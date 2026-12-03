"""Private owned nodes as input dependencies in the real canonical fitting graph."""

import math
import pickle
from copy import deepcopy

import numpy as np
import pytest
from scipy.special import voigt_profile

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._computed_model import (
    _with_computed_quantities,
)
from spectrochempy.analysis.curvefitting._continuous_profiles import (
    _continuous_peak_model,
)
from spectrochempy.analysis.curvefitting._continuous_profiles import _voigt_area_model
from spectrochempy.analysis.curvefitting._continuous_profiles import _voigt_height_model

F = float(np.sqrt(8 * np.log(2)))


def chain(typed=False):
    units = {"axis_unit": "Hz", "signal_unit": "V"} if typed else {}
    first = _continuous_peak_model(
        "gaussian", intensity="height", width="fwhm", prefix="p_", **units
    )
    second = _continuous_peak_model(
        "gaussian", intensity="area", width="sigma", prefix="q_", **units
    )
    third = _continuous_peak_model(
        "lorentzian", intensity="height", width="gamma", prefix="r_", **units
    )
    model = first + (second + third)
    values = {
        "p_height": 2.3,
        "p_center": -1.5,
        "p_fwhm": 1.1,
        "q_area": 1.2,
        "q_center": 0.3,
        "q_sigma": 0.5,
        "r_height": 0.7,
        "r_center": 1.9,
        "r_gamma": 0.6,
    }
    factors = dict.fromkeys(values, 1.0)
    if typed:
        factors.update(p_height=0.001, p_fwhm=1000, q_sigma=1000, r_gamma=0.001)
        values = {
            name: scp.Parameter(
                value / factors[name],
                unit="mV"
                if name == "p_height"
                else "kHz"
                if factors[name] == 1000
                else "mHz"
                if name == "r_gamma"
                else "V*Hz"
                if name == "q_area"
                else "V"
                if name == "r_height"
                else "Hz",
                backend_unit="V"
                if name.endswith("height")
                else "V*Hz"
                if name.endswith("area")
                else "Hz",
                diagnostic_reference=1
                * scp.ur(
                    "V"
                    if name.endswith("height")
                    else "V*Hz"
                    if name.endswith("area")
                    else "Hz"
                ),
            )
            for name, value in values.items()
        }
    params = model.make_params(**values)
    for name in ("p_center", "q_center", "r_center"):
        params[name].set(vary=False)
    params["p_fwhm"].set(min=0.2 / factors["p_fwhm"], max=2 / factors["p_fwhm"])
    params["q_sigma"].set(expr="p_sigma")
    params["r_gamma"].set(expr="q_fwhm/2")
    return model, params, factors


def data(typed=False, voigt=False):
    x = np.linspace(-5, 5, 171)[::-1]
    x += 0.001 * np.sin(np.arange(x.size))
    if voigt:
        c = voigt_profile(0, 0.7, 0.4)
        y = (
            2.8
            / c
            * (voigt_profile(x + 1.3, 0.7, 0.4) + voigt_profile(x - 1.4, 0.7, 0.4))
        )
    else:
        sigma = 1.4 / F
        y = 2.8 * np.exp(-0.5 * ((x + 1.5) / sigma) ** 2)
        y += (
            1.7 * np.exp(-0.5 * ((x - 0.3) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
        )
        y += 0.9 / (1 + ((x - 1.9) / 0.7) ** 2)
    y += 0.0001 * np.cos(np.arange(x.size))
    return scp.NDDataset(
        y * (1000 if typed else 1),
        units="mV" if typed else None,
        coordset=[scp.Coord(x, units="Hz" if typed else None, rounding=False)],
        mask=np.arange(x.size) % 17 == 0,
    )


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize(
    "transport",
    [deepcopy, lambda model: pickle.loads(pickle.dumps(model))],  # noqa: S301
)
def test_owned_width_chain_matches_expanded_graph_covariance_and_independent_fits(
    typed, transport
):
    model, params, factors = chain(typed)
    model = transport(model)
    expanded = params.copy()
    expanded["q_sigma"].set(expr=f"p_fwhm/{F!r}")
    expanded["r_gamma"].set(expr=f"q_sigma*{F!r}/2")
    ds = data(typed)
    fit = scp.Optimize(model=model, params=params, bounds_mode="native")
    other = scp.Optimize(model=model, params=params, bounds_mode="native")
    result = fit.fit(ds).result
    reference = (
        scp.Optimize(model=model, params=expanded, bounds_mode="native").fit(ds).result
    )
    assert result.parameter_names == reference.parameter_names
    assert set(result.parameter_names) == {"p_height", "p_fwhm", "q_area", "r_height"}
    np.testing.assert_array_equal(result.covariance, reference.covariance)
    np.testing.assert_array_equal(result.stderr, reference.stderr)
    np.testing.assert_array_equal(result.residuals.data, reference.residuals.data)
    assert result.params["q_sigma"].value * factors["q_sigma"] == pytest.approx(
        result.params["p_sigma"].value
    )
    assert result.params["r_gamma"].value * factors["r_gamma"] == pytest.approx(
        result.params["q_fwhm"].value / 2
    )
    assert result.params["q_sigma"].stderr * factors["q_sigma"] == pytest.approx(
        result.params["p_sigma"].stderr
    )
    assert result.params["r_gamma"].stderr * factors["r_gamma"] == pytest.approx(
        result.params["p_fwhm"].stderr * factors["p_fwhm"] / 2
    )
    retained = result.params
    other.fit(ds * 1.2)
    fit.fit(ds * 0.9)
    assert retained["p_area"].value != pytest.approx(
        other.result.params["p_area"].value
    )
    assert retained["p_area"].value != pytest.approx(fit.result.params["p_area"].value)
    assert params["q_sigma"].expr == "p_sigma"
    assert params["p_height"].value == 2.3 / factors["p_height"]
    initial = fit.initial_params
    initial["p_sigma"].set(expr="p_fwhm")
    assert fit.initial_params["p_sigma"].expr != initial["p_sigma"].expr


@pytest.mark.parametrize("typed", [False, True])
def test_voigt_owned_area_feeds_second_peak_and_propagates_correlated_errors(typed):
    units = {"axis_unit": "Hz", "signal_unit": "V"} if typed else {}
    first = _voigt_height_model(prefix="p_", **units)
    second = _voigt_area_model(prefix="q_", **units)
    model = first + second
    values = {
        "p_height": 2.3,
        "p_center": -1.3,
        "p_sigma": 0.55,
        "p_gamma": 0.3,
        "q_area": 2,
        "q_center": 1.4,
        "q_sigma": 0.55,
        "q_gamma": 0.3,
    }
    if typed:
        values = {
            n: scp.Parameter(
                v,
                unit="V"
                if n.endswith("height")
                else "V*Hz"
                if n.endswith("area")
                else "Hz",
                backend_unit="V"
                if n.endswith("height")
                else "V*Hz"
                if n.endswith("area")
                else "Hz",
                diagnostic_reference=1
                * scp.ur(
                    "V"
                    if n.endswith("height")
                    else "V*Hz"
                    if n.endswith("area")
                    else "Hz"
                ),
            )
            for n, v in values.items()
        }
    params = model.make_params(**values)
    for n in ("p_center", "q_center"):
        params[n].set(vary=False)
    for n in ("p_sigma", "p_gamma"):
        params[n].set(min=0.05, max=2)
    params["q_area"].set(expr="p_area")
    params["q_sigma"].set(expr="p_sigma")
    params["q_gamma"].set(expr="p_gamma")
    reference = params.copy()
    reference["q_area"].set(expr=first._computed_quantities["p_area"].expr)
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native")
        .fit(data(typed, True))
        .result
    )
    plain = (
        scp.Optimize(model=model, params=reference, bounds_mode="native")
        .fit(data(typed, True))
        .result
    )
    np.testing.assert_array_equal(result.covariance, plain.covariance)
    np.testing.assert_array_equal(result.residuals.data, plain.residuals.data)
    h, s, g = (result.params["p_" + n].value for n in ("height", "sigma", "gamma"))
    c = voigt_profile(0, s, g)
    derivatives = []
    for index, value in enumerate((s, g)):
        step = value * 1e-4
        samples = []
        for offset in (2, 1, -1, -2):
            widths = [s, g]
            widths[index] += offset * step
            samples.append(voigt_profile(0, *widths))
        derivatives.append(
            (-samples[0] + 8 * samples[1] - 8 * samples[2] + samples[3]) / (12 * step)
        )
    gradient = np.array(
        [
            {
                "p_height": 1 / c,
                "p_sigma": -h * derivatives[0] / c**2,
                "p_gamma": -h * derivatives[1] / c**2,
            }[n]
            for n in result.parameter_names
        ]
    )
    expected = math.sqrt(gradient @ result.covariance @ gradient)
    for n in ("p_area", "q_area"):
        assert result.params[n].value == pytest.approx(h / c)
        assert result.params[n].stderr == pytest.approx(expected, rel=2e-7)
        assert result.params[n].uncertainty_status == "available_first_order"
    assert result.params["q_height"].value == pytest.approx(h)
    assert result.params["q_height"].stderr == pytest.approx(
        result.params["p_height"].stderr, rel=2e-7
    )


@pytest.mark.parametrize(
    "problem,pattern",
    [
        ("cycle", "Cyclic"),
        ("unknown", "Unknown expression"),
        ("negative", "positive"),
        ("units", "unit|dimension"),
        ("owned", "model-owned"),
    ],
)
def test_invalid_owned_input_dependencies_fail_before_fitting(problem, pattern):
    model, params, _ = chain(problem == "units")
    if problem == "cycle":
        params["p_fwhm"].set(expr="q_fwhm")
    elif problem == "unknown":
        params["q_sigma"].set(expr="absent")
    elif problem == "negative":
        params["q_sigma"].set(expr="-p_sigma")
    elif problem == "units":
        params["q_sigma"].set(expr="p_area")
    else:
        params["p_sigma"].set(expr="p_fwhm")
    with pytest.raises(ValueError, match=pattern):
        scp.Optimize(model=model, params=params, bounds_mode="native")


def test_auxiliary_must_reach_a_callable_input_even_through_owned_nodes():
    model, params, _ = chain()
    model = _with_computed_quantities(
        model, {"extra_width": scp.Parameter(expr="scale*p_sigma")}
    )
    params = model.make_params(
        **{n: p for n, p in params.items() if n not in model._computed_quantities}
    )
    params.add("scale", 1, vary=False)
    with pytest.raises(ValueError, match="Unused auxiliary"):
        scp.Optimize(model=model, params=params)
    params["q_sigma"].set(expr="extra_width")
    scp.Optimize(model=model, params=params)


@pytest.mark.parametrize("fixed", [False, True])
def test_source_exclusions_and_constants_survive_owned_input_chain(fixed):
    model, params, _ = chain()
    if fixed:
        params["p_fwhm"].set(vary=False)
    fit = scp.Optimize(
        model=model,
        params=params,
        bounds_mode="native",
        **({} if fixed else {"max_fun_calls": 1}),
    )
    result = fit.fit(data()).result
    for n in ("p_sigma", "q_sigma", "q_fwhm", "r_gamma"):
        assert result.params[n].stderr is None
        if fixed:
            assert result.params[n].uncertainty_status == "constant_relation"
        else:
            assert result.params[n].source_reason == "not_converged"
