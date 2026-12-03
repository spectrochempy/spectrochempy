"""Private height-coordinate Voigt: physical normalization and owned area."""

import inspect
import math
from copy import deepcopy

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import voigt_profile

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._continuous_profiles import (
    _continuous_peak_model,
)
from spectrochempy.analysis.curvefitting._continuous_profiles import _voigt_area_model
from spectrochempy.analysis.curvefitting._continuous_profiles import _voigt_height_model


def model(typed=False, prefix="p_"):
    return _voigt_height_model(
        prefix=prefix, **({"axis_unit": "Hz", "signal_unit": "V"} if typed else {})
    )


def normalized(x, height, center, sigma, gamma):
    return (
        height
        * voigt_profile(x - center, sigma, gamma)
        / voigt_profile(0, sigma, gamma)
    )


@pytest.mark.parametrize("sigma,gamma", [(0.2, 0.7), (0.8, 0.15), (1.3, 0.6)])
@pytest.mark.parametrize("height", [-2.8, 0, 2.8])
def test_signed_center_height_integral_and_sampling_independence(sigma, gamma, height):
    peak = model()
    kernel = peak._parts[0][0]
    assert tuple(inspect.signature(kernel).parameters) == (
        "x",
        "height",
        "center",
        "sigma",
        "gamma",
    )
    x = np.array([-3.7, -1.2, 0.1, 0.4, 0.8, 1.7, 4.1])
    center = 0.4
    actual = kernel(x, height, center, sigma, gamma)
    np.testing.assert_allclose(
        actual, normalized(x, height, center, sigma, gamma), rtol=2e-13, atol=0
    )
    assert actual[3] == pytest.approx(height, rel=2e-13, abs=0)
    np.testing.assert_array_equal(
        kernel(x[::-1], height, center, sigma, gamma), actual[::-1]
    )
    dense = np.sort(np.r_[x, [-2, 0.2, 1.9]])
    np.testing.assert_array_equal(
        kernel(dense, height, center, sigma, gamma)[np.searchsorted(dense, x)], actual
    )
    integral = quad(
        lambda point: kernel(np.array([point]), height, center, sigma, gamma)[0],
        -np.inf,
        np.inf,
    )[0]
    assert integral == pytest.approx(
        height / voigt_profile(0, sigma, gamma), rel=2e-10, abs=1e-13
    )


@pytest.mark.parametrize("zero", ["sigma", "gamma"])
@pytest.mark.parametrize("height", [-2.8, 0, 2.8])
def test_pure_branches_are_exact_existing_height_profiles(zero, height):
    family, width = (
        ("lorentzian", "gamma") if zero == "sigma" else ("gaussian", "sigma")
    )
    pure = _continuous_peak_model(family, intensity="height", width=width)._parts[0][0]
    kernel = model()._parts[0][0]
    x = np.array([-2.4, -0.5, 0.2, 0.7, 1.1, 3.2])
    sigma, gamma = (0, 0.7) if zero == "sigma" else (0.7, 0)
    actual = kernel(x, height, 0.2, sigma, gamma)
    np.testing.assert_array_equal(actual, pure(x, height, 0.2, 0.7))
    np.testing.assert_allclose(
        kernel(x, height, 0.2, sigma or 1e-9, gamma or 1e-9),
        actual,
        rtol=0,
        atol=5e-9 * abs(height),
    )


def configured(peak, typed=False):
    factors = {"height": 0.001, "center": 0.001, "sigma": 1000, "gamma": 0.001}
    units = {"height": "mV", "center": "mHz", "sigma": "kHz", "gamma": "mHz"}
    values = {}
    for name, value in [
        ("height", 2.3),
        ("center", 0.1),
        ("sigma", 0.55),
        ("gamma", 0.3),
    ]:
        physical = "V" if name == "height" else "Hz"
        values["p_" + name] = (
            scp.Parameter(
                value / factors[name],
                unit=units[name],
                backend_unit=physical,
                diagnostic_reference=1 * scp.ur(physical),
            )
            if typed
            else value
        )
    params = peak.make_params(**values)
    for name in ("sigma", "gamma"):
        f = factors[name] if typed else 1
        params["p_" + name].set(min=0.05 / f, max=2 / f)
    return params


def data(typed=False, sign=1):
    x = np.linspace(-5, 5, 121)[::-1]
    x += 0.002 * np.sin(np.arange(x.size))
    y = normalized(x, sign * 2.8, 0.2, 0.7, 0.4) + 0.0001 * np.cos(np.arange(x.size))
    return scp.NDDataset(
        y * (1000 if typed else 1),
        units="mV" if typed else None,
        coordset=[
            scp.Coord(
                x * (1000 if typed else 1),
                units="mHz" if typed else None,
                rounding=False,
            )
        ],
        mask=np.arange(x.size) % 17 == 0,
    )


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_fit_owned_area_mixed_units_full_covariance_and_independent_refit(typed, sign):
    peak = model(typed)
    params = configured(peak, typed)
    params["p_height"].set(value=params["p_height"].value * sign)
    ds = data(typed, sign)
    fit = scp.Optimize(model=peak, params=params, bounds_mode="native").fit(ds)
    result = fit.result
    area = result.params["p_area"]
    factors = (
        {"p_height": 0.001, "p_center": 0.001, "p_sigma": 1000, "p_gamma": 0.001}
        if typed
        else dict.fromkeys(result.parameter_names, 1)
    )
    h, s, g = (
        result.params["p_" + n].value * factors["p_" + n]
        for n in ("height", "sigma", "gamma")
    )
    c = voigt_profile(0, s, g)

    def partial(index):
        widths = [s, g]
        step = widths[index] * 1e-4
        values = []
        for offset in (2, 1, -1, -2):
            v = widths.copy()
            v[index] += offset * step
            values.append(voigt_profile(0, *v))
        return (-values[0] + 8 * values[1] - 8 * values[2] + values[3]) / (12 * step)

    physical = {
        "p_height": 1 / c,
        "p_center": 0,
        "p_sigma": -h * partial(0) / c**2,
        "p_gamma": -h * partial(1) / c**2,
    }
    gradient = np.array([physical[n] * factors[n] for n in result.parameter_names])
    assert area.value == pytest.approx(h / c, rel=2e-13)
    assert area.stderr == pytest.approx(
        math.sqrt(gradient @ result.covariance @ gradient), rel=2e-7
    )
    assert not np.isclose(
        area.stderr,
        math.sqrt(np.sum(gradient**2 * np.diag(result.covariance))),
        rtol=0.01,
        atol=0,
    )
    assert area.kind == "linked" and area.uncertainty_status == "available_first_order"
    assert area.unit == (scp.ur.V * scp.ur.Hz if typed else None)
    plain = params.copy()
    for n in peak._computed_quantities:
        del plain[n]
    reference = scp.Optimize(
        model=peak._source_model, params=plain, bounds_mode="native"
    ).fit(ds)
    for one, two in [
        (result.covariance, reference.result.covariance),
        (result.stderr, reference.result.stderr),
        (fit.jacobian, reference.jacobian),
        (result.residuals.data, reference.result.residuals.data),
    ]:
        np.testing.assert_array_equal(one, two)
    retained = result.params
    copied = deepcopy(fit)
    copied.fit(ds * 1.2)
    assert copied.result.params["p_area"].value == pytest.approx(
        area.value * 1.2, rel=2e-5
    )
    assert retained["p_area"].value == area.value
    assert params["p_height"].value == sign * (2300 if typed else 2.3)
    assert "p_area" in fit.report()


@pytest.mark.parametrize("typed", [False, True])
def test_area_and_height_components_compose_with_explicit_shared_widths(typed):
    options = {"axis_unit": "Hz", "signal_unit": "V"} if typed else {}
    p = model(typed)
    q = _voigt_area_model(prefix="q_", **options)

    def background(x, offset):
        return np.full_like(x, offset)

    bg = scp.Model(
        background,
        prefix="b_",
        **(
            {"input_units": {"x": "Hz", "offset": "V"}, "output_unit": "V"}
            if typed
            else {}
        ),
    )
    peak = p + q + bg
    params = peak.make_params(
        b_offset=0.1,
        p_height=2.3,
        p_center=-1,
        p_sigma=0.7,
        p_gamma=0.4,
        q_area=1.5,
        q_center=1,
        q_sigma=0.7,
        q_gamma=0.4,
    )
    for n, param in params.items():
        if typed and param.vary:
            param.set(backend_unit=param.unit, diagnostic_reference=1 * param.unit)
        if n.endswith(("sigma", "gamma")) and param.expr is None:
            param.set(min=0.05, max=2)
    params["q_sigma"].set(expr="p_sigma")
    params["q_gamma"].set(expr="p_gamma")
    x = np.linspace(-6, 6, 151)
    ds = scp.NDDataset(
        normalized(x, 2.8, -1, 0.7, 0.4)
        + 1.4 * voigt_profile(x - 1, 0.7, 0.4)
        + 0.2
        + 0.0001 * np.cos(np.arange(x.size)),
        coordset=[scp.Coord(x, units="Hz" if typed else None, rounding=False)],
        units="V" if typed else None,
    )
    result = (
        scp.Optimize(model=peak, params=params, bounds_mode="native").fit(ds).result
    )
    c = voigt_profile(0, result.params["p_sigma"].value, result.params["p_gamma"].value)
    assert result.params["p_area"].value == pytest.approx(
        result.params["p_height"].value / c, rel=2e-13
    )
    assert result.params["q_height"].value == pytest.approx(
        result.params["q_area"].value * c, rel=2e-13
    )
    assert result.params["p_area"].stderr > 0 and result.params["q_height"].stderr > 0
    assert (
        len(peak._expression_functions) == 2
        and len(p._expression_functions) == len(q._expression_functions) == 1
    )


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("zero", ["height", "sigma", "gamma"])
def test_fixed_zero_height_or_pure_limit_keeps_area_error_unavailable(typed, zero):
    peak = model(typed)
    params = configured(peak, typed)
    for p in params.values():
        if p.expr is None:
            p.set(vary=False)
    params["p_" + zero].set(value=0, min=None, max=None)
    result = (
        scp.Optimize(model=peak, params=params, bounds_mode="native")
        .fit(data(typed))
        .result
    )
    factors = (
        {"height": 0.001, "sigma": 1000, "gamma": 0.001}
        if typed
        else dict.fromkeys(("height", "sigma", "gamma"), 1)
    )
    h, s, g = (
        result.params["p_" + n].value * factors[n] for n in ("height", "sigma", "gamma")
    )
    assert result.params["p_area"].value == pytest.approx(
        h / voigt_profile(0, s, g), rel=2e-13
    )
    assert result.params["p_area"].stderr is None
    assert result.params["p_area"].uncertainty_status == "constant_relation"


@pytest.mark.parametrize(
    "sigma,gamma,height",
    [(1, 1, 1e308), (1e-100, 0, 1e-300), (1e-320, 0, 1), (1e-320, 1, 1)],
)
def test_nonrepresentable_conversion_or_density_is_refused(sigma, gamma, height):
    peak = model()
    kernel = peak._parts[0][0]
    with pytest.raises(ValueError, match="range|finite"):
        kernel(np.array([0, 1]), height, 0, sigma, gamma)
    params = peak.make_params(p_height=height, p_center=0, p_sigma=sigma, p_gamma=gamma)
    for p in params.values():
        if p.expr is None:
            p.set(vary=False)
    with pytest.raises(ValueError, match="range|finite"):
        scp.Optimize(model=peak, params=params, bounds_mode="native").fit(
            scp.NDDataset([0, 0], coordset=[scp.Coord([0, 1], rounding=False)])
        )


@pytest.mark.parametrize("sigma,gamma", [(-1, 0.4), (0.7, -1), (0, 0)])
def test_domain_rejected_before_fit(sigma, gamma):
    peak = model()
    params = peak.make_params(p_height=0, p_center=0, p_sigma=sigma, p_gamma=gamma)
    for p in params.values():
        if p.expr is None:
            p.set(vary=False)
    with pytest.raises(ValueError, match="nonnegative|not both"):
        scp.Optimize(model=peak, params=params, bounds_mode="native")


def test_owned_area_role_and_source_covariance_exclusion():
    peak = model()
    params = configured(peak)
    with pytest.raises(ValueError, match="Cannot override"):
        peak.make_params(p_area=1)
    invalid = params.copy()
    invalid["p_height"].set(expr="p_area")
    with pytest.raises(ValueError, match="Cyclic|Result-only"):
        scp.Optimize(model=peak, params=invalid, bounds_mode="native")
    params["p_sigma"].set(max=0.6)
    result = (
        scp.Optimize(model=peak, params=params, bounds_mode="native").fit(data()).result
    )
    assert result.covariance_reason == "active_bounds"
    assert result.params["p_area"].stderr is None
    assert result.params["p_area"].source_reason == "active_bounds"


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("zero", ["sigma", "gamma"])
def test_linked_zero_width_with_other_free_parameters_matches_pure_height_fit(
    typed, zero
):
    peak = model(typed)
    params = configured(peak, typed)
    params["p_" + zero].set(expr="0*p_center", min=None, max=None)
    family, width = (
        ("lorentzian", "gamma") if zero == "sigma" else ("gaussian", "sigma")
    )
    pure = _continuous_peak_model(
        family,
        intensity="height",
        width=width,
        prefix="p_",
        **({"axis_unit": "Hz", "signal_unit": "V"} if typed else {}),
    )
    fit = scp.Optimize(model=peak, params=params, bounds_mode="native").fit(data(typed))
    reference = scp.Optimize(
        model=pure,
        params=pure.make_params(
            **{n: params[n] for n in ("p_height", "p_center", "p_" + width)}
        ),
        bounds_mode="native",
    ).fit(data(typed))
    np.testing.assert_array_equal(fit.result.covariance, reference.result.covariance)
    np.testing.assert_array_equal(
        fit.result.residuals.data, reference.result.residuals.data
    )
    assert fit.result.params["p_" + zero].value == 0
    assert fit.result.params["p_" + zero].stderr is None
    assert fit.result.params["p_area"].stderr == pytest.approx(
        reference.result.params["p_area"].stderr, rel=2e-6
    )
