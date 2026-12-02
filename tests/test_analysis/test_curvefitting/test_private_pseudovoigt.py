"""Private pseudo-Voigt area fractions: independent physics and real fits."""

import inspect
import math
from copy import deepcopy

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import cauchy
from scipy.stats import norm

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._continuous_profiles import (
    _continuous_peak_model,
)

CG = math.sqrt(4 * math.log(2) / math.pi)
CL = 2 / math.pi


def reference(x, intensity, value, center, fwhm, fraction):
    gaussian = norm(loc=center, scale=fwhm / math.sqrt(8 * math.log(2)))
    lorentz = cauchy(loc=center, scale=fwhm / 2)
    density = fraction * gaussian.pdf(x) + (1 - fraction) * lorentz.pdf(x)
    return (
        value
        * density
        / ((fraction * CG + (1 - fraction) * CL) / fwhm if intensity == "height" else 1)
    )


def model(intensity="height", prefix="p_", typed=False):
    return _continuous_peak_model(
        "pseudovoigt",
        intensity=intensity,
        width="fwhm",
        prefix=prefix,
        **({"axis_unit": "Hz", "signal_unit": "V"} if typed else {}),
    )


@pytest.mark.parametrize("intensity", ["area", "height"])
@pytest.mark.parametrize("fraction", [0, 0.2, 0.5, 0.8, 1])
@pytest.mark.parametrize("sign", [-1, 0, 1])
def test_reference_signed_area_half_height_and_grid_invariance(
    intensity, fraction, sign
):
    kernel = model(intensity)._parts[0][0]
    center, fwhm, value = 1.25, 0.7, sign * 2.8
    x = np.array([-4, -1.7, -0.5, 0.1, 1.7, 2.9, 6.2])
    expected = reference(x, intensity, value, center, fwhm, fraction)
    np.testing.assert_allclose(
        kernel(x, value, center, fwhm, fraction), expected, rtol=2e-13, atol=1e-15
    )
    np.testing.assert_allclose(
        kernel(x[::-1], value, center, fwhm, fraction),
        expected[::-1],
        rtol=2e-13,
        atol=1e-15,
    )
    extra = np.sort(np.r_[x, center])
    np.testing.assert_allclose(
        kernel(extra, value, center, fwhm, fraction)[np.searchsorted(extra, x)],
        expected,
        rtol=2e-13,
        atol=1e-15,
    )
    height = kernel(np.array([center]), value, center, fwhm, fraction)[0]
    np.testing.assert_allclose(
        kernel(
            np.array([center - fwhm / 2, center + fwhm / 2]),
            value,
            center,
            fwhm,
            fraction,
        ),
        height / 2,
        rtol=2e-14,
        atol=1e-15,
    )
    area = quad(
        lambda point: kernel(np.array([point]), value, center, fwhm, fraction)[0],
        -np.inf,
        np.inf,
    )[0]
    expected_area = (
        value
        if intensity == "area"
        else value * fwhm / (fraction * CG + (1 - fraction) * CL)
    )
    assert area == pytest.approx(expected_area, rel=1e-10, abs=1e-12)
    if fraction in (0, 1):
        pure = _continuous_peak_model(
            "gaussian" if fraction == 1 else "lorentzian",
            intensity=intensity,
            width="fwhm",
        )._parts[0][0]
        np.testing.assert_array_equal(
            kernel(x, value, center, fwhm, fraction), pure(x, value, center, fwhm)
        )


def configured(peak, intensity, typed=False):
    values = {intensity: 2, "center": 0.1, "fwhm": 1.2, "gaussian_fraction": 0.4}
    if typed:
        units = {
            intensity: "mV*Hz" if intensity == "area" else "mV",
            "center": "mHz",
            "fwhm": "kHz",
            "gaussian_fraction": "percent",
        }
        factors = {
            intensity: 0.001,
            "center": 0.001,
            "fwhm": 1000,
            "gaussian_fraction": 0.01,
        }
        backend = {
            intensity: "V*Hz" if intensity == "area" else "V",
            "center": "Hz",
            "fwhm": "mHz",
            "gaussian_fraction": "dimensionless",
        }
        for name, value in values.copy().items():
            unit = "V*Hz" if intensity == "area" else "V"
            reference_unit = (
                "dimensionless"
                if name == "gaussian_fraction"
                else unit
                if name == intensity
                else "Hz"
            )
            values[name] = scp.Parameter(
                value / factors[name],
                unit=units[name],
                backend_unit=backend[name],
                diagnostic_reference=1 * scp.ur(reference_unit),
            )
    params = peak.make_params(**{"p_" + name: value for name, value in values.items()})
    params["p_fwhm"].set(min=0.0001 if typed else 0.1, max=0.003 if typed else 3)
    params["p_gaussian_fraction"].set(min=0, max=100 if typed else 1)
    return params


def data(intensity, typed=False):
    x = np.linspace(-4, 4, 161)[::-1]
    x += 0.002 * np.sin(np.arange(x.size))
    y = reference(x, intensity, 2.8, 0.2, 1.4, 0.65) + 0.0005 * np.cos(
        np.arange(x.size)
    )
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


@pytest.mark.parametrize("intensity", ["area", "height"])
@pytest.mark.parametrize("typed", [False, True])
def test_actual_fits_correlated_errors_percent_and_unchanged_free_covariance(
    intensity, typed
):
    peak = model(intensity, typed=typed)
    params = configured(peak, intensity, typed)
    fit = scp.Optimize(model=peak, params=params, bounds_mode="native").fit(
        data(intensity, typed)
    )
    result = fit.result
    plain_params = params.copy()
    for name in peak._computed_quantities:
        del plain_params[name]
    plain = (
        scp.Optimize(
            model=peak._source_model, params=plain_params, bounds_mode="native"
        )
        .fit(data(intensity, typed))
        .result
    )
    np.testing.assert_array_equal(result.covariance, plain.covariance)
    np.testing.assert_array_equal(result.stderr, plain.stderr)
    np.testing.assert_array_equal(result.residuals.data, plain.residuals.data)
    assert result.parameter_names == plain.parameter_names
    fi, fw, fe = (0.001, 1000, 0.01) if typed else (1, 1, 1)
    amount = result.params["p_" + intensity].value * fi
    width = result.params["p_fwhm"].value * fw
    eta = result.params["p_gaussian_fraction"].value * fe
    assert amount == pytest.approx(2.8, rel=0.002)
    assert width == pytest.approx(1.4, rel=0.002)
    assert eta == pytest.approx(0.65, rel=0.003)
    d = eta * CG + (1 - eta) * CL
    target = "height" if intensity == "area" else "area"
    expected = amount * d / width if intensity == "area" else amount * width / d
    derivatives = {
        "p_" + intensity: fi * (d / width if intensity == "area" else width / d),
        "p_fwhm": fw * (-expected / width if intensity == "area" else expected / width),
        "p_gaussian_fraction": fe
        * (
            amount * (CG - CL) / width
            if intensity == "area"
            else -amount * width * (CG - CL) / d**2
        ),
        "p_center": 0,
    }
    gradient = np.array([derivatives[name] for name in result.parameter_names])
    estimate = result.params["p_" + target]
    assert estimate.value == pytest.approx(expected, rel=1e-12)
    assert estimate.stderr == pytest.approx(
        np.sqrt(gradient @ result.covariance @ gradient), rel=2e-5
    )
    assert estimate.uncertainty_status == "available_first_order"
    if typed:
        assert estimate.unit == scp.ur("V" if target == "height" else "V*Hz")
    assert params["p_gaussian_fraction"].value == (40 if typed else 0.4)


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize(
    "change",
    [
        "negative",
        "above",
        "no_bounds",
        "wide_bounds",
        "linked_negative",
        "linked_above",
    ],
)
def test_fraction_domain_before_fit_in_declared_units(typed, change):
    peak = model(typed=typed)
    params = configured(peak, "height", typed)
    p = params["p_gaussian_fraction"]
    if change in ("negative", "above"):
        p.set(
            min=None,
            max=None,
            vary=False,
            value=(-1 if change == "negative" else 101)
            if typed
            else (-0.01 if change == "negative" else 1.01),
        )
    elif change == "no_bounds":
        p.set(min=None, max=None)
    elif change == "wide_bounds":
        p.set(min=0, max=101 if typed else 1.01)
    else:
        params["p_gaussian_fraction"] = scp.Parameter(
            expr="-0.1" if change == "linked_negative" else "1.1",
            **({"unit": "percent", "backend_unit": "dimensionless"} if typed else {}),
        )
    with pytest.raises(ValueError, match=r"fraction|within|\[0, 1\]"):
        scp.Optimize(model=peak, params=params, bounds_mode="native")


@pytest.mark.parametrize("intensity", ["area", "height"])
def test_fraction_links_composition_copy_and_common_parity(intensity):
    first = model(intensity, prefix="p_")
    second = model(intensity, prefix="q_")
    peak = scp.LinearModel(prefix="bg_") + first + second
    params = peak.make_params(
        **{
            "p_" + intensity: 2,
            "p_center": -0.8,
            "p_fwhm": 1.2,
            "p_gaussian_fraction": 0.4,
            "q_" + intensity: 1,
            "q_center": 1,
            "q_fwhm": scp.Parameter(expr="p_fwhm"),
            "q_gaussian_fraction": scp.Parameter(expr="p_gaussian_fraction"),
        }
    )
    params["p_fwhm"].set(min=0.1, max=3)
    params["p_gaussian_fraction"].set(min=0, max=1)
    for name in ("p_center", "q_center"):
        params[name].set(vary=False)
    x = np.linspace(-4, 4, 151)
    y = (
        reference(x, intensity, 2.8, -0.8, 1.4, 0.65)
        + reference(x, intensity, 1.3, 1, 1.4, 0.65)
        + 0.2
        + 0.01 * x
        + 0.0005 * np.cos(np.arange(x.size))
    )
    ds = scp.NDDataset(
        y, coordset=[scp.Coord(x, rounding=False)], mask=np.arange(x.size) % 17 == 0
    )
    one = scp.Optimize(model=peak, params=params, bounds_mode="native").fit(ds)
    retained = one.result.params
    two = scp.Optimize(model=deepcopy(peak), params=params, bounds_mode="native").fit(
        ds * 1.2
    )
    target = "p_height" if intensity == "area" else "p_area"
    assert retained[target].value != pytest.approx(two.result.params[target].value)
    assert retained[target].stderr > 0
    assert (
        retained["p_gaussian_fraction"].value == retained["q_gaussian_fraction"].value
    )
    assert params["p_gaussian_fraction"].value == 0.4
    inputs = {n: p for n, p in params.items() if n not in peak._computed_quantities}
    aliases = {name: "p" + chr(ord("a") + i) for i, name in enumerate(sorted(inputs))}
    declarations = []
    for name in sorted(inputs):
        p = inputs[name]
        if p.expr is not None:
            declarations.append(f"> {aliases[name]}: {aliases[p.expr]} ")
        else:
            declarations.append(
                f"{'$' if p.vary else '*'} {aliases[name]}: {p.value}, {p.min if p.min is not None else 'none'}, {p.max if p.max is not None else 'none'}"
            )
    script = "COMMON:\n" + "\n".join(declarations)
    functions = {}
    for i, (function, prefix, defaults) in enumerate(peak._parts):
        label = f"part{i}"

        def adapter(x, *values, function=function):
            return function(x, *values)

        arguments = ["x", *[f"a{j}" for j in range(len(defaults))]]
        adapter.__signature__ = inspect.Signature(
            inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for n in arguments
        )
        functions[label] = adapter
        script += f"\nMODEL: {label}\nshape: {label}\n" + "\n".join(
            f"> a{j}: {aliases[prefix + local]}" for j, local in enumerate(defaults)
        )
    common = scp.Optimize(
        usermodels=functions,
        script="",
        bounds_mode="native",
        autobase=False,
        autoampl=False,
        amplitude_mode="area",
    )
    common.script = script
    common.fit(ds)
    np.testing.assert_array_equal(
        one.result.residuals.data, common.result.residuals.data
    )
    np.testing.assert_array_equal(one.jacobian, common.jacobian)
    np.testing.assert_array_equal(one.result.covariance, common.result.covariance)


@pytest.mark.parametrize("fraction", [0, 1])
@pytest.mark.parametrize("intensity", ["area", "height"])
def test_pure_limit_fits_and_constant_fraction(fraction, intensity):
    peak = model(intensity)
    params = configured(peak, intensity)
    params["p_gaussian_fraction"].set(value=fraction, vary=False, min=None, max=None)
    ds = data(intensity)
    result = (
        scp.Optimize(model=peak, params=params, bounds_mode="native").fit(ds).result
    )
    pure = _continuous_peak_model(
        "gaussian" if fraction else "lorentzian",
        intensity=intensity,
        width="fwhm",
        prefix="p_",
    )
    pure_params = params.copy()
    del pure_params["p_gaussian_fraction"]
    for name in list(pure_params):
        if name in peak._computed_quantities:
            del pure_params[name]
    for name, p in pure.make_params(**dict(pure_params)).items():
        pure_params[name] = p
    expected = (
        scp.Optimize(model=pure, params=pure_params, bounds_mode="native")
        .fit(ds)
        .result
    )
    np.testing.assert_array_equal(result.residuals.data, expected.residuals.data)
    np.testing.assert_array_equal(result.covariance, expected.covariance)
    assert result.params["p_gaussian_fraction"].stderr is None


def test_runtime_fraction_refusal_and_no_pseudo_sigma():
    peak = model()
    kernel = peak._parts[0][0]
    for fraction in (-0.001, 1.001, np.nan, np.inf):
        with pytest.raises(ValueError):
            kernel(np.array([0, 1]), 2, 0, 1, fraction)
    assert set(
        peak.make_params(p_height=2, p_center=0, p_fwhm=1, p_gaussian_fraction=0.4)
    ) == {"p_area", "p_height", "p_center", "p_fwhm", "p_gaussian_fraction"}
    with pytest.raises(ValueError):
        _continuous_peak_model("pseudovoigt", intensity="height", width="sigma")


def test_bound_source_exclusion_and_no_fraction_clamping():
    peak = model()
    params = configured(peak, "height")
    for name in ("p_height", "p_center", "p_fwhm"):
        params[name].set(vary=False)
    x = np.linspace(-4, 4, 81)
    y = reference(x, "height", 2, 0.1, 1.2, -0.25)
    ds = scp.NDDataset(y, coordset=[scp.Coord(x, rounding=False)])
    result = (
        scp.Optimize(model=peak, params=params, bounds_mode="native").fit(ds).result
    )
    assert result.covariance_reason == "active_bounds"
    assert result.params["p_area"].stderr is None
    assert result.params["p_area"].source_reason == "active_bounds"


@pytest.mark.parametrize("start", [0, 1])
def test_native_fraction_endpoint_starts_preserve_initial_configuration(start):
    peak = model()
    params = configured(peak, "height")
    params["p_gaussian_fraction"].set(value=start)
    fit = scp.Optimize(model=peak, params=params, bounds_mode="native").fit(
        data("height")
    )
    assert fit.result.params["p_gaussian_fraction"].value == pytest.approx(
        0.65, rel=0.003
    )
    assert params["p_gaussian_fraction"].value == start
    assert fit.initial_params["p_gaussian_fraction"].value == start


@pytest.mark.parametrize("fraction", [0.1, 0.5, 0.9])
def test_area_and_height_modes_keep_the_same_area_fraction(fraction):
    x = np.linspace(-4, 4, 61)
    height, width = -2.8, 1.4
    area = height * width / (fraction * CG + (1 - fraction) * CL)
    direct = model("height")._parts[0][0](x, height, 0.2, width, fraction)
    converted = model("area")._parts[0][0](x, area, 0.2, width, fraction)
    np.testing.assert_allclose(direct, converted, rtol=2e-14, atol=1e-15)


def test_pure_gaussian_does_not_evaluate_an_unused_out_of_range_lorentzian():
    x = np.array([7e153])
    pure = model()._parts[0][0](x, 1, 0, 1, 1)
    np.testing.assert_array_equal(pure, [0])
    with pytest.raises(ValueError, match="numerical range"):
        model()._parts[0][0](x, 1, 0, 1, 0.5)


def test_fraction_units_must_be_dimensionless():
    peak = model(typed=True)
    params = configured(peak, "height", True)
    params["p_gaussian_fraction"] = scp.Parameter(
        0.4, vary=False, unit="s", backend_unit="s"
    )
    with pytest.raises(ValueError, match="compatible dimensions"):
        scp.Optimize(model=peak, params=params, bounds_mode="native")
