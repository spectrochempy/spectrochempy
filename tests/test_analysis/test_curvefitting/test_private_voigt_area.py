"""Private Voigt convolution: independent references and canonical fit workflows."""

import inspect
import math
from copy import deepcopy

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import voigt_profile
from scipy.stats import cauchy
from scipy.stats import norm

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._continuous_profiles import (
    _continuous_peak_model,
)
from spectrochempy.analysis.curvefitting._continuous_profiles import _voigt_area_model

C = math.sqrt(8 * math.log(2))


def model(typed=False, prefix="p_"):
    return _voigt_area_model(
        prefix=prefix,
        **({"axis_unit": "Hz", "signal_unit": "V"} if typed else {}),
    )


@pytest.mark.parametrize("sigma,gamma", [(0.2, 0.7), (0.8, 0.15), (1.3, 0.6)])
@pytest.mark.parametrize("sign", [-1, 0, 1])
def test_independent_convolution_signed_area_and_grid_invariance(sigma, gamma, sign):
    kernel = model()._parts[0][0]
    x = np.array([-3.7, -1.2, 0.1, 0.8, 1.7, 4.1])
    area, center = sign * 2.8, 0.4
    expected = np.array(
        [
            area
            * quad(
                lambda t, point=point: norm.pdf(t, scale=sigma)
                * cauchy.pdf(point - center - t, scale=gamma),
                -np.inf,
                np.inf,
                epsabs=1e-12,
                epsrel=1e-12,
            )[0]
            for point in x
        ]
    )
    actual = kernel(x, area, center, sigma, gamma)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-14)
    np.testing.assert_array_equal(
        kernel(x[::-1], area, center, sigma, gamma), actual[::-1]
    )
    enlarged = np.sort(np.r_[x, center])
    np.testing.assert_array_equal(
        kernel(enlarged, area, center, sigma, gamma)[np.searchsorted(enlarged, x)],
        actual,
    )
    total = quad(
        lambda t: kernel(np.array([t]), area, center, sigma, gamma)[0],
        -np.inf,
        np.inf,
    )[0]
    assert total == pytest.approx(area, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("zero", ["sigma", "gamma"])
@pytest.mark.parametrize("area", [-2.8, 0, 2.8])
def test_exact_pure_limits_and_approach(zero, area):
    kernel = model()._parts[0][0]
    family, width = (
        ("lorentzian", "gamma") if zero == "sigma" else ("gaussian", "sigma")
    )
    pure = _continuous_peak_model(family, intensity="area", width=width)._parts[0][0]
    x = np.array([-2.4, -0.5, 0.2, 0.7, 1.1, 3.2])
    sigma, gamma = (0, 0.7) if zero == "sigma" else (0.7, 0)
    actual = kernel(x, area, 0.2, sigma, gamma)
    np.testing.assert_array_equal(actual, pure(x, area, 0.2, 0.7))
    near = kernel(x, area, 0.2, sigma or 1e-9, gamma or 1e-9)
    np.testing.assert_allclose(near, actual, rtol=0, atol=5e-9 * abs(area))


def parameters(peak, typed=False):
    values = {"area": 2.3, "center": 0.1, "sigma": 0.55, "gamma": 0.3}
    factors = {"area": 0.001, "center": 0.001, "sigma": 1000, "gamma": 0.001}
    if typed:
        units = {"area": "mV*Hz", "center": "mHz", "sigma": "kHz", "gamma": "mHz"}
        for name, value in values.copy().items():
            unit = "V*Hz" if name == "area" else "Hz"
            values[name] = scp.Parameter(
                value / factors[name],
                unit=units[name],
                backend_unit=unit,
                diagnostic_reference=1 * scp.ur(unit),
            )
    params = peak.make_params(**{"p_" + name: p for name, p in values.items()})
    for width in ("sigma", "gamma"):
        factor = factors[width] if typed else 1
        params["p_" + width].set(min=0.05 / factor, max=2 / factor)
    return params


def data(typed=False):
    x = np.linspace(-5, 5, 161)[::-1]
    x += 0.002 * np.sin(np.arange(x.size))
    y = 2.8 * voigt_profile(x - 0.2, 0.7, 0.4) + 0.0001 * np.cos(np.arange(x.size))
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
def test_fit_units_component_widths_and_unchanged_free_covariance(typed):
    peak = model(typed)
    params = parameters(peak, typed)
    fit = scp.Optimize(model=peak, params=params, bounds_mode="native").fit(data(typed))
    result = fit.result
    plain_params = params.copy()
    for name in peak._computed_quantities:
        del plain_params[name]
    plain = scp.Optimize(
        model=peak._source_model, params=plain_params, bounds_mode="native"
    ).fit(data(typed))
    np.testing.assert_array_equal(result.covariance, plain.result.covariance)
    np.testing.assert_array_equal(result.stderr, plain.result.stderr)
    np.testing.assert_array_equal(result.residuals.data, plain.result.residuals.data)
    np.testing.assert_array_equal(fit.jacobian, plain.jacobian)
    assert result.parameter_names == plain.result.parameter_names
    assert result.params["p_area"].value * (0.001 if typed else 1) == pytest.approx(
        2.8, rel=0.002
    )
    for width, target, factor, expected in (
        ("sigma", "gaussian_fwhm", C * (1000 if typed else 1), C * 0.7),
        ("gamma", "lorentzian_fwhm", 2 * (0.001 if typed else 1), 0.8),
    ):
        source, estimate = result.params["p_" + width], result.params["p_" + target]
        assert estimate.value == pytest.approx(source.value * factor, rel=1e-14)
        assert estimate.value == pytest.approx(expected, rel=0.002)
        assert estimate.stderr == pytest.approx(source.stderr * factor, rel=2e-5)
        assert estimate.uncertainty_status == "available_first_order"
        if typed:
            assert estimate.unit == scp.ur("Hz")
    assert "p_gaussian_fwhm" in fit.report()
    assert "p_height" in result.params and "p_fwhm" not in result.params
    assert params["p_area"].value == (2300 if typed else 2.3)


@pytest.mark.parametrize("width", ["sigma", "gamma"])
@pytest.mark.parametrize(
    "kind", ["negative", "linked_negative", "unbounded", "zero_min"]
)
def test_configuration_domain_before_fit(width, kind):
    peak = model()
    params = parameters(peak)
    if kind == "negative":
        params["p_" + width].set(value=-0.1, min=None, max=None, vary=False)
    elif kind == "linked_negative":
        params["p_" + width] = scp.Parameter(expr="-0.1")
    else:
        params["p_" + width].set(min=None if kind == "unbounded" else 0)
    with pytest.raises(
        ValueError, match="Voigt width|requires min|must be nonnegative"
    ):
        scp.Optimize(model=peak, params=params, bounds_mode="native")


@pytest.mark.parametrize("linked", [False, True])
def test_both_zero_refused_before_fit_even_with_zero_area(linked):
    peak = model()
    params = parameters(peak)
    params["p_area"].set(value=0, vary=False)
    for name in ("p_sigma", "p_gamma"):
        params[name] = (
            scp.Parameter(expr="0") if linked else scp.Parameter(0, vary=False)
        )
    with pytest.raises(ValueError, match="not both.*zero"):
        scp.Optimize(model=peak, params=params, bounds_mode="native")


@pytest.mark.parametrize(
    "sigma,gamma", [(-0.1, 0.7), (0.7, -0.1), (0, 0), (np.nan, 1), (1, np.inf)]
)
def test_runtime_width_domain(sigma, gamma):
    with pytest.raises(ValueError):
        model()._parts[0][0](np.array([0, 1]), 2.8, 0, sigma, gamma)


@pytest.mark.parametrize("zero", ["sigma", "gamma"])
@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("typed", [False, True])
def test_pure_fit_zero_width_is_not_assigned_an_uncertainty(zero, linked, typed):
    peak = model(typed)
    params = parameters(peak, typed)
    units = (
        {"unit": "kHz" if zero == "sigma" else "mHz", "backend_unit": "Hz"}
        if typed
        else {}
    )
    params["p_" + zero] = (
        scp.Parameter(expr="0*p_center", **units)
        if linked
        else scp.Parameter(0, vary=False, **units)
    )
    family, width = (
        ("lorentzian", "gamma") if zero == "sigma" else ("gaussian", "sigma")
    )
    pure = _continuous_peak_model(
        family,
        intensity="area",
        width=width,
        prefix="p_",
        **({"axis_unit": "Hz", "signal_unit": "V"} if typed else {}),
    )
    remaining = {
        n: p for n, p in params.items() if n in ["p_area", "p_center", "p_" + width]
    }
    ds = data(typed)
    fit = scp.Optimize(model=peak, params=params, bounds_mode="native").fit(ds)
    reference = scp.Optimize(
        model=pure, params=pure.make_params(**remaining), bounds_mode="native"
    ).fit(ds)
    np.testing.assert_array_equal(fit.result.covariance, reference.result.covariance)
    np.testing.assert_array_equal(
        fit.result.residuals.data, reference.result.residuals.data
    )
    assert fit.result.params["p_" + zero].stderr is None
    target = "gaussian_fwhm" if zero == "sigma" else "lorentzian_fwhm"
    assert fit.result.params["p_" + target].value == 0
    assert fit.result.params["p_" + target].stderr is None


def common_fit(peak, params, ds):
    inputs = {n: p for n, p in params.items() if n not in peak._computed_quantities}
    aliases = {name: "p" + chr(ord("a") + i) for i, name in enumerate(sorted(inputs))}
    declarations = []
    for name in sorted(inputs):
        p = inputs[name]
        if p.expr is not None:
            declarations.append(f"> {aliases[name]}: {aliases[p.expr]}")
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

        adapter.__signature__ = inspect.Signature(
            inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for n in ["x", *[f"a{j}" for j in range(len(defaults))]]
        )
        functions[label] = adapter
        script += f"\nMODEL: {label}\nshape: {label}\n" + "\n".join(
            f"> a{j}: {aliases[prefix + local]}" for j, local in enumerate(defaults)
        )
    fit = scp.Optimize(
        usermodels=functions,
        script="",
        bounds_mode="native",
        autobase=False,
        autoampl=False,
        amplitude_mode="area",
    )
    fit.script = script
    return fit.fit(ds)


def test_composition_shared_widths_copy_isolation_and_common_parity():
    peak = scp.LinearModel(prefix="bg_") + model() + model(prefix="q_")
    params = peak.make_params(
        p_area=2.3,
        p_center=-1,
        p_sigma=0.55,
        p_gamma=0.3,
        q_area=1.1,
        q_center=1,
        q_sigma=scp.Parameter(expr="p_sigma"),
        q_gamma=scp.Parameter(expr="p_gamma"),
    )
    for width in ("sigma", "gamma"):
        params["p_" + width].set(min=0.05, max=2)
    for name in ("p_center", "q_center"):
        params[name].set(vary=False)
    x = np.linspace(-5, 5, 151)[::-1]
    x += 0.003 * np.sin(np.arange(x.size))
    y = (
        2.8 * voigt_profile(x + 1, 0.7, 0.4)
        + 1.5 * voigt_profile(x - 1, 0.7, 0.4)
        + 0.2
        + 0.01 * x
        + 0.0001 * np.cos(np.arange(x.size))
    )
    ds = scp.NDDataset(
        y, coordset=[scp.Coord(x, rounding=False)], mask=np.arange(x.size) % 17 == 0
    )
    one = scp.Optimize(model=peak, params=params, bounds_mode="native").fit(ds)
    retained = one.result.params
    two = scp.Optimize(model=deepcopy(peak), params=params, bounds_mode="native").fit(
        ds * 1.2
    )
    assert retained["p_area"].value != pytest.approx(two.result.params["p_area"].value)
    assert retained["p_gaussian_fwhm"].value == retained["q_gaussian_fwhm"].value
    assert retained["p_lorentzian_fwhm"].stderr == pytest.approx(
        retained["q_lorentzian_fwhm"].stderr
    )
    assert retained["p_lorentzian_fwhm"].stderr > 0
    assert params["p_area"].value == 2.3
    common = common_fit(peak, params, ds)
    np.testing.assert_array_equal(
        one.result.residuals.data, common.result.residuals.data
    )
    np.testing.assert_array_equal(one.jacobian, common.jacobian)
    np.testing.assert_array_equal(one.result.covariance, common.result.covariance)


def test_numerical_range_and_no_silent_reinterpretation():
    peak = model()
    kernel = peak._parts[0][0]
    for scale in (1e-100, 1, 1e100):
        x = scale * np.array([-2, 0, 1])
        expected = voigt_profile(x / scale, 0.7, 0.4)
        np.testing.assert_allclose(
            kernel(x, scale, 0, 0.7 * scale, 0.4 * scale), expected, rtol=1e-14
        )
    with pytest.raises(ValueError, match="numerical range"):
        kernel(np.array([1e308]), 1, -1e308, 1, 1)
    assert set(peak.make_params(p_area=1, p_center=0, p_sigma=1, p_gamma=1)) == {
        "p_area",
        "p_center",
        "p_sigma",
        "p_gamma",
        "p_gaussian_fwhm",
        "p_lorentzian_fwhm",
        "p_height",
    }
    with pytest.raises(ValueError, match="Cannot override model-owned"):
        peak.make_params(p_height=1)


def test_covariance_source_exclusion_is_preserved():
    peak = model()
    params = parameters(peak)
    params["p_sigma"].set(max=0.6)
    fit = scp.Optimize(model=peak, params=params, bounds_mode="native").fit(data())
    assert fit.result.covariance_reason == "active_bounds"
    assert fit.result.params["p_gaussian_fwhm"].stderr is None
    assert fit.result.params["p_gaussian_fwhm"].source_reason == "active_bounds"
    assert fit.result.params["p_height"].stderr is None
    assert fit.result.params["p_height"].source_reason == "active_bounds"


@pytest.mark.parametrize("width", ["sigma", "gamma"])
def test_width_units_require_axis_dimension(width):
    peak = model(True)
    params = parameters(peak, True)
    params["p_" + width] = scp.Parameter(0.7, vary=False, unit="s", backend_unit="s")
    with pytest.raises(ValueError, match="compatible dimensions"):
        scp.Optimize(model=peak, params=params, bounds_mode="native")


@pytest.mark.parametrize("reverse", [False, True])
def test_legacy_area_profile_requires_explicit_width_and_sampling_conversion(reverse):
    from spectrochempy.analysis.curvefitting._models import voigtmodel

    x = np.array([-4, -2.7, -0.5, 0.1, 0.7, 2.4, 5.3])
    if reverse:
        x = x[::-1]
    sigma, gamma, area, center = 0.7, 0.4, -2.8, 0.2
    old_width = 2.3548 * sigma + 2 * gamma
    old_ratio = 2.3548 * sigma / old_width
    historical = voigtmodel().f(
        x, area / abs(x[1] - x[0]), center, old_width, old_ratio
    )
    actual = model()._parts[0][0](x, area, center, sigma, gamma)
    np.testing.assert_allclose(actual, historical, rtol=2e-14, atol=1e-15)


@pytest.mark.parametrize(
    "sigma,gamma,area,x",
    [
        (1e-300, 1e10, 1e10, [0, 1e10, 1e11]),
        (1e-320, 1, 1, [0, 1, 10]),
        (1, 1, 1e300, [1e200, 2e200, 3e200]),
    ],
)
def test_unrepresentable_intermediate_density_is_refused_by_kernel_and_fit(
    sigma, gamma, area, x
):
    peak = model()
    with pytest.raises(ValueError, match="numerical range"):
        peak._parts[0][0](np.array(x), area, 0, sigma, gamma)
    params = peak.make_params(p_area=area, p_center=0, p_sigma=sigma, p_gamma=gamma)
    for name in ("p_area", "p_center", "p_sigma", "p_gamma"):
        params[name].set(vary=False)
    ds = scp.NDDataset([0.1, 0.2, 0.3], coordset=[scp.Coord(x, rounding=False)])
    with pytest.raises(ValueError, match="numerical range"):
        scp.Optimize(model=peak, params=params, bounds_mode="native").fit(ds)
