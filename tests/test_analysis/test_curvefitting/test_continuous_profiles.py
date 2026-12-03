"""Independent continuous references and real estimator qualification (private)."""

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

MODES = [
    (family, intensity, width)
    for family, widths in (
        ("gaussian", ("fwhm", "sigma")),
        ("lorentzian", ("fwhm", "gamma")),
    )
    for intensity in ("area", "height")
    for width in widths
]


def reference(family, intensity, width_name, x, value, center, width):
    fwhm = width * (
        math.sqrt(8 * math.log(2))
        if width_name == "sigma"
        else 2
        if width_name == "gamma"
        else 1
    )
    distribution = (
        norm(loc=center, scale=fwhm / math.sqrt(8 * math.log(2)))
        if family == "gaussian"
        else cauchy(loc=center, scale=fwhm / 2)
    )
    density = distribution.pdf(x)
    return value * density / (distribution.pdf(center) if intensity == "height" else 1)


@pytest.mark.parametrize("family,intensity,width", MODES)
@pytest.mark.parametrize("sign", [-1, 0, 1])
def test_kernels_against_scipy_grid_independence_area_and_half_height(
    family, intensity, width, sign
):
    model = _continuous_peak_model(family, intensity=intensity, width=width)
    kernel = model._parts[0][0]
    center, w, value = 1.25, 0.7, sign * 2.8
    x = np.array([-4, -1.7, -0.5, 0.1, 1.7, 2.9, 6.2])
    expected = reference(family, intensity, width, x, value, center, w)
    np.testing.assert_allclose(
        kernel(x, value, center, w), expected, rtol=2e-13, atol=1e-15
    )
    np.testing.assert_allclose(
        kernel(x[::-1], value, center, w), expected[::-1], rtol=2e-13, atol=1e-15
    )
    extra = np.sort(np.r_[x, center, center - 0.0001])
    np.testing.assert_allclose(
        kernel(extra, value, center, w)[np.searchsorted(extra, x)],
        expected,
        rtol=2e-13,
        atol=1e-15,
    )
    fwhm = w * (
        math.sqrt(8 * math.log(2)) if width == "sigma" else 2 if width == "gamma" else 1
    )
    peak = kernel(np.array([center]), value, center, w)[0]
    np.testing.assert_allclose(
        kernel(np.array([center - fwhm / 2, center + fwhm / 2]), value, center, w),
        peak / 2,
        rtol=2e-14,
        atol=1e-15,
    )
    area = quad(
        lambda point: kernel(np.array([point]), value, center, w)[0], -np.inf, np.inf
    )[0]
    expected_area = (
        value
        if intensity == "area"
        else value / reference(family, "area", width, center, 1, center, w)
    )
    assert area == pytest.approx(expected_area, rel=1e-10, abs=1e-12)


def parameters(model, intensity, width, typed=False):
    values = {intensity: 2, "center": 0.1, width: 0.7}
    if not typed:
        params = model.make_params(**{"p_" + n: v for n, v in values.items()})
        params["p_" + width].set(min=0.1, max=2)
        return params
    units = {
        intensity: "mV*Hz" if intensity == "area" else "mV",
        "center": "mHz",
        width: "kHz",
    }
    factors = {intensity: 0.001, "center": 0.001, width: 1000}
    backend = {
        intensity: "V*Hz" if intensity == "area" else "V",
        "center": "Hz",
        width: "mHz",
    }
    values = {
        "p_" + name: scp.Parameter(
            value / factors[name],
            unit=units[name],
            backend_unit=backend[name],
            diagnostic_reference=1 * scp.ur("V*Hz" if intensity == "area" else "V")
            if name == intensity
            else 1 * scp.ur.Hz,
        )
        for name, value in values.items()
    }
    params = model.make_params(**values)
    params["p_" + width].set(min=0.0001, max=0.002)
    return params


@pytest.mark.parametrize("family,intensity,width", MODES)
@pytest.mark.parametrize("typed", [False, True])
def test_real_fit_alternative_values_correlated_errors_and_unchanged_free_covariance(
    family, intensity, width, typed
):
    model = _continuous_peak_model(
        family,
        intensity=intensity,
        width=width,
        prefix="p_",
        **({"axis_unit": "Hz", "signal_unit": "V"} if typed else {}),
    )
    params = parameters(model, intensity, width, typed)
    x = np.linspace(-4, 4, 121)[::-1]
    x += 0.002 * np.sin(np.arange(x.size))
    values = reference(family, intensity, width, x, 2.8, 0.2, 0.8) + 0.0005 * np.cos(
        np.arange(x.size)
    )
    ds = scp.NDDataset(
        values * (1000 if typed else 1),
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
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds)
    result = fit.result
    base_params = params.copy()
    for name in model._computed_quantities:
        del base_params[name]
    plain = (
        scp.Optimize(
            model=model._source_model, params=base_params, bounds_mode="native"
        )
        .fit(ds)
        .result
    )
    np.testing.assert_array_equal(result.covariance, plain.covariance)
    np.testing.assert_array_equal(result.stderr, plain.stderr)
    np.testing.assert_array_equal(result.residuals.data, plain.residuals.data)
    assert result.parameter_names == plain.parameter_names
    factor_i, factor_w = (0.001, 1000) if typed else (1, 1)
    measured_i, measured_w = (
        result.params["p_" + intensity].value * factor_i,
        result.params["p_" + width].value * factor_w,
    )
    assert measured_i == pytest.approx(2.8, rel=0.002)
    assert measured_w == pytest.approx(0.8, rel=0.002)
    density = reference(family, "area", width, 0, 1, 0, measured_w)
    target = "height" if intensity == "area" else "area"
    expected = measured_i * density if intensity == "area" else measured_i / density
    assert result.params["p_" + target].value == pytest.approx(expected, rel=1e-12)
    derivatives = {
        "p_" + intensity: factor_i * (density if intensity == "area" else 1 / density),
        "p_" + width: factor_w
        * (-expected / measured_w if intensity == "area" else expected / measured_w),
        "p_center": 0,
    }
    gradient = np.array([derivatives[n] for n in result.parameter_names])
    estimate = result.params["p_" + target]
    assert estimate.stderr == pytest.approx(
        np.sqrt(gradient @ result.covariance @ gradient), rel=2e-5
    )
    assert estimate.uncertainty_status == "available_first_order"
    if typed:
        assert estimate.unit == scp.ur("V" if target == "height" else "V*Hz")
    assert params["p_" + intensity].value == (2000 if typed else 2)


def test_composed_gaussian_lorentzian_linked_width_copies_and_source_exclusions():
    gaussian = _continuous_peak_model(
        "gaussian", intensity="height", width="sigma", prefix="g_"
    )
    lorentz = _continuous_peak_model(
        "lorentzian", intensity="area", width="gamma", prefix="l_"
    )
    model = gaussian + lorentz + scp.LinearModel(prefix="bg_")
    params = model.make_params(
        g_height=-2,
        g_center=-0.8,
        g_sigma=0.4,
        l_area=1.5,
        l_center=1,
        l_gamma=scp.Parameter(expr="g_sigma"),
    )
    params["g_sigma"].set(min=0.1, max=1)
    params["g_center"].set(vary=False)
    params["l_center"].set(vary=False)
    x = np.linspace(-4, 4, 151)
    y = (
        reference("gaussian", "height", "sigma", x, -2.8, -0.8, 0.5)
        + reference("lorentzian", "area", "gamma", x, 2.1, 1, 0.5)
        + 0.2
        + 0.01 * x
        + 0.0005 * np.sin(np.arange(x.size))
    )
    ds = scp.NDDataset(y, coordset=[scp.Coord(x, rounding=False)])
    first = scp.Optimize(model=model, params=params, bounds_mode="native")
    second = scp.Optimize(model=deepcopy(model), params=params, bounds_mode="native")
    first.fit(ds)
    retained = first.result.params
    second.fit(ds * 1.2)
    assert retained["g_area"].value != pytest.approx(
        second.result.params["g_area"].value
    )
    assert retained["g_area"].stderr > 0
    assert retained["l_fwhm"].value == pytest.approx(2 * retained["g_sigma"].value)
    assert params["g_height"].value == -2
    excluded = (
        scp.Optimize(model=model, params=params, bounds_mode="native", max_fun_calls=1)
        .fit(ds)
        .result
    )
    assert excluded.params["g_area"].stderr is None
    assert excluded.params["g_area"].source_reason == "not_converged"
    fixed = params.copy()
    fixed["g_sigma"].set(vary=False)
    result = scp.Optimize(model=model, params=fixed).fit(ds).result
    assert result.params["g_fwhm"].stderr is None
    assert result.params["g_fwhm"].uncertainty_status == "constant_relation"


@pytest.mark.parametrize(
    "change", ["zero", "negative", "unbounded", "zero_min", "linked_negative"]
)
def test_width_configuration_fails_before_fit_even_after_composition(change):
    model = _continuous_peak_model(
        "gaussian", intensity="area", width="sigma", prefix="p_"
    ) + scp.LinearModel(prefix="bg_")
    params = model.make_params(p_area=2, p_center=0, p_sigma=1)
    if change in ("zero", "negative"):
        params["p_sigma"].set(value=0 if change == "zero" else -1, vary=False)
    elif change == "zero_min":
        params["p_sigma"].set(min=0)
    elif change == "linked_negative":
        params["p_sigma"].set(expr="p_area-3")
    with pytest.raises(ValueError, match="positive|min > 0"):
        scp.Optimize(model=model, params=params)


def test_no_defaults_no_public_exports_and_explicit_units_only():
    model = _continuous_peak_model("lorentzian", intensity="height", width="gamma")
    with pytest.raises(ValueError, match="requires an initial"):
        model.make_params()
    with pytest.raises(ValueError, match="model-owned"):
        model.make_params(height=1, area=1, center=0, gamma=1)
    for options in ({"axis_unit": "Hz"}, {"axis_unit": "degC", "signal_unit": "V"}):
        with pytest.raises(ValueError):
            _continuous_peak_model(
                "gaussian", intensity="height", width="fwhm", **options
            )
    for family, intensity, width in (
        ("voigt", "area", "fwhm"),
        ("lorentzian", "height", "sigma"),
        ("gaussian", "amplitude", "fwhm"),
    ):
        with pytest.raises(ValueError):
            _continuous_peak_model(family, intensity=intensity, width=width)
    assert not hasattr(scp, "_continuous_peak_model")


def test_zero_intensity_does_not_identify_shape_or_invent_errors():
    model = _continuous_peak_model(
        "gaussian", intensity="height", width="fwhm"
    ) + scp.LinearModel(prefix="bg_")
    params = model.make_params(height=0, center=0, fwhm=1, bg_intercept=0.9)
    params["height"].set(vary=False)
    params["center"].set(vary=False)
    params["fwhm"].set(min=0.1, max=3)
    ds = scp.NDDataset(
        1 + 0.001 * np.cos(np.arange(41)), coordset=[scp.Coord.linspace(-3, 3, 41)]
    )
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds).result
    )
    assert result.covariance is None
    assert result.covariance_reason == "rank_deficient"
    assert result.params["area"].stderr is None


def test_gaussian_rescales_underflowing_tail_and_lorentz_fails_closed_on_overflow():
    gaussian = _continuous_peak_model(
        "gaussian", intensity="height", width="sigma"
    )._parts[0][0]
    x = np.array([math.sqrt(1500)])
    expected = math.exp(math.log(1e300) - 750)
    assert gaussian(x, 1e300, 0, 1)[0] == pytest.approx(expected, rel=1e-12, abs=0)
    lorentz = _continuous_peak_model(
        "lorentzian", intensity="height", width="gamma"
    )._parts[0][0]
    with pytest.raises(ValueError, match="numerical range"):
        lorentz(np.array([1e300]), 1, 0, 1)


@pytest.mark.parametrize("family,intensity,width", MODES)
def test_common_same_kernel_and_historical_profile_with_explicit_conversion(
    family, intensity, width
):
    model = _continuous_peak_model(
        family, intensity=intensity, width=width, prefix="p_"
    )
    params = parameters(model, intensity, width)
    kernel = model._parts[0][0]
    x = np.linspace(-4, 4, 101)[::-1]
    x += 0.003 * np.sin(np.arange(x.size))
    values = reference(family, intensity, width, x, 2.8, 0.2, 0.8)
    fwhm = 0.8 * (
        math.sqrt(8 * math.log(2)) if width == "sigma" else 2 if width == "gamma" else 1
    )
    area = (
        2.8
        if intensity == "area"
        else 2.8 / reference(family, "area", width, 0.2, 1, 0.2, 0.8)
    )
    legacy = scp.gaussian if family == "gaussian" else scp.lorentzian
    old_width = (
        fwhm * 2.3548 / math.sqrt(8 * math.log(2)) if family == "gaussian" else fwhm
    )
    np.testing.assert_allclose(
        legacy(x, ampl=area / abs(x[1] - x[0]), pos=0.2, width=old_width),
        values,
        rtol=2e-13,
        atol=1e-14,
    )
    ds = scp.NDDataset(
        values + 0.0005 * np.cos(np.arange(x.size)),
        coordset=[scp.Coord(x, rounding=False)],
        mask=np.arange(x.size) % 17 == 0,
    )
    python = scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds)
    independent = {
        intensity: "2, none, none",
        "center": "0.1, none, none",
        width: "0.7, 0.1, 2",
    }
    aliases = {name: chr(ord("a") + i) for i, name in enumerate(sorted(independent))}
    script = "COMMON:\n" + "\n".join(
        f"$ {aliases[name]}: {independent[name]}" for name in sorted(independent)
    )
    script += "\nMODEL: peak\nshape: continuous\n" + "\n".join(
        f"> {name}: {aliases[name]}" for name in (intensity, "center", width)
    )
    common = scp.Optimize(
        script="",
        usermodels={"continuous": kernel},
        bounds_mode="native",
        autobase=False,
        autoampl=False,
        amplitude_mode="area",
    )
    common.script = script
    common.fit(ds)
    for name in ("fitted", "residuals"):
        np.testing.assert_array_equal(
            getattr(python.result, name).data, getattr(common.result, name).data
        )
        np.testing.assert_array_equal(
            getattr(python.result, name).mask, getattr(common.result, name).mask
        )
    np.testing.assert_array_equal(python.jacobian, common.jacobian)
    np.testing.assert_array_equal(python.result.covariance, common.result.covariance)


@pytest.mark.parametrize(
    "options",
    [
        {"autobase": True},
        {"autoampl": True},
        {"amplitude_mode": "height"},
        {"warm_start": True},
        {"script": "COMMON:"},
    ],
)
def test_historical_options_do_not_override_continuous_model_meaning(options):
    model = _continuous_peak_model("gaussian", intensity="height", width="fwhm")
    params = model.make_params(height=1, center=0, fwhm=1)
    params["fwhm"].set(min=0.1)
    with pytest.raises(ValueError):
        scp.Optimize(model=model, params=params, **options)
