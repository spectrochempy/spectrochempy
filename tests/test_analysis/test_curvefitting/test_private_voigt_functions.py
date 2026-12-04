"""Private pseudo-Voigt/Voigt values preserve the shared continuous laws."""

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import voigt_profile
from scipy.stats import cauchy
from scipy.stats import norm

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._profile_functions import _gaussian
from spectrochempy.analysis.curvefitting._profile_functions import _lorentzian
from spectrochempy.analysis.curvefitting._profile_functions import _pseudovoigt
from spectrochempy.analysis.curvefitting._profile_functions import _voigt

F = math.sqrt(8 * math.log(2))
GRIDS = [
    np.linspace(-3, 3, 81),
    np.array([-3.0, -1.2, -0.4, 0.2, 0.8, 2.0, 3.0]),
    np.array([3.0, 1.8, 0.2, -0.3, -1.1, -3.0]),
]


@pytest.mark.parametrize("x", GRIDS)
@pytest.mark.parametrize("intensity", ["area", "height"])
@pytest.mark.parametrize("value", [-2.0, 0.0, 2.0])
@pytest.mark.parametrize("fraction", [0.0, 0.35, 1.0])
def test_pseudovoigt_matches_independent_area_mixture(x, intensity, value, fraction):
    density = fraction * norm.pdf(x, loc=0.2, scale=0.8 / F) + (
        1 - fraction
    ) * cauchy.pdf(x, loc=0.2, scale=0.4)
    center = fraction * norm.pdf(0, scale=0.8 / F) + (1 - fraction) * cauchy.pdf(
        0, scale=0.4
    )
    expected = value * density / (center if intensity == "height" else 1)
    out = _pseudovoigt(
        x, center=0.2, fwhm=0.8, gaussian_fraction=fraction, **{intensity: value}
    )
    np.testing.assert_allclose(out, expected, rtol=3e-14, atol=1e-15)
    if fraction in (0.0, 1.0):
        function = _gaussian if fraction == 1 else _lorentzian
        np.testing.assert_array_equal(
            out, function(x, center=0.2, fwhm=0.8, **{intensity: value})
        )


@pytest.mark.parametrize("x", GRIDS)
@pytest.mark.parametrize("intensity", ["area", "height"])
@pytest.mark.parametrize("value", [-2.0, 0.0, 2.0])
@pytest.mark.parametrize("sigma,gamma", [(0.0, 0.3), (0.4, 0.0), (0.4, 0.3)])
def test_voigt_matches_independent_convolution_and_pure_limits(
    x, intensity, value, sigma, gamma
):
    density = voigt_profile(x - 0.2, sigma, gamma)
    expected = (
        value
        * density
        / (voigt_profile(0, sigma, gamma) if intensity == "height" else 1)
    )
    out = _voigt(x, center=0.2, sigma=sigma, gamma=gamma, **{intensity: value})
    np.testing.assert_allclose(out, expected, rtol=3e-14, atol=1e-15)
    if sigma == 0 or gamma == 0:
        function = _lorentzian if sigma == 0 else _gaussian
        width = {"gamma": gamma} if sigma == 0 else {"sigma": sigma}
        np.testing.assert_array_equal(
            out, function(x, center=0.2, **width, **{intensity: value})
        )


@pytest.mark.parametrize(
    "function,widths",
    [
        (_pseudovoigt, {"fwhm": 0.8, "gaussian_fraction": 0.35}),
        (_voigt, {"sigma": 0.4, "gamma": 0.3}),
    ],
)
def test_area_height_and_sampling_are_continuous(function, widths):
    integral, _ = quad(
        lambda x: function([x], center=0.2, area=-2.3, **widths)[0], -np.inf, np.inf
    )
    assert integral == pytest.approx(-2.3, abs=1e-9)
    assert function([0.2], center=0.2, height=-2.3, **widths)[0] == pytest.approx(-2.3)
    for grid in GRIDS:
        expected = function(grid, center=0.2, area=2, **widths)
        np.testing.assert_array_equal(
            function(grid[::-1], center=0.2, area=2, **widths)[::-1], expected
        )
        np.testing.assert_array_equal(
            function(np.r_[grid, 0.7], center=0.2, area=2, **widths)[:-1], expected
        )
    if function is _pseudovoigt:
        np.testing.assert_allclose(
            function([0.2, 0.6], center=0.2, height=2, **widths), [2, 1], rtol=2e-14
        )


@pytest.mark.parametrize(
    "function,cls,widths",
    [
        (
            _pseudovoigt,
            scp.PseudoVoigtModel,
            {"fwhm": 800.0, "gaussian_fraction": 0.35},
        ),
        (_pseudovoigt, scp.PseudoVoigtModel, {"fwhm": 800.0, "gaussian_fraction": 0.0}),
        (_pseudovoigt, scp.PseudoVoigtModel, {"fwhm": 800.0, "gaussian_fraction": 1.0}),
        (_voigt, scp.VoigtModel, {"sigma": 400.0, "gamma": 300.0}),
        (_voigt, scp.VoigtModel, {"sigma": 0.0, "gamma": 300.0}),
        (_voigt, scp.VoigtModel, {"sigma": 400.0, "gamma": 0.0}),
    ],
)
@pytest.mark.parametrize("intensity", ["area", "height"])
def test_typed_scp_boundary_matches_models_and_keeps_copies(
    function, cls, widths, intensity
):
    x = scp.Coord(
        [1.5, 0.9, 0.4, 0.2, -0.4, -1.3], units="kHz", rounding=False, title="frequency"
    )
    original = x.data.copy()
    source = scp.NDDataset(
        np.arange(x.size), coordset=[x], dims=["t"], mask=[0, 1, 0, 0, 0, 0]
    )
    value = scp.Quantity(1200.0, "mV*Hz" if intensity == "area" else "mV")
    center = scp.Quantity(0.2, "kHz")
    arguments = {
        k: scp.Quantity(v / 1000, "kHz")
        if k != "gaussian_fraction"
        else scp.Quantity(v * 100, "percent")
        for k, v in widths.items()
    }
    out = function(
        source,
        center=center,
        **{intensity: value},
        **arguments,
        axis_unit="Hz",
        signal_unit="V",
    )
    declarations = {"center": 200.0, intensity: 1.2, **widths}
    params = {}
    for name, v in declarations.items():
        unit = (
            "dimensionless"
            if name == "gaussian_fraction"
            else "V*Hz"
            if name == "area"
            else "V"
            if name == "height"
            else "Hz"
        )
        params[name] = scp.Parameter(v, vary=False, unit=unit, backend_unit=unit)
    model = cls(**params, axis_unit="Hz", signal_unit="V")
    result = (
        scp.Optimize(model=model, params=model.make_params(), bounds_mode="native")
        .fit(out)
        .result
    )
    keep = ~source.mask
    np.testing.assert_allclose(
        result.fitted.data.ravel()[keep], out.data[keep], rtol=1e-13, atol=1e-15
    )
    np.testing.assert_array_equal(out.t.data, original)
    np.testing.assert_array_equal(out.copy().t.data, original)
    np.testing.assert_array_equal(out.mask, source.mask)
    assert out.units == scp.ur.V
    assert out.t.units == scp.ur.kHz
    assert out.dims == ["t"]
    out.mask[0] = True
    out.t[0] = 9
    np.testing.assert_array_equal(source.t.data, original)
    assert not source.mask[0]
    assert value.magnitude == 1200.0
    assert center.magnitude == 0.2 and center.units == scp.ur.kHz
    if "gaussian_fraction" in arguments:
        assert (
            arguments["gaussian_fraction"].magnitude
            == widths["gaussian_fraction"] * 100
        )


@pytest.mark.parametrize(
    "function,widths",
    [
        (_pseudovoigt, {"fwhm": 1e-5, "gaussian_fraction": 0.35}),
        (_voigt, {"sigma": 1e-5, "gamma": 1e-5}),
    ],
)
@pytest.mark.parametrize("typed", [False, True])
def test_precise_fallback_narrow_peaks_and_large_origins(function, widths, typed):
    x = scp.NDDataset(
        [0.123456789, 0.2234567891, 0.323456789],
        units="kHz" if typed else None,
        mask=[0, 1, 0],
    )
    original = x.data.copy()
    options = {"axis_unit": "kHz", "signal_unit": "V"} if typed else {}
    out = function(x, center=original[0], height=2, **widths, **options)
    expected = function(original, center=original[0], height=2, **widths)
    np.testing.assert_allclose(out.data, expected, rtol=1e-14, atol=1e-20)
    assert out.data[0] == pytest.approx(2)
    np.testing.assert_array_equal(out.copy().copy().x.data, original)
    large = function([1e9 - 1, 1e9, 1e9 + 1], center=1e9, height=2, **widths)
    centered = function([-1, 0, 1], center=0, height=2, **widths)
    np.testing.assert_array_equal(large, centered)


@pytest.mark.parametrize(
    "function,widths,extra",
    [
        (_pseudovoigt, {"fwhm": 1, "gaussian_fraction": 0.35}, {"ratio": 0.5}),
        (_pseudovoigt, {"fwhm": 1, "gaussian_fraction": 0.35}, {"normalized": False}),
        (_pseudovoigt, {"fwhm": 1, "gaussian_fraction": 0.35}, {"sigma": 1}),
        (_voigt, {"sigma": 1, "gamma": 0.3}, {"ratio": 0.5}),
        (_voigt, {"sigma": 1, "gamma": 0.3}, {"fwhm": 1}),
        (_voigt, {"sigma": 1, "gamma": 0.3}, {"width": 1}),
    ],
)
def test_old_and_wrong_parameterizations_are_rejected(function, widths, extra):
    with pytest.raises(TypeError):
        function([0.0], center=0, height=2, **widths, **extra)
    with pytest.raises(TypeError):
        function([0.0], 2, 0, 1)
    with pytest.raises(ValueError, match="exactly one"):
        function([0.0], center=0, **widths)
    with pytest.raises(ValueError, match="exactly one"):
        function([0.0], center=0, area=2, height=2, **widths)


@pytest.mark.parametrize(
    "fraction", [-0.1, 1.1, np.nan, np.inf, True, 1j, scp.Quantity(1, "Hz")]
)
def test_fraction_domain_and_units_are_not_inferred(fraction):
    with pytest.raises(ValueError):
        _pseudovoigt(
            [0.0],
            center=0,
            height=2,
            fwhm=1,
            gaussian_fraction=fraction,
            axis_unit="Hz",
            signal_unit="V",
        )


@pytest.mark.parametrize(
    "sigma,gamma",
    [(-1, 0.3), (0.4, -1), (0, 0), (np.nan, 0.3), (0.4, np.inf), (True, 0.3)],
)
def test_voigt_width_domain_is_shared_with_models(sigma, gamma):
    for intensity in ("area", "height"):
        with pytest.raises(ValueError):
            _voigt([0.0], center=0, sigma=sigma, gamma=gamma, **{intensity: 2})


def test_numerical_range_refusals_are_not_rescued():
    with pytest.raises(ValueError, match="numerical range"):
        _voigt([1e200], center=0, area=1, sigma=1, gamma=1)
    with pytest.raises(ValueError):
        _pseudovoigt([0.0], center=0, height=2, fwhm=0, gaussian_fraction=0.35)
    with pytest.raises(ValueError):
        _pseudovoigt(
            [0.0],
            center=0,
            height=2,
            fwhm=1,
            gaussian_fraction=scp.Quantity(0.35, "dimensionless"),
        )


def test_generated_composition_with_linked_width_and_background_fits():
    x = scp.Coord(
        np.linspace(4, -4, 161) + 0.001 * np.sin(np.arange(161)), rounding=False
    )
    data = _pseudovoigt(x, center=-1, height=2.3, fwhm=0.4 * F, gaussian_fraction=0.35)
    data += _voigt(x, center=1.1, area=1.4, sigma=0.4, gamma=0.3)
    data += 0.01 * x.data + 0.05 + 0.00001 * np.cos(np.arange(161))
    data[::19] = scp.MASKED
    model = (
        scp.PseudoVoigtModel(
            prefix="p_",
            height=2,
            center=scp.Parameter(-1, vary=False),
            fwhm=scp.Parameter(expr="v_gaussian_fwhm"),
            gaussian_fraction=scp.Parameter(0.35, vary=False),
        )
        + scp.VoigtModel(
            prefix="v_",
            area=1,
            center=scp.Parameter(1.1, vary=False),
            sigma=scp.Parameter(0.5, min=0.1, max=1),
            gamma=scp.Parameter(0.4, min=0.1, max=1),
        )
        + scp.LinearModel(prefix="b_")
    )
    params = model.make_params(b_slope=0, b_intercept=0)
    first = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    second = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    for name, target in (("p_height", 2.3), ("v_sigma", 0.4), ("v_gamma", 0.3)):
        assert first.result.params[name].value == pytest.approx(target, abs=1e-3)
        assert second.result.params[name].value == first.result.params[name].value
    assert params["v_sigma"].value == 0.5
    assert first.result.params["p_fwhm"].kind == "linked"
    assert "p_fwhm" in first.report()
