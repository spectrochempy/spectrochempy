"""Continuous complex profiles against real kernels and causal transforms."""

import math

import numpy as np
import pytest
from scipy.integrate import quad

import spectrochempy as scp

CASES = [
    ("gaussian", {"sigma": 0.7}),
    ("voigt", {"sigma": 0.7, "gamma": 0.4}),
    ("pseudovoigt", {"fwhm": 1.3, "gaussian_fraction": 0.35}),
]


@pytest.mark.parametrize("family,widths", CASES)
@pytest.mark.parametrize(
    "mode,value", [("height", 2.3), ("height", -2.3), ("area", -1.7), ("height", 0)]
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_real_channel_and_coordinate_order(family, widths, mode, value, sign):
    x = np.array([-3.0, -0.5, 0.2, 0.7, 2.8])
    options = dict(center=0.2, **widths, **{mode: value})
    helper = getattr(scp, "complex_" + family)
    actual = helper(x, dispersion_sign=sign, **options)
    np.testing.assert_array_equal(actual.real, getattr(scp, family)(x, **options))
    np.testing.assert_array_equal(
        helper(x[::-1], dispersion_sign=sign, **options)[::-1], actual
    )
    np.testing.assert_array_equal(
        helper(np.r_[x, 0.9], dispersion_sign=sign, **options)[: len(x)], actual
    )
    np.testing.assert_array_equal(
        helper(x, dispersion_sign=-sign, **options), actual.conjugate()
    )
    assert actual.dtype.kind == "c"


@pytest.mark.parametrize("family,widths", CASES)
@pytest.mark.parametrize("mode", ["height", "area"])
def test_independent_causal_half_fourier_integral(family, widths, mode):
    def decay(t):
        if family == "gaussian":
            return np.exp(-0.5 * (widths["sigma"] * t) ** 2)
        if family == "voigt":
            return np.exp(-0.5 * (widths["sigma"] * t) ** 2 - widths["gamma"] * t)
        fraction, fwhm = widths["gaussian_fraction"], widths["fwhm"]
        sigma = fwhm / math.sqrt(8 * math.log(2))
        return fraction * np.exp(-0.5 * (sigma * t) ** 2) + (1 - fraction) * np.exp(
            -fwhm * t / 2
        )

    center_density = quad(decay, 0, np.inf, epsabs=1e-12)[0] / np.pi
    area = -1.7 if mode == "area" else -1.7 / center_density
    offsets = np.array([-2.4, -0.4, 0, 0.8, 3.2])
    expected = []
    for offset in offsets:
        real = quad(decay, 0, np.inf, weight="cos", wvar=offset, epsabs=1e-12)[0]
        imag = -quad(decay, 0, np.inf, weight="sin", wvar=offset, epsabs=1e-12)[0]
        expected.append(area * complex(real, imag) / np.pi)
    actual = getattr(scp, "complex_" + family)(
        offsets + 0.3, center=0.3, **widths, **{mode: -1.7}
    )
    np.testing.assert_allclose(actual, expected, rtol=3e-11, atol=3e-12)


@pytest.mark.parametrize("mode,value", [("height", -2.3), ("area", 4.1)])
@pytest.mark.parametrize("sign", [-1, 1])
def test_pure_limits_and_gaussian_width_equivalence(mode, value, sign):
    x = np.array([-2.2, -0.1, 0, 0.7, 3.1])
    intensity = {mode: value, "center": 0, "dispersion_sign": sign}
    for family, fraction in [("gaussian", 1), ("lorentzian", 0)]:
        expected = getattr(scp, "complex_" + family)(x, fwhm=1.3, **intensity)
        actual = scp.complex_pseudovoigt(
            x, fwhm=1.3, gaussian_fraction=fraction, **intensity
        )
        np.testing.assert_array_equal(actual, expected)
        widths = (
            {"sigma": 0.7, "gamma": 0}
            if family == "gaussian"
            else {"sigma": 0, "gamma": 0.4}
        )
        pure = getattr(scp, "complex_" + family)(
            x,
            **({"sigma": 0.7} if family == "gaussian" else {"gamma": 0.4}),
            **intensity,
        )
        np.testing.assert_array_equal(scp.complex_voigt(x, **widths, **intensity), pure)
    np.testing.assert_allclose(
        scp.complex_gaussian(x, sigma=0.7, **intensity),
        scp.complex_gaussian(x, fwhm=0.7 * math.sqrt(8 * math.log(2)), **intensity),
        rtol=2e-15,
        atol=1e-16,
    )


def test_pseudovoigt_fraction_weights_areas_in_both_channels():
    x = np.linspace(-3, 3, 17)
    gaussian = scp.complex_gaussian(x, center=0, area=2.3, fwhm=1.3)
    lorentzian = scp.complex_lorentzian(x, center=0, area=2.3, fwhm=1.3)
    expected = 0.35 * gaussian + 0.65 * lorentzian
    result = scp.complex_pseudovoigt(
        x, center=0, area=2.3, fwhm=1.3, gaussian_fraction=0.35
    )
    np.testing.assert_allclose(result, expected, rtol=3e-15, atol=1e-16)
    by_height = scp.complex_pseudovoigt(
        x, center=0, height=result[8].real, fwhm=1.3, gaussian_fraction=0.35
    )
    np.testing.assert_allclose(by_height, result, rtol=3e-15, atol=1e-16)


@pytest.mark.parametrize("family,widths", CASES)
def test_units_masks_and_independent_source(family, widths):
    axis = scp.Coord([0.3, 0.2, 0.05, -0.1], units="kHz", rounding=False)
    source = scp.NDDataset([9, 8, 7, 6], dims=["y"], coordset=[axis], mask=[0, 1, 0, 0])
    source.meta.example = "original"
    before = source.copy()
    params = {
        name: (
            scp.Quantity(value, "Hz")
            if name != "gaussian_fraction"
            else scp.Quantity(value, "dimensionless")
        )
        for name, value in widths.items()
    }
    helper = getattr(scp, "complex_" + family)
    actual = helper(
        source,
        center=scp.Quantity(100, "Hz"),
        area=scp.Quantity(2000, "mV*Hz"),
        axis_unit="Hz",
        signal_unit="V",
        **params,
    )
    expected = helper(axis.data * 1000, center=100, area=2, **widths)
    np.testing.assert_allclose(actual.data, expected)
    np.testing.assert_array_equal(actual.y.data, source.y.data)
    np.testing.assert_array_equal(actual.mask, source.mask)
    assert actual.y.units == scp.ur.kHz and actual.units == scp.ur.V
    assert actual.dims == ["y"]
    actual.y._data[0] = 900
    actual.mask = False
    np.testing.assert_array_equal(source.y.data, before.y.data)
    np.testing.assert_array_equal(source.mask, before.mask)
    np.testing.assert_array_equal(source.data, before.data)
    assert source.meta == before.meta
    assert source.history_entries == before.history_entries
    quantity = helper(
        scp.Quantity([0, 1], "kHz"),
        center=0,
        height=2,
        axis_unit="Hz",
        signal_unit="V",
        **widths,
    )
    assert quantity.units == scp.ur.V
    np.testing.assert_allclose(
        quantity.magnitude, helper([0, 1000], center=0, height=2, **widths)
    )


@pytest.mark.parametrize("family,widths", CASES)
@pytest.mark.parametrize(
    "bad",
    [
        {"dispersion_sign": True},
        {"dispersion_sign": 0},
        {"dispersion_sign": np.nan},
        {"height": 1, "area": 2},
        {"center": np.inf},
        {"axis_unit": "Hz"},
        {"axis_unit": "degC", "signal_unit": "V"},
    ],
)
def test_invalid_common_inputs(family, widths, bad):
    params = dict(center=0, height=1, **widths)
    params.update(bad)
    with pytest.raises((TypeError, ValueError)):
        getattr(scp, "complex_" + family)([-1, 0, 1], **params)


@pytest.mark.parametrize("family,widths", CASES)
def test_missing_intensity_and_bad_grid(family, widths):
    helper = getattr(scp, "complex_" + family)
    with pytest.raises(ValueError, match="exactly one intensity"):
        helper([0], center=0, **widths)
    with pytest.raises((TypeError, ValueError)):
        helper([0, np.nan], center=0, height=1, **widths)
    with pytest.raises((TypeError, ValueError)):
        helper([0], center=0, height=1, amplitude=2, **widths)


@pytest.mark.parametrize(
    "family,widths",
    [
        ("gaussian", {"sigma": 0}),
        ("gaussian", {"sigma": 1, "fwhm": 2}),
        ("voigt", {"sigma": 0, "gamma": 0}),
        ("voigt", {"sigma": -1, "gamma": 2}),
        ("pseudovoigt", {"fwhm": 1, "gaussian_fraction": -0.1}),
        ("pseudovoigt", {"fwhm": 0, "gaussian_fraction": 0.4}),
    ],
)
def test_invalid_family_parameters(family, widths):
    with pytest.raises(ValueError):
        getattr(scp, "complex_" + family)([0], center=0, height=1, **widths)


def test_gaussian_dispersion_survives_absorption_underflow():
    value = scp.complex_gaussian([100], center=0, height=1e-100, sigma=1)[0]
    assert value.real == 0 and value.imag < 0 and np.isfinite(value.imag)
    assert value.imag == pytest.approx(
        -1e-100 * math.sqrt(2 / math.pi) / 100, rel=2e-4, abs=0
    )


@pytest.mark.parametrize("family,widths", CASES)
def test_public_identity_and_range_errors(family, widths):
    from spectrochempy.analysis.curvefitting import _models

    helper = getattr(scp, "complex_" + family)
    assert helper is getattr(_models, "complex_" + family)
    with pytest.raises(ValueError, match="qualified numerical range"):
        helper([1e308], center=-1e308, height=1, **widths)


@pytest.mark.parametrize("mode", ["height", "area"])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("intensity_sign", [-1, 1])
@pytest.mark.parametrize("displacement", [1e-20, 1e-160])
def test_voigt_scaling_preserves_representable_tiny_dispersion(
    mode, sign, intensity_sign, displacement
):
    helper = scp.complex_voigt
    reference = helper(
        [1e-180],
        center=0,
        sigma=1,
        gamma=1,
        dispersion_sign=sign,
        **{mode: intensity_sign * 1e140},
    )
    result = helper(
        [displacement],
        center=0,
        sigma=1e160,
        gamma=1e160,
        dispersion_sign=sign,
        **{mode: intensity_sign * (1e140 if mode == "height" else 1e300)},
    )
    assert result.imag[0] != 0
    np.testing.assert_allclose(
        result.imag, reference.imag * (displacement * 1e20), rtol=2e-14, atol=0
    )
    np.testing.assert_allclose(result.real, reference.real, rtol=2e-14, atol=0)


@pytest.mark.parametrize(
    "family,widths,coefficient",
    [
        ("gaussian", {"sigma": 1e100}, math.sqrt(2 / math.pi)),
        ("gaussian", {"fwhm": 1e100}, 4 * math.sqrt(math.log(2) / math.pi)),
        ("lorentzian", {"gamma": 1e100}, 1),
        ("lorentzian", {"fwhm": 1e100}, 2),
    ],
)
@pytest.mark.parametrize("displacement", [1e-300, 1e-220])
def test_underflowed_offset_does_not_destroy_representable_dispersion(
    family, widths, coefficient, displacement
):
    value = getattr(scp, "complex_" + family)(
        [displacement], center=0, height=1e300, **widths
    )[0]
    assert value.real == pytest.approx(1e300)
    assert value.imag == pytest.approx(
        -coefficient * (displacement * 1e200), rel=2e-14, abs=0
    )


def test_voigt_recovers_underflowed_faddeeva_imaginary_factor():
    result = scp.complex_voigt([1], center=0, area=1e308, sigma=1e-100, gamma=1e200)
    reference = scp.complex_lorentzian([1], center=0, area=1e308, gamma=1e200)
    assert result.imag[0] < 0
    np.testing.assert_allclose(result.imag, reference.imag, rtol=2e-14, atol=0)
