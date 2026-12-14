"""Continuous complex Lorentzian conventions and public input boundaries."""

import warnings

import numpy as np
import pytest
from scipy.integrate import quad

import spectrochempy as scp


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "intensity,value", [("height", 2.3), ("height", -2.3), ("area", 4.2), ("height", 0)]
)
@pytest.mark.parametrize("width", ["gamma", "fwhm"])
def test_channels_match_analytic_response_and_real_helper(
    sign, intensity, value, width
):
    x = np.array([-3.0, -0.5, 0.2, 0.7, 2.8])
    gamma = 0.4
    options = {
        "center": 0.2,
        width: gamma if width == "gamma" else 2 * gamma,
        intensity: value,
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actual = scp.complex_lorentzian(x, dispersion_sign=sign, **options)
    assert not caught
    height = value if intensity == "height" else value / (np.pi * gamma)
    expected = height / (1 - 1j * sign * (x - 0.2) / gamma)
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=1e-16)
    np.testing.assert_array_equal(actual.real, scp.lorentzian(x, **options))
    np.testing.assert_array_equal(
        scp.complex_lorentzian(x[::-1], dispersion_sign=sign, **options)[::-1], actual
    )
    np.testing.assert_array_equal(
        scp.complex_lorentzian(np.r_[x, 0.9], dispersion_sign=sign, **options)[
            : len(x)
        ],
        actual,
    )
    assert actual.dtype.kind == "c"


def test_absorption_height_width_and_continuous_area():
    result = scp.complex_lorentzian([-1, 0, 1], center=0, height=2, fwhm=2)
    np.testing.assert_allclose(result, [1 + 1j, 2 + 0j, 1 - 1j])
    integral, _ = quad(
        lambda value: scp.complex_lorentzian([value], center=0.2, area=-2.3, gamma=0.8)[
            0
        ].real,
        -np.inf,
        np.inf,
    )
    assert integral == pytest.approx(-2.3, abs=1e-9)


def test_default_sign_matches_causal_exponential_fourier_integral():
    gamma, height = 1.3, 2.0
    frequencies = np.array([-2.0, 0.0, 1.3, 4.0])
    reference = []
    for frequency in frequencies:
        real = quad(
            lambda t: height * 2 * np.pi * gamma * np.exp(-2 * np.pi * gamma * t),
            0,
            np.inf,
            weight="cos",
            wvar=2 * np.pi * frequency,
        )[0]
        imag = -quad(
            lambda t: height * 2 * np.pi * gamma * np.exp(-2 * np.pi * gamma * t),
            0,
            np.inf,
            weight="sin",
            wvar=2 * np.pi * frequency,
        )[0]
        reference.append(complex(real, imag))
    actual = scp.complex_lorentzian(frequencies, center=0, height=height, gamma=gamma)
    np.testing.assert_allclose(actual, reference, rtol=2e-11, atol=2e-12)


def test_units_masks_coordinates_and_independent_source():
    axis = scp.Coord([0.3, 0.2, 0.05, -0.1], units="kHz", rounding=False)
    data = scp.NDDataset([9, 8, 7, 6], dims=["y"], coordset=[axis], mask=[0, 1, 0, 0])
    data.meta.example = "original"
    before = data.copy()
    center = scp.Quantity(100, "Hz")
    area = scp.Quantity(2000, "mV*Hz")
    width = scp.Quantity(0.08, "kHz")
    actual = scp.complex_lorentzian(
        data, center=center, area=area, fwhm=width, axis_unit="Hz", signal_unit="V"
    )
    expected = scp.complex_lorentzian(axis.data * 1000, center=100, area=2, fwhm=80)
    assert actual.dims == ["y"] and actual.units == scp.ur.V
    np.testing.assert_allclose(actual.data, expected)
    np.testing.assert_array_equal(actual.y.data, axis.data)
    np.testing.assert_array_equal(actual.mask, data.mask)
    assert actual.y.units == scp.ur.kHz
    assert (
        center.magnitude == 100 and area.magnitude == 2000 and width.magnitude == 0.08
    )
    actual.y.ito("Hz")
    actual.mask = False
    np.testing.assert_array_equal(data.data, before.data)
    np.testing.assert_array_equal(data.mask, before.mask)
    np.testing.assert_array_equal(data.y.data, before.y.data)
    assert data.y.units == before.y.units
    assert data.meta == before.meta
    assert data.history_entries == before.history_entries


def test_quantity_and_dataset_fallback_inputs():
    x = scp.Quantity([-1.0, 0.0, 1.0], "kHz")
    typed = scp.complex_lorentzian(
        x, center=0, height=3, fwhm=2000, axis_unit="Hz", signal_unit="V"
    )
    assert typed.units == scp.ur.V
    np.testing.assert_allclose(typed.magnitude, [1.5 + 1.5j, 3, 1.5 - 1.5j])
    grid = scp.NDDataset([-1.0, 0.0, 1.0], units="kHz")
    result = scp.complex_lorentzian(
        grid, center=0, height=3, fwhm=2000, axis_unit="Hz", signal_unit="V"
    )
    np.testing.assert_array_equal(result.x.data, grid.data)
    assert result.x.units == scp.ur.kHz
    np.testing.assert_array_equal(result.data, typed.magnitude)


def test_representable_dispersion_survives_absorption_underflow():
    result = scp.complex_lorentzian([1e150], center=0, height=1e-100, gamma=1)
    assert result.real[0] == 0
    assert result.imag[0] == pytest.approx(-1e-250, rel=1e-14, abs=0)
    with pytest.raises(ValueError, match="numerical range"):
        scp.complex_lorentzian([1e200], center=0, height=1, gamma=1)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"height": 1},
        {"gamma": 1},
        {"height": 1, "area": 2, "gamma": 1},
        {"height": 1, "gamma": 1, "fwhm": 2},
        {"height": 1, "gamma": 0},
        {"height": 1, "gamma": -1},
        {"height": np.nan, "gamma": 1},
        {"height": 1j, "gamma": 1},
        {"height": True, "gamma": 1},
        {"height": 1, "gamma": np.inf},
        *(
            {"height": 1, "gamma": 1, "dispersion_sign": sign}
            for sign in [True, 0, 2, np.nan, 1j, "-1"]
        ),
    ],
)
def test_invalid_parameters_are_refused(options):
    with pytest.raises(ValueError):
        scp.complex_lorentzian([-1.0, 0.0, 1.0], center=0, **options)


@pytest.mark.parametrize("x", [[0, np.nan], [0, np.inf], [1 + 1j], [], [[1, 2]]])
def test_invalid_coordinates_are_refused(x):
    with pytest.raises(ValueError):
        scp.complex_lorentzian(x, center=0, height=1, gamma=1)


def test_unit_contract_and_legacy_keyword_refusals():
    x = scp.Coord([-1.0, 0.0, 1.0], units="Hz")
    with pytest.raises(ValueError, match="explicit units"):
        scp.complex_lorentzian(x, center=0, height=1, gamma=1)
    with pytest.raises(ValueError, match="both"):
        scp.complex_lorentzian(x, center=0, height=1, gamma=1, axis_unit="Hz")
    with pytest.raises(ValueError):
        scp.complex_lorentzian(
            x,
            center=0,
            height=1,
            gamma=scp.Quantity(1, "s"),
            axis_unit="Hz",
            signal_unit="V",
        )
    for legacy in ({"ampl": 1}, {"normalized": True}, {"width": 1}):
        with pytest.raises(TypeError):
            scp.complex_lorentzian(x, center=0, height=1, gamma=1, **legacy)
    from spectrochempy.analysis.curvefitting._models import complex_lorentzian

    assert scp.complex_lorentzian is complex_lorentzian
