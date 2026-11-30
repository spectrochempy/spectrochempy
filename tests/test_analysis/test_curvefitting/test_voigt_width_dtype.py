"""Qualify the float64 Voigt kernel boundary without rounding native centers."""

from copy import deepcopy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.special import voigt_profile

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._profile_models import profile_values


def flat(values):
    return np.ones_like(values)


@pytest.mark.parametrize("ratio", [0, 0.37, 1])
@pytest.mark.parametrize("extended", ["width", "ratio", "both"])
@pytest.mark.parametrize("unit", ["Hz", "mHz"])
def test_simulation_and_fixed_fit_accept_extended_voigt_scalars(ratio, extended, unit):
    width = np.longdouble("1.25") if extended != "ratio" else 1.25
    fraction = np.longdouble(str(ratio)) if extended != "width" else ratio
    x = scp.Coord.linspace(-3, 3, 25, units="Hz", rounding=False)
    y = scp.Coord([0, 1], units="s")
    template = scp.NDDataset(np.zeros((2, 25)), coordset=[y, x], units="V")
    peak = {
        "height": 2,
        "axes": {
            "x": {
                "model": "voigt",
                "parameters": {
                    "center": 0.125,
                    "width": scp.Quantity(width * (1000 if unit == "mHz" else 1), unit),
                    "ratio": fraction,
                },
            },
            "y": {"model": flat, "parameters": {}},
        },
    }
    sigma = float(fraction * width / np.sqrt(8 * np.log(2)))
    gamma = float((1 - fraction) * width / 2)
    oracle = 2 * voigt_profile(x.data - 0.125, sigma, gamma)
    oracle /= voigt_profile(0, sigma, gamma)
    simulated = scp.simulate_peaks(template, [peak])
    assert_allclose(simulated.data, np.broadcast_to(oracle, template.shape), rtol=2e-15)
    peak["height"] = {"value": 2, "fixed": True}
    peak["axes"]["x"]["parameters"] = {
        name: {"value": value, "fixed": True}
        for name, value in peak["axes"]["x"]["parameters"].items()
    }
    fit = scp.Optimize(peaks=[peak]).fit(simulated)
    assert_allclose(fit.result.fitted.data, simulated.data, rtol=2e-15)
    assert fit.result.diagnostics["covariance_reason"] == "no_free_parameters"


def test_extended_voigt_matches_independent_convolution():
    width, fraction = np.longdouble("1.25"), np.longdouble("0.37")
    sigma = float(fraction * width / np.sqrt(8 * np.log(2)))
    gamma = float((1 - fraction) * width / 2)
    x = np.array([-2, -0.5, 0, 0.75, 3.0])

    def convolution(offset):
        return quad(
            lambda u: np.exp(-u * u / 2)
            / np.sqrt(2 * np.pi)
            * gamma
            / (np.pi * ((offset - sigma * u) ** 2 + gamma * gamma)),
            -np.inf,
            np.inf,
            epsabs=1e-13,
            epsrel=1e-13,
        )[0]

    actual = profile_values(
        x,
        {
            "model": "voigt",
            "parameters": {"center": 0, "width": width, "ratio": fraction},
        },
    )
    oracle = np.array([convolution(offset) / convolution(0) for offset in x])
    assert_allclose(actual, oracle, rtol=3e-13, atol=1e-15)


@pytest.mark.parametrize("shared", [False, True])
def test_log_width_fit_matches_float_input_and_physical_inference(shared):
    x = scp.Coord.linspace(-3, 3, 31, units="Hz", rounding=False)
    y = scp.Coord([0, 1, 2], units="s")
    sigma, gamma = 0.4 * 1.3 / np.sqrt(8 * np.log(2)), 0.6 * 1.3 / 2
    signal = (
        2 * voigt_profile(x.data - 0.1, sigma, gamma) / voigt_profile(0, sigma, gamma)
    )
    data = np.broadcast_to(signal, (3, 31)) + 0.001 * np.cos(np.arange(93)).reshape(
        3, 31
    )
    source = scp.NDDataset(data, coordset=[y, x], units="V")
    source[0, :2] = scp.MASKED

    def configuration(dtype):
        width = {"value": dtype(1.1), "bounds": (0.5, 2)}
        axis = {
            "model": "voigt",
            "parameters": {
                "center": {"value": 0.1, "fixed": True},
                "width": {"shared": "span"} if shared else width,
                "ratio": {"value": dtype(0.4), "fixed": True},
            },
        }
        peak = {
            "height": {"value": 1.8, "bounds": (0.5, 3)},
            "axes": {"x": axis, "y": {"model": flat, "parameters": {}}},
        }
        definitions = {"span": {**width, "unit": "Hz"}} if shared else {}
        name = (
            "shared_parameters['span']"
            if shared
            else "peaks[0].axes['x'].parameters['width']"
        )
        return (
            [peak],
            definitions,
            {name: {"coordinate_transform": "log", "log_reference": 1000 * scp.ur.mHz}},
        )

    fits = []
    for dtype in (float, np.longdouble):
        peaks, definitions, coordinates = configuration(dtype)
        before = deepcopy(peaks)
        fits.append(
            scp.Optimize(
                peaks=peaks,
                shared_parameters=definitions,
                parameter_coordinates=coordinates,
            ).fit(source)
        )
        assert peaks == before
    reference, actual = fits
    assert actual.result.diagnostics["covariance_reason"] is None
    assert actual.result.parameter_names == reference.result.parameter_names
    assert_allclose(
        actual.result.fitted.data, reference.result.fitted.data, rtol=2e-8, atol=2e-10
    )
    assert_allclose(actual.jacobian, reference.jacobian, rtol=3e-7, atol=1e-9)
    assert_allclose(
        actual.result.covariance, reference.result.covariance, rtol=3e-7, atol=1e-14
    )


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= 52, reason="Extended center precision unavailable"
)
def test_extended_center_is_subtracted_before_kernel_conversion():
    center = np.longdouble(2**53) + np.longdouble("0.125")
    offsets = np.array([-2, -0.5, 0, 0.5, 2], dtype=np.longdouble)
    parameters = {
        "center": center,
        "width": np.longdouble("1.25"),
        "ratio": np.longdouble("0.4"),
    }
    actual = profile_values(
        center + offsets, {"model": "voigt", "parameters": parameters}
    )
    expected = profile_values(
        offsets, {"model": "voigt", "parameters": {**parameters, "center": 0}}
    )
    assert_allclose(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "width, ratio", [("1e400", "0.4"), ("1e-400", "0.4"), ("1", "1e-400")]
)
def test_unrepresentable_extended_component_widths_fail_explicitly(width, ratio):
    if np.finfo(np.longdouble).max <= np.finfo(float).max:
        pytest.skip("Extended exponent range unavailable")
    width = np.longdouble(width)
    with pytest.raises(ValueError, match="Voigt component widths.*float64"):
        profile_values(
            np.array([0.0, 1]),
            {
                "model": "voigt",
                "parameters": {
                    "center": 0,
                    "width": width,
                    "ratio": np.longdouble(ratio),
                },
            },
        )
