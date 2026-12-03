"""Independent numerical references for the unregistered Voigt center prototype."""

import math
from copy import deepcopy
from decimal import Decimal
from decimal import localcontext

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import voigt_profile

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._voigt_center import _VoigtCenterDensity


@pytest.mark.parametrize(
    "sigma,gamma",
    [(0, 1), (1, 0), (1, 1), (0.1, 2), (2, 0.1), (1e-12, 1), (1, 1e-12)],
)
def test_values_against_scipy_and_partials_against_adaptive_fourier(sigma, gamma):
    function = _VoigtCenterDensity()
    value = function(sigma, gamma)
    assert value == pytest.approx(voigt_profile(0, sigma, gamma), rel=2e-13)
    expected = (
        -sigma
        / math.pi
        * quad(
            lambda t: t**2 * math.exp(-0.5 * (sigma * t) ** 2 - gamma * t),
            0,
            np.inf,
            epsabs=1e-12,
            epsrel=1e-12,
        )[0],
        -1
        / math.pi
        * quad(
            lambda t: t * math.exp(-0.5 * (sigma * t) ** 2 - gamma * t),
            0,
            np.inf,
            epsabs=1e-12,
            epsrel=1e-12,
        )[0],
    )
    np.testing.assert_allclose(
        function.gradient(sigma, gamma), expected, rtol=2e-13, atol=0
    )
    assert function(sigma, gamma) == value


@pytest.mark.parametrize("sigma,gamma", [(0.7, 0.4), (0.4, 0.7), (1, 1), (2, 3)])
def test_gradient_against_five_point_differences(sigma, gamma):
    f = _VoigtCenterDensity()
    numerical = []
    for axis, coordinate in enumerate((sigma, gamma)):
        h = coordinate * 1e-3
        values = []
        for offset in (-2, -1, 1, 2):
            pair = [sigma, gamma]
            pair[axis] += offset * h
            values.append(f(*pair))
        numerical.append(
            (values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * h)
        )
    np.testing.assert_allclose(f.gradient(sigma, gamma), numerical, rtol=2e-8, atol=0)


@pytest.mark.parametrize("sigma", [1e-6, 1e-12, 1e-100])
def test_small_gaussian_partial_does_not_disappear_near_lorentz(sigma):
    f = _VoigtCenterDensity()
    dsigma, dgamma = f.gradient(sigma, 1)
    assert dsigma < 0
    assert dsigma == pytest.approx(-2 * sigma / math.pi, rel=1e-10)
    assert dgamma == pytest.approx(-1 / math.pi, rel=1e-10)
    assert f(sigma, 1) == pytest.approx(1 / math.pi, rel=1e-10)


@pytest.mark.parametrize("sigma,gamma", [(0, 0.7), (0.7, 0), (0.7, 0.4), (0.4, 0.7)])
@pytest.mark.parametrize("scale", [1e-120, 1, 1e120])
def test_homogeneity_of_value_and_both_physical_partials(sigma, gamma, scale):
    f = _VoigtCenterDensity()
    assert f(sigma * scale, gamma * scale) * scale == pytest.approx(
        f(sigma, gamma), rel=2e-13
    )
    np.testing.assert_allclose(
        np.array(f.gradient(sigma * scale, gamma * scale)) * scale * scale,
        f.gradient(sigma, gamma),
        rtol=2e-13,
        atol=0,
    )


def test_pure_boundary_values_and_inward_partials():
    f = _VoigtCenterDensity()
    sigma, gamma = 0.7, 0.4
    assert f(sigma, 0) == pytest.approx(1 / (sigma * math.sqrt(2 * math.pi)), rel=2e-13)
    np.testing.assert_allclose(
        f.gradient(sigma, 0),
        [-1 / (sigma**2 * math.sqrt(2 * math.pi)), -1 / (math.pi * sigma**2)],
        rtol=2e-13,
    )
    assert f(0, gamma) == pytest.approx(1 / (math.pi * gamma), rel=2e-13)
    np.testing.assert_allclose(
        f.gradient(0, gamma), [0, -1 / (math.pi * gamma**2)], rtol=2e-13, atol=0
    )


@pytest.mark.parametrize("sigma", [1e-300, np.nextafter(0.0, 1.0)])
def test_representable_partials_survive_unrepresentable_intermediate_powers(sigma):
    gamma = 1e-150
    f = _VoigtCenterDensity()
    with localcontext() as context:
        context.prec = 80
        s, g, pi = (Decimal.from_float(v) for v in (float(sigma), gamma, math.pi))
        expected = [float(-2 * s / (pi * g**3)), float(-1 / (pi * g**2))]
    np.testing.assert_allclose(f.gradient(sigma, gamma), expected, rtol=2e-13, atol=0)
    assert f(sigma, gamma) == pytest.approx(1 / (math.pi * gamma), rel=2e-13)


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_value_can_be_representable_while_gradient_is_refused(scale):
    f = _VoigtCenterDensity()
    assert f(scale, scale) * scale == pytest.approx(f(1, 1), rel=2e-13)
    with pytest.raises(ValueError, match="float64 range"):
        f.gradient(scale, scale)


def test_value_refusal_at_origin_scale_and_subnormal_absolute_rounding():
    f = _VoigtCenterDensity()
    tiny = np.nextafter(0.0, 1.0)
    with pytest.raises(ValueError, match="float64 range"):
        f(tiny, tiny)
    actual = f(1e308, 1e308)
    expected = voigt_profile(0, 1e308, 1e308)
    assert actual > 0
    assert abs(actual - expected) <= 8 * tiny


@pytest.mark.parametrize(
    "sigma,gamma",
    [
        (-1, 1),
        (1, -1),
        (0, 0),
        (np.nan, 1),
        (1, np.inf),
        (True, 1),
        (1j, 1),
        ([1], 1),
        (2**53 + 1, 1),
    ],
)
def test_invalid_widths_are_refused_in_value_and_gradient(sigma, gamma):
    f = _VoigtCenterDensity()
    for method in (f, f.gradient):
        with pytest.raises(ValueError):
            method(sigma, gamma)


@pytest.mark.parametrize("unit", ["Hz", "s", "dimensionless"])
def test_units_are_inverse_width_and_external_transport_is_explicit(unit):
    f = _VoigtCenterDensity()
    assert f.output_unit(unit, unit) == scp.ur(unit) ** -1
    assert f.output_unit(unit, unit) / scp.ur(unit) == scp.ur(unit) ** -2


def test_unit_conversion_of_value_and_partials_uses_canonical_input_units():
    f = _VoigtCenterDensity()
    unit_hz, unit_khz = f.output_unit("Hz", "Hz"), f.output_unit("kHz", "kHz")
    sigma, gamma = 0.7, 0.4
    value = f(sigma / 1000, gamma / 1000) * unit_khz
    assert value.to(unit_hz).magnitude == pytest.approx(f(sigma, gamma), rel=2e-13)
    for converted, expected in zip(
        f.gradient(sigma / 1000, gamma / 1000), f.gradient(sigma, gamma), strict=True
    ):
        assert (converted * unit_khz / scp.ur.kHz).to(
            unit_hz / scp.ur.Hz
        ).magnitude == pytest.approx(expected, rel=2e-13)


@pytest.mark.parametrize(
    "units", [("Hz", "kHz"), ("Hz", "s"), ("degC", "degC"), (None, "Hz")]
)
def test_incompatible_unknown_affine_or_unconverted_units_are_refused(units):
    with pytest.raises(ValueError):
        _VoigtCenterDensity().output_unit(*units)


def test_copy_retains_no_values_or_unit_state():
    original = _VoigtCenterDensity()
    copied = deepcopy(original)
    value, gradient = original(0.7, 0.4), original.gradient(0.7, 0.4)
    copied(0.1, 2)
    copied.gradient(2, 0.1)
    copied.output_unit("s", "s")
    assert original(0.7, 0.4) == value
    assert original.gradient(0.7, 0.4) == gradient


def test_euler_identity_across_width_ratios_and_quadrature_switch():
    function = _VoigtCenterDensity()
    for gamma in np.r_[np.logspace(-60, 60, 61), 1 - 1e-12, 1, 1 + 1e-12]:
        value = function(1, gamma)
        dsigma, dgamma = function.gradient(1, gamma)
        assert dsigma + gamma * dgamma == pytest.approx(-value, rel=2e-13)


@pytest.mark.parametrize("typed", [False, True])
def test_public_expression_language_does_not_admit_the_private_function(typed):
    def signal(x, a):
        return a * x

    model = scp.Model(
        signal,
        **(
            {"input_units": {"x": "s", "a": "Hz"}, "output_unit": "dimensionless"}
            if typed
            else {}
        ),
    )
    units = {"unit": "Hz", "backend_unit": "Hz"} if typed else {}
    params = model.make_params(a=scp.Parameter(expr="voigtcenter(b, b)", **units))
    params["b"] = scp.Parameter(
        1,
        **(
            {"unit": "s", "backend_unit": "s", "diagnostic_reference": 1 * scp.ur.s}
            if typed
            else {}
        ),
    )
    with pytest.raises(ValueError, match="Expressions accept|Typed expressions accept"):
        scp.Optimize(model=model, params=params)
