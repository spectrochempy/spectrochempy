"""
Private numerical qualification of Voigt center density and physical partials.

For nonnegative Gaussian sigma and Lorentzian gamma, not both zero,
C = integral(exp(-sigma**2*t**2/2-gamma*t), t=0..infinity)/pi.
Its partials are negative moments, avoiding cancellation in erfcx derivatives.
Scaling by max(sigma, gamma) bounds the quadrature inputs. Composite 32-point
Gauss-Legendre panels cover [0, 12] when sigma dominates, [0, 48] otherwise.
The omitted tails are below 4e-18 for moments zero through two in scaled units;
this is not an interval-arithmetic certificate for the floating quadrature.

Values have inverse-width units and partials inverse-width-squared units.
Both numerical inputs must already use the same multiplicative unit: transport
belongs to M4, not this primitive. Nonfinite, zero-rounded positive outputs
are refused separately for value and gradient; subnormals retain float64
absolute rounding, without a relative-precision guarantee.

Boundary partials are inward derivatives, not a statistical qualification at
bounds. This prototype is not registered in the expression language, Model,
Optimize or FitResult. It does not expose height, propagate covariance, add a
post-fit result dictionary, or relax the full-grid Voigt kernel's range gate.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import roots_legendre

from spectrochempy.analysis.curvefitting._callable_units import _factor
from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _unit


def _panels(edges):
    nodes, weights = roots_legendre(32)
    coordinates, factors = [], []
    for left, right in zip(edges, edges[1:], strict=False):
        half = (right - left) / 2
        coordinates.extend((nodes + 1) * half + left)
        factors.extend(weights * half)
    return tuple(coordinates), tuple(factors)


_GAUSSIAN_PANELS = _panels((0, 4, 12))
_LORENTZIAN_PANELS = _panels((0, 4, 12, 24, 48))


def _moments(sigma, gamma):
    sigma, gamma = (_scalar(value, 1.0) for value in (sigma, gamma))
    if sigma < 0 or gamma < 0 or (sigma == 0 and gamma == 0):
        raise ValueError("Voigt sigma and gamma must be nonnegative and not both zero")
    scale = max(sigma, gamma)
    nodes, weights = _GAUSSIAN_PANELS if sigma > gamma else _LORENTZIAN_PANELS
    u = np.asarray(nodes)
    with np.errstate(under="ignore"):
        weighted = np.asarray(weights) * np.exp(
            -0.5 * ((sigma / scale) * u) ** 2 - (gamma / scale) * u
        )
    moments = tuple(math.fsum(weighted * u**power) / math.pi for power in range(3))
    return sigma, scale, moments


def _positive_ratio(coefficient, numerator=(), denominator=()):
    mantissa, exponent = math.frexp(coefficient)
    for value in numerator:
        factor, power = math.frexp(value)
        mantissa *= factor
        exponent += power
    for value in denominator:
        factor, power = math.frexp(value)
        mantissa /= factor
        exponent -= power
    try:
        result = math.ldexp(mantissa, exponent)
    except OverflowError as error:
        raise ValueError("Voigt center outside qualified float64 range") from error
    if not math.isfinite(result) or result <= 0:
        raise ValueError("Voigt center outside qualified float64 range")
    return result


@dataclass(frozen=True)
class _VoigtCenterDensity:
    """Bivariate scalar prototype, independent of any fit or expression registry."""

    def __call__(self, sigma, gamma):
        _, scale, moments = _moments(sigma, gamma)
        return _positive_ratio(moments[0], denominator=(scale,))

    def gradient(self, sigma, gamma):
        """Return physical partials in sigma/gamma order, without finite differences."""
        sigma, scale, moments = _moments(sigma, gamma)
        dsigma = (
            -_positive_ratio(moments[2], (sigma,), (scale, scale, scale))
            if sigma != 0
            else 0.0
        )
        dgamma = -_positive_ratio(moments[1], denominator=(scale, scale))
        return dsigma, dgamma

    def output_unit(self, sigma_unit, gamma_unit):
        """Require explicitly identical numerical units before scalar evaluation."""
        sigma, gamma = _unit(sigma_unit), _unit(gamma_unit)
        if _factor(sigma, gamma) != 1:
            raise ValueError("Voigt center inputs require the same numerical unit")
        return sigma**-1
