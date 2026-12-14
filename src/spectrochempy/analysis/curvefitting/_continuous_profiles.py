"""
Private continuous peak models, independent of sampling.

Intensity and width modes are explicit, with no initial values or width bound
chosen by this factory. Area is signed over R; height is signed at the center.
Widths are exact FWHM, Gaussian sigma, or Lorentzian gamma (HWHM). Numerical
kernels require finite float64-compatible coordinates and positive widths.
Nonfinite intermediates are refused; this is not an extended-range kernel.
Pseudo-Voigt uses one FWHM and a Gaussian area fraction in [0, 1], including
when height is independent. A free fraction requires explicit physical bounds;
no sigma, default mixture, clipping or automatic bound is supplied.

Typed kernels explicitly declare axis and signal units; center/width use the
axis unit, height the signal unit, and area their product. Parameter declarations
may use compatible units through the existing M4 bindings and must still supply
their backend units and physical references. Computed outputs use the kernel's
declared units. These internal choices do not freeze a public constructor.

No historical function, COMMON shape, ND route or public Model class is replaced.

The separate Voigt prototypes use Gaussian sigma and Lorentzian gamma as
independent convolution widths, not a mixture fraction or total FWHM. Fixed or
linked zero widths admit a pure profile, but both zero is refused. Free widths
require explicit positive lower bounds. Area/height are explicit input modes,
with the other intensity and the two component FWHMs as owned outputs. Total
FWHM remains unqualified. Center-density, area and grid-density intermediates
must be representable; no extended-range rescue is attempted.
For an interior Voigt, the intermediate density must be finite and positive;
zero from underflow or an internal special-function overflow is refused, even
if the final multiplication could restore a representable value.
"""

import inspect
import math
from dataclasses import dataclass

import numpy as np
from scipy.special import voigt_profile

from spectrochempy.analysis.curvefitting._callable_units import _factor
from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _unit
from spectrochempy.analysis.curvefitting._callable_units import _vector
from spectrochempy.analysis.curvefitting._computed_model import (
    _with_computed_quantities,
)
from spectrochempy.analysis.curvefitting._expression_functions import (
    _PrivateExpressionFunction,
)
from spectrochempy.analysis.curvefitting._voigt_center import _VoigtCenterDensity
from spectrochempy.analysis.curvefitting.model import Model
from spectrochempy.analysis.curvefitting.model import Parameter

_FWHM_PER_SIGMA = math.sqrt(8 * math.log(2))
_GAUSSIAN_CENTER_DENSITY = math.sqrt(4 * math.log(2) / math.pi)


def _validate_profile_width(configured, initial, prefix, width):
    parameter = configured[width]
    name = prefix + width
    if width in initial and initial[width] <= 0:
        raise ValueError(f"Profile width {name!r} must be strictly positive")
    if parameter.vary and (parameter.min is None or parameter.min <= 0):
        raise ValueError(f"A varying profile width {name!r} requires min > 0")


@dataclass(frozen=True)
class _ContinuousPeak:
    family: str
    intensity: str
    width: str

    @property
    def __signature__(self):
        return inspect.Signature(
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name in ("x", self.intensity, "center", self.width)
        )

    @property
    def _width_factor(self):
        if self.width == "fwhm":
            return 1.0
        return _FWHM_PER_SIGMA if self.family == "gaussian" else 2.0

    @property
    def _normalization(self):
        constant = (
            _GAUSSIAN_CENTER_DENSITY if self.family == "gaussian" else 2 / math.pi
        )
        return constant / self._width_factor

    def __call__(self, x, intensity, center, width):
        x = _vector(x, 1.0)
        intensity, center, width = (_scalar(v, 1.0) for v in (intensity, center, width))
        if width <= 0:
            raise ValueError(f"{self.width} must be strictly positive")
        try:
            with np.errstate(
                over="raise", invalid="raise", divide="raise", under="ignore"
            ):
                z = ((x - center) / width) / self._width_factor
                height = (
                    intensity * self._normalization / width
                    if self.intensity == "area"
                    else intensity
                )
                if not math.isfinite(height):
                    raise ValueError(
                        "Continuous profile outside qualified numerical range"
                    )
                if self.family == "gaussian" and height != 0:
                    result = math.copysign(1, height) * np.exp(
                        math.log(abs(height)) - 4 * math.log(2) * z**2
                    )
                elif self.family == "gaussian":
                    result = np.zeros_like(x)
                else:
                    result = height / (1 + 4 * z**2)
        except (FloatingPointError, OverflowError) as error:
            raise ValueError(
                "Continuous profile outside qualified numerical range"
            ) from error
        if not np.all(np.isfinite(result)):
            raise ValueError("Continuous profile outside qualified numerical range")
        return result

    def _validate_profile_parameters(self, configured, initial, prefix):
        _validate_profile_width(configured, initial, prefix, self.width)


@dataclass(frozen=True)
class _PseudoVoigtPeak:
    intensity: str

    @property
    def __signature__(self):
        return inspect.Signature(
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name in ("x", self.intensity, "center", "fwhm", "gaussian_fraction")
        )

    def __call__(self, x, intensity, center, fwhm, gaussian_fraction):
        fraction = _scalar(gaussian_fraction, 1.0)
        if not 0 <= fraction <= 1:
            raise ValueError("gaussian_fraction must lie in [0, 1]")
        if fraction == 0 or fraction == 1:
            family = "gaussian" if fraction == 1 else "lorentzian"
            return _ContinuousPeak(family, self.intensity, "fwhm")(
                x, intensity, center, fwhm
            )
        gaussian_height, lorentzian_height = self._mixed_heights(
            intensity, fwhm, fraction
        )
        gaussian = _ContinuousPeak("gaussian", "height", "fwhm")(
            x, gaussian_height, center, fwhm
        )
        lorentzian = _ContinuousPeak("lorentzian", "height", "fwhm")(
            x, lorentzian_height, center, fwhm
        )
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                result = gaussian + lorentzian
        except FloatingPointError as error:
            raise ValueError(
                "Continuous profile outside qualified numerical range"
            ) from error
        if not np.all(np.isfinite(result)):
            raise ValueError("Continuous profile outside qualified numerical range")
        return result

    def _mixed_heights(self, intensity, fwhm, fraction):
        intensity, fwhm = (_scalar(value, 1.0) for value in (intensity, fwhm))
        if fwhm <= 0:
            raise ValueError("fwhm must be strictly positive")
        norm = fraction * _GAUSSIAN_CENTER_DENSITY + (1 - fraction) * (2 / math.pi)
        height = intensity * norm / fwhm if self.intensity == "area" else intensity
        if not math.isfinite(height):
            raise ValueError("Continuous profile outside qualified numerical range")
        gaussian_height = height * (fraction * _GAUSSIAN_CENTER_DENSITY / norm)
        lorentzian_height = height * ((1 - fraction) * (2 / math.pi) / norm)
        return gaussian_height, lorentzian_height

    def _validate_profile_parameters(self, configured, initial, prefix):
        _validate_profile_width(configured, initial, prefix, "fwhm")
        name = "gaussian_fraction"
        parameter = configured[name]
        factor = (
            1.0
            if parameter.unit is None
            else _factor(parameter.unit, _unit("dimensionless"))
        )
        if name in initial and not 0 <= _scalar(initial[name], factor) <= 1:
            raise ValueError(f"Profile fraction {prefix + name!r} must lie in [0, 1]")
        if parameter.vary and (
            parameter.min is None
            or parameter.max is None
            or _scalar(parameter.min, factor) < 0
            or _scalar(parameter.max, factor) > 1
        ):
            raise ValueError(
                f"A varying profile fraction {prefix + name!r} requires explicit bounds within [0, 1]"
            )


def _continuous_peak_model(
    family, *, intensity, width, prefix="", axis_unit=None, signal_unit=None
):
    """Build an internal profile with explicit modes and owned alternative quantities."""
    widths = {
        "gaussian": ("fwhm", "sigma"),
        "lorentzian": ("fwhm", "gamma"),
        "pseudovoigt": ("fwhm",),
    }
    if family not in widths or width not in widths[family]:
        raise ValueError(
            "Choose gaussian fwhm/sigma, lorentzian fwhm/gamma or pseudovoigt fwhm"
        )
    if intensity not in ("area", "height"):
        raise ValueError("Choose exactly one intensity mode: area or height")
    kernel = (
        _PseudoVoigtPeak(intensity)
        if family == "pseudovoigt"
        else _ContinuousPeak(family, intensity, width)
    )
    units, options = {}, {}
    if axis_unit is not None or signal_unit is not None:
        if axis_unit is None or signal_unit is None:
            raise ValueError(
                "Typed profiles require explicit axis_unit and signal_unit"
            )
        axis, signal = _unit(axis_unit), _unit(signal_unit)
        units = {
            "center": axis,
            "fwhm": axis,
            "sigma": axis,
            "gamma": axis,
            "area": signal * axis,
            "height": signal,
            "gaussian_fraction": _unit("dimensionless"),
        }
        options = {
            "input_units": {
                "x": axis,
                intensity: units[intensity],
                "center": axis,
                width: axis,
            },
            "output_unit": signal,
        }
        if family == "pseudovoigt":
            options["input_units"]["gaussian_fraction"] = units["gaussian_fraction"]
    source = Model(kernel, prefix=prefix, **options)
    other_intensity = "height" if intensity == "area" else "area"
    norm = (
        f"({prefix}gaussian_fraction*{_GAUSSIAN_CENTER_DENSITY!r}"
        f"+(1-{prefix}gaussian_fraction)*{2 / math.pi!r})"
        if family == "pseudovoigt"
        else repr(kernel._normalization)
    )
    intensity_expression = (
        f"{prefix}{intensity}*{norm}/{prefix}{width}"
        if intensity == "area"
        else f"{prefix}{intensity}*{prefix}{width}/{norm}"
    )
    expressions = {other_intensity: intensity_expression}
    if family != "pseudovoigt":
        other_width = next(name for name in widths[family] if name != width)
        factor = _FWHM_PER_SIGMA if family == "gaussian" else 2.0
        expressions[
            other_width
        ] = f"{prefix}{width}{'/' if width == 'fwhm' else '*'}{factor!r}"
    quantities = {}
    for name, expr in expressions.items():
        quantities[prefix + name] = Parameter(
            expr=expr,
            **({"unit": units[name], "backend_unit": units[name]} if units else {}),
        )
    return _with_computed_quantities(source, quantities)


@dataclass(frozen=True)
class _VoigtAreaPeak:
    def __call__(self, x, area, center, sigma, gamma):
        x = _vector(x, 1.0)
        area, center, sigma, gamma = (
            _scalar(value, 1.0) for value in (area, center, sigma, gamma)
        )
        if sigma < 0 or gamma < 0 or (sigma == 0 and gamma == 0):
            raise ValueError(
                "Voigt sigma and gamma must be nonnegative and not both zero"
            )
        if sigma == 0 or gamma == 0:
            family, width, value = (
                ("lorentzian", "gamma", gamma)
                if sigma == 0
                else ("gaussian", "sigma", sigma)
            )
            return _ContinuousPeak(family, "area", width)(x, area, center, value)
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                density = voigt_profile(x - center, sigma, gamma)
                if not np.all(np.isfinite(density)) or np.any(density <= 0):
                    raise ValueError(
                        "Continuous profile outside qualified numerical range"
                    )
                result = area * density
        except (FloatingPointError, OverflowError) as error:
            raise ValueError(
                "Continuous profile outside qualified numerical range"
            ) from error
        if not np.all(np.isfinite(result)):
            raise ValueError("Continuous profile outside qualified numerical range")
        return result

    def _validate_profile_parameters(self, configured, initial, prefix):
        for width in ("sigma", "gamma"):
            parameter = configured[width]
            if width in initial and initial[width] < 0:
                raise ValueError(f"Voigt width {prefix + width!r} must be nonnegative")
            if parameter.vary and (parameter.min is None or parameter.min <= 0):
                raise ValueError(
                    f"A varying Voigt width {prefix + width!r} requires min > 0"
                )
        if initial.get("sigma") == 0 and initial.get("gamma") == 0:
            raise ValueError("Voigt sigma and gamma must not both be zero")


@dataclass(frozen=True)
class _VoigtHeightPeak(_VoigtAreaPeak):
    """Use explicit signed center height, retaining the area kernel's range bank."""

    def __call__(self, x, height, center, sigma, gamma):
        x = _vector(x, 1.0)
        height, center, sigma, gamma = (
            _scalar(value, 1.0) for value in (height, center, sigma, gamma)
        )
        density = _VoigtCenterDensity()(sigma, gamma)
        area = height / density
        if not math.isfinite(area) or (height != 0 and area == 0):
            raise ValueError(
                "Voigt height-to-area conversion outside qualified numerical range"
            )
        if sigma == 0 or gamma == 0:
            family, width, value = (
                ("lorentzian", "gamma", gamma)
                if sigma == 0
                else ("gaussian", "sigma", sigma)
            )
            return _ContinuousPeak(family, "height", width)(x, height, center, value)
        return super().__call__(x, area, center, sigma, gamma)


def _voigt_model(intensity, *, prefix, axis_unit, signal_unit):
    """Build either private intensity coordinate with the same owned context."""
    if intensity not in ("area", "height"):
        raise ValueError("Voigt intensity must be area or height")
    options, units = {}, {}
    if axis_unit is not None or signal_unit is not None:
        if axis_unit is None or signal_unit is None:
            raise ValueError(
                "Typed profiles require explicit axis_unit and signal_unit"
            )
        axis, signal = _unit(axis_unit), _unit(signal_unit)
        units = {"unit": axis, "backend_unit": axis}
        options = {
            "input_units": {
                "x": axis,
                intensity: signal * axis if intensity == "area" else signal,
                "center": axis,
                "sigma": axis,
                "gamma": axis,
            },
            "output_unit": signal,
        }
    kernel = _VoigtAreaPeak() if intensity == "area" else _VoigtHeightPeak()
    source = Model(kernel, prefix=prefix, **options)
    function_name = "voigtcenter" + prefix.encode().hex()
    other = "height" if intensity == "area" else "area"
    expr = (
        f"{prefix}area*{function_name}({prefix}sigma,{prefix}gamma)"
        if intensity == "area"
        else f"{prefix}height/{function_name}({prefix}sigma,{prefix}gamma)"
    )
    other_unit = (signal if intensity == "area" else signal * axis) if options else None
    return _with_computed_quantities(
        source,
        {
            prefix + "gaussian_fwhm": Parameter(
                expr=f"{prefix}sigma*{_FWHM_PER_SIGMA!r}", **units
            ),
            prefix + "lorentzian_fwhm": Parameter(expr=f"2*{prefix}gamma", **units),
            prefix + other: Parameter(
                expr=expr,
                **({"unit": other_unit, "backend_unit": other_unit} if options else {}),
            ),
        },
        expression_functions=(
            _PrivateExpressionFunction(function_name, 2, _VoigtCenterDensity()),
        ),
    )


def _voigt_area_model(*, prefix="", axis_unit=None, signal_unit=None):
    """Qualify private area-normalized Voigt with owned height, no total FWHM."""
    return _voigt_model(
        "area", prefix=prefix, axis_unit=axis_unit, signal_unit=signal_unit
    )


def _voigt_height_model(*, prefix="", axis_unit=None, signal_unit=None):
    """
    Qualify private height-normalized Voigt with owned area, no total FWHM.

    Names encode each complete prefix to keep composed contexts distinct.
    No public constructor/default or extended-range numerical policy is implied.
    """
    return _voigt_model(
        "height", prefix=prefix, axis_unit=axis_unit, signal_unit=signal_unit
    )
