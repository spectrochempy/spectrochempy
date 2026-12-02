"""
Private continuous Gaussian/Lorentzian models, independent of sampling.

Intensity and width modes are explicit, with no initial values or width bound
chosen by this factory. Area is signed over R; height is signed at the center.
Widths are exact FWHM, Gaussian sigma, or Lorentzian gamma (HWHM). Numerical
kernels require finite float64-compatible coordinates and positive widths.
Nonfinite intermediates are refused; this is not an extended-range kernel.

Typed kernels explicitly declare axis and signal units; center/width use the
axis unit, height the signal unit, and area their product. Parameter declarations
may use compatible units through the existing M4 bindings and must still supply
their backend units and physical references. Computed outputs use the kernel's
declared units. These internal choices do not freeze a public constructor.

No historical function, COMMON shape, ND route or public Model class is replaced.
"""

import inspect
import math
from dataclasses import dataclass

import numpy as np

from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _unit
from spectrochempy.analysis.curvefitting._callable_units import _vector
from spectrochempy.analysis.curvefitting._computed_model import (
    _with_computed_quantities,
)
from spectrochempy.analysis.curvefitting.model import Model
from spectrochempy.analysis.curvefitting.model import Parameter

_FWHM_PER_SIGMA = math.sqrt(8 * math.log(2))
_GAUSSIAN_CENTER_DENSITY = math.sqrt(4 * math.log(2) / math.pi)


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
        parameter = configured[self.width]
        name = prefix + self.width
        if self.width in initial and initial[self.width] <= 0:
            raise ValueError(f"Profile width {name!r} must be strictly positive")
        if parameter.vary and (parameter.min is None or parameter.min <= 0):
            raise ValueError(f"A varying profile width {name!r} requires min > 0")


def _continuous_peak_model(
    family, *, intensity, width, prefix="", axis_unit=None, signal_unit=None
):
    """Build an internal profile with explicit modes and owned alternative quantities."""
    widths = {"gaussian": ("fwhm", "sigma"), "lorentzian": ("fwhm", "gamma")}
    if family not in widths or width not in widths[family]:
        raise ValueError("Choose gaussian fwhm/sigma or lorentzian fwhm/gamma")
    if intensity not in ("area", "height"):
        raise ValueError("Choose exactly one intensity mode: area or height")
    kernel = _ContinuousPeak(family, intensity, width)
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
    source = Model(kernel, prefix=prefix, **options)
    other_intensity = "height" if intensity == "area" else "area"
    other_width = next(name for name in widths[family] if name != width)
    norm = kernel._normalization
    intensity_expression = (
        f"{prefix}{intensity}*{norm!r}/{prefix}{width}"
        if intensity == "area"
        else f"{prefix}{intensity}*{prefix}{width}/{norm!r}"
    )
    factor = _FWHM_PER_SIGMA if family == "gaussian" else 2.0
    width_expression = f"{prefix}{width}{'/' if width == 'fwhm' else '*'}{factor!r}"
    quantities = {}
    for name, expr in (
        (other_intensity, intensity_expression),
        (other_width, width_expression),
    ):
        quantities[prefix + name] = Parameter(
            expr=expr,
            **({"unit": units[name], "backend_unit": units[name]} if units else {}),
        )
    return _with_computed_quantities(source, quantities)
