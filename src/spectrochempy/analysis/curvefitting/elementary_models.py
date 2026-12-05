"""Composable backgrounds and logistic transitions on the canonical Model backend."""

import inspect
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.special import expit

from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _unit
from spectrochempy.analysis.curvefitting._callable_units import _vector
from spectrochempy.analysis.curvefitting._computed_model import _ComputedModel
from spectrochempy.analysis.curvefitting._continuous_profiles import (
    _validate_profile_width,
)
from spectrochempy.analysis.curvefitting.model import Model
from spectrochempy.analysis.curvefitting.model import Parameter

__all__ = ["ConstantModel", "PolynomialModel", "SigmoidModel"]


def _scaled_axis(x, origin, scale):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        difference = x - origin
        result = difference / scale
        overflow = np.isinf(difference)
        result[overflow] = x[overflow] / scale - origin / scale
    return result


def _constant(x, level):
    return np.full_like(_vector(x, 1.0), _scalar(level, 1.0))


@dataclass(frozen=True)
class _Polynomial:
    degree: int

    @property
    def __signature__(self):
        return inspect.Signature(
            inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for name in (
                "x",
                "degree",
                "origin",
                "axis_scale",
                *(f"c{i}" for i in range(self.degree + 1)),
            )
        )

    def __call__(self, x, degree, origin, axis_scale, *coefficients):
        x = _vector(x, 1.0)
        degree, origin, axis_scale = (
            _scalar(v, 1.0) for v in (degree, origin, axis_scale)
        )
        if degree != self.degree or len(coefficients) != self.degree + 1:
            raise ValueError("Polynomial degree is fixed at model construction")
        if axis_scale <= 0:
            raise ValueError("Polynomial axis_scale must be strictly positive")
        coefficients = [_scalar(v, 1.0) for v in coefficients]
        if self.degree == 0:
            return np.full_like(x, coefficients[0])
        z = _scaled_axis(x, origin, axis_scale)
        if not np.all(np.isfinite(z)) or np.any((z == 0) & (x != origin)):
            raise ValueError(
                "Polynomial coordinates outside the qualified numerical range"
            )
        try:
            with np.errstate(over="raise", invalid="raise", under="ignore"):
                result = np.polynomial.polynomial.polyval(z, coefficients)
        except FloatingPointError as error:
            raise ValueError(
                "Polynomial outside the qualified numerical range"
            ) from error
        if not np.all(np.isfinite(result)):
            raise ValueError("Polynomial outside the qualified numerical range")
        return result

    def _validate_profile_parameters(self, configured, initial, prefix):
        for name in ("degree", "origin", "axis_scale"):
            p = configured[name]
            if (
                p.vary
                or p.expr is not None
                or p.min is not None
                or p.max is not None
                or p.scale != "lin"
            ):
                raise ValueError(
                    f"Polynomial configuration {prefix + name!r} must remain fixed without bounds or links"
                )
        p = configured["degree"]
        if p.unit is not None and p.unit != _unit("dimensionless"):
            raise ValueError("Polynomial degree must use the dimensionless kernel unit")
        if initial.get("degree") != self.degree:
            raise ValueError("Polynomial degree is fixed at model construction")
        if initial.get("axis_scale", 0) <= 0:
            raise ValueError("Polynomial axis_scale must be strictly positive")


@dataclass(frozen=True)
class _Sigmoid:
    def __call__(self, x, step, center, width):
        x = _vector(x, 1.0)
        step, center, width = (_scalar(v, 1.0) for v in (step, center, width))
        if width <= 0:
            raise ValueError("Sigmoid width must be strictly positive")
        return step * expit(_scaled_axis(x, center, width))

    def _validate_profile_parameters(self, configured, initial, prefix):
        _validate_profile_width(configured, initial, prefix, "width")


class _ElementaryModel(_ComputedModel):
    def _initialize(self, kernel, initial, *, prefix, axis_unit, signal_unit, fixed=()):
        units, options = {}, {}
        if axis_unit is not None or signal_unit is not None:
            if axis_unit is None or signal_unit is None:
                raise ValueError(
                    "Typed models require explicit axis_unit and signal_unit"
                )
            axis, signal = _unit(axis_unit), _unit(signal_unit)
            units = {
                name: _unit("dimensionless")
                if name == "degree"
                else axis
                if name in ("x", "origin", "axis_scale", "center", "width")
                else signal
                for name in inspect.signature(kernel).parameters
            }
            options = {"input_units": units, "output_unit": signal}
        source = Model(kernel, prefix=prefix, **options)
        defaults = source._parts[0][2]
        for name, value in initial.items():
            if value is None:
                continue
            if isinstance(value, Parameter):
                if units and value.unit is None:
                    raise ValueError(
                        f"Typed parameter {prefix + name!r} requires an explicit unit"
                    )
                defaults[name] = deepcopy(value)
            else:
                defaults[name] = Parameter(
                    value,
                    unit=units.get(name),
                    vary=name not in fixed,
                    backend_unit=units.get(name) if name in fixed else None,
                )
        super().__init__(source, {})


class ConstantModel(_ElementaryModel):
    """
    Constant signed level, with no total-area or peak-width interpretation.

    Supply level here or in make_params; no initial level is inferred.
    axis_unit and signal_unit must be both explicit or both absent. A typed
    level uses signal units and requires the existing explicit backend unit
    and, when free, physical diagnostic reference. Prefixes, links, composition,
    copies and results follow Model. There is no implicit baseline subtraction.
    """

    def __init__(self, *, level=None, prefix="", axis_unit=None, signal_unit=None):
        self._initialize(
            _constant,
            {"level": level},
            prefix=prefix,
            axis_unit=axis_unit,
            signal_unit=signal_unit,
        )


class PolynomialModel(_ElementaryModel):
    """
    Polynomial sum(c_i*z**i), z=(x-origin)/axis_scale, degree 0 through 10.

    Degree is an integer fixed at construction. Explicit origin and strictly
    positive axis_scale are fixed configuration parameters, retained in the
    initial and fitted parameter views. They may be updated explicitly before
    constructing Optimize, but cannot vary, have bounds or be linked. Degree
    changes require another model. Supply every c0..cN with make_params; there
    is no global amplitude, guessed coefficient, grid-dependent centering or
    automatic conditioning. All coefficients use signal units when typed;
    origin/axis_scale use axis units, degree is dimensionless. Fixed constructor
    configuration uses the explicitly selected kernel units for calculation;
    free typed coefficients require backend units and physical references.
    High degree or poor scaling can still be ill-conditioned. No total area,
    peak height or conversion to coefficients on absolute x is supplied.
    Historical polynomial/polynomialbaseline conventions are unchanged.
    """

    def __init__(
        self, degree, *, origin, axis_scale, prefix="", axis_unit=None, signal_unit=None
    ):
        if (
            isinstance(degree, (bool, np.bool_))
            or not isinstance(degree, Integral)
            or not 0 <= degree <= 10
        ):
            raise ValueError("Polynomial degree must be an integer from 0 through 10")
        self._initialize(
            _Polynomial(int(degree)),
            {"degree": int(degree), "origin": origin, "axis_scale": axis_scale},
            prefix=prefix,
            axis_unit=axis_unit,
            signal_unit=signal_unit,
            fixed=("degree", "origin", "axis_scale"),
        )


class SigmoidModel(_ElementaryModel):
    """
    Logistic transition step*expit((x-center)/width), with width strictly positive.

    Step is the signed right-minus-left plateau difference: the left plateau
    is zero and the right plateau is step. Negative step gives a descending
    transition; add a ConstantModel for an independent background. At center
    the value is step/2. Width is the logistic scale in axis units, not FWHM.
    Supply step, center and width here or through make_params; a free width
    needs an explicitly positive lower bound. No area, peak height, automatic
    orientation or initial estimate is inferred. Typed step uses signal units,
    center/width use axis units, with the existing explicit backend/reference
    rules. Historical sigmoid/sigmoidmodel keep their coupled parameterization.
    """

    def __init__(
        self,
        *,
        step=None,
        center=None,
        width=None,
        prefix="",
        axis_unit=None,
        signal_unit=None,
    ):
        self._initialize(
            _Sigmoid(),
            {"step": step, "center": center, "width": width},
            prefix=prefix,
            axis_unit=axis_unit,
            signal_unit=signal_unit,
        )
