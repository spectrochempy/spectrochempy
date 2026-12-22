"""
Private multiplicative unit bindings for scalar 1D callable qualification.

This adapts numerical magnitudes, not a function's physical law. Input units
name every original argument, parameter units name every scalar argument, and
coordinate/observation units are explicit. Unknown units are not dimensionless.
Names/kinds are retained for existing callable consumers; scalar defaults are
converted from the function's units to the binding's external parameter units.
The coordinate vector must be supplied. Existing consumer naming rules apply.

Conversion factors and metadata are snapshotted. Each call owns its converted
coordinate/output arrays; the callable must remain deterministic, as for Model.
M4b/M1 still owns expressions, parameter identities and configuration. The
caller must supply the actual coordinate/observation units: this module does
not inspect datasets. The typed Model facade supplies validated dataset units
and complete declarations; no units are chosen automatically. This
module does not pack a solver vector, transport covariance, alter stationarity
scales or stopping rules, or expose public Model/Parameter unit keywords.

The qualified numerical boundary is float64. Integer magnitudes beyond 2**53
and extended precision not exactly representable in float64 are refused rather
than silently losing precision. Factors and reciprocals must be finite/positive;
nonfinite values and nonzero terms converted to zero are refused, without
clipping. Sequence scalars are checked before NumPy can infer a common dtype.
Exact Python/NumPy float16/32/64 types defer finitude checks to the vector;
other scalar types retain individual precision and range validation.
Numeric arrays and typed memoryviews are validated as provided; source types lost before the call
cannot be recovered. Affine/logarithmic units and contextual dimension changes are excluded.
"""

import inspect
import math
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from numbers import Real

import numpy as np

from spectrochempy.analysis.curvefitting._model_evaluation import _call_model_function
from spectrochempy.analysis.curvefitting._model_evaluation import (
    _UnrepresentableTrialError,
)
from spectrochempy.analysis.curvefitting._unit_parameter_plan import _multiplicative
from spectrochempy.analysis.curvefitting._unit_parameter_plan import _scaled
from spectrochempy.core.units import ur


def _unit(value):
    if value is None:
        raise ValueError("Every binding requires an explicit unit; None is unknown")
    if getattr(value, "_REGISTRY", ur) is not ur:
        raise ValueError("Units must belong to the SpectroChemPy registry")
    if not isinstance(value, (str, ur.Unit)):
        raise ValueError("Declare a unit, not a quantity or numerical magnitude")
    result = ur.Unit(value)
    _multiplicative(result)
    return result


def _factor(source, target):
    if source.dimensionality != target.dimensionality:
        raise ValueError("Binding units must have compatible dimensions")
    factor = float(ur.Quantity(1, source).to(target).magnitude)
    if not math.isfinite(factor) or factor <= 0 or not math.isfinite(1 / factor):
        raise ValueError("Unit conversion outside qualified float64 range")
    return factor


def _scalar(value, factor):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError("Callable parameters must be finite real scalar magnitudes")
    if isinstance(value, Integral) and abs(int(value)) > 2**53:
        raise ValueError("Integer magnitude outside qualified float64 precision")
    if isinstance(value, np.floating) and not np.isfinite(value):
        raise _UnrepresentableTrialError(
            "Callable parameters must be finite real scalar magnitudes"
        )
    if (
        isinstance(value, np.floating)
        and value.dtype.itemsize > 8
        and value != float(value)
    ):
        raise ValueError("Extended magnitude outside qualified float64 precision")
    return _scaled(value, factor)


def _vector(value, factor, *, shape=None):
    if np.ma.isMaskedArray(value) or hasattr(value, "units"):
        raise ValueError(
            "Bindings require numerical vectors; masks/units belong to the caller"
        )
    if shape is not None and np.shape(value) != shape:
        raise ValueError("Callable result must preserve the coordinate grid shape")
    if isinstance(value, Sequence) and not isinstance(
        value, (np.ndarray, memoryview, str, bytes)
    ):
        float16, float32, float64 = np.float16, np.float32, np.float64
        for item in value:
            kind = type(item)
            if not (
                kind is float or kind is float16 or kind is float32 or kind is float64
            ):
                _scalar(item, 1.0)
    array = np.asarray(value)
    if array.ndim != 1 or array.size == 0 or array.dtype.kind not in "iuf":
        raise ValueError(
            "Callable coordinates/results must be nonempty real numerical vectors"
        )
    if not np.all(np.isfinite(array)):
        raise _UnrepresentableTrialError("Callable coordinates/results must be finite")
    if array.dtype.kind in "iu" and (np.any(array > 2**53) or np.any(array < -(2**53))):
        raise ValueError("Integer vector outside qualified float64 precision")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        converted = np.asarray(array, dtype=np.float64)
        if (
            array.dtype.kind == "f"
            and array.dtype.itemsize > 8
            and np.any(array != converted)
        ):
            raise ValueError("Extended vector outside qualified float64 precision")
        converted = converted * factor
    if not np.all(np.isfinite(converted)) or np.any((array != 0) & (converted == 0)):
        raise _UnrepresentableTrialError(
            "Vector conversion outside qualified float64 range"
        )
    return converted


@dataclass(frozen=True)
class _CallableUnitBinding:
    function: object
    signature: inspect.Signature
    input_units: tuple
    parameter_units: tuple
    coordinate_unit: object
    output_unit: object
    observation_unit: object
    input_factors: tuple
    output_factor: float

    @property
    def __signature__(self):
        return self.signature

    def __call__(self, *args, **kwargs):
        supplied = self.signature.bind(*args, **kwargs)
        supplied.apply_defaults()
        values = list(supplied.arguments.values())
        coordinate = _vector(values[0], self.input_factors[0])
        shape = coordinate.shape
        parameters = [
            _scalar(value, factor)
            for value, factor in zip(values[1:], self.input_factors[1:], strict=True)
        ]
        return _vector(
            _call_model_function(self.function, coordinate, *parameters),
            self.output_factor,
            shape=shape,
        )


def _bind_callable_units(
    function,
    *,
    input_units,
    output_unit,
    parameter_units,
    coordinate_unit,
    observation_unit,
):
    """Prepare private magnitude conversion without inferring any unit or role."""
    if not callable(function):
        raise TypeError("function must be callable")
    original = inspect.signature(function)
    arguments = list(original.parameters.values())
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    if not arguments or any(p.kind not in kinds for p in arguments):
        raise ValueError("Unit bindings require an axis and fixed positional arguments")
    if not isinstance(input_units, Mapping) or not isinstance(parameter_units, Mapping):
        raise TypeError("Unit declarations must be mappings")
    declared, configured = dict(input_units), dict(parameter_units)
    names = [p.name for p in arguments]
    if set(declared) != set(names) or set(configured) != set(names[1:]):
        raise ValueError("Unit declarations must name every argument exactly")
    declared = tuple((name, _unit(declared[name])) for name in names)
    configured = tuple((name, _unit(configured[name])) for name in names[1:])
    coordinate, output, observed = (
        _unit(coordinate_unit),
        _unit(output_unit),
        _unit(observation_unit),
    )
    factors = (_factor(coordinate, declared[0][1]),) + tuple(
        _factor(source, target)
        for (_, source), (_, target) in zip(configured, declared[1:], strict=True)
    )
    external = [arguments[0].replace(default=inspect.Parameter.empty)]
    for parameter, factor in zip(arguments[1:], factors[1:], strict=True):
        default = parameter.default
        if default is not inspect.Parameter.empty:
            default = _scalar(default, 1 / factor)
        external.append(parameter.replace(default=default))
    return _CallableUnitBinding(
        function,
        original.replace(parameters=external),
        declared,
        configured,
        coordinate,
        output,
        observed,
        factors,
        _factor(output, observed),
    )
