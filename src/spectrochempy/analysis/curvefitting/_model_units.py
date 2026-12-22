"""Explicit multiplicative metadata for the public scalar model configuration."""

import inspect
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from dataclasses import replace

import numpy as np

from spectrochempy.analysis.curvefitting._callable_units import _bind_callable_units
from spectrochempy.analysis.curvefitting._callable_units import _factor
from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _unit
from spectrochempy.analysis.curvefitting._callable_units import _vector
from spectrochempy.analysis.curvefitting._model_evaluation import (
    _UnrepresentableTrialError,
)
from spectrochempy.analysis.curvefitting._models import usermodel
from spectrochempy.analysis.curvefitting._parameter_space import _prepared_parameters
from spectrochempy.analysis.curvefitting._parameter_units import _bind_parameter_units
from spectrochempy.analysis.curvefitting._unit_parameter_plan import _parameter
from spectrochempy.analysis.curvefitting._unit_parameter_plan import (
    _prepare_unit_backend_configuration,
)
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.core.units import ur


def _magnitude(value, unit, name):
    factor = 1.0
    if hasattr(value, "units"):
        if not isinstance(value, ur.Quantity) or value._REGISTRY is not ur:
            raise ValueError(f"{name} requires a scalar SCP quantity")
        factor = _factor(_unit(value.units), unit)
        value = value.magnitude
    try:
        return _scalar(value, factor)
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error


def _diagnostic_reference(value, unit):
    if value is None:
        return None
    if not isinstance(value, ur.Quantity) or value._REGISTRY is not ur:
        raise TypeError("diagnostic_reference requires a positive scalar SCP quantity")
    magnitude = _magnitude(value, unit, "diagnostic_reference")
    if magnitude <= 0:
        raise ValueError("diagnostic_reference must be strictly positive")
    return ur.Quantity(magnitude, unit)


def _model_contract(function, inputs, output):
    if inputs is None and output is None:
        return None
    if inputs is None or output is None:
        raise ValueError("A typed Model requires complete input_units and output_unit")
    if not isinstance(inputs, Mapping):
        raise TypeError(
            "input_units must map every original function argument to a unit"
        )
    names = tuple(inspect.signature(function).parameters)
    if set(inputs) != set(names):
        raise ValueError(
            "input_units must name every original function argument exactly"
        )
    return tuple((name, _unit(inputs[name])) for name in names), _unit(output)


def _parameter_unit_maps(model, params, names):
    """Return complete declared/backend canonical units and free references."""
    contracts = getattr(model, "_unit_contracts", None)
    if contracts is None:
        if any(parameter.unit is not None for parameter in params.values()):
            raise ValueError("Parameter units require a complete typed Model contract")
        return None
    declared, backend, references = {}, {}, {}
    for name, parameter in params.items():
        if parameter.unit is None or parameter.backend_unit is None:
            raise ValueError(f"Typed parameter {name!r} requires unit and backend_unit")
        identifier = ("common", names[name])
        declared[identifier], backend[identifier] = (
            parameter.unit,
            parameter.backend_unit,
        )
        if parameter.vary:
            reference = parameter.diagnostic_reference
            if reference is None:
                raise ValueError(
                    f"Free typed parameter {name!r} requires diagnostic_reference"
                )
            references[identifier] = reference
    for index, (_, prefix, defaults) in enumerate(model._parts):
        inputs, _ = contracts[prefix]
        inputs = dict(inputs)
        for argument, local in enumerate(defaults):
            try:
                _factor(params[prefix + local].unit, inputs[local])
            except ValueError as error:
                raise ValueError(
                    f"Model parameter {prefix + local!r}: {error}"
                ) from error
            identifier = ("components", f"component{index}", f"a{argument}")
            declared[identifier] = backend[identifier] = inputs[local]
    return declared, backend, references


@dataclass(frozen=True)
class _ModelUnitBackend:
    """Transport declared magnitudes around the shared canonical backend."""

    definition: object
    configuration: object
    binding: object
    factors: tuple

    def fitted_values(self, resolved, names):
        """Convert all reported magnitudes, also checking trial representability."""
        result = {}
        for name, factor in self.factors:
            try:
                result[name] = _scalar(
                    resolved.common_params[names[name]].value, factor
                )
            except ValueError as error:
                error_type = (
                    _UnrepresentableTrialError
                    if isinstance(error, _UnrepresentableTrialError)
                    else ValueError
                )
                raise error_type(
                    f"Parameter {name!r} is outside its declared-unit range"
                ) from error
        return result

    def free_values(self, values):
        return (
            self.binding.to_declared(values)
            if self.binding is not None
            else np.array(values, copy=True)
        )

    def covariance(self, covariance):
        return self.binding.declared_covariance(covariance)


def _prepare_model_backend(model, params, names, spec):
    """Snapshot declared configuration and prepare explicit backend magnitudes."""

    units = _parameter_unit_maps(model, params, names)
    if units is None:
        return None
    declared, backend, references = units
    records = tuple(
        replace(p, unit=declared[p.identifier]) for p in _prepared_parameters(spec)
    )
    has_free = any(not record.fixed for record in records)
    conversion = _bind_parameter_units(
        records if has_free else tuple(replace(p, fixed=False) for p in records),
        backend,
    )
    definition = deepcopy(spec)
    for record in conversion.backend_layout.parameters:
        parameter = _parameter(definition, record.identifier)
        parameter.value, parameter.bounds = record.value, record.bounds
    configuration = _prepare_unit_backend_configuration(
        definition,
        backend,
        references,
        expression_functions=getattr(model, "_expression_functions", ()),
    )
    factors = tuple(
        (name, _factor(p.backend_unit, p.unit)) for name, p in params.items()
    )
    return _ModelUnitBackend(
        definition, configuration, conversion if has_free else None, factors
    )


def _model_registry(model, coordinate_unit, observation_unit):
    """Prepare numerical function conversions on the actual dataset unit contract."""
    contracts = model._unit_contracts
    registry = {}
    for index, (function, prefix, defaults) in enumerate(model._parts):
        inputs, output = contracts[prefix]
        inputs = dict(inputs)
        bound = _bind_callable_units(
            function,
            input_units=inputs,
            output_unit=output,
            parameter_units={name: inputs[name] for name in defaults},
            coordinate_unit=coordinate_unit,
            observation_unit=observation_unit,
        )

        def adapter(x, *values, function=bound):
            return function(x, *values)

        entry = usermodel()
        entry.f = adapter
        entry._handles_model_callback = True
        entry.args = [f"a{i}" for i in range(len(defaults))]
        registry["pythonmodel" if index == 0 else f"pythonmodel{index}"] = entry
    return registry


def _prepare_model_data(data):
    """Validate supplied magnitudes before any estimator or dtype coercion."""

    if not isinstance(data, NDDataset):
        raise TypeError(
            "Typed models require an NDDataset with explicit observation and coordinate units"
        )
    if not data.size:
        raise ValueError("Typed models require nonempty 1D data")
    if data.ndim > 2 or data.shape[-1] != data.size:
        raise NotImplementedError(
            "Typed models require a single 1D last-axis coordinate"
        )
    try:
        coordinate = data.coordset[data.dims[-1]]
        coordinate_unit = _unit(coordinate.units)
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("Typed models require an explicit coordinate unit") from error
    observation_unit = _unit(data.units)
    _vector(coordinate.data, 1.0)
    values = data.data.real if data.dtype.kind in "fiuc" else data.real.data
    keep = ~np.broadcast_to(data.mask, values.shape) & np.isfinite(values)
    _vector(values[keep], 1.0)
    if values.dtype.itemsize > 8:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            data = data.real.copy(keepname=True).astype(np.float64)
    return data, coordinate_unit, observation_unit
