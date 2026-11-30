"""
Private multiplicative conversion between declared and explicit backend units.

This qualification adapter snapshots scalar independent parameter records. It
requires a backend unit for every canonical identifier; it chooses neither SI
units nor a solver policy. Fixed records are converted but have no vector slot.
Expressions remain owned by M4b/M1, not by these records. Unbounded ends use
None; this bank requires finite scalar values inside ordered bounds, including
fixed records. At least one independent free parameter is required.

The linear M2 coordinate map implements unit conversion, including Jacobian
and free covariance transport. A backend may separately use M2 log coordinates:
convert log references first, then transport its Jacobian/covariance through
M2 back to backend magnitudes before applying this unit map once. Residual
weighting and inference eligibility remain the caller's responsibility.

No Optimize route selects this adapter. The caller must keep axis/observation
units and backend units fixed when comparing configurations. This does not
establish stationarity or stopping invariance under changes of backend units,
select their normalization, propagate linked errors, or add public metadata.
The float64/registry/range gates are shared with the private callable binding.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import replace

import numpy as np

from spectrochempy.analysis.curvefitting._callable_units import _factor
from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _unit
from spectrochempy.analysis.curvefitting._callable_units import _vector
from spectrochempy.analysis.curvefitting._parameter_coordinates import (
    _ParameterCoordinates,
)
from spectrochempy.analysis.curvefitting._prepared_parameter import _ParameterLayout
from spectrochempy.analysis.curvefitting._prepared_parameter import _PreparedParameter


@dataclass(frozen=True)
class _ParameterUnitBinding:
    declared_layout: _ParameterLayout
    backend_layout: _ParameterLayout
    conversion: _ParameterCoordinates

    def _values(self, values):
        result = _vector(values, 1.0)
        if result.shape != (len(self.declared_layout.free_parameters),):
            raise ValueError("Unit conversion must match the free parameter layout")
        return result

    def to_backend(self, values):
        """Convert a complete declared free vector without enforcing bounds."""
        return self.conversion.to_solver(self._values(values))

    def to_declared(self, values):
        """Convert a backend free vector, returning an owned finite float64 array."""
        return self.conversion.to_physical(self._values(values))

    def backend_references(self, references):
        """Convert explicit positive log references; retain None for linear slots."""
        references = tuple(references)
        n = len(self.declared_layout.free_parameters)
        if len(references) != n:
            raise ValueError("Log references must match the free parameter layout")
        values = list(self.declared_layout.free_values)
        for index, value in enumerate(references):
            if value is not None:
                values[index] = _scalar(value, 1.0)
                if values[index] <= 0:
                    raise ValueError("Log references must be strictly positive")
        converted = self.to_backend(values)
        return tuple(
            None if value is None else float(converted[index])
            for index, value in enumerate(references)
        )

    def _matrix(self, matrix, *, square):
        if np.ma.isMaskedArray(matrix) or hasattr(matrix, "units"):
            raise ValueError("Unit transport requires numerical unmasked matrices")
        matrix = np.asarray(matrix)
        n = len(self.declared_layout.free_parameters)
        if (
            matrix.ndim != 2
            or matrix.shape[1] != n
            or (square and matrix.shape[0] != n)
        ):
            raise ValueError("Matrix shape must match the free parameter layout")
        return _vector(matrix.reshape(-1), 1.0).reshape(matrix.shape)

    def declared_jacobian(self, backend_jacobian):
        """Convert Jr,p_backend to Jr,p_declared without reweighting residuals."""
        return self.conversion.physical_jacobian(
            self._matrix(backend_jacobian, square=False), self.conversion.initial
        )

    def declared_covariance(self, backend_covariance):
        """Transport an eligible free covariance, without a second variance factor."""
        return self.conversion.physical_covariance(
            self._matrix(backend_covariance, square=True), self.conversion.initial
        )


def _bind_parameter_units(parameters, backend_units):
    """Snapshot scalar records and a complete explicit identifier-to-unit map."""
    parameters = tuple(parameters)
    if not all(isinstance(p, _PreparedParameter) for p in parameters):
        raise TypeError("Unit binding requires prepared parameter records")
    if not isinstance(backend_units, Mapping):
        raise TypeError("Backend units must be an explicit mapping")
    backend_units = dict(backend_units)
    if set(backend_units) != {p.identifier for p in parameters}:
        raise ValueError("Backend units must name every canonical identifier exactly")
    declared, backend, free_factors = [], [], []
    for parameter in parameters:
        if not isinstance(parameter.fixed, (bool, np.bool_)):
            raise ValueError("Fixed flags must be boolean")
        source, target = (
            _unit(parameter.unit),
            _unit(backend_units[parameter.identifier]),
        )
        factor = _factor(source, target)
        value = _scalar(parameter.value, 1.0)
        low, high = (
            None if bound is None else _scalar(bound, 1.0) for bound in parameter.bounds
        )
        if (
            (low is not None and high is not None and low >= high)
            or (low is not None and value < low)
            or (high is not None and value > high)
        ):
            raise ValueError("Declared values must lie inside ordered bounds")
        normalized = replace(parameter, value=value, bounds=(low, high), unit=source)
        declared.append(normalized)
        backend.append(
            replace(
                normalized,
                value=_scalar(value, factor),
                bounds=tuple(
                    None if b is None else _scalar(b, factor) for b in (low, high)
                ),
                unit=target,
            )
        )
        if not parameter.fixed:
            free_factors.append(factor)
    layout = _ParameterLayout(tuple(declared))
    if not layout.free_parameters:
        raise ValueError("Unit vector binding requires at least one free parameter")
    conversion = _ParameterCoordinates(
        _ParameterLayout(tuple(declared), tuple(1 / f for f in free_factors))
    )
    index = 0
    for position, parameter in enumerate(backend):
        if not parameter.fixed:
            backend[position] = replace(
                parameter,
                value=conversion.initial[index],
                bounds=tuple(
                    None if np.isinf(b) else float(b) for b in conversion.bounds[index]
                ),
            )
            index += 1
    return _ParameterUnitBinding(layout, _ParameterLayout(tuple(backend)), conversion)
