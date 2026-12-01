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
Scalar, registry and range gates reuse the private callable helpers. Source
scalars are checked before NumPy can infer a common dtype for mixed sequences.
"""

from collections.abc import Mapping
from collections.abc import Sequence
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
        n = len(self.declared_layout.free_parameters)
        if np.ma.isMaskedArray(values) or hasattr(values, "units"):
            raise ValueError("Unit conversion requires unmasked numerical vectors")
        if isinstance(values, np.ndarray):
            if values.shape != (n,) or values.dtype.kind not in "iuf":
                raise ValueError("Unit conversion must match the free parameter layout")
            return _vector(values, 1.0)
        if (
            not isinstance(values, Sequence)
            or isinstance(values, (str, bytes))
            or len(values) != n
        ):
            raise ValueError("Unit conversion must match the free parameter layout")
        return np.array([_scalar(value, 1.0) for value in values], dtype=float)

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
        if isinstance(matrix, np.ndarray):
            if matrix.ndim != 2 or matrix.dtype.kind not in "iuf":
                raise ValueError("Unit transport requires real numerical matrices")
        elif not isinstance(matrix, Sequence) or isinstance(matrix, (str, bytes)):
            raise ValueError("Unit transport requires real numerical matrices")
        n = len(self.declared_layout.free_parameters)
        if not len(matrix) or (square and len(matrix) != n):
            raise ValueError("Matrix shape must match the free parameter layout")
        if isinstance(matrix, np.ndarray):
            if matrix.shape[1] != n:
                raise ValueError("Matrix shape must match the free parameter layout")
            return _vector(matrix.reshape(-1), 1.0).reshape(matrix.shape)
        return np.stack([self._values(row) for row in matrix])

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


def _prepare_unit_parameters(parameters, backend_units):
    """Validate and snapshot scalar unit records, including fully fixed layouts."""
    parameters = tuple(parameters)
    if not all(isinstance(p, _PreparedParameter) for p in parameters):
        raise TypeError("Unit binding requires prepared parameter records")
    if not isinstance(backend_units, Mapping):
        raise TypeError("Backend units must be an explicit mapping")
    backend_units = dict(backend_units)
    if set(backend_units) != {p.identifier for p in parameters}:
        raise ValueError("Backend units must name every canonical identifier exactly")
    declared, targets, factors = [], [], []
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
        declared.append(
            replace(parameter, value=value, bounds=(low, high), unit=source)
        )
        targets.append(target)
        factors.append(factor)
    return tuple(declared), tuple(targets), tuple(factors)


def _bind_parameter_units(parameters, backend_units):
    """Snapshot scalar records and a complete explicit identifier-to-unit map."""
    declared, targets, factors = _prepare_unit_parameters(parameters, backend_units)
    layout = _ParameterLayout(declared)
    if not layout.free_parameters:
        raise ValueError("Unit vector binding requires at least one free parameter")
    all_coordinates = _ParameterCoordinates(
        _ParameterLayout(
            tuple(replace(p, fixed=False) for p in declared),
            tuple(1 / factor for factor in factors),
        )
    )
    conversion = _ParameterCoordinates(
        _ParameterLayout(
            tuple(declared),
            tuple(1 / f for p, f in zip(declared, factors, strict=True) if not p.fixed),
        )
    )
    backend = tuple(
        replace(
            parameter,
            value=all_coordinates.initial[index],
            bounds=tuple(
                None if np.isinf(b) else float(b) for b in all_coordinates.bounds[index]
            ),
            unit=targets[index],
        )
        for index, parameter in enumerate(declared)
    )
    return _ParameterUnitBinding(layout, _ParameterLayout(backend), conversion)
