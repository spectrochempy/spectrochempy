"""
Private qualification of parameter-reference coordinates for stationarity.

Each free independent record requires an explicit positive SCP quantity, keyed
by canonical identifier. References are converted to the record's multiplicative
unit and snapshotted. Fixed records have no diagnostic coordinate or reference.
No reference is inferred from units, initial values, bounds or a log transform.

Only the diagnostic is evaluated in q = p / p_char. Inputs remain physical
magnitudes in record order, with the retained solver Jacobian Jr,z and signed
dp/dz. The diagnostic receives dq/dz = (dp/dz) / p_char; its physical probes
are mapped back to p before calling the supplied numerical residual. Reference
selection does not guarantee that these probes will be numerically resolved.

This adapter is not selected by Optimize. It neither changes a solver's values,
bounds or stopping rules, nor transports covariance or rescales residuals.
Current and callback residuals are finite, unmasked, real 1D numerical vectors;
masked observations must already have been selected by the caller. The private
float64 precision/range gates and owned-array conversions remain in force.
The existing diagnostic tolerance and result keys are retained. The optional
data_reference is the existing numerical observation reference for roundoff,
in the caller's residual convention, not a parameter or log reference.
Affine units, automatic reference selection and public metadata are excluded.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from spectrochempy.analysis.curvefitting._callable_units import _factor
from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _unit
from spectrochempy.analysis.curvefitting._callable_units import _vector
from spectrochempy.analysis.curvefitting._parameter_coordinates import (
    _ParameterCoordinates,
)
from spectrochempy.analysis.curvefitting._parameter_units import _bind_parameter_units
from spectrochempy.analysis.curvefitting._parameter_units import _ParameterUnitBinding
from spectrochempy.analysis.curvefitting._prepared_parameter import _ParameterLayout
from spectrochempy.analysis.curvefitting._prepared_parameter import _PreparedParameter
from spectrochempy.analysis.curvefitting._stationarity import _physical_stationarity
from spectrochempy.core.units import ur


@dataclass(frozen=True)
class _ReferenceStationarity:
    binding: _ParameterUnitBinding
    coordinates: _ParameterCoordinates

    def diagnose(
        self, residual, values, current, jacobian, derivatives, *, data_reference=None
    ):
        """Return existing diagnostic keys without modifying the fitted state."""
        unavailable = _physical_stationarity(
            residual,
            values,
            self.coordinates.bounds,
            current,
            None,
            derivatives,
            reference=data_reference,
        )
        if jacobian is None:
            return unavailable
        try:
            normalized = self.coordinates.to_solver(self.binding.to_backend(values))
            derivatives = self.binding.to_backend(derivatives)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                normalized_derivatives = derivatives / np.asarray(
                    self.coordinates.layout.free_scales
                )
            if not np.isfinite(normalized_derivatives).all() or np.any(
                (derivatives != 0) & (normalized_derivatives == 0)
            ):
                raise ValueError(
                    "Diagnostic coordinate derivatives are not representable"
                )
            jacobian = self.binding.declared_jacobian(jacobian)
            current = _vector(current, 1.0)
            if hasattr(data_reference, "units"):
                raise ValueError("The data reference must contain numerical magnitudes")

            def normalized_residual(trial):
                physical = self.coordinates.to_physical(trial)
                return _vector(residual(physical), 1.0)

            return _physical_stationarity(
                normalized_residual,
                normalized,
                self.coordinates.bounds,
                current,
                jacobian,
                normalized_derivatives,
                reference=data_reference,
            )
        except Exception as error:
            unavailable[
                "physical_stationarity_reason"
            ] = f"{type(error).__name__}: {error}"
            return unavailable


def _prepare_reference_stationarity(parameters, references):
    """Snapshot complete free-identifier references and validated physical records."""
    parameters = tuple(parameters)
    if not all(isinstance(parameter, _PreparedParameter) for parameter in parameters):
        raise TypeError("Diagnostic coordinates require prepared parameter records")
    binding = _bind_parameter_units(
        parameters, {p.identifier: p.unit for p in parameters}
    )
    layout = binding.declared_layout
    if not isinstance(references, Mapping):
        raise TypeError("Diagnostic references require a canonical identifier mapping")
    references = dict(references)
    if set(references) != {p.identifier for p in layout.free_parameters}:
        raise ValueError(
            "Diagnostic references must name every free identifier exactly"
        )
    scales = []
    for parameter in layout.free_parameters:
        reference = references[parameter.identifier]
        if not isinstance(reference, ur.Quantity) or reference._REGISTRY is not ur:
            raise TypeError("Diagnostic references require scalar SCP quantities")
        scale = _scalar(
            reference.magnitude, _factor(_unit(reference.units), parameter.unit)
        )
        if scale <= 0:
            raise ValueError("Diagnostic references must be strictly positive")
        scales.append(scale)
    coordinates = _ParameterCoordinates(
        _ParameterLayout(layout.parameters, tuple(scales))
    )
    return _ReferenceStationarity(binding, coordinates)
