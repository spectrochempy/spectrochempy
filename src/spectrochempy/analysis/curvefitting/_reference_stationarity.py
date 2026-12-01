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

The explicit typed 1D Model facade selects this adapter with complete physical
references. A bound private backend
context can select it explicitly and separately qualify the covariance bound
neighborhood in the same reference coordinates. It neither changes a solver's
values, bounds or stopping rules, nor transports covariance or rescales residuals.
Current and callback residuals are finite, unmasked, real 1D numerical vectors;
masked observations must already have been selected by the caller. The private
float64 precision/range gates and owned-array conversions remain in force.
The existing diagnostic tolerance and result keys are retained. The optional
data_reference is the existing numerical observation reference for roundoff,
in the caller's residual convention, not a parameter or log reference.
Affine units and automatic reference selection are excluded. Public metadata
is owned by the typed Model facade, not this numerical diagnostic.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import replace

import numpy as np

from spectrochempy.analysis.curvefitting._callable_units import _factor
from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _unit
from spectrochempy.analysis.curvefitting._callable_units import _vector
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._parameter_coordinates import (
    _ParameterCoordinates,
)
from spectrochempy.analysis.curvefitting._parameter_plan import _ParameterPlan
from spectrochempy.analysis.curvefitting._parameter_space import _coordinate_vector
from spectrochempy.analysis.curvefitting._parameter_space import _prepared_parameters
from spectrochempy.analysis.curvefitting._parameter_units import _bind_parameter_units
from spectrochempy.analysis.curvefitting._parameter_units import _ParameterUnitBinding
from spectrochempy.analysis.curvefitting._prepared_parameter import _ParameterLayout
from spectrochempy.analysis.curvefitting._prepared_parameter import _PreparedParameter
from spectrochempy.analysis.curvefitting._stationarity import _bound_neighborhood
from spectrochempy.analysis.curvefitting._stationarity import _physical_stationarity
from spectrochempy.core.units import ur


@dataclass(frozen=True)
class _ReferenceStationarity:
    binding: _ParameterUnitBinding
    coordinates: _ParameterCoordinates

    def covariance_near_bounds(self, values):
        """Qualify the existing conservative neighborhood in p/p_char."""
        normalized = self.coordinates.to_solver(self.binding.to_backend(values))
        bounds = np.asarray(self.coordinates.bounds).reshape(-1, 2)
        with np.errstate(over="raise", invalid="raise"):
            return bool(np.any(_bound_neighborhood(normalized, *bounds.T)))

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


@dataclass(frozen=True)
class _BackendReferenceStationarity:
    """Bind explicit numerical backend units to a canonical declaration snapshot."""

    plan: _ParameterPlan
    adapter: _ReferenceStationarity

    def validate(self, definition, plan):
        """Reject a stale or differently ordered context before optimization."""
        if (
            not isinstance(definition, _FitModelSpec)
            or not isinstance(plan, _ParameterPlan)
            or not plan.vector_compatible
        ):
            raise ValueError(
                "Reference diagnostics require a qualified canonical scalar plan"
            )
        declared = self.adapter.binding.declared_layout.parameters
        if (
            plan != self.plan
            or tuple((c.label, c.model_name) for c in definition.components)
            != plan.components
            or _prepared_parameters(definition) != self.plan.parameters
            or tuple(replace(p, unit=None) for p in declared) != self.plan.parameters
            or self.adapter.coordinates.layout.parameters != declared
        ):
            raise ValueError(
                "Reference diagnostic snapshot must match the canonical definition"
            )
        _coordinate_vector(definition, plan, self.adapter.coordinates)


def _prepare_backend_reference_stationarity(
    definition, plan, backend_units, references
):
    """
    Prepare an opt-in native scalar backend diagnostic, without typing a model.

    The complete unit mapping explicitly declares the magnitudes used by the
    numerical objective. Canonical records have unknown units; none are inferred
    from references, names or functions. This does not compile dimensionful
    expressions or validate a callable's physical law. Those are caller duties.
    """
    if (
        not isinstance(definition, _FitModelSpec)
        or not isinstance(plan, _ParameterPlan)
        or not plan.vector_compatible
    ):
        raise ValueError(
            "Reference diagnostics require a qualified canonical scalar plan"
        )
    if not isinstance(backend_units, Mapping):
        raise TypeError(
            "Backend units require an explicit canonical identifier mapping"
        )
    parameters = _prepared_parameters(definition)
    backend_units = dict(backend_units)
    if set(backend_units) != {p.identifier for p in parameters}:
        raise ValueError("Backend units must name every canonical identifier exactly")
    adapter = _prepare_reference_stationarity(
        tuple(replace(p, unit=backend_units[p.identifier]) for p in parameters),
        references,
    )
    prepared = _BackendReferenceStationarity(plan, adapter)
    prepared.validate(definition, plan)
    return prepared
