"""Translate named ND coordinate declarations into the shared private space."""

from collections.abc import Mapping
from copy import deepcopy

from pint import Quantity as PintQuantity

from spectrochempy.analysis.curvefitting._optimize_model import _parameter_layout
from spectrochempy.analysis.curvefitting._parameter_coordinates import (
    _ParameterCoordinates,
)
from spectrochempy.analysis.curvefitting._prepared_parameter import _ParameterLayout
from spectrochempy.analysis.curvefitting.simulation import _parameter_value
from spectrochempy.core.units import ur


def _coordinate_magnitude(value, unit, name, *, interval=False):
    if isinstance(value, PintQuantity):
        target = value.units
        if not interval and ur.Quantity(0, target).to_base_units().magnitude != 0:
            raise ValueError(f"{name} requires multiplicative units")
    return _parameter_value(
        value, unit if unit is not None else ur.dimensionless, name, interval=interval
    )


def _prepare_callback_coordinates(specs, declarations):
    """Copy and validate explicit free coordinates without changing physical scales."""
    if not isinstance(declarations, Mapping) or not declarations:
        raise ValueError("parameter_coordinates must be a nonempty mapping")
    declarations = deepcopy(declarations)
    layout = _parameter_layout(specs)
    names = set(layout.free_names)
    if declarations.keys() - names:
        raise ValueError("parameter_coordinates must name independent free parameters")
    transforms, references, normalizations = [], [], []
    for record, historical_scale in zip(
        layout.free_parameters, layout.free_scales, strict=True
    ):
        if not record.bounds[0] < record.value < record.bounds[1]:
            raise ValueError(
                f"{record.name}: explicit coordinates require strictly interior starts"
            )
        declaration = declarations.get(record.name, {})
        if not isinstance(declaration, Mapping) or declaration.keys() - {
            "coordinate_transform",
            "log_reference",
            "normalization_scale",
        }:
            raise ValueError(f"{record.name}: invalid coordinate declaration")
        transform = declaration.get("coordinate_transform", "lin")
        if transform not in ("lin", "log"):
            raise ValueError(f"{record.name}: coordinate_transform must be lin or log")
        reference = None
        normalization = historical_scale
        if transform == "log":
            if record.unit is not None:
                zero = ur.Quantity(0, record.unit).to_base_units().magnitude
                if zero != 0:
                    raise ValueError("Log coordinates require multiplicative units")
            if "log_reference" not in declaration:
                raise ValueError(
                    f"{record.name}: positive explicit log_reference required"
                )
            reference = _coordinate_magnitude(
                declaration["log_reference"], record.unit, "log_reference"
            )
            normalization = 1.0
        elif "log_reference" in declaration:
            raise ValueError("Linear coordinates do not use log_reference")
        if "normalization_scale" in declaration:
            spec = specs[record.name]
            if transform == "lin" and isinstance(spec, Mapping) and "scale" in spec:
                raise ValueError(
                    "Linear normalization_scale conflicts with explicit scale"
                )
            normalization = _coordinate_magnitude(
                declaration["normalization_scale"],
                None if transform == "log" else record.unit,
                "normalization_scale",
                interval=transform == "lin",
            )
        transforms.append(transform)
        references.append(reference)
        normalizations.append(normalization)
    return _ParameterCoordinates(
        _ParameterLayout(layout.parameters, tuple(normalizations)),
        tuple(transforms),
        tuple(references),
    )
