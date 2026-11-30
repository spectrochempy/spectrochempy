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


def _coordinate_settings(
    layout, declarations, *, explicit_scales=(), native_centers=None
):
    """Validate named declarations independently of the caller's model topology."""
    if not isinstance(declarations, Mapping) or not declarations:
        raise ValueError("parameter_coordinates must be a nonempty mapping")
    declarations = deepcopy(declarations)
    names = set(layout.free_names)
    if declarations.keys() - names:
        raise ValueError("parameter_coordinates must name independent free parameters")
    transforms, references, normalizations, origins = [], [], [], []
    for record, historical_scale in zip(
        layout.free_parameters, layout.free_scales, strict=True
    ):
        if not record.bounds[0] < record.value < record.bounds[1]:
            raise ValueError(
                f"{record.name}: explicit coordinates require strictly interior starts"
            )
        declaration = declarations.get(record.name, {})
        allowed = {"coordinate_transform", "log_reference", "normalization_scale"}
        if native_centers is not None:
            allowed.add("origin")
        if not isinstance(declaration, Mapping) or declaration.keys() - allowed:
            raise ValueError(f"{record.name}: invalid coordinate declaration")
        transform = declaration.get("coordinate_transform", "lin")
        if transform not in ("lin", "log"):
            raise ValueError(f"{record.name}: coordinate_transform must be lin or log")
        origin = None
        if native_centers is not None:
            if record.name in native_centers:
                if transform != "lin" or "origin" not in declaration:
                    raise ValueError(
                        "Free native centers require explicit linear origins"
                    )
                origin = _parameter_value(
                    declaration["origin"],
                    record.unit if record.unit is not None else ur.dimensionless,
                    "origin",
                )
            elif "origin" in declaration:
                raise ValueError(
                    "Only free native centers support explicit origins here"
                )
        origins.append(origin)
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
            if transform == "lin" and record.name in explicit_scales:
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
    return tuple(transforms), tuple(references), tuple(normalizations), tuple(origins)


def _prepare_callback_coordinates(specs, declarations):
    """Copy and validate explicit free coordinates without changing physical scales."""
    if not isinstance(declarations, Mapping) or not declarations:
        raise ValueError("parameter_coordinates must be a nonempty mapping")
    layout = _parameter_layout(specs)
    explicit_scales = {
        name
        for name, spec in specs.items()
        if isinstance(spec, Mapping) and "scale" in spec
    }
    transforms, references, normalizations, _ = _coordinate_settings(
        layout, declarations, explicit_scales=explicit_scales
    )
    return _ParameterCoordinates(
        _ParameterLayout(layout.parameters, normalizations), transforms, references
    )
