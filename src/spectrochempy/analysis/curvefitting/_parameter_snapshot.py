"""
Named snapshots for the qualified Python 1D result view.

The caller binds an already eligible physical free covariance to exact names,
values and declared units. Source validation retains M3a's PD/zero-only bank;
there is no covariance reconstruction, repair, solver transport or reweighting.
Per-target expected refusals are separate from configuration errors. Fixed and
structurally constant links carry no experimental stderr; active flat links
are unavailable at first order. Joint matrices and linked intervals are absent.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import replace
from types import MappingProxyType

import numpy as np

from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _vector
from spectrochempy.analysis.curvefitting._linked_uncertainty import _LinkedParameterMap
from spectrochempy.analysis.curvefitting._linked_uncertainty import (
    _LinkedUncertaintyError,
)
from spectrochempy.analysis.curvefitting._linked_uncertainty import (
    _prepare_linked_parameter_map,
)
from spectrochempy.analysis.curvefitting._linked_uncertainty import (
    _validate_linked_plan,
)
from spectrochempy.analysis.curvefitting._unit_parameter_plan import _parameter


@dataclass(frozen=True)
class _PhysicalFreeCovariance:
    """Explicit private binding, in physical declared magnitudes, never solver q."""

    identifiers: tuple
    units: tuple
    values: np.ndarray
    matrix: np.ndarray | None
    reason: str | None = None

    def __post_init__(self):
        identifiers, units = tuple(self.identifiers), tuple(self.units)
        size = len(identifiers)
        if len(set(identifiers)) != size or len(units) != size:
            raise ValueError(
                "Free covariance binding requires distinct identifiers and units"
            )
        if size:
            values = _vector(self.values, 1.0).copy()
        elif (
            np.ma.isMaskedArray(self.values)
            or hasattr(self.values, "units")
            or np.asarray(self.values).shape != (0,)
            or np.asarray(self.values).dtype.kind not in "iuf"
        ):
            raise ValueError("An all-fixed binding requires an empty real vector")
        else:
            values = np.empty(0)
        if values.shape != (size,):
            raise ValueError("Free covariance values must match identifiers")
        values.flags.writeable = False
        matrix = self.matrix
        if matrix is None:
            if not isinstance(self.reason, str) or not self.reason:
                raise ValueError("Unavailable source covariance requires a reason")
        else:
            if self.reason is not None:
                raise ValueError(
                    "Available source covariance cannot have an absence reason"
                )
            probe = _LinkedParameterMap((), identifiers, [], np.empty((0, size)))
            probe.propagate(matrix)
            matrix = np.array(matrix, dtype=float, copy=True)
            matrix.flags.writeable = False
        object.__setattr__(self, "identifiers", identifiers)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "matrix", matrix)


@dataclass(frozen=True)
class _ParameterEstimate:
    value: float
    unit: object
    kind: str
    stderr: float | None
    uncertainty_status: str
    source_reason: str | None = None

    def __repr__(self):
        from spectrochempy.analysis._base._fit_display import _parameter_estimate_text

        return _parameter_estimate_text(self.__dict__.get("_display_name"), self)

    def _repr_html_(self):
        from spectrochempy.analysis._base._fit_display import _parameter_estimate_html

        return _parameter_estimate_html(self.__dict__.get("_display_name"), self)


@dataclass(frozen=True)
class _ReadOnlyEstimates(Mapping):
    _entries: Mapping

    def __post_init__(self):
        entries = {}
        for name, estimate in self._entries.items():
            owned = replace(estimate)
            object.__setattr__(owned, "_display_name", name)
            entries[name] = owned
        object.__setattr__(self, "_entries", MappingProxyType(entries))

    def __getitem__(self, name):
        return self._entries[name]

    def __iter__(self):
        return iter(self._entries)

    def __len__(self):
        return len(self._entries)

    def __reduce__(self):
        return type(self), (dict(self._entries),)


@dataclass(frozen=True)
class _ParameterSnapshot:
    params: Mapping
    derived_uncertainty_status: str

    def __post_init__(self):
        object.__setattr__(self, "params", _ReadOnlyEstimates(self.params))


def _prepare_parameter_snapshot(
    plan, definition, *, names, units, covariance, reported_values=None
):
    """
    Snapshot selected public names; units cover even internal component aliases.

    Mapping order is provided by the caller's public declaration layout; free
    array order is instead verified against the canonical plan. Eligibility is
    an upstream responsibility, not inferred from a plausible covariance matrix.
    Optional reported values are the caller's canonical outputs. Free/fixed
    values must bind exactly; linked values are projected, never replaced by
    another unit-dependent resolution. Their derivatives still use the plan.
    """
    plan, typed = _validate_linked_plan(plan, definition)
    identifiers = {s[2] for s in plan.sources}
    if (
        not isinstance(names, Mapping)
        or any(not isinstance(n, str) or not n for n in names)
        or len(set(names.values())) != len(names)
        or not set(names.values()) <= identifiers
        or set(units) != identifiers
    ):
        raise ValueError(
            "Names must be distinct canonical identifiers; units must cover the plan"
        )
    expected_units = (
        {identifier: unit for identifier, unit, _ in typed.declarations}
        if typed is not None
        else dict.fromkeys(identifiers)
    )
    if dict(units) != expected_units:
        raise ValueError("Snapshot units must exactly match the physical plan units")
    if not isinstance(covariance, _PhysicalFreeCovariance):
        raise TypeError(
            "Snapshot requires an explicit physical free covariance binding"
        )
    free = tuple(p.identifier for p in plan.parameters if not p.fixed)
    if covariance.identifiers != free or covariance.units != tuple(
        units[i] for i in free
    ):
        raise ValueError("Covariance order and units must match the physical free plan")
    if reported_values is None:
        resolved = (typed or plan).resolve(definition)
        values = {i: _scalar(_parameter(resolved, i).value, 1.0) for i in identifiers}
    else:
        values = {
            s[2]: _scalar(_parameter(definition, s[2]).value, 1.0)
            for s in plan.sources
            if not s[-1]
        }
    if not np.array_equal(covariance.values, [values[i] for i in free]):
        raise ValueError("Covariance values do not match this fitted parameter state")
    if reported_values is not None:
        if not isinstance(reported_values, Mapping) or set(reported_values) != set(
            names
        ):
            raise ValueError("Reported values must cover the selected public names")
        projected = {names[n]: _scalar(v, 1.0) for n, v in reported_values.items()}
        unlinked = {s[2] for s in plan.sources if not s[-1]}
        if any(projected[i] != values[i] for i in projected.keys() & unlinked):
            raise ValueError("Reported free/fixed values must match the fitted state")
        values.update(projected)
    keys = {key: identifier for key, _, identifier, *_ in plan.sources}
    active = {key for key, identifier in keys.items() if identifier in free}
    dependencies = dict(plan.dependencies)
    changed = True
    while changed:
        previous = len(active)
        active.update(key for key, deps in dependencies.items() if set(deps) & active)
        changed = len(active) != previous
    active_ids = {keys[key] for key in active}
    linked = {s[2] for s in plan.sources if s[-1]}
    free_errors = (
        dict(zip(free, np.sqrt(np.diag(covariance.matrix)), strict=True))
        if covariance.matrix is not None
        else {}
    )
    entries, statuses = {}, []
    for name, identifier in names.items():
        error, reason = None, None
        if identifier in free:
            kind = "free"
            status = "available" if free_errors else "source_unavailable"
            error = free_errors.get(identifier)
            reason = covariance.reason
        elif identifier not in linked:
            kind, status = "fixed", "fixed"
        else:
            kind = "linked"
            if identifier not in active_ids:
                status = "constant_relation"
            elif covariance.matrix is None:
                status, reason = "source_unavailable", covariance.reason
            else:
                try:
                    with np.errstate(
                        over="raise", under="raise", invalid="raise", divide="raise"
                    ):
                        mapped = _prepare_linked_parameter_map(
                            typed or plan,
                            definition,
                            [identifier],
                            reported_values=values
                            if reported_values is not None
                            else None,
                        )
                        if not np.any(mapped.jacobian):
                            status = "first_order_flat"
                        else:
                            propagated = mapped.propagate(covariance.matrix)
                            error = float(np.sqrt(propagated[0, 0]))
                            status = "available_first_order"
                except _LinkedUncertaintyError as refusal:
                    status = refusal.status
                except (FloatingPointError, OverflowError):
                    status = "numeric_range"
            if identifier in active_ids:
                statuses.append(status)
        entries[name] = _ParameterEstimate(
            float(values[identifier]),
            units[identifier],
            kind,
            None if error is None else float(error),
            status,
            reason,
        )
    count = statuses.count("available_first_order")
    summary = (
        "not_applicable"
        if not statuses
        else "available"
        if count == len(statuses)
        else "partial"
        if count
        else "unavailable"
    )
    return _ParameterSnapshot(entries, summary)
