"""
Binding of the public Python 1D named view to one canonical fit result.

Reported values and free uncertainties remain those of the canonical result.
A declared physical plan qualifies the local differential only. Expected
source-bank refusals make linked propagation unavailable without altering the
source fit's arrays or eligibility. Malformed binding data remain errors.
"""

from copy import deepcopy
from dataclasses import replace

from spectrochempy.analysis.curvefitting._callable_units import _factor
from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._linked_uncertainty import (
    _LinkedUncertaintyError,
)
from spectrochempy.analysis.curvefitting._model_units import _parameter_unit_maps
from spectrochempy.analysis.curvefitting._parameter_plan import _compile_parameter_plan
from spectrochempy.analysis.curvefitting._parameter_snapshot import _ParameterEstimate
from spectrochempy.analysis.curvefitting._parameter_snapshot import _ParameterSnapshot
from spectrochempy.analysis.curvefitting._parameter_snapshot import (
    _PhysicalFreeCovariance,
)
from spectrochempy.analysis.curvefitting._parameter_snapshot import (
    _prepare_parameter_snapshot,
)
from spectrochempy.analysis.curvefitting._unit_parameter_plan import (
    _compile_unit_parameter_plan,
)
from spectrochempy.analysis.curvefitting.model import _expression_plan


def _prepare_python_result_snapshot(configuration, fitted_spec, result):
    """Project one owned canonical result; do not refit or recompute covariance."""
    model, initial, public = configuration
    names = {name: ("common", public[name]) for name in initial}
    values = result.fitted_parameters
    if set(values) != set(names) or set(fitted_spec.common_params) != set(
        public.values()
    ):
        raise ValueError(
            "Result values must match the configured Python parameter names"
        )
    unit_maps = _parameter_unit_maps(model, initial, public)
    expression_functions = getattr(model, "_expression_functions", ())
    expressions, dependencies = _expression_plan(
        initial,
        public,
        typed=unit_maps is not None,
        expression_functions=expression_functions,
    )
    spec = deepcopy(fitted_spec)
    for name, key in public.items():
        parameter = fitted_spec.common_params[key]
        if (
            parameter.reference != expressions.get(name)
            or parameter.vary != initial[name].vary
        ):
            raise ValueError(
                "Python result configuration does not match the fitted definition"
            )
        if parameter.reference is None:
            factor = (
                1.0
                if unit_maps is None
                else _factor(
                    unit_maps[1][("common", key)], unit_maps[0][("common", key)]
                )
            )
            if _scalar(parameter.value, factor) != values[name]:
                raise ValueError("Python result values do not match the fitted state")
        spec.common_params[key].value = values[name]
        spec.common_params[key].bounds = (initial[name].min, initial[name].max)
    if unit_maps is None:
        plan = _compile_parameter_plan(spec, expression_functions=expression_functions)
        units = dict.fromkeys(
            [("common", key) for key in spec.common_params]
            + [
                ("components", c.label, key)
                for c in spec.components
                for key in c.params
            ]
        )
    else:
        units = unit_maps[0]
        plan = _compile_unit_parameter_plan(
            spec,
            units,
            validate_values=False,
            expression_functions=expression_functions,
        )
    base = getattr(plan, "plan", plan)
    free = tuple(p.identifier for p in base.parameters if not p.fixed)
    if tuple(names[n] for n in result.parameter_names) != free:
        raise ValueError("Result free order does not match the canonical Python plan")
    free_units = tuple(units[i] for i in free)
    if unit_maps is not None and tuple(result.parameter_units) != free_units:
        raise ValueError("Result free units do not match the declared Python plan")
    arguments = {
        "identifiers": free,
        "units": free_units,
        "values": [values[n] for n in result.parameter_names],
    }
    try:
        source = _PhysicalFreeCovariance(
            **arguments,
            matrix=result.covariance,
            reason=result.diagnostics.get("covariance_reason"),
        )
    except _LinkedUncertaintyError as refusal:
        source = _PhysicalFreeCovariance(
            **arguments, matrix=None, reason=refusal.status
        )
    if base.fallback:
        active = set(result.parameter_names)
        changed = True
        while changed:
            previous = len(active)
            active.update(n for n, deps in dependencies.items() if deps & active)
            changed = len(active) != previous
        entries = {}
        for name, identifier in names.items():
            linked = name in expressions
            status = (
                (
                    "source_unavailable"
                    if source.matrix is None
                    else "unsupported_relation"
                )
                if name in active
                else "constant_relation"
            )
            entries[name] = _ParameterEstimate(
                float(values[name]),
                units[identifier],
                "linked" if linked else "fixed",
                None,
                status if linked else "fixed",
                source.reason
                if linked and name in active and source.matrix is None
                else None,
            )
        snapshot = _ParameterSnapshot(
            entries, "unavailable" if active & expressions.keys() else "not_applicable"
        )
    else:
        snapshot = _prepare_parameter_snapshot(
            plan,
            spec,
            names=names,
            units=units,
            covariance=source,
            reported_values=values,
        )
    errors = result.stderr
    entries = dict(snapshot.params)
    for index, name in enumerate(result.parameter_names):
        entries[name] = replace(
            entries[name],
            kind="free",
            stderr=None if errors is None else float(errors[index]),
            uncertainty_status="source_unavailable" if errors is None else "available",
            source_reason=result.diagnostics.get("covariance_reason")
            if errors is None
            else None,
        )
    return _ParameterSnapshot(entries, snapshot.derived_uncertainty_status)
