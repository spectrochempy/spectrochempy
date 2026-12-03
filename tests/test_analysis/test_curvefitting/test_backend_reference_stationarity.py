"""Qualification of opt-in reference diagnostics in the canonical scalar backend."""

import pickle
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._callable_units import _bind_callable_units
from spectrochempy.analysis.curvefitting._modelspec import _ComponentSpec
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._parameter_coordinates import (
    _ParameterCoordinates,
)
from spectrochempy.analysis.curvefitting._parameter_plan import _compile_parameter_plan
from spectrochempy.analysis.curvefitting._prepared_parameter import _ParameterLayout
from spectrochempy.analysis.curvefitting._reference_stationarity import (
    _prepare_backend_reference_stationarity,
)
from spectrochempy.analysis.curvefitting.optimize import _optimize
from spectrochempy.core.units import ur

TAU = ("components", "signal", "tau")
OFFSET = ("components", "signal", "offset")


def _time(value, unit):
    return float((value * ur.s).to(unit).magnitude)


def _definition(unit="s"):
    return _FitModelSpec(
        [
            _ComponentSpec(
                "signal",
                "decay",
                {
                    "tau": _ParamSpec(
                        "tau", _time(4e-9, unit), bounds=(_time(1e-10, unit), None)
                    ),
                    "offset": _ParamSpec("offset", 0.2, vary=False),
                },
            )
        ]
    )


def _context(definition, plan, unit="s", reference=None):
    return _prepare_backend_reference_stationarity(
        definition,
        plan,
        {TAU: unit, OFFSET: "dimensionless"},
        {TAU: 10 * ur.ns if reference is None else reference},
    )


def _decay(time, tau, offset):
    return np.exp(-time / tau) + offset


def test_context_snapshots_explicit_units_and_complete_canonical_plan():
    definition = _definition()
    plan = _compile_parameter_plan(definition)
    units = {TAU: "s", OFFSET: "dimensionless"}
    quantity = 10 * ur.ns
    references = {TAU: quantity}
    context = _prepare_backend_reference_stationarity(
        definition, plan, units, references
    )
    units[TAU] = "kg"
    references[TAU] = 1 * ur.s
    quantity.ito("ms")
    assert all(p.unit is None for p in plan.parameters)
    assert context.adapter.binding.declared_layout.free_units == (ur.s,)
    assert context.adapter.coordinates.layout.free_scales == (1e-8,)
    for snapshot in (context, deepcopy(context), pickle.loads(pickle.dumps(context))):  # noqa: S301
        snapshot.validate(definition, _compile_parameter_plan(definition))


@pytest.mark.parametrize(
    "units",
    [
        None,
        [],
        {},
        {TAU: "s"},
        {TAU: None, OFFSET: "dimensionless"},
        {TAU: "s", OFFSET: "dimensionless", ("other",): "s"},
    ],
)
def test_backend_basis_cannot_be_inferred_from_references_or_partial_units(units):
    definition = _definition()
    with pytest.raises((TypeError, ValueError)):
        _prepare_backend_reference_stationarity(
            definition, _compile_parameter_plan(definition), units, {TAU: 10 * ur.ns}
        )


@pytest.mark.parametrize(
    "mutation",
    [
        "value",
        "bounds",
        "fixed",
        "fixed_value",
        "fixed_bounds",
        "source_name",
        "owner",
        "plan_components",
        "plan_signature",
        "plan_parameters",
        "missing_plan",
        "wrong_context",
        "transform",
    ],
)
def test_stale_or_incompatible_context_fails_before_any_solver_call(
    monkeypatch, mutation
):
    import spectrochempy.analysis.curvefitting.optimize as module

    definition = _definition()
    plan = _compile_parameter_plan(definition)
    context = _context(definition, plan)
    current = deepcopy(definition)
    mode = "native"
    tau = current.components[0].params["tau"]
    offset = current.components[0].params["offset"]
    if mutation == "value":
        tau.value *= 2
    elif mutation == "bounds":
        tau.bounds = (tau.bounds[0], 1e-7)
    elif mutation == "fixed":
        tau.vary = False
    elif mutation == "fixed_value":
        offset.value = 0.3
    elif mutation == "fixed_bounds":
        offset.bounds = (0, 1)
    elif mutation == "source_name":
        tau.name = "another_tau"
    elif mutation == "owner":
        current.components[0].label = "other"
    elif mutation == "plan_components":
        plan = replace(plan, components=(("other", "decay"),))
    elif mutation == "plan_signature":
        plan = replace(plan, definition_signature=())
    elif mutation == "plan_parameters":
        plan = replace(plan, parameters=plan.parameters[::-1])
    elif mutation == "missing_plan":
        plan = None
    elif mutation == "wrong_context":
        context = context.adapter
    elif mutation == "transform":
        mode = "transform"

    def forbidden(*args, **kwargs):
        pytest.fail("The solver must not run with a mismatched diagnostic snapshot")

    monkeypatch.setattr(module._fit_backend, "_native_least_squares", forbidden)
    with pytest.raises((TypeError, ValueError)):
        _optimize(
            forbidden,
            current,
            args=(np.ones(3),),
            bounds_mode=mode,
            parameter_plan=plan,
            reference_stationarity=context,
        )


def test_preparation_refuses_mismatched_definition_and_plan_even_at_equal_sizes():
    definition = _definition()
    plan = _compile_parameter_plan(definition)
    changed = deepcopy(definition)
    changed.components[0].params["offset"].value = 0.4
    with pytest.raises(ValueError, match="snapshot"):
        _context(changed, plan)
    with pytest.raises(ValueError, match="snapshot"):
        _context(definition, replace(plan, components=(("other", "decay"),)))


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
@pytest.mark.parametrize("logarithmic", [False, True])
@pytest.mark.parametrize("observation_unit", ["dimensionless", "percent"])
def test_private_backend_matches_fit_and_explicit_post_fit_diagnostic(
    monkeypatch, unit, logarithmic, observation_unit
):
    import spectrochempy.analysis.curvefitting.optimize as module

    original = module._optimize
    enabled = False
    captured = []
    characteristic = _time(1e-8, unit)

    def run(*args, **kwargs):
        plan = kwargs["parameter_plan"]
        coordinates = _ParameterCoordinates(
            _ParameterLayout(
                plan.parameters, (1.3 if logarithmic else characteristic,)
            ),
            ("log" if logarithmic else "lin",),
            (_time(2e-8, unit) if logarithmic else None,),
        )
        context = _context(args[1], plan, unit) if enabled else None
        result = original(
            *args,
            **kwargs,
            parameter_coordinates=coordinates,
            reference_stationarity=context,
        )
        captured.append((context, result))
        return result

    monkeypatch.setattr(module, "_optimize", run)
    function = _bind_callable_units(
        _decay,
        input_units={"time": "s", "tau": "s", "offset": "dimensionless"},
        parameter_units={"tau": unit, "offset": "dimensionless"},
        coordinate_unit="ns",
        output_unit="dimensionless",
        observation_unit=observation_unit,
    )
    time = np.array([0.3, 0.7, 1.2, 2, 3.5, 5, 7, 10, 15])[::-1]
    scale = float((1 * ur.dimensionless).to(observation_unit).magnitude)
    intensity = (np.exp(-time / 5) + 0.2 + 1e-4 * np.sin(np.arange(time.size))) * scale
    mask = np.array([False, True, False, False, False, False, False, False, False])
    data = scp.NDDataset(
        intensity,
        coordset=[scp.Coord(time, units="ns")],
        units=observation_unit,
        mask=mask,
    )
    parameters = {
        "tau": _ParamSpec("tau", _time(4e-9, unit), bounds=(_time(1e-10, unit), None)),
        "offset": _ParamSpec("offset", 0.2, vary=False),
    }
    options = {"label": "signal", "bounds_mode": "native"}
    baseline = scp.Optimize._from_callable(function, parameters, **options).fit(data)
    enabled = True
    candidate = scp.Optimize._from_callable(function, parameters, **options).fit(data)
    context, (_, _, meta, artifacts) = captured[-1]
    values = np.array([candidate.fp["tau_signal"]])

    def physical(values):
        return (intensity - function(time, values[0], 0.2))[~mask]

    direct = context.adapter.diagnose(
        physical,
        values,
        physical(values),
        artifacts["jacobian"],
        artifacts["parameter_transform_derivatives"],
        data_reference=intensity[~mask],
    )
    assert (
        meta["physical_stationarity_status"]
        == direct["physical_stationarity_status"]
        == "satisfied"
    )
    assert meta["stationarity_evaluations"] == direct["stationarity_evaluations"] == 0
    assert meta["physical_projected_gradient"] == pytest.approx(
        direct["physical_projected_gradient"], rel=1e-6, abs=1e-12
    )
    seconds = float((values[0] * ur(unit)).to("s").magnitude)
    assert seconds == pytest.approx(5e-9, rel=0.001, abs=0)
    np.testing.assert_array_equal(candidate.predict().data, baseline.predict().data)
    np.testing.assert_array_equal(candidate.jacobian, baseline.jacobian)
    if baseline.result.covariance is None:
        assert candidate.result.covariance is None
    else:
        np.testing.assert_array_equal(
            candidate.result.covariance, baseline.result.covariance
        )
    assert (
        candidate.result.diagnostics["covariance_reason"]
        == baseline.result.diagnostics["covariance_reason"]
    )
    assert (
        candidate.result.diagnostics["solver_nfev"]
        == baseline.result.diagnostics["solver_nfev"]
    )
    assert (
        candidate.result.diagnostics["solver_xtol"]
        == baseline.result.diagnostics["solver_xtol"]
        == 1e-12
    )
    assert (
        candidate.result.diagnostics["ncalls"] - baseline.result.diagnostics["ncalls"]
        == direct["stationarity_evaluations"]
        - baseline.result.diagnostics["stationarity_evaluations"]
    )
    if unit == "s":
        assert (
            baseline.result.diagnostics["physical_stationarity_status"] == "unavailable"
        )
        assert candidate.result.covariance is None
    assert parameters["tau"].value == _time(4e-9, unit)
    np.testing.assert_array_equal(data.mask, mask)
    again = scp.Optimize._from_callable(function, parameters, **options).fit(data)
    np.testing.assert_array_equal(again.predict().data, candidate.predict().data)
    assert (
        context.adapter.coordinates.initial
        == captured[-1][0].adapter.coordinates.initial
    )


def test_common_aliases_and_python_share_the_backend_diagnostic(monkeypatch):
    import spectrochempy.analysis.curvefitting.optimize as module

    original = module._optimize
    contexts = []

    def run(*args, **kwargs):
        definition, plan = args[1], kwargs["parameter_plan"]
        units = {
            TAU: "ns",
            OFFSET: "dimensionless",
            ("common", "tau"): "ns",
            ("common", "offset"): "dimensionless",
        }
        context = _prepare_backend_reference_stationarity(
            definition,
            plan,
            {p.identifier: units[p.identifier] for p in plan.parameters},
            {p.identifier: 10 * ur.ns for p in plan.parameters if not p.fixed},
        )
        coordinates = _ParameterCoordinates(
            _ParameterLayout(plan.parameters, (1.3,)),
            ("log",),
            (20.0,),
        )
        contexts.append(context)
        return original(
            *args,
            **kwargs,
            parameter_coordinates=coordinates,
            reference_stationarity=context,
        )

    monkeypatch.setattr(module, "_optimize", run)
    time = np.array([0.3, 0.7, 1.2, 2, 3.5, 5, 7, 10, 15])[::-1]
    data = scp.NDDataset(
        _decay(time, 5, 0.2) + 1e-4 * np.sin(np.arange(time.size)),
        coordset=[scp.Coord(time, units="ns")],
        mask=[False, True, False, False, False, False, False, False, False],
    )
    python = scp.Optimize._from_callable(
        _decay,
        _definition("ns").components[0].params,
        label="signal",
        bounds_mode="native",
    ).fit(data)
    common = scp.Optimize(
        script="",
        usermodels={"decay": _decay},
        bounds_mode="native",
        amplitude_mode="area",
    )
    common.script = """
COMMON:
$ tau: 4, 0.1, none
* offset: 0.2
MODEL: signal
shape: decay
> tau: tau
> offset: offset
"""
    common.fit(data)
    np.testing.assert_allclose(
        common.predict().data, python.predict().data, rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(common.jacobian, python.jacobian, rtol=2e-7, atol=0)
    np.testing.assert_allclose(
        common.result.covariance, python.result.covariance, rtol=1e-6, atol=0
    )
    assert common.fp["tau"] == pytest.approx(python.fp["tau_signal"], rel=1e-12, abs=0)
    assert len(contexts[1].plan.parameters) == 4
    assert tuple(
        p.identifier for p in contexts[1].adapter.coordinates.layout.free_parameters
    ) == (("common", "tau"),)
    for estimator in (common, python):
        assert (
            estimator.result.diagnostics["physical_stationarity_status"] == "satisfied"
        )


@pytest.mark.parametrize("reference", [10 * ur.ns, 1 * ur.s])
def test_private_native_route_keeps_covariance_when_reference_is_inadequate(
    monkeypatch, reference
):
    import spectrochempy.analysis.curvefitting.optimize as module

    original = module._optimize
    definition = _definition("ns")
    time = np.array([0.3, 0.7, 1.2, 2, 3.5, 5, 7, 10, 15])
    data = scp.NDDataset(
        _decay(time, 5, 0.2) + 1e-4 * np.sin(np.arange(time.size)),
        coordset=[scp.Coord(time, units="ns")],
    )

    def run(*args, **kwargs):
        context = _context(args[1], kwargs["parameter_plan"], "ns", reference)
        return original(*args, **kwargs, reference_stationarity=context)

    options = {"label": "signal", "bounds_mode": "native"}
    baseline = scp.Optimize._from_callable(
        _decay, definition.components[0].params, **options
    ).fit(data)
    monkeypatch.setattr(module, "_optimize", run)
    candidate = scp.Optimize._from_callable(
        _decay, definition.components[0].params, **options
    ).fit(data)
    assert candidate.fp["tau_signal"] == baseline.fp["tau_signal"]
    np.testing.assert_array_equal(candidate.jacobian, baseline.jacobian)
    assert baseline.result.covariance is not None
    np.testing.assert_array_equal(
        candidate.result.covariance, baseline.result.covariance
    )
    assert (
        candidate.result.diagnostics["solver_nfev"]
        == baseline.result.diagnostics["solver_nfev"]
    )
    expected = "satisfied" if reference.units == ur.ns else "unavailable"
    assert candidate.result.diagnostics["physical_stationarity_status"] == expected
