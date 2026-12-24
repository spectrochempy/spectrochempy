"""Qualify the private shared-reference covariance gate through Optimize.result."""

from copy import deepcopy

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
from spectrochempy.analysis.curvefitting._prepared_parameter import _PreparedParameter
from spectrochempy.analysis.curvefitting._reference_stationarity import (
    _prepare_backend_reference_stationarity,
)
from spectrochempy.analysis.curvefitting._reference_stationarity import (
    _prepare_reference_stationarity,
)
from spectrochempy.analysis.curvefitting.optimize import _optimize
from spectrochempy.core.units import ur

TAU = ("components", "signal", "tau")
OFFSET = ("components", "signal", "offset")
COMMON_TAU = ("common", "tau")
COMMON_OFFSET = ("common", "offset")


def _time(ns, unit):
    return float((ns * ur.ns).to(unit).magnitude)


def _ramp(x, tau, offset):
    return x * tau / 10 + offset


def _function(unit):
    return _bind_callable_units(
        _ramp,
        input_units={"x": "dimensionless", "tau": "ns", "offset": "dimensionless"},
        parameter_units={"tau": unit, "offset": "dimensionless"},
        coordinate_unit="dimensionless",
        output_unit="dimensionless",
        observation_unit="dimensionless",
    )


def _parameters(unit):
    return {
        "tau": _ParamSpec("tau", _time(4, unit), bounds=(_time(0.1, unit), None)),
        "offset": _ParamSpec("offset", 0.1),
    }


def _data(x=None):
    if x is None:
        x = np.array([0.3, 0.7, 1.2, 2, 3.5, 5, 7, 10, 15])[::-1]
    mask = np.zeros(x.size, dtype=bool)
    if x.size > 2:
        mask[1] = True
    y = _ramp(x, 5, 0.2) + 1e-3 * np.sin(np.arange(x.size))
    return scp.NDDataset(y, coordset=[scp.Coord(x)], mask=mask), x, y, mask


def _inject(monkeypatch, unit="s", mode="lin"):
    import spectrochempy.analysis.curvefitting.optimize as module

    original = module._optimize
    state = {"enabled": False, "reference": 10 * ur.ns, "contexts": [], "reuse": False}
    units = {
        TAU: unit,
        OFFSET: "dimensionless",
        COMMON_TAU: unit,
        COMMON_OFFSET: "dimensionless",
    }
    time_ids = (TAU, COMMON_TAU)

    def run(*args, **kwargs):
        plan = kwargs["parameter_plan"]
        free = tuple(p for p in plan.parameters if not p.fixed)
        if state["reuse"] and state["contexts"]:
            context = state["contexts"][0]
        else:
            context = _prepare_backend_reference_stationarity(
                args[1],
                plan,
                {p.identifier: units[p.identifier] for p in plan.parameters},
                {
                    p.identifier: state["reference"]
                    if p.identifier in time_ids
                    else 1 * ur.dimensionless
                    for p in free
                },
            )
        state["contexts"].append(context)
        if mode != "native":
            scales = {
                TAU: 1.3 if mode == "log" else _time(10, unit),
                OFFSET: 1,
                COMMON_TAU: 1.3 if mode == "log" else _time(10, unit),
                COMMON_OFFSET: 1,
            }
            kwargs["parameter_coordinates"] = _ParameterCoordinates(
                _ParameterLayout(
                    plan.parameters, tuple(scales[p.identifier] for p in free)
                ),
                tuple(
                    "log" if mode == "log" and p.identifier in time_ids else "lin"
                    for p in free
                ),
                tuple(
                    _time(20, unit)
                    if mode == "log" and p.identifier in time_ids
                    else None
                    for p in free
                ),
            )
        kwargs["reference_stationarity"] = context
        kwargs["reference_covariance"] = state["enabled"]
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "_optimize", run)
    return state


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
@pytest.mark.parametrize("mode", ["native", "lin", "log"])
def test_private_result_uses_reference_gate_without_changing_raw_fit(
    monkeypatch, unit, mode
):
    state = _inject(monkeypatch, unit, mode)
    state["reuse"] = True
    data, x, y, mask = _data()
    parameters = _parameters(unit)
    options = {"label": "signal", "bounds_mode": "native"}
    diagnostic_only = scp.Optimize._from_callable(
        _function(unit), parameters, **options
    ).fit(data)
    baseline_result = diagnostic_only.result
    state["enabled"] = True
    selected = scp.Optimize._from_callable(_function(unit), parameters, **options).fit(
        data
    )
    result = selected.result
    context = state["contexts"][-1]
    assert selected._solver_artifacts["covariance_near_parameter_bounds"] is False
    assert "covariance_near_parameter_bounds" not in diagnostic_only._solver_artifacts
    for key, value in diagnostic_only._solver_artifacts.items():
        np.testing.assert_equal(selected._solver_artifacts[key], value)
    selected_meta = selected._fit_meta.copy()
    baseline_meta = diagnostic_only._fit_meta.copy()
    selected_probes = selected_meta.pop("covariance_probe_evaluations", 0)
    baseline_probes = baseline_meta.pop("covariance_probe_evaluations", 0)
    assert selected_meta.pop("ncalls") - selected_probes == (
        baseline_meta.pop("ncalls") - baseline_probes
    )
    assert selected_meta == baseline_meta
    np.testing.assert_array_equal(
        selected.predict().data, diagnostic_only.predict().data
    )
    np.testing.assert_array_equal(
        [selected.fp[n] for n in context.plan.free_names],
        [diagnostic_only.fp[n] for n in context.plan.free_names],
    )
    columns = {OFFSET: np.ones(x.size), TAU: x}
    free = context.adapter.coordinates.layout.free_parameters
    design = np.column_stack([columns[p.identifier] for p in free])[~mask]
    expected_values = np.linalg.lstsq(design, y[~mask], rcond=None)[0]
    normalized_values = context.adapter.coordinates.to_solver(
        [selected.fp[name] for name in context.plan.free_names]
    )
    np.testing.assert_allclose(normalized_values, expected_values, rtol=2e-8, atol=0)
    residual = y[~mask] - design @ expected_values
    variance = residual @ residual / (design.shape[0] - 2)
    expected_covariance = variance * np.linalg.inv(design.T @ design)
    scales = np.array(context.adapter.coordinates.layout.free_scales)
    np.testing.assert_allclose(
        result.covariance / scales[:, None] / scales[None, :],
        expected_covariance,
        rtol=2e-6,
        atol=0,
    )
    np.testing.assert_allclose(
        result.stderr / scales, np.sqrt(np.diag(expected_covariance)), rtol=2e-6, atol=0
    )
    assert result.diagnostics["covariance_reason"] is None
    assert result.diagnostics["reduced_chi_square"] == pytest.approx(variance, rel=1e-8)
    assert result.diagnostics["covariance_coordinates"] == "physical"
    if unit == "s":
        assert baseline_result.covariance is None
        assert baseline_result.diagnostics["covariance_reason"] == "active_bounds"
        assert selected._solver_artifacts["near_parameter_bounds"]
    else:
        np.testing.assert_array_equal(result.covariance, baseline_result.covariance)
    state["enabled"] = False
    again = scp.Optimize._from_callable(_function(unit), parameters, **options).fit(
        data
    )
    assert (
        again.result.diagnostics["covariance_reason"]
        == baseline_result.diagnostics["covariance_reason"]
    )
    assert "covariance_near_parameter_bounds" not in again._solver_artifacts
    assert state["contexts"][0] is state["contexts"][1] is state["contexts"][2]
    np.testing.assert_array_equal(again.predict().data, diagnostic_only.predict().data)
    np.testing.assert_array_equal(data.mask, mask)
    assert parameters["tau"].value == _time(4, unit)


def test_common_aliases_share_the_selected_physical_covariance(monkeypatch):
    state = _inject(monkeypatch, "s", "log")
    state["enabled"] = True
    data, *_ = _data()
    function = _function("s")
    python = scp.Optimize._from_callable(
        function, _parameters("s"), label="signal", bounds_mode="native"
    ).fit(data)
    common = scp.Optimize(
        script="",
        usermodels={"ramp": function},
        bounds_mode="native",
        amplitude_mode="area",
    )
    common.script = """
COMMON:
$ tau: 4e-9, 1e-10, none
$ offset: 0.1
MODEL: signal
shape: ramp
> tau: tau
> offset: offset
"""
    common.fit(data)
    np.testing.assert_allclose(
        common.predict().data, python.predict().data, rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        common.result.covariance, python.result.covariance, rtol=2e-6, atol=0
    )
    assert common._solver_artifacts["near_parameter_bounds"]
    assert common._solver_artifacts["covariance_near_parameter_bounds"] is False
    assert common.result.diagnostics["covariance_reason"] is None
    assert len(state["contexts"][-1].plan.parameters) == 4


@pytest.mark.parametrize("unit", ["s", "ns"])
@pytest.mark.parametrize(
    "value,bounds,reference,expected",
    [
        (0, (0, None), 10 * ur.ns, True),
        (-0.0, (None, 0), 10 * ur.ns, True),
        (5, (0.1, None), 10 * ur.ns, False),
        (5, (0.1, None), 1 * ur.s, True),
        (-5, (None, -0.1), 10 * ur.ns, False),
        (1e9 + 5, (1e9, None), 10 * ur.ns, True),
        (1e9 + 5, (1e9, 1e9 + 10), 10 * ur.ns, False),
    ],
)
def test_shared_reference_gate_preserves_exact_and_conservative_exclusions(
    unit, value, bounds, reference, expected
):
    point = np.array([_time(value, unit)])
    record = _PreparedParameter(
        TAU,
        "tau_signal",
        point[0],
        tuple(None if b is None else _time(b, unit) for b in bounds),
        unit=unit,
    )
    prepared = _prepare_reference_stationarity([record], {TAU: reference})
    before = point.copy()
    assert prepared.covariance_near_bounds(point) is expected
    np.testing.assert_array_equal(point, before)


@pytest.mark.parametrize(
    "value,bounds", [(0, (-1e308, 1e308)), (1e308, (-1e308, None))]
)
def test_unrepresentable_neighborhood_arithmetic_is_not_a_bound_classification(
    value, bounds
):
    record = _PreparedParameter(TAU, "tau_signal", 0, bounds, unit="dimensionless")
    prepared = _prepare_reference_stationarity([record], {TAU: 1 * ur.dimensionless})
    with pytest.raises(FloatingPointError):
        prepared.covariance_near_bounds([value])


@pytest.mark.parametrize(
    "case", ["no_context", "stale", "transform", "simplex", "not_bool"]
)
def test_invalid_private_selection_fails_before_solver(monkeypatch, case):
    import spectrochempy.analysis.curvefitting.optimize as module

    spec = _FitModelSpec([_ComponentSpec("signal", "ramp", _parameters("s"))])
    plan = _compile_parameter_plan(spec)
    context = _prepare_backend_reference_stationarity(
        spec,
        plan,
        {TAU: "s", OFFSET: "dimensionless"},
        {TAU: 10 * ur.ns, OFFSET: 1 * ur.dimensionless},
    )
    current = deepcopy(spec)
    if case == "stale":
        current.components[0].params["tau"].value *= 2

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid selection must fail before entering the solver")

    monkeypatch.setattr(module._fit_backend, "_native_least_squares", forbidden)
    with pytest.raises((TypeError, ValueError)):
        _optimize(
            forbidden,
            current,
            args=(np.ones(4),),
            parameter_plan=plan,
            bounds_mode="transform" if case == "transform" else "native",
            method="simplex" if case == "simplex" else "least_squares",
            reference_stationarity=None if case == "no_context" else context,
            reference_covariance=1 if case == "not_bool" else True,
        )


@pytest.mark.parametrize(
    "failure",
    [
        "rank_deficient",
        "insufficient_degrees_of_freedom",
        "not_converged",
        "active_bounds",
        "singular_transform",
        "reference_neighborhood",
    ],
)
def test_result_retains_other_exclusions_with_selected_reference_gate(
    monkeypatch, failure
):
    state = _inject(monkeypatch, "ns", "lin")
    state["enabled"] = True
    if failure == "reference_neighborhood":
        state["reference"] = 1 * ur.s
    x = None
    if failure == "rank_deficient":
        x = np.ones(9)
    elif failure == "insufficient_degrees_of_freedom":
        x = np.array([1.0, 3.0])
    data, *_ = _data(x)
    parameters = _parameters("ns")
    if failure == "active_bounds":
        parameters["tau"].bounds = (0.1, 4.5)
    fit = scp.Optimize._from_callable(
        _function("ns"),
        parameters,
        label="signal",
        bounds_mode="native",
        max_fun_calls=1 if failure == "not_converged" else 1000,
    ).fit(data)
    if failure == "singular_transform":
        fit._solver_artifacts["parameter_transform_derivatives"] = (0, 1)
    assert fit.result.covariance is None
    assert fit.result.diagnostics["covariance_reason"] == (
        "active_bounds" if failure == "reference_neighborhood" else failure
    )


def _scaled_ramp(x, tau):
    return x * tau / 1e9


def test_unrepresentable_final_reference_coordinates_keep_fit_but_exclude_covariance(
    monkeypatch,
):
    state = _inject(monkeypatch, "ns", "log")
    state["reference"] = 1e-300 * ur.ns
    x = np.array([0.3, 0.7, 1.2, 2, 3.5, 5, 7, 10, 15])
    data = scp.NDDataset(x + 1e-3 * np.sin(np.arange(x.size)), coordset=[scp.Coord(x)])
    parameters = {"tau": _ParamSpec("tau", 1e7, bounds=(1e6, None))}
    baseline = scp.Optimize._from_callable(
        _scaled_ramp, parameters, label="signal", bounds_mode="native"
    ).fit(data)
    assert baseline.result.covariance is not None
    state["enabled"] = True
    fit = scp.Optimize._from_callable(
        _scaled_ramp, parameters, label="signal", bounds_mode="native"
    ).fit(data)
    assert fit.result.diagnostics["success"]
    assert fit.fp["tau_signal"] > 1e8
    assert fit._solver_artifacts["near_parameter_bounds"] is False
    assert fit._solver_artifacts["covariance_near_parameter_bounds"] is None
    assert fit.result.covariance is None
    assert fit.result.diagnostics["covariance_reason"] == "numeric_range"
    assert fit.result.diagnostics["physical_stationarity_status"] == "unavailable"
    np.testing.assert_array_equal(fit.predict().data, baseline.predict().data)
    np.testing.assert_array_equal(fit.jacobian, baseline.jacobian)
    assert fit.fp["tau_signal"] == baseline.fp["tau_signal"]
