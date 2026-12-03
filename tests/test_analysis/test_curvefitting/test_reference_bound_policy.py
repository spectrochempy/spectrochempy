"""
Compare bound/covariance candidates without selecting a new engine policy.

The candidate applies the existing neighborhood rule in q=p/p_char after
explicit private preparation. Covariance comparisons are post-fit local
calculations only; no estimator artifacts or result configuration are changed.
"""

from dataclasses import replace

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._callable_units import _bind_callable_units
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._parameter_coordinates import (
    _ParameterCoordinates,
)
from spectrochempy.analysis.curvefitting._prepared_parameter import _ParameterLayout
from spectrochempy.analysis.curvefitting._prepared_parameter import _PreparedParameter
from spectrochempy.analysis.curvefitting._reference_stationarity import (
    _prepare_reference_stationarity,
)
from spectrochempy.analysis.curvefitting._stationarity import _bound_neighborhood
from spectrochempy.analysis.curvefitting.optimize import _compute_covariance_matrix
from spectrochempy.core.units import ur

TAU = ("components", "signal", "tau")
OFFSET = ("components", "signal", "offset")


def _magnitude(nanoseconds, unit):
    return float((nanoseconds * ur.ns).to(unit).magnitude)


def _classify(value_ns, bounds_ns, unit, reference):
    value = _magnitude(value_ns, unit)
    bounds = tuple(None if b is None else _magnitude(b, unit) for b in bounds_ns)
    record = _PreparedParameter(TAU, "tau_signal", value, bounds, unit=unit)
    adapter = _prepare_reference_stationarity((record,), {TAU: reference})
    physical_bounds = [
        [
            -np.inf if bounds[0] is None else bounds[0],
            np.inf if bounds[1] is None else bounds[1],
        ]
    ]
    raw = _bound_neighborhood(np.array([value]), *np.array(physical_bounds).T)
    normalized = adapter.coordinates.to_solver([value])
    candidate = _bound_neighborhood(
        normalized, *np.asarray(adapter.coordinates.bounds).T
    )
    exact = tuple(bound is not None and value == bound for bound in bounds)
    return (
        tuple(bool(flag[0]) for flag in raw),
        tuple(bool(flag[0]) for flag in candidate),
        exact,
    )


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
@pytest.mark.parametrize(
    "value,bounds,expected,exact",
    [
        (5, (0, None), (False, False), (False, False)),
        (-5, (None, 0), (False, False), (False, False)),
        (0.0, (0, None), (True, False), (True, False)),
        (-0.0, (None, 0), (False, True), (False, True)),
        (1e-8, (0, None), (True, False), (False, False)),
        (-1e-8, (None, 0), (False, True), (False, False)),
        (0, (None, None), (False, False), (False, False)),
        (0, (-10, 10), (False, False), (False, False)),
        (5, (0, 10), (False, False), (False, False)),
        (10, (0, 10), (False, True), (False, True)),
        (1e-8, (0, 10), (True, False), (False, False)),
    ],
)
def test_reference_neighborhood_distinguishes_exact_and_conservative_bounds(
    unit, value, bounds, expected, exact
):
    raw, candidate, activity = _classify(value, bounds, unit, 10 * ur.ns)
    assert candidate == expected
    assert activity == exact
    if value in (5, -5) and None in bounds:
        expected_raw = (False, False)
        if unit == "s":
            expected_raw = (True, False) if value > 0 else (False, True)
        assert raw == expected_raw
    if None not in bounds:
        assert raw == candidate


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
def test_positive_reference_changes_one_sided_eligibility_but_not_exact_activity(unit):
    for reference, near in ((10 * ur.ns, False), (1 * ur.s, True)):
        _, candidate, exact = _classify(5, (0, None), unit, reference)
        assert candidate == (near, False)
        assert exact == (False, False)
        _, candidate, exact = _classify(5, (0, 10), unit, reference)
        assert candidate == exact == (False, False)


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
def test_reference_does_not_remove_the_large_parameter_magnitude_floor(unit):
    _, candidate, exact = _classify(1e9 + 5, (1e9, None), unit, 10 * ur.ns)
    assert candidate == (True, False)
    assert exact == (False, False)
    _, candidate, exact = _classify(1e9 + 5, (1e9, 1e9 + 10), unit, 10 * ur.ns)
    assert candidate == exact == (False, False)


def _ramp(x, tau, offset):
    return x * tau / 10 + offset


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
@pytest.mark.parametrize("logarithmic", [False, True])
def test_two_parameter_local_covariance_candidate_preserves_fit_and_variance(
    monkeypatch, unit, logarithmic
):
    import spectrochempy.analysis.curvefitting.optimize as module

    original = module._optimize
    plans = []

    def run(*args, **kwargs):
        plan = kwargs["parameter_plan"]
        plans.append(plan)
        free = tuple(p for p in plan.parameters if not p.fixed)
        scales = {TAU: 1.3 if logarithmic else _magnitude(10, unit), OFFSET: 1}
        coordinates = _ParameterCoordinates(
            _ParameterLayout(
                plan.parameters, tuple(scales[p.identifier] for p in free)
            ),
            tuple(
                "log" if p.identifier == TAU and logarithmic else "lin" for p in free
            ),
            tuple(
                _magnitude(20, unit) if p.identifier == TAU and logarithmic else None
                for p in free
            ),
        )
        return original(*args, **kwargs, parameter_coordinates=coordinates)

    monkeypatch.setattr(module, "_optimize", run)
    function = _bind_callable_units(
        _ramp,
        input_units={"x": "dimensionless", "tau": "ns", "offset": "dimensionless"},
        parameter_units={"tau": unit, "offset": "dimensionless"},
        coordinate_unit="dimensionless",
        output_unit="dimensionless",
        observation_unit="dimensionless",
    )
    x = np.array([0.3, 0.7, 1.2, 2, 3.5, 5, 7, 10, 15])[::-1]
    intensity = _ramp(x, 5, 0.2) + 1e-3 * np.sin(np.arange(x.size))
    mask = np.array([False, True, False, False, False, False, False, False, False])
    data = scp.NDDataset(intensity, coordset=[scp.Coord(x)], mask=mask)
    parameters = {
        "tau": _ParamSpec(
            "tau", _magnitude(4, unit), bounds=(_magnitude(0.1, unit), None)
        ),
        "offset": _ParamSpec("offset", 0.1),
    }
    fit = scp.Optimize._from_callable(
        function, parameters, label="signal", bounds_mode="native"
    ).fit(data)
    result = fit.result
    plan = plans[-1]
    units = {TAU: unit, OFFSET: "dimensionless"}
    adapter = _prepare_reference_stationarity(
        tuple(replace(p, unit=units[p.identifier]) for p in plan.parameters),
        {TAU: 10 * ur.ns, OFFSET: 1 * ur.dimensionless},
    )
    values = np.array([fit.fp[name] for name in plan.free_names])
    normalized = adapter.coordinates.to_solver(values)
    near = _bound_neighborhood(normalized, *np.asarray(adapter.coordinates.bounds).T)
    assert not np.any(near)
    assert all(
        low is None or value > low
        for value, (low, _) in zip(
            values, adapter.coordinates.layout.free_bounds, strict=True
        )
    )
    raw_jacobian = fit.jacobian.copy()
    raw_derivatives = fit._solver_artifacts["parameter_transform_derivatives"]
    predictions = fit.predict().data.copy()
    diagnostics = result.diagnostics.copy()
    candidate = _compute_covariance_matrix(
        fit.X,
        fit.predict(),
        fit.jacobian,
        diagnostics,
        transform_derivatives=fit._solver_artifacts["parameter_transform_derivatives"],
        near_bounds=bool(np.any(near)),
    )
    columns = {OFFSET: np.ones(x.size), TAU: x}
    design = np.column_stack(
        [columns[p.identifier] for p in adapter.coordinates.layout.free_parameters]
    )[~mask]
    expected_values = np.linalg.lstsq(design, intensity[~mask], rcond=None)[0]
    residual = intensity[~mask] - design @ expected_values
    sigma2 = residual @ residual / (design.shape[0] - 2)
    expected_covariance = sigma2 * np.linalg.inv(design.T @ design)
    np.testing.assert_allclose(normalized, expected_values, rtol=2e-8, atol=0)
    scales = np.array(adapter.coordinates.layout.free_scales)
    np.testing.assert_allclose(
        candidate / scales[:, None] / scales[None, :],
        expected_covariance,
        rtol=2e-6,
        atol=0,
    )
    assert (
        diagnostics["reduced_chi_square"]
        == result.diagnostics["reduced_chi_square"]
        == pytest.approx(sigma2, rel=1e-8)
    )
    assert diagnostics["covariance_reason"] is None
    if unit == "s":
        assert result.covariance is None
        assert result.diagnostics["covariance_reason"] == "active_bounds"
        assert fit._solver_artifacts["near_parameter_bounds"]
    else:
        np.testing.assert_array_equal(candidate, result.covariance)
    assert (
        fit.result.diagnostics["covariance_reason"]
        == result.diagnostics["covariance_reason"]
    )
    np.testing.assert_array_equal(fit.jacobian, raw_jacobian)
    np.testing.assert_array_equal(
        fit._solver_artifacts["parameter_transform_derivatives"], raw_derivatives
    )
    np.testing.assert_array_equal(fit.predict().data, predictions)
    np.testing.assert_array_equal([fit.fp[name] for name in plan.free_names], values)
    np.testing.assert_array_equal(data.mask, mask)
    assert parameters["tau"].value == _magnitude(4, unit)


@pytest.mark.parametrize(
    "failure",
    [
        "rank_deficient",
        "insufficient_degrees_of_freedom",
        "not_converged",
        "singular_transform",
        "active_bounds",
        "reference_neighborhood",
    ],
)
def test_candidate_neighborhood_does_not_bypass_other_covariance_gates(failure):
    observed = scp.NDDataset([1, 2.1, 2.9, 4.1])
    fitted = scp.NDDataset([1, 2, 3, 4])
    jacobian = np.column_stack([np.ones(4), np.arange(4)])
    diagnostics = {
        "success": failure != "not_converged",
        "degrees_of_freedom": 0 if failure == "insufficient_degrees_of_freedom" else 2,
        "n_varying_parameters": 2,
        "n_observations": 4,
        "reduced_chi_square": 0.015,
    }
    if failure == "rank_deficient":
        jacobian[:, 1] = jacobian[:, 0]
    reference = 1 * ur.s if failure == "reference_neighborhood" else 10 * ur.ns
    _, near, exact = _classify(
        0 if failure == "active_bounds" else 5, (0, None), "s", reference
    )
    if failure == "reference_neighborhood":
        assert exact == (False, False)
    covariance = _compute_covariance_matrix(
        observed,
        fitted,
        jacobian,
        diagnostics,
        transform_derivatives=[0 if failure == "singular_transform" else 1, 1],
        near_bounds=any(near),
    )
    assert covariance is None
    assert diagnostics["covariance_reason"] == (
        "active_bounds" if failure == "reference_neighborhood" else failure
    )
