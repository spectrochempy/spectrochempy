"""Independent references for the opt-in private diagnostic coordinate adapter."""

import pickle
from copy import deepcopy
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from pint import UnitRegistry

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._parameter_coordinates import (
    _ParameterCoordinates,
)
from spectrochempy.analysis.curvefitting._prepared_parameter import _ParameterLayout
from spectrochempy.analysis.curvefitting._prepared_parameter import _PreparedParameter
from spectrochempy.analysis.curvefitting._reference_stationarity import (
    _prepare_reference_stationarity,
)
from spectrochempy.analysis.curvefitting._stationarity import _physical_stationarity
from spectrochempy.core.units import ur

TAU = ("components", "signal", "tau")
BIAS = ("common", "bias")
FIXED = ("common", "fixed")


def _time(seconds, unit):
    return float((seconds * ur.s).to(unit).magnitude)


def _record(unit="s", *, logarithmic=False):
    tau = _time(1e-8, unit)
    return _PreparedParameter(
        TAU, "tau_signal", tau, (tau / 100 if logarithmic else 0, None), unit=unit
    )


def _residual(tau):
    return lambda values: np.array([np.exp(-values[0] / tau) - 0.2, 0.1])


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
@pytest.mark.parametrize("logarithmic", [False, True])
@pytest.mark.parametrize("sign", [-1, 0, 1])
def test_normalized_diagnostic_and_solver_chain_rule(unit, logarithmic, sign):
    record = _record(unit, logarithmic=logarithmic)
    tau = record.value
    solver = _ParameterCoordinates(
        _ParameterLayout((record,), (1.3 if logarithmic else tau / 3,)),
        ("log" if logarithmic else "lin",),
        (2 * tau if logarithmic else None,),
    )
    values = solver.to_physical(solver.initial)
    derivatives = sign * solver.derivatives(solver.initial)
    jacobian = np.array([[-np.exp(-1) / tau], [0.0]]) * derivatives
    residual = _residual(tau)
    current = residual(values)
    original = [array.copy() for array in (values, derivatives, jacobian, current)]
    adapter = _prepare_reference_stationarity([record], {TAU: 10 * ur.ns})
    result = adapter.diagnose(residual, values, current, jacobian, derivatives)
    expected = (np.exp(-1) - 0.2) / np.hypot(np.exp(-1) - 0.2, 0.1)
    assert result["physical_stationarity_status"] == "not_satisfied"
    assert result["physical_projected_gradient"] == pytest.approx(expected)
    assert result["physical_stationarity_reason"] is None
    assert result["physical_stationarity_tolerance"] == 1e-6
    assert (result["stationarity_evaluations"] > 0) == (sign == 0)
    for array, expected_array in zip(
        (values, derivatives, jacobian, current), original, strict=True
    ):
        np.testing.assert_array_equal(array, expected_array)
    legacy = _physical_stationarity(
        residual,
        values,
        [(record.bounds[0], np.inf)],
        current,
        jacobian,
        derivatives,
    )
    if unit == "s":
        assert legacy["physical_stationarity_status"] == "unavailable"


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
def test_inadequate_positive_reference_remains_unavailable(unit):
    record = _record(unit)
    residual = _residual(record.value)
    adapter = _prepare_reference_stationarity([record], {TAU: 1 * ur.s})
    result = adapter.diagnose(
        residual,
        [record.value],
        residual([record.value]),
        [[-np.exp(-1) / record.value], [0]],
        [1],
    )
    assert result["physical_stationarity_status"] == "unavailable"
    assert "Unresolved physical derivative" in result["physical_stationarity_reason"]


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
@pytest.mark.parametrize("side", ["lower", "upper"])
def test_true_boundary_optimum_keeps_projection_and_feasible_physical_probes(
    unit, side
):
    bounds = (0, None) if side == "lower" else (None, 0)
    sign = 1 if side == "lower" else -1
    record = _PreparedParameter(TAU, "tau_signal", 0, bounds, unit=unit)
    scale = _time(1e-8, unit)
    adapter = _prepare_reference_stationarity([record], {TAU: 10 * ur.ns})
    trials = []

    def residual(values):
        trials.append(values.copy())
        assert sign * values[0] >= 0
        return np.array([values[0] / scale + sign, 0.1])

    result = adapter.diagnose(residual, [0], [sign, 0.1], np.zeros((2, 1)), [0])
    assert result["physical_stationarity_status"] == "satisfied"
    assert result["physical_projected_gradient"] == 0
    assert result["stationarity_evaluations"] == len(trials) > 0


def test_free_order_reference_snapshot_and_independent_copies():
    parameters = [
        _record("ms"),
        _PreparedParameter(FIXED, "fixed", 1, fixed=True, unit="s"),
        _PreparedParameter(BIAS, "bias", 50, (0, 100), unit="percent"),
    ]
    quantity = 10 * ur.ns
    references = {BIAS: 0.5 * ur.dimensionless, TAU: quantity}
    adapter = _prepare_reference_stationarity(parameters, references)
    parameters.reverse()
    references[TAU] = 1 * ur.s
    quantity.ito("ms")
    assert adapter.coordinates.layout.free_names == ("tau_signal", "bias")
    np.testing.assert_allclose(adapter.coordinates.layout.free_scales, [1e-5, 50])
    np.testing.assert_allclose(adapter.coordinates.initial, [1, 1])
    with pytest.raises(FrozenInstanceError):
        adapter.coordinates = None
    for instance in (adapter, deepcopy(adapter), pickle.loads(pickle.dumps(adapter))):  # noqa: S301

        def residual(values):
            return np.array([np.exp(-values[0] / 1e-5) - 0.2, values[1] / 50 - 0.4])

        values = np.array([1e-5, 50])
        result = instance.diagnose(
            residual,
            values,
            residual(values),
            [[-np.exp(-1) / 1e-5, 0], [0, 1 / 50]],
            [1, 1],
        )
        expected = 0.6 / np.hypot(np.exp(-1) - 0.2, 0.6)
        assert result["physical_projected_gradient"] == pytest.approx(expected)
        assert result["physical_stationarity_status"] == "not_satisfied"
        np.testing.assert_array_equal(values, [1e-5, 50])


@pytest.mark.parametrize(
    "reference",
    [
        None,
        1,
        True,
        0 * ur.s,
        -1 * ur.s,
        np.nan * ur.s,
        np.inf * ur.s,
        1 * ur.kg,
        ur.Quantity(10, "degC"),
        ur.Quantity(1, "decibel"),
        ur.Quantity([1], "s"),
        ur.Quantity(2**53 + 1, "s"),
        1 * UnitRegistry().s,
    ],
)
def test_invalid_physical_references_are_refused_during_preparation(reference):
    with pytest.raises((TypeError, ValueError)):
        _prepare_reference_stationarity([_record()], {TAU: reference})


@pytest.mark.parametrize(
    "references",
    [None, [], {}, {"tau_signal": 10 * ur.ns}, {TAU: 10 * ur.ns, FIXED: 1 * ur.s}],
)
def test_reference_mapping_must_match_free_canonical_identities(references):
    with pytest.raises((TypeError, ValueError)):
        _prepare_reference_stationarity([_record()], references)


@pytest.mark.parametrize("field", ["values", "current", "jacobian", "derivatives"])
def test_invalid_runtime_magnitudes_leave_the_next_diagnostic_unchanged(field):
    record = _record()
    residual = _residual(record.value)
    adapter = _prepare_reference_stationarity([record], {TAU: 10 * ur.ns})
    valid = {
        "values": [record.value],
        "current": residual([record.value]),
        "jacobian": [[-np.exp(-1) / record.value], [0]],
        "derivatives": [1],
    }
    invalid = dict(valid)
    invalid[field] = [[True], [False]] if field == "jacobian" else [True]
    result = adapter.diagnose(residual, **invalid)
    assert result["physical_stationarity_status"] == "unavailable"
    assert result["physical_projected_gradient"] is None
    assert result["stationarity_evaluations"] == 0
    assert (
        adapter.diagnose(residual, **valid)["physical_stationarity_status"]
        == "not_satisfied"
    )


@pytest.mark.parametrize("invalid", ["outside_bounds", "data_quantity"])
def test_invalid_physical_point_or_observation_reference_is_unavailable(invalid):
    record = _record()
    adapter = _prepare_reference_stationarity([record], {TAU: 10 * ur.ns})
    result = adapter.diagnose(
        _residual(record.value),
        [-1e-8 if invalid == "outside_bounds" else record.value],
        [0.2, 0.1],
        [[1], [0]],
        [1],
        data_reference=ur.Quantity([1, 0.1], "s")
        if invalid == "data_quantity"
        else None,
    )
    assert result["physical_stationarity_status"] == "unavailable"
    assert result["stationarity_evaluations"] == 0


def test_callback_failure_counts_probes_and_missing_jacobian_stays_unavailable():
    record = _record()
    adapter = _prepare_reference_stationarity([record], {TAU: 10 * ur.ns})

    def failing(values):
        raise RuntimeError("reference probe failure")

    result = adapter.diagnose(failing, [record.value], [0.2, 0.1], [[0], [0]], [0])
    assert result["physical_stationarity_status"] == "unavailable"
    assert "reference probe failure" in result["physical_stationarity_reason"]
    assert result["stationarity_evaluations"] == 1
    missing = adapter.diagnose(failing, [record.value], [0.2, 0.1], None, [0])
    assert missing["physical_stationarity_reason"] == "missing_jacobian"
    assert missing["stationarity_evaluations"] == 0


@pytest.mark.parametrize(
    "value,reference,derivative", [(1e-8, 1e300, 1e-300), (1e-200, 1e-300, 1e100)]
)
def test_unrepresentable_normalized_derivatives_are_unavailable(
    value, reference, derivative
):
    record = _PreparedParameter(TAU, "tau_signal", value, (0, None), unit="s")
    adapter = _prepare_reference_stationarity([record], {TAU: reference * ur.s})
    result = adapter.diagnose(
        _residual(value), [value], [0.2, 0.1], [[1], [0]], [derivative]
    )
    assert result["physical_stationarity_status"] == "unavailable"
    assert "not representable" in result["physical_stationarity_reason"]
    assert result["stationarity_evaluations"] == 0


def test_unrepresentable_reference_coordinates_are_refused_before_evaluation():
    record = _PreparedParameter(TAU, "tau_signal", 1e-200, (0, None), unit="s")
    with pytest.raises(ValueError, match="representable"):
        _prepare_reference_stationarity([record], {TAU: 1e200 * ur.s})
    with pytest.raises(TypeError, match="prepared parameter"):
        _prepare_reference_stationarity([object()], {TAU: 10 * ur.ns})


@pytest.mark.parametrize(
    "output",
    [
        np.array([np.nan, 0.1]),
        np.ones((2, 1)),
        np.ma.array([1, 0.1], mask=[False, True]),
        np.array([1, 0.1]) * ur.s,
    ],
)
def test_invalid_callback_vectors_are_unavailable_without_modifying_input(output):
    record = _record()
    adapter = _prepare_reference_stationarity([record], {TAU: 10 * ur.ns})
    values = np.array([record.value])
    result = adapter.diagnose(lambda trial: output, values, [0.2, 0.1], [[0], [0]], [0])
    assert result["physical_stationarity_status"] == "unavailable"
    assert result["stationarity_evaluations"] == 1
    np.testing.assert_array_equal(values, [record.value])


def test_post_fit_diagnostic_preserves_estimator_results_and_covariance():
    time = np.array([0.3, 0.7, 1.2, 2, 3.5, 5, 7, 10, 15])[::-1]
    intensity = np.exp(-time / 5) + 1e-4 * np.sin(np.arange(time.size))
    mask = np.array([False, True, False, False, False, False, False, False, False])
    data = scp.NDDataset(intensity, coordset=[scp.Coord(time, units="ns")], mask=mask)

    def normalized(time, tau):
        return np.exp(-time / (10 * tau))

    fit = scp.Optimize._from_callable(
        normalized,
        {"tau": _ParamSpec("tau", 0.4, bounds=(0.01, None))},
        label="signal",
        bounds_mode="native",
    ).fit(data)
    before = deepcopy(fit.result.diagnostics)
    covariance = fit.result.covariance.copy()
    jacobian = fit.jacobian.copy()
    fitted = fit.predict().data.copy()
    tau = fit.fp["tau_signal"] * 1e-8
    record = _PreparedParameter(TAU, "tau_signal", tau, (1e-10, None), unit="s")

    def physical(values):
        return intensity[~mask] - np.exp(-(time[~mask] * 1e-9) / values[0])

    expected_jacobian = (
        -np.exp(-(time[~mask] * 1e-9) / tau) * (time[~mask] * 1e-9) / tau**2 * 1e-8
    )
    np.testing.assert_allclose(jacobian[:, 0], expected_jacobian, rtol=1e-5, atol=0)

    adapter = _prepare_reference_stationarity([record], {TAU: 10 * ur.ns})
    result = adapter.diagnose(
        physical,
        [tau],
        physical([tau]),
        jacobian,
        [1e-8],
        data_reference=np.ma.array(intensity, mask=mask),
    )
    assert result["physical_stationarity_status"] == "satisfied"
    legacy = _physical_stationarity(
        physical, [tau], [(1e-10, np.inf)], physical([tau]), jacobian, [1e-8]
    )
    assert legacy["physical_stationarity_status"] == "unavailable"
    assert fit.result.diagnostics == before
    np.testing.assert_array_equal(fit.result.covariance, covariance)
    np.testing.assert_array_equal(fit.jacobian, jacobian)
    np.testing.assert_array_equal(fit.predict().data, fitted)
    np.testing.assert_array_equal(data.mask, mask)
