"""Qualification candidates for unit-stable coordinates, without engine policy changes."""

import numpy as np
import pytest
from scipy.optimize import brentq

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._callable_units import _bind_callable_units
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._parameter_coordinates import (
    _ParameterCoordinates,
)
from spectrochempy.analysis.curvefitting._parameter_units import _bind_parameter_units
from spectrochempy.analysis.curvefitting._prepared_parameter import _ParameterLayout
from spectrochempy.analysis.curvefitting._prepared_parameter import _PreparedParameter
from spectrochempy.analysis.curvefitting._stationarity import _physical_stationarity
from spectrochempy.core.units import ur

TAU = ("components", "signal", "tau")


def _time_magnitude(seconds, unit):
    return float((seconds * ur.s).to(unit).magnitude)


def _decay_diagnostic(unit, *, reference_seconds=None, probe=False):
    tau = _time_magnitude(1e-8, unit)
    scale = 1 if reference_seconds is None else _time_magnitude(reference_seconds, unit)
    value = tau / scale

    def residual(values):
        return np.array([np.exp(-values[0] * scale / tau) - 0.2, 0.1])

    jacobian = np.array([[-np.exp(-1) * scale / tau], [0.0]])
    return _physical_stationarity(
        residual,
        [value],
        [(0, np.inf)],
        residual([value]),
        jacobian,
        [0.0 if probe else 1.0],
    )


def test_historical_one_sided_probes_depend_on_backend_unit():
    """The same physical point can lose diagnostic availability, not stationarity."""
    seconds = _decay_diagnostic("s")
    assert seconds["physical_stationarity_status"] == "unavailable"
    assert "Unresolved physical derivative" in seconds["physical_stationarity_reason"]
    assert seconds["physical_projected_gradient"] is None
    assert seconds["stationarity_evaluations"] > 0
    expected = (np.exp(-1) - 0.2) / np.hypot(np.exp(-1) - 0.2, 0.1)
    for unit in ("ms", "ns"):
        diagnostics = _decay_diagnostic(unit)
        assert diagnostics["physical_stationarity_status"] == "not_satisfied"
        assert diagnostics["physical_projected_gradient"] == pytest.approx(expected)
        assert diagnostics["stationarity_evaluations"] == 0


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
@pytest.mark.parametrize("probe", [False, True])
def test_explicit_physical_reference_candidate_preserves_diagnostic(unit, probe):
    """Evaluate the unchanged diagnostic in p/reference for this candidate only."""
    diagnostics = _decay_diagnostic(unit, reference_seconds=1e-8, probe=probe)
    expected = (np.exp(-1) - 0.2) / np.hypot(np.exp(-1) - 0.2, 0.1)
    assert diagnostics["physical_stationarity_status"] == "not_satisfied"
    assert diagnostics["physical_projected_gradient"] == pytest.approx(expected)
    assert diagnostics["physical_stationarity_reason"] is None
    assert (diagnostics["stationarity_evaluations"] > 0) == probe


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
def test_positive_reference_alone_does_not_qualify_numerical_policy(unit):
    diagnostics = _decay_diagnostic(unit, reference_seconds=1.0)
    assert diagnostics["physical_stationarity_status"] == "unavailable"
    assert (
        "Unresolved physical derivative" in diagnostics["physical_stationarity_reason"]
    )


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
def test_m2_solver_conditioning_alone_preserves_physical_probe_unit_dependence(unit):
    tau = _time_magnitude(1e-8, unit)
    record = _PreparedParameter(TAU, "tau_signal", tau, (0, None), unit=unit)
    coordinates = _ParameterCoordinates(_ParameterLayout((record,), (tau,)))
    value = coordinates.to_physical(coordinates.initial)
    derivatives = coordinates.derivatives(coordinates.initial)

    def residual(values):
        return np.array([np.exp(-values[0] / tau) - 0.2, 0.1])

    solver_jacobian = np.array([[-np.exp(-1) / tau], [0.0]]) * derivatives
    diagnostics = _physical_stationarity(
        residual,
        value,
        [(0, np.inf)],
        residual(value),
        solver_jacobian,
        derivatives,
    )
    assert (
        diagnostics["physical_stationarity_status"]
        == _decay_diagnostic(unit)["physical_stationarity_status"]
    )
    np.testing.assert_allclose(coordinates.initial, [1])


def _decay(time, tau):
    return np.exp(-time / tau)


@pytest.mark.parametrize("declared_unit", ["s", "ns"])
@pytest.mark.parametrize("backend_unit", ["s", "ms"])
@pytest.mark.parametrize("observation_unit", ["dimensionless", "percent"])
def test_reference_candidate_fit_covariance_and_common_parity(
    declared_unit, backend_unit, observation_unit
):
    """Manual candidate preparation qualifies the native engine, not a public route."""
    declaration = _PreparedParameter(
        TAU,
        "tau_signal",
        _time_magnitude(1e-8, declared_unit),
        (_time_magnitude(1e-9, declared_unit), _time_magnitude(1e-7, declared_unit)),
        unit=declared_unit,
    )
    binding = _bind_parameter_units([declaration], {TAU: backend_unit})
    reference = _time_magnitude(1e-8, backend_unit)
    coordinates = _ParameterCoordinates(
        _ParameterLayout(binding.backend_layout.parameters, (reference,))
    )
    callable_binding = _bind_callable_units(
        _decay,
        input_units={"time": "s", "tau": "s"},
        output_unit="dimensionless",
        parameter_units={"tau": backend_unit},
        coordinate_unit="ns",
        observation_unit="dimensionless",
    )

    def normalized(time, tau):
        return callable_binding(time, coordinates.to_physical([tau])[0])

    time = np.array([3, 5, 9, 14, 20, 28, 38, 51, 65], dtype=float)[::-1]
    intensity = np.exp(-time / 20) + 0.001 * np.sin(np.arange(time.size))
    mask = np.array([False, True, False, False, False, False, False, False, False])
    output_scale = float((1 * ur.dimensionless).to(observation_unit).magnitude)
    supplied = scp.NDDataset(
        intensity * output_scale,
        coordset=[scp.Coord(time, units="ns")],
        units=observation_unit,
        mask=mask,
    )
    data = supplied.to("dimensionless")
    initial = float(coordinates.initial[0])
    low, high = map(float, coordinates.bounds[0])
    spec = {"tau": _ParamSpec("tau", initial, bounds=(low, high))}
    fit = scp.Optimize._from_callable(
        normalized, spec, label="signal", bounds_mode="native", method="least_squares"
    ).fit(data)
    value = fit.fp["tau_signal"]
    backend_value = coordinates.to_physical([value])
    declared_value = binding.to_declared(backend_value)[0]
    seconds = float((declared_value * ur(declared_unit)).to("s").magnitude)
    time_seconds = time[~mask] * 1e-9

    def analytic_gradient(tau):
        fitted = np.exp(-time_seconds / tau)
        return (fitted - intensity[~mask]) @ (fitted * time_seconds / tau**2)

    expected_seconds = brentq(analytic_gradient, 1e-8, 3e-8, xtol=1e-20)
    assert seconds == pytest.approx(expected_seconds, rel=1e-8, abs=0)
    fitted = np.exp(-time / (seconds * 1e9))
    np.testing.assert_allclose(
        fit.predict().data.ravel()[~mask], fitted[~mask], rtol=1e-9
    )
    residual = intensity[~mask] - fitted[~mask]
    jacobian_seconds = fitted[~mask] * (time[~mask] * 1e-9) / seconds**2
    expected_variance = (
        (residual @ residual)
        / (residual.size - 1)
        / (jacobian_seconds @ jacobian_seconds)
    )
    physical_covariance = coordinates.physical_covariance(
        fit.result.covariance, [value]
    )
    covariance = binding.declared_covariance(physical_covariance)[0, 0]
    seconds_per_unit = float((1 * ur(declared_unit)).to("s").magnitude)
    assert covariance * seconds_per_unit**2 == pytest.approx(
        expected_variance, rel=1e-5, abs=0
    )
    assert fit.result.diagnostics["physical_stationarity_status"] == "satisfied"
    assert fit.result.diagnostics["termination_policy"] == "step"
    common = scp.Optimize(
        script="",
        usermodels={"decay": normalized},
        amplitude_mode="area",
        bounds_mode="native",
    )
    common.script = f"""
COMMON:
$ tau: {initial!r}, {low!r}, {high!r}
MODEL: signal
shape: decay
> tau: tau
"""
    common.fit(data)
    np.testing.assert_allclose(common.predict().data, fit.predict().data, rtol=1e-10)
    np.testing.assert_allclose(
        common.result.covariance, fit.result.covariance, rtol=1e-8
    )
    assert common.result.diagnostics["physical_stationarity_status"] == "satisfied"
    np.testing.assert_array_equal(supplied.mask, mask)
    np.testing.assert_array_equal(supplied.data, intensity * output_scale)
    assert declaration.value == _time_magnitude(1e-8, declared_unit)
