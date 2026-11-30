"""Public log coordinates for profiled NNLS callbacks, without joint inference."""

from copy import deepcopy

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._optimize_model import _parameter_layout
from spectrochempy.analysis.curvefitting._optimize_model import fit_callable_model
from spectrochempy.analysis.curvefitting._parameter_coordinates import (
    _ParameterCoordinates,
)
from spectrochempy.analysis.curvefitting._prepared_parameter import _ParameterLayout
from tests.test_analysis.test_curvefitting.test_nd_projected_coordinates import (
    joint_reference,
)
from tests.test_analysis.test_curvefitting.test_nd_projected_coordinates import (
    profiled_derivative,
)
from tests.test_analysis.test_curvefitting.test_nd_projected_coordinates import (
    projected_problem,
)


def declarations(normalization=1):
    return {
        "tau": {
            "coordinate_transform": "log",
            "log_reference": 500 * scp.ur.ms,
            "normalization_scale": normalization,
        }
    }


@pytest.mark.parametrize("unit", ["s", "ms"])
@pytest.mark.parametrize("normalization", [0.25, 2])
@pytest.mark.parametrize("intensity", [1e-6, 1, 1e6])
def test_public_projection_matches_joint_fit_profile_derivative_and_private_hook(
    unit, normalization, intensity
):
    data, model, specs, space, valid, basis, derivative, factor = projected_problem(
        unit, normalization, intensity
    )
    before = deepcopy(specs)
    options = {"ftol": 1e-12, "xtol": 1e-12, "gtol": 1e-12}
    private, _ = fit_callable_model(
        data, model, specs, 300, True, options, parameter_coordinates=space
    )
    reference, scale = joint_reference(data, valid, basis, factor)
    fit = scp.Optimize(
        model=model,
        parameters=specs,
        linear_amplitudes=True,
        parameter_coordinates=declarations(normalization),
        solver_options=options,
        max_fun_calls=300,
    ).fit(data)
    result = fit.result
    tau = result.fitted_parameters["tau"].magnitude
    amplitudes = np.array(list(result.amplitudes.values()))
    np.testing.assert_allclose(tau / factor, reference.x[0], rtol=2e-6)
    np.testing.assert_allclose(amplitudes / scale, reference.x[1:], rtol=2e-6)
    expected = profiled_derivative(
        basis(tau)[valid.ravel()],
        derivative(tau)[valid.ravel()],
        data.data[valid],
        amplitudes,
    )
    np.testing.assert_allclose(
        fit.jacobian[:, 0] / (intensity / factor),
        expected / (intensity / factor),
        rtol=3e-5,
        atol=3e-8,
    )
    np.testing.assert_array_equal(fit.jacobian, private["jacobian"])
    np.testing.assert_array_equal(result.fitted.data, private["fitted"].data)
    assert result.amplitudes == private["amplitudes"]
    assert result.parameter_names == ("tau",)
    assert result.parameter_units == (scp.ur.Unit(unit),)
    assert result.component_names == ("decay", "background")
    assert result.covariance is None and result.stderr is None
    assert result.confidence_intervals is None
    assert result.diagnostics["covariance_reason"] == "profiled_amplitudes"
    assert result.diagnostics["jacobian_coordinates"] == "physical"
    assert result.diagnostics["n_nonlinear_parameters"] == 1
    assert result.diagnostics["n_linear_parameters"] == 2
    assert result.diagnostics["degrees_of_freedom"] == valid.sum() - 3
    assert result.parameters["linear_amplitudes"] is True
    assert (
        result.parameters["parameter_coordinates"]["tau"]["log_reference"]
        == 0.5 * factor
    )
    np.testing.assert_array_equal(result.fitted.mask, ~valid)
    np.testing.assert_array_equal(result.fitted.x.data, data.x.data)
    np.testing.assert_allclose(
        sum(c.data for c in result.components), result.fitted.data
    )
    assert result.fitted.units == data.units
    assert not fit.jacobian.flags.writeable
    assert specs == before


def test_projected_parameter_config_and_two_estimators_are_independent():
    data, model, specs, *_ = projected_problem()
    coords = declarations()
    options = {"ftol": 1e-12, "xtol": 1e-12, "gtol": 1e-12}
    first = scp.Optimize(
        model=model,
        parameters=specs,
        linear_amplitudes=True,
        parameter_coordinates=coords,
        solver_options=options,
    )
    second = scp.Optimize(
        model=model,
        parameters=specs,
        linear_amplitudes=True,
        parameter_coordinates=coords,
        solver_options=options,
    )
    specs["tau"]["value"] = 2 * scp.ur.s
    coords["tau"]["log_reference"] = 99 * scp.ur.s
    options["x_scale"] = 99
    first.fit(data)
    expected = first.result.amplitudes
    first.result.amplitudes["decay"] = 999
    first.result.parameters["parameter_coordinates"]["tau"]["log_reference"] = 999
    first.fit(data)
    second.fit(data)
    assert first.result.amplitudes == second.result.amplitudes == expected
    assert (
        first.result.parameters["parameter_coordinates"]["tau"]["initial_value"] == 0.35
    )
    assert (
        second.result.parameters["parameter_coordinates"]["tau"]["log_reference"] == 0.5
    )
    np.testing.assert_array_equal(first.jacobian, second.jacobian)


def test_mixed_linear_log_profiled_nonlinear_parameters():
    data, model, specs, *_ = projected_problem()
    specs["tilt"].update(fixed=False, bounds=(-0.3, 0.6), scale=0.1)
    physical = _parameter_layout(specs)
    space = _ParameterCoordinates(
        _ParameterLayout(physical.parameters, (0.1, 2)), ("lin", "log"), (None, 0.5)
    )
    private, _ = fit_callable_model(
        data, model, specs, 300, True, {}, parameter_coordinates=space
    )
    fit = scp.Optimize(
        model=model,
        parameters=specs,
        linear_amplitudes=True,
        parameter_coordinates=declarations(2),
        max_fun_calls=300,
    ).fit(data)
    assert fit.result.parameter_names == ("tilt", "tau")
    np.testing.assert_array_equal(fit.jacobian, private["jacobian"])
    assert fit.result.amplitudes == private["amplitudes"]
    assert fit.result.diagnostics["covariance_reason"] == "profiled_amplitudes"


def test_stable_active_projected_bound_retains_conservative_inference():
    data, model, specs, _, valid, basis, derivative, factor = projected_problem(
        second=-0.2
    )
    fit = scp.Optimize(
        model=model,
        parameters=specs,
        linear_amplitudes=True,
        parameter_coordinates=declarations(),
    ).fit(data)
    result = fit.result
    assert result.amplitudes["background"] == 0
    assert result.diagnostics["active_amplitude_bounds"] == ("background",)
    tau = result.fitted_parameters["tau"].magnitude
    expected = profiled_derivative(
        basis(tau)[valid.ravel()],
        derivative(tau)[valid.ravel()],
        data.data[valid],
        np.array(list(result.amplitudes.values())),
    )
    np.testing.assert_allclose(fit.jacobian[:, 0], expected, rtol=3e-5, atol=1e-7)
    assert result.covariance is None and result.stderr is None
    assert result.diagnostics["covariance_reason"] == "profiled_amplitudes"


def test_nonlinear_budget_and_active_parameter_bound_stay_physical():
    data, model, specs, *_ = projected_problem()
    specs["tau"]["bounds"] = (0.08, 0.5)
    exhausted = scp.Optimize(
        model=model,
        parameters=specs,
        linear_amplitudes=True,
        parameter_coordinates=declarations(),
        max_fun_calls=1,
    ).fit(data)
    assert not exhausted.result.diagnostics["success"]
    assert exhausted.result.diagnostics["ncalls"] == 1
    assert exhausted.result.diagnostics["covariance_reason"] == "profiled_amplitudes"
    fit = scp.Optimize(
        model=model,
        parameters=specs,
        linear_amplitudes=True,
        parameter_coordinates=declarations(),
    ).fit(data)
    assert fit.result.diagnostics["active_parameter_bounds"] == ("tau",)
    assert fit.result.fitted_parameters["tau"].magnitude == pytest.approx(0.5, rel=1e-6)
    assert fit.result.covariance is None


@pytest.mark.parametrize("target", ["decay", "background", "tilt"])
def test_projected_amplitudes_and_fixes_are_not_coordinate_targets(target):
    _, _, specs, *_ = projected_problem()

    def forbidden(*args, **kwargs):
        pytest.fail("callback invoked before invalid coordinate rejection")

    with pytest.raises(ValueError, match="independent free parameters"):
        scp.Optimize(
            model=forbidden,
            parameters=specs,
            linear_amplitudes=True,
            parameter_coordinates={
                target: {"coordinate_transform": "log", "log_reference": 1}
            },
        )


def test_projected_none_keeps_historical_route():
    data, model, specs, *_ = projected_problem()
    first = scp.Optimize(model=model, parameters=specs, linear_amplitudes=True).fit(
        data
    )
    second = scp.Optimize(
        model=model,
        parameters=specs,
        linear_amplitudes=True,
        parameter_coordinates=None,
    ).fit(data)
    np.testing.assert_array_equal(first.jacobian, second.jacobian)
    assert first.result.amplitudes == second.result.amplitudes
    assert "parameter_coordinates" not in first.result.parameters


def test_projection_without_nonlinear_parameters_still_needs_no_coordinates():
    data, model, specs, *_ = projected_problem()
    specs["tau"]["fixed"] = True
    fit = scp.Optimize(model=model, parameters=specs, linear_amplitudes=True).fit(data)
    assert fit.result.parameter_names == () and fit.jacobian is None
    assert fit.result.diagnostics["n_nonlinear_parameters"] == 0
    assert fit.result.diagnostics["covariance_reason"] == "profiled_amplitudes"
    with pytest.raises(ValueError, match="independent free parameters"):
        scp.Optimize(
            model=model,
            parameters=specs,
            linear_amplitudes=True,
            parameter_coordinates=declarations(),
        )


def test_projection_still_requires_named_components():
    data, original, specs, *_ = projected_problem()

    def unlabelled(template, tilt, tau):
        return original(template, tilt, tau)["decay"]

    fit = scp.Optimize(
        model=unlabelled,
        parameters=specs,
        linear_amplitudes=True,
        parameter_coordinates=declarations(),
    )
    with pytest.raises(ValueError, match="mapping of named components"):
        fit.fit(data)


@pytest.mark.parametrize("value", [0.08, 3])
def test_projected_log_starts_on_bound_rejected_before_callback(value):
    _, _, specs, *_ = projected_problem()
    specs["tau"]["value"] = value * scp.ur.s

    def forbidden(*a, **k):
        pytest.fail("invalid starts must not evaluate model")

    with pytest.raises(ValueError, match="strictly interior"):
        scp.Optimize(
            model=forbidden,
            parameters=specs,
            linear_amplitudes=True,
            parameter_coordinates=declarations(),
        )


@pytest.mark.parametrize("case", ["duplicate", "zero"])
def test_degenerate_projected_components_do_not_create_uncertainties(case):
    data, original, specs, *_ = projected_problem()

    def model(template, tilt, tau):
        part = original(template, tilt, tau)["decay"]
        if case == "zero":
            return {"unsupported": np.zeros_like(part)}
        return {"first": part, "duplicate": part.copy()}

    fit = scp.Optimize(
        model=model,
        parameters=specs,
        linear_amplitudes=True,
        parameter_coordinates=declarations(),
    ).fit(data)
    assert fit.result.covariance is None and fit.result.stderr is None
    assert fit.result.confidence_intervals is None
    assert fit.result.diagnostics["covariance_reason"] == "profiled_amplitudes"
    assert fit.result.diagnostics["n_linear_parameters"] == (1 if case == "zero" else 2)
    if case == "zero":
        assert fit.result.amplitudes == {"unsupported": 0}
        assert fit.result.diagnostics["active_amplitude_bounds"] == ("unsupported",)
