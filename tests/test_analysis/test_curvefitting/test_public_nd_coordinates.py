"""User-facing ND coordinates, physical inference and configuration isolation."""

from copy import deepcopy

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._coordinate_declarations import (
    _prepare_callback_coordinates,
)
from spectrochempy.analysis.curvefitting._optimize_model import _parameter_layout
from spectrochempy.analysis.curvefitting._optimize_model import fit_callable_model
from spectrochempy.analysis.curvefitting._parameter_coordinates import (
    _ParameterCoordinates,
)
from spectrochempy.analysis.curvefitting._prepared_parameter import _ParameterLayout


@pytest.fixture
def problem():
    x = scp.Coord.linspace(1, -1, 17, rounding=False)
    y = scp.Coord(
        [-0.6, -0.59, -0.3, -0.05, 0.0, 0.1, 0.3, 0.6, 0.65, 0.8, 0.9, 1.0, 1.2],
        rounding=False,
    )
    xx, yy = np.meshgrid(x.data, y.data)
    data = scp.NDDataset(
        2 * xx - 0.3 * (yy + 1.2 * xx) + 0.2 + 0.01 * np.cos(3 * xx + 7 * yy),
        coordset=[y, x],
        units="V",
    )
    data[2:5, 1:8] = scp.MASKED
    data.data[0, 0] = np.nan

    def callback(template, gain, tilt, floor):
        tx, ty = template.x.data[None, :], template.y.data[:, None]
        return gain * tx + tilt * (ty + 1.2 * tx) + floor

    parameters = {
        "gain": {"value": 0.3, "unit": "V", "bounds": (0.001, 10), "scale": 0.5},
        "floor": {"value": 0.2, "unit": "V", "fixed": True},
        "tilt": {"value": -0.1, "unit": "V", "bounds": (-2, 2)},
    }
    declarations = {"gain": {"coordinate_transform": "log", "log_reference": 0.5}}
    return data, callback, parameters, declarations


@pytest.mark.parametrize("unit", ["V", "mV"])
@pytest.mark.parametrize("normalization", [0.25, 2])
@pytest.mark.parametrize("reference", [0.3, 0.5, 100])
def test_public_fit_units_solution_and_correlated_covariance(
    problem, unit, normalization, reference
):
    data, callback, parameters, declarations = problem
    factor = scp.ur.Quantity(1, "V").to(unit).magnitude
    for spec in parameters.values():
        spec["value"] *= scp.ur.V
        spec["unit"] = unit
        if "bounds" in spec:
            spec["bounds"] = tuple(v * scp.ur.V for v in spec["bounds"])
        if "scale" in spec:
            spec["scale"] *= scp.ur.V
    declarations["gain"].update(
        log_reference=reference * scp.ur.V,
        normalization_scale=normalization * scp.ur.dimensionless,
    )

    def converted(template, gain, tilt, floor):
        return callback(template, gain / factor, tilt / factor, floor / factor)

    fit = scp.Optimize(
        model=converted,
        parameters=parameters,
        parameter_coordinates=declarations,
        solver_options={"ftol": 1e-12, "xtol": 1e-12, "gtol": 1e-12},
    ).fit(data)
    valid = ~data.mask & np.isfinite(data.data)
    xx, yy = np.meshgrid(data.x.data, data.y.data)
    design = np.column_stack((xx[valid], (yy + 1.2 * xx)[valid])) / factor
    observed = data.data[valid] - 0.2
    expected = np.linalg.lstsq(design, observed, rcond=None)[0]
    residual = observed - design @ expected
    covariance = (
        np.linalg.inv(design.T @ design) * (residual @ residual) / (valid.sum() - 2)
    )
    result = fit.result
    assert result.diagnostics["success"]
    assert result.parameter_names == ("gain", "tilt")
    np.testing.assert_allclose(
        [result.fitted_parameters[n].magnitude for n in result.parameter_names],
        expected,
        rtol=1e-7,
    )
    np.testing.assert_allclose(fit.jacobian, -design, rtol=3e-6, atol=2e-8 / factor)
    np.testing.assert_allclose(result.covariance, covariance, rtol=5e-6)
    assert result.diagnostics["covariance_reason"] is None
    assert result.diagnostics["jacobian_coordinates"] == "physical"
    config = result.parameters["parameter_coordinates"]["gain"]
    assert config["log_reference"] == pytest.approx(reference * factor)
    assert config["normalization_scale"] == normalization
    np.testing.assert_array_equal(result.fitted.mask, ~valid)
    np.testing.assert_array_equal(result.fitted.x.data, data.x.data)
    assert result.fitted.units == data.units


def test_two_estimators_copies_refits_and_result_configuration(problem):
    data, callback, parameters, declarations = problem
    before = deepcopy((parameters, declarations))
    first = scp.Optimize(
        model=callback, parameters=parameters, parameter_coordinates=declarations
    )
    second = scp.Optimize(
        model=callback, parameters=parameters, parameter_coordinates=declarations
    )
    parameters["gain"]["value"] = 9
    declarations["gain"]["log_reference"] = 8
    first.fit(data)
    expected = first.result.fitted_parameters
    first.result.parameters["parameter_coordinates"]["gain"]["log_reference"] = 7
    first.fit(data)
    second.fit(data)
    assert first.result.fitted_parameters == expected == second.result.fitted_parameters
    assert (
        first.result.parameters["parameter_coordinates"]["gain"]["initial_value"]
        == before[0]["gain"]["value"]
    )
    assert (
        second.result.parameters["parameter_coordinates"]["gain"]["log_reference"]
        == 0.5
    )


def test_explicit_linear_parity_and_absent_option_preserve_historical_path(problem):
    data, callback, parameters, _ = problem
    legacy = scp.Optimize(model=callback, parameters=parameters).fit(data)
    explicit_none = scp.Optimize(
        model=callback, parameters=parameters, parameter_coordinates=None
    ).fit(data)
    linear = scp.Optimize(
        model=callback, parameters=parameters, parameter_coordinates={"gain": {}}
    ).fit(data)
    np.testing.assert_array_equal(legacy.jacobian, explicit_none.jacobian)
    assert "parameter_coordinates" not in legacy.result.parameters
    np.testing.assert_allclose(
        linear.result.covariance, legacy.result.covariance, rtol=2e-5
    )
    np.testing.assert_allclose(linear.predict().data, legacy.predict().data, rtol=2e-5)


@pytest.mark.parametrize(
    "declaration",
    [
        {},
        [],
        {"missing": {}},
        {"floor": {}},
        {"gain": 1},
        {"gain": {"coordinate_transform": "sqrt"}},
        {"gain": {"coordinate_transform": "log"}},
        {"gain": {"log_reference": 1}},
        {"gain": {"origin": 0}},
        {"gain": {"normalization_scale": 1}},
        *[
            {"gain": {"coordinate_transform": "log", "log_reference": v}}
            for v in [
                None,
                0,
                -1,
                True,
                np.nan,
                np.inf,
                1j,
                [1],
                scp.ur.Quantity(1, "s"),
                scp.ur.Quantity(1, "degC"),
            ]
        ],
        *[
            {
                "gain": {
                    "coordinate_transform": "log",
                    "log_reference": 1,
                    "normalization_scale": v,
                }
            }
            for v in [0, -1, True, np.nan, np.inf, scp.ur.Quantity(1, "V")]
        ],
    ],
)
def test_bad_declarations_rejected_before_callback(problem, declaration):
    _, _, parameters, _ = problem

    def forbidden(*args, **kwargs):
        pytest.fail("callback executed during configuration validation")

    with pytest.raises((ValueError, TypeError)):
        scp.Optimize(
            model=forbidden, parameters=parameters, parameter_coordinates=declaration
        )


@pytest.mark.parametrize(
    "name,bound", [("gain", 0.001), ("gain", 10), ("tilt", -2), ("tilt", 2)]
)
def test_all_free_starts_must_be_interior(problem, name, bound):
    _, callback, parameters, declarations = problem
    parameters[name]["value"] = bound
    with pytest.raises(ValueError, match="strictly interior"):
        scp.Optimize(
            model=callback, parameters=parameters, parameter_coordinates=declarations
        )


@pytest.mark.parametrize(
    "extra",
    [
        {"solver_options": {"x_scale": 1}},
        {"peaks": []},
        {"script": ""},
        {"bounds_mode": "native"},
    ],
)
def test_incompatible_callback_options(problem, extra):
    _, callback, parameters, declarations = problem
    with pytest.raises(ValueError):
        scp.Optimize(
            model=callback,
            parameters=parameters,
            parameter_coordinates=declarations,
            **extra,
        )


@pytest.mark.parametrize(
    "model",
    [
        None,
        "exponential_decay",
        scp.GaussianModel(area=1, fwhm=1, center=0, prefix="p_"),
    ],
)
def test_other_routes_reject_coordinates(model):
    with pytest.raises(ValueError, match="grid callback"):
        scp.Optimize(model=model, parameter_coordinates={"tau": {}})


def test_dimensionless_quantities_and_linear_units(problem):
    _, _, parameters, _ = problem
    parameters["gain"].pop("scale")
    declarations = {"gain": {"normalization_scale": 500 * scp.ur.mV}}
    space = _prepare_callback_coordinates(parameters, declarations)
    assert space.layout.free_scales[0] == 0.5
    parameters["gain"]["unit"] = None
    declarations["gain"] = {
        "coordinate_transform": "log",
        "log_reference": scp.ur.Quantity(50, "percent"),
    }
    assert _prepare_callback_coordinates(parameters, declarations).references[0] == 0.5


@pytest.mark.parametrize("option", ["autobase", "autoampl", "dry"])
def test_historical_grid_option_exclusions_preserved(problem, option):
    data, callback, parameters, declarations = problem
    fit = scp.Optimize(
        model=callback,
        parameters=parameters,
        parameter_coordinates=declarations,
        **{option: True},
    )
    with pytest.raises(ValueError, match="ND fitting requires"):
        fit.fit(data)


def test_warm_start_does_not_reuse_adjusted_parameters(problem):
    data, callback, parameters, declarations = problem
    fit = scp.Optimize(
        model=callback,
        parameters=parameters,
        parameter_coordinates=declarations,
        warm_start=True,
    ).fit(data)
    assert (
        fit.result.parameters["parameter_coordinates"]["gain"]["initial_value"] == 0.3
    )
    fit.fit(data)
    assert (
        fit.result.parameters["parameter_coordinates"]["gain"]["initial_value"] == 0.3
    )


def test_public_matches_prepared_private_hook(problem):
    data, callback, parameters, declarations = problem
    physical = _parameter_layout(parameters)
    space = _ParameterCoordinates(
        _ParameterLayout(physical.parameters, (1.0, physical.free_scales[1])),
        ("log", "lin"),
        (0.5, None),
    )
    private, _ = fit_callable_model(
        data, callback, parameters, 2000, False, {}, parameter_coordinates=space
    )
    public = scp.Optimize(
        model=callback, parameters=parameters, parameter_coordinates=declarations
    ).fit(data)
    np.testing.assert_array_equal(public.jacobian, private["jacobian"])
    np.testing.assert_array_equal(public.result.covariance, private["covariance"])
    np.testing.assert_array_equal(public.predict().data, private["fitted"].data)


@pytest.mark.parametrize(
    "entry",
    [
        {"coordinate_transform": "log", "log_reference": 1e-300 * scp.ur.yV},
        {"coordinate_transform": "log", "log_reference": 1e300 * scp.ur.YV},
        {
            "coordinate_transform": "log",
            "log_reference": 1,
            "normalization_scale": 1e-320,
        },
    ],
)
def test_coordinate_range_errors_are_not_silently_clipped(problem, entry):
    _, callback, parameters, _ = problem
    with pytest.raises(ValueError):
        scp.Optimize(
            model=callback, parameters=parameters, parameter_coordinates={"gain": entry}
        )
