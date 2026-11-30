"""Public native coordinates reuse qualified physical fits and copied inputs."""

from copy import deepcopy

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis.curvefitting import _optimize_profiles as backend
from tests.test_analysis.test_curvefitting.test_native_origin_precision import (
    origin_problem,
)
from tests.test_analysis.test_curvefitting.test_native_profile_coordinates import (
    assert_center_inference,
)
from tests.test_analysis.test_curvefitting.test_native_profile_coordinates import (
    center_problem,
)
from tests.test_analysis.test_curvefitting.test_native_profile_coordinates import (
    kinetic_problem,
)


@pytest.mark.parametrize("unit", ["s", "ms"])
@pytest.mark.parametrize("intensity", ["V", "mV"])
def test_shared_log_time_and_background_match_private_fit(unit, intensity):
    source, specs, shared, expected, *_ = kinetic_problem(unit, intensity)
    names = expected.layout.free_names
    coordinates = {
        names[0]: {"coordinate_transform": "log", "log_reference": 500 * scp.ur.ms},
        names[1]: {"normalization_scale": 400 * scp.ur.mV},
    }
    fit = scp.Optimize(
        peaks=specs, shared_parameters=shared, parameter_coordinates=coordinates
    ).fit(source)
    private, _ = backend.fit_profiles(
        source, specs, 2000, shared, parameter_coordinates=expected
    )
    np.testing.assert_array_equal(fit.jacobian, private["jacobian"])
    np.testing.assert_array_equal(fit.result.covariance, private["covariance"])
    np.testing.assert_array_equal(fit.result.fitted.data, private["fitted"].data)
    assert fit.result.parameter_names == names
    assert fit.result.diagnostics["jacobian_coordinates"] == "physical"
    assert (
        fit.result.parameters["parameter_coordinates"][names[0]]["log_reference"]
        == expected.references[0]
    )
    np.testing.assert_array_equal(
        fit.result.fitted.mask, source.mask | ~np.isfinite(source.data)
    )


@pytest.mark.parametrize("unit", ["Hz", "kHz"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("model", ["gaussian", "lorentzian", "voigt", "pseudovoigt"])
def test_native_centers_use_explicit_converted_origins(unit, shared, model):
    source, specs, definitions, layout, _ = origin_problem(
        unit=unit, shared=shared, model=model
    )
    for axis in specs[0]["axes"].values():
        if "width" in axis:
            axis["width"]["value"] = float(axis["width"]["value"])
    name = layout.free_names[0]
    declarations = {name: {"origin": 0 * scp.ur.Hz}}
    private_space = backend._prepare_native_coordinates(
        source, specs, definitions, declarations
    )
    private, _ = backend.fit_profiles(
        source, specs, 2000, definitions, parameter_coordinates=private_space
    )
    fit = scp.Optimize(
        peaks=specs, shared_parameters=definitions, parameter_coordinates=declarations
    ).fit(source)
    np.testing.assert_array_equal(fit.jacobian, private["jacobian"])
    np.testing.assert_array_equal(fit.result.covariance, private["covariance"])
    assert fit.result.parameters["parameter_coordinates"][name]["origin"] == 0
    assert fit.result.parameter_names == (name,)


def test_snapshots_two_estimators_and_refit_are_independent():
    source, specs, shared, layout, _ = origin_problem(shared=True)
    name = layout.free_names[0]
    declarations = {name: {"origin": 0}}
    before = deepcopy((specs, shared, declarations))
    first = scp.Optimize(
        peaks=specs, shared_parameters=shared, parameter_coordinates=declarations
    )
    second = scp.Optimize(
        peaks=specs, shared_parameters=shared, parameter_coordinates=declarations
    )
    shared["position"]["value"] = 3
    declarations[name]["origin"] = 2**80
    first.fit(source)
    expected = first.result.fitted.data.copy()
    first.result.parameters["parameter_coordinates"][name]["origin"] = 2**80
    first.fit(source)
    second.fit(source)
    np.testing.assert_array_equal(first.result.fitted.data, expected)
    np.testing.assert_array_equal(second.result.fitted.data, expected)
    assert (
        first.result.parameters["parameter_coordinates"][name]["initial_value"]
        == before[1]["position"]["value"]
    )


@pytest.mark.parametrize(
    "declaration",
    [
        {},
        [],
        {"unknown": {}},
        {"origin": None},
        {"origin": 2**80},
        {"coordinate_transform": "log", "log_reference": 1},
        {"origin": 1 * scp.ur.s},
    ],
)
def test_invalid_native_declarations_fail_before_evaluation(declaration, monkeypatch):
    source, specs, shared, layout, _ = origin_problem()
    coordinates = (
        declaration if declaration in ({}, []) else {layout.free_names[0]: declaration}
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid coordinates reached evaluation")

    monkeypatch.setattr(backend, "evaluate_profiles", forbidden)
    monkeypatch.setattr(backend, "least_squares", forbidden)
    with pytest.raises(ValueError):
        scp.Optimize(
            peaks=specs, shared_parameters=shared, parameter_coordinates=coordinates
        ).fit(source)


def test_inclusive_starts_remain_legacy_only():
    source, specs, shared, layout, _ = origin_problem("-4")
    with pytest.raises(ValueError, match="strictly interior"):
        scp.Optimize(
            peaks=specs,
            shared_parameters=shared,
            parameter_coordinates={layout.free_names[0]: {"origin": -4}},
        ).fit(source)
    legacy = scp.Optimize(peaks=specs, shared_parameters=shared).fit(source)
    explicit_none = scp.Optimize(
        peaks=specs, shared_parameters=shared, parameter_coordinates=None
    ).fit(source)
    np.testing.assert_array_equal(legacy.jacobian, explicit_none.jacobian)
    assert "parameter_coordinates" not in legacy.result.parameters


@pytest.mark.parametrize("ndim", [2, 3, 4])
def test_general_native_route_in_multiple_dimensions(ndim):
    coords = [
        scp.Coord.linspace(-2, 2, n, rounding=False) for n in [3] * (ndim - 1) + [15]
    ]
    grid = scp.zeros(tuple(c.size for c in coords), coordset=coords, units="V")
    axes = {
        dim: {"model": "gaussian", "parameters": {"center": 0, "width": 1}}
        for dim in grid.dims
    }
    source = scp.simulate_peaks(grid, [{"height": 1.5, "axes": axes}])
    source += scp.normal(scale=0.001, size=source.shape, seed=42, units="V")
    for axis in axes.values():
        axis["parameters"] = {
            name: {"value": value, "fixed": True}
            for name, value in axis["parameters"].items()
        }
    spec = [{"height": {"value": 0.7, "bounds": (0.1, 4)}, "axes": axes}]
    fit = scp.Optimize(
        peaks=spec,
        parameter_coordinates={
            "peaks[0].height": {
                "coordinate_transform": "log",
                "log_reference": 1 * scp.ur.V,
            }
        },
    ).fit(source)
    valid = ~source.mask & np.isfinite(source.data)
    basis = scp.simulate_peaks(
        grid,
        [
            {
                "height": 1,
                "axes": {
                    dim: {"model": "gaussian", "center": 0, "width": 1}
                    for dim in grid.dims
                },
            }
        ],
    ).data[valid]
    expected = np.dot(basis, source.data[valid]) / np.dot(basis, basis)
    assert fit.result.peaks[0]["height"] == pytest.approx(expected, rel=1e-7)
    np.testing.assert_allclose(fit.jacobian[:, 0], -basis, rtol=3e-6, atol=1e-10)


def test_historical_analytic_peak_route_is_not_silently_replaced():
    peaks = [
        {
            "height": 1,
            "axes": {
                dim: {"model": "gaussian", "center": 0, "width": 1}
                for dim in ("x", "y")
            },
        }
    ]
    with pytest.raises(ValueError, match="general profiles"):
        scp.Optimize(peaks=peaks, parameter_coordinates={"peaks[0].height": {}})


@pytest.mark.parametrize("origin", [0, 2**53])
@pytest.mark.parametrize("shared_center", [False, True])
@pytest.mark.parametrize("normalization", [0.5, 2])
def test_large_center_log_width_and_physical_covariance(
    origin, shared_center, normalization
):
    source, specs, shared, qualified, _ = center_problem(
        origin, shared_center, normalization=normalization
    )
    names = qualified.layout.free_names
    declarations = {
        names[0]: {"normalization_scale": 1 * scp.ur.V},
        names[1]: {
            "origin": origin - 2,
            "normalization_scale": normalization * scp.ur.Hz,
        },
        names[2]: {
            "coordinate_transform": "log",
            "log_reference": 2 * scp.ur.Hz,
            "normalization_scale": 0.5,
        },
    }
    fit = scp.Optimize(
        peaks=specs,
        shared_parameters=shared,
        parameter_coordinates=declarations,
        max_fun_calls=500,
    ).fit(source)
    assert_center_inference(source, fit._nd_fit, shared_center)
    expected, _ = backend.fit_profiles(
        source, specs, 500, shared, parameter_coordinates=qualified
    )
    np.testing.assert_array_equal(fit.jacobian, expected["jacobian"])
    np.testing.assert_array_equal(fit.result.covariance, expected["covariance"])


@pytest.mark.parametrize("name", ["unknown", "peaks[0].height"])
def test_unknown_and_fixed_targets_fail_before_evaluation(name, monkeypatch):
    source, specs, shared, _, _ = origin_problem()

    def forbidden(*args, **kwargs):
        pytest.fail("Invalid target reached evaluation")

    monkeypatch.setattr(backend, "evaluate_profiles", forbidden)
    with pytest.raises(ValueError, match="independent free"):
        scp.Optimize(
            peaks=specs, shared_parameters=shared, parameter_coordinates={name: {}}
        ).fit(source)
