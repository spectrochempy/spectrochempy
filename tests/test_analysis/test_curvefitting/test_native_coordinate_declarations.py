"""Private declaration lowering preserves canonical native profile bindings."""

import numpy as np
import pytest
from pint import UnitRegistry

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._centered_coordinates import _magnitude
from spectrochempy.analysis.curvefitting._optimize_profiles import (
    _prepare_native_coordinates,
)
from spectrochempy.analysis.curvefitting._optimize_profiles import fit_profiles
from tests.test_analysis.test_curvefitting.test_native_origin_precision import (
    origin_problem,
)
from tests.test_analysis.test_curvefitting.test_native_profile_coordinates import flat
from tests.test_analysis.test_curvefitting.test_native_profile_coordinates import (
    kinetic_problem,
)


@pytest.mark.parametrize("unit", ["s", "ms"])
@pytest.mark.parametrize("intensity_unit", ["V", "mV"])
@pytest.mark.parametrize("normalization", [0.25, 2])
def test_preconverted_time_and_intensity_match_qualified_private_space(
    unit, intensity_unit, normalization
):
    source, specs, shared, expected, *_ = kinetic_problem(
        unit, intensity_unit, normalization
    )
    names = expected.layout.free_names
    space = _prepare_native_coordinates(
        source,
        specs,
        shared,
        {
            names[0]: {
                "coordinate_transform": "log",
                "log_reference": 500 * scp.ur.ms,
                "normalization_scale": normalization,
            },
            names[1]: {"normalization_scale": 0.4 * scp.ur.V},
        },
    )
    assert space.layout.parameters == expected.layout.parameters
    assert space.transforms == expected.transforms
    assert space.references == expected.references
    assert space.origins == expected.origins
    np.testing.assert_array_equal(space.initial, expected.initial)
    np.testing.assert_array_equal(space.bounds, expected.bounds)
    actual, _ = fit_profiles(source, specs, 400, shared, parameter_coordinates=space)
    qualified, _ = fit_profiles(
        source, specs, 400, shared, parameter_coordinates=expected
    )
    np.testing.assert_array_equal(actual["values"], qualified["values"])
    np.testing.assert_array_equal(actual["jacobian"], qualified["jacobian"])
    np.testing.assert_array_equal(actual["covariance"], qualified["covariance"])


@pytest.mark.parametrize("unit", ["Hz", "kHz"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("model", ["gaussian", "lorentzian", "voigt", "pseudovoigt"])
def test_origin_and_default_normalization_use_the_canonical_center_unit(
    unit, shared, model
):
    source, specs, definitions, layout, factor = origin_problem(
        unit=unit, shared=shared, model=model, widths=(2, 0.25)
    )
    name = layout.free_names[0]
    space = _prepare_native_coordinates(
        source, specs, definitions, {name: {"origin": 1000 * scp.ur.mHz}}
    )
    assert space.layout.parameters == layout.parameters
    assert space.transforms == ("lin",)
    np.testing.assert_allclose(
        space.origins,
        (np.longdouble(1) * factor,),
        rtol=2 * np.finfo(float).eps,
        atol=0,
    )
    expected_width = np.longdouble(0.25 if shared else 2) * factor
    assert space.layout.free_scales == (expected_width,)
    restored = space.to_physical(space.initial)
    np.testing.assert_array_equal(restored, layout.free_values)


@pytest.mark.parametrize(
    "declaration",
    [
        {},
        {"coordinate_transform": "log", "log_reference": 1},
        {"origin": None},
        {"origin": True},
        {"origin": 1 * scp.ur.s},
    ],
)
def test_native_centers_need_valid_explicit_linear_origins(declaration):
    source, specs, shared, layout, _ = origin_problem()
    with pytest.raises(ValueError):
        _prepare_native_coordinates(
            source, specs, shared, {layout.free_names[0]: declaration}
        )


def test_far_origins_are_rejected_by_existing_physical_precision_criterion():
    source, specs, shared, layout, _ = origin_problem()
    with pytest.raises(ValueError, match="loses anchor offsets"):
        _prepare_native_coordinates(
            source,
            specs,
            shared,
            {layout.free_names[0]: {"origin": np.longdouble(2**53)}},
        )


def test_origin_remains_unsupported_for_noncenter_parameters():
    source, specs, shared, expected, *_ = kinetic_problem()
    with pytest.raises(ValueError, match="Only free native centers"):
        _prepare_native_coordinates(
            source, specs, shared, {expected.layout.free_names[0]: {"origin": 0}}
        )


@pytest.mark.parametrize("foreign", [False, True])
def test_integer_quantity_origin_keeps_precision_before_unit_conversion(foreign):
    value = 2**53 + 1
    if np.finfo(np.longdouble).nmant <= 52:
        with pytest.raises(ValueError, match="loses precision"):
            _magnitude(value)
        return
    source, specs, shared, layout, _ = origin_problem(
        str(value), (None, None), unit="kHz"
    )
    registry = UnitRegistry() if foreign else scp.ur
    coords = _prepare_native_coordinates(
        source,
        specs,
        shared,
        {layout.free_names[0]: {"origin": registry.Quantity(value, "Hz")}},
    )
    assert coords.origins == layout.free_values


def test_unitless_native_origin_accepts_dimensionless_quantity():
    source = scp.NDDataset(
        np.ones((3, 4)), coordset=[scp.Coord([0, 1, 2]), scp.Coord([-1, 0, 1, 2])]
    )
    specs = [
        {
            "height": {"value": 1, "fixed": True},
            "axes": {
                "x": {
                    "model": "gaussian",
                    "center": {"value": 0.1, "bounds": (-2, 2)},
                    "width": {"value": 1, "fixed": True},
                },
                "y": {"model": flat, "parameters": {}},
            },
        }
    ]
    coords = _prepare_native_coordinates(
        source,
        specs,
        None,
        {
            "peaks[0].axes['x'].parameters['center']": {
                "origin": scp.ur.Quantity(0, "dimensionless")
            }
        },
    )
    assert coords.origins == (0,)
