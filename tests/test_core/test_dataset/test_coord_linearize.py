"""
Regression tests for Coord.linearize() linearity detection.

These tests cover the symmetric handling of ascending and descending axes,
and ensure that irregular or duplicated coordinates are never silently
rewritten into an artificial uniform grid.
"""

import warnings

import numpy as np
import pytest

from spectrochempy import NDDataset
from spectrochempy.core.dataset.coord import Coord

# ==============================================================================
# Regular axes: intentional linearization must be preserved
# ==============================================================================


class TestLinearizeRegularAxes:
    def test_strictly_increasing_regular_is_linear(self):
        values = np.linspace(0.0, 100.0, 51)
        c = Coord(values)
        assert c.linear
        np.testing.assert_allclose(c.data, values)

    def test_strictly_decreasing_regular_is_linear(self):
        values = np.linspace(100.0, 0.0, 51)
        c = Coord(values)
        assert c.linear
        np.testing.assert_allclose(c.data, values)

    @pytest.mark.parametrize("reverse", [False, True])
    def test_near_regular_within_tolerance_is_linear(self, reverse):
        # relative spacing deviation well below the linearization tolerance
        base = np.linspace(0.0, 10.0, 21)
        values = base.copy()
        values[5] += 0.0001  # ~0.02% spacing deviation
        if reverse:
            values = values[::-1].copy()
        c = Coord(values)
        assert c.linear

    def test_ascending_descending_equivalence_for_regular_axes(self):
        asc = Coord(np.arange(20) * 0.5)
        desc = Coord((np.arange(20) * 0.5)[::-1].copy())
        assert asc.linear == desc.linear

    def test_linearization_preserves_units_and_title(self):
        c = Coord(np.linspace(0, 10, 11), units="cm^-1", title="wavenumber")
        assert c.units is not None
        assert c.title == "wavenumber"
        assert c.linear


# ==============================================================================
# Irregular axes: values must be preserved exactly, never rewritten
# ==============================================================================


class TestLinearizeIrregularAxes:
    @pytest.mark.parametrize(
        "values",
        [
            np.array([0.0, 1.0, 3.0, 6.0, 10.0]),  # accelerating
            np.array([0.0, 4.0, 7.0, 9.0, 10.0]),  # decelerating
        ],
    )
    def test_irregular_increasing_not_linear(self, values):
        c = Coord(values)
        assert not c.linear
        np.testing.assert_allclose(c.data, values)

    @pytest.mark.parametrize(
        "values",
        [
            np.array([10.0, 9.0, 7.0, 4.0, 0.0]),
            np.array([10.0, 6.0, 3.0, 1.0, 0.0]),
        ],
    )
    def test_irregular_decreasing_not_linear(self, values):
        c = Coord(values)
        assert not c.linear
        np.testing.assert_allclose(c.data, values)

    @pytest.mark.parametrize(
        "values",
        [
            np.array([0.0, 1.0, 3.0, 6.0, 10.0]),
            np.array([0.0, 4.0, 7.0, 9.0, 10.0]),
        ],
    )
    def test_same_geometry_both_orientations(self, values):
        asc = Coord(values)
        desc = Coord(values[::-1].copy())
        assert asc.linear == desc.linear == False  # noqa: E712
        np.testing.assert_allclose(desc.data, values[::-1])

    def test_irregular_data_kept_at_full_precision(self):
        values = np.array([0.0, 0.1, 0.3001, 0.6002, 1.0002])
        c = Coord(values)
        assert not c.linear
        np.testing.assert_allclose(c._data.squeeze(), values)


# ==============================================================================
# Duplicates: must never be erased by an artificial linspace
# ==============================================================================


class TestLinearizeDuplicateValues:
    def test_adjacent_duplicate_increasing(self):
        values = np.array([0.0, 1.0, 1.0, 2.5, 4.0])
        c = Coord(values)
        assert not c.linear
        np.testing.assert_allclose(c._data.squeeze(), values)

    def test_adjacent_duplicate_decreasing(self):
        # historical bug: this axis was silently replaced by a uniform grid
        values = np.array([4.0, 2.5, 1.0, 1.0, 0.0])
        c = Coord(values)
        assert not c.linear
        np.testing.assert_allclose(c._data.squeeze(), values)

    @pytest.mark.parametrize("position", ["start", "middle", "end"])
    def test_duplicate_positions_decreasing(self, position):
        values = np.array([8.0, 6.0, 4.0, 2.0, 0.0])
        idx = {"start": 0, "middle": 2, "end": 3}[position]
        values[idx] = values[idx + 1]
        c = Coord(values)
        assert not c.linear
        np.testing.assert_allclose(c._data.squeeze(), values)

    def test_multiple_duplicates_decreasing(self):
        values = np.array([9.0, 9.0, 7.0, 5.0, 5.0, 2.0, 0.0, 0.0])
        c = Coord(values)
        assert not c.linear
        np.testing.assert_allclose(c._data.squeeze(), values)

    def test_duplicate_symmetry_between_orientations(self):
        asc_values = np.array([0.0, 1.0, 1.0, 3.0, 5.0])
        desc_values = asc_values[::-1].copy()
        asc = Coord(asc_values)
        desc = Coord(desc_values)
        assert asc.linear == desc.linear == False  # noqa: E712
        np.testing.assert_allclose(asc._data.squeeze(), asc_values)
        np.testing.assert_allclose(desc._data.squeeze(), desc_values)

    def test_fully_constant_axis_stays_constant(self):
        # intentional historical behavior: uniform detection keeps the axis
        # linear, and the values are unchanged anyway
        values = np.full(6, 5.0)
        c = Coord(values)
        np.testing.assert_allclose(c.data, values)


# ==============================================================================
# Non-finite values: no artificial linearization, no silent loss
# ==============================================================================


class TestLinearizeNonFiniteValues:
    @pytest.mark.parametrize(
        "values",
        [
            np.array([0.0, 1.0, np.nan, 3.0]),
            np.array([1.0, 2.0, 3.0, np.inf]),
            np.array([-np.inf, 1.0, 2.0, 3.0]),
        ],
    )
    def test_non_finite_values_are_never_linearized(self, values):
        c = Coord(values)
        assert not c.linear
        np.testing.assert_equal(c._data.squeeze(), values)

    def test_non_finite_symmetry_between_orientations(self):
        asc = Coord(np.array([1.0, 2.0, 3.0, np.inf]))
        desc = Coord(np.array([3.0, 2.0, 1.0, -np.inf]))
        assert not asc.linear
        assert not desc.linear


# ==============================================================================
# Integration: NDDataset construction preserves provided coordinates
# ==============================================================================


class TestNDDatasetDescendingDuplicateIntegration:
    def test_dataset_keeps_descending_duplicated_coordinates(self):
        # historical bug: this axis was replaced by a uniform grid at
        # dataset-construction time, before any processing could see it
        values = np.array([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 1.0, 0.0])
        ds = NDDataset(np.arange(len(values), dtype=float))
        ds.set_coordset(Coord(title="x", data=values))
        np.testing.assert_allclose(ds.x._data.squeeze(), values)
        np.testing.assert_allclose(ds.x.data, values)
        assert not ds.x.linear


@pytest.mark.parametrize("reverse", [False, True])
def test_default_linearization_tolerance_preserves_one_percent_spacing_change(reverse):
    values = np.array([0.0, 1.0, 2.01])
    if reverse:
        values = values[::-1]
    coord = Coord(values, rounding=False)

    assert coord._linearize_below == 0.1
    assert not coord.linear
    np.testing.assert_array_equal(coord.data, values)


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64, np.int64, np.float64])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("rounding", [False, True])
@pytest.mark.parametrize(
    "values, linear",
    [
        ([0, 1, 3, 10], False),
        ([0, 1, 2, 3], True),
        ([0, 1, 1, 3], False),
        ([0, 3, 1, 10], False),
    ],
)
def test_integer_coordinate_geometry(dtype, reverse, rounding, values, linear):
    values = np.array(values, dtype=dtype)
    if reverse:
        values = values[::-1]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        coord = Coord(values, units="s", rounding=rounding)
        np.testing.assert_array_equal(coord.data, values)
        assert coord.linear == linear
        expected_spacing = np.unique(np.diff(values.astype(float)))
        np.testing.assert_array_equal(
            np.sort(np.atleast_1d(coord.spacing.magnitude)), expected_spacing
        )
        np.testing.assert_array_equal(coord.to("ms").data, values * 1000.0)


@pytest.mark.parametrize("rounding", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_large_integer_values_are_not_rewritten_by_linearization(rounding, reverse):
    origin = 2**53
    values = origin + np.arange(-4, 7, dtype=np.int64)
    if reverse:
        values = values[::-1].copy()
    coord = Coord(values, dtype=np.int64, units="Hz", rounding=rounding)

    np.testing.assert_array_equal(coord._data, values, strict=True)
    np.testing.assert_array_equal(coord.data, values, strict=True)
    assert coord.linear
    assert np.sign(coord.spacing) == (-1 if reverse else 1)
    assert (coord._uniform_grid is not None) is not rounding
    np.testing.assert_array_equal(np.abs(np.diff(coord._data)), 1)
    assert abs(coord.spacing) == 1.0 * coord.units


@pytest.mark.parametrize("rounding", [False, True])
def test_large_integer_axis_native_roundtrip(tmp_path, rounding):
    origin = 2**53
    values = origin + np.arange(-4, 7, dtype=np.int64)
    dataset = NDDataset(
        np.ones(values.size),
        coordset=[Coord(values, dtype=np.int64, units="Hz", rounding=rounding)],
    )

    restored = NDDataset.load(dataset.write(tmp_path / "large-int.scp"))

    np.testing.assert_array_equal(restored.x._data, values, strict=True)
    np.testing.assert_array_equal(restored.x.data, values, strict=True)
    assert restored.x.linear
    assert restored.x.spacing == 1.0 * restored.x.units


@pytest.mark.parametrize("step", [3, 10005])
def test_uniform_integer_axis_with_large_step_stays_linear(step):
    values = 2**53 + step * np.arange(5, dtype=np.int64)
    coord = Coord(values, dtype=np.int64, rounding=False)

    np.testing.assert_array_equal(coord._data, values)
    assert coord.linear
    assert coord.spacing == step * 1.0


@pytest.mark.parametrize("rounding", [False, True])
def test_rounding_does_not_rewrite_uniform_integer_axis(rounding):
    origin = 2**53 + 1
    values = origin + 10010 * np.arange(3, dtype=np.int64)
    coord = Coord(values, dtype=np.int64, rounding=rounding)

    np.testing.assert_array_equal(coord._data, values)
    assert coord.linear


@pytest.mark.parametrize(
    "values",
    [
        np.array([0, 1000, 2001, 3001], dtype=np.int64),
        np.array([0, 10000, 20001, 30001], dtype=np.int64),
    ],
)
@pytest.mark.parametrize("rounding", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_approximately_uniform_integer_axis_keeps_values(values, rounding, reverse):
    if reverse:
        values = values[::-1].copy()
    coord = Coord(values, rounding=rounding)

    np.testing.assert_array_equal(coord.data, values, strict=True)
    assert not coord.linear
    assert coord._uniform_grid is None


@pytest.mark.parametrize("rounding", [False, True])
def test_large_unsigned_integer_values_are_preserved(rounding):
    values = np.uint64(2**53) + np.arange(5, dtype=np.uint64)
    coord = Coord(values, rounding=rounding)

    np.testing.assert_array_equal(coord._data, values, strict=True)
    np.testing.assert_array_equal(coord.data, values, strict=True)
    assert coord.linear


def test_non_uniform_unsigned_axis_is_not_linear():
    origin = np.uint64(2**53)
    values = origin + np.array([0, 10000, 20002], dtype=np.uint64)
    coord = Coord(values, rounding=False)

    np.testing.assert_array_equal(coord._data, values, strict=True)
    assert not coord.linear
    assert coord._uniform_grid is None


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (np.uint8, [0, 10, 21]),
        (np.uint16, [0, 1000, 2001]),
        (np.uint64, [0, 1000, 2001]),
    ],
)
def test_ordinary_non_uniform_unsigned_grid_uses_float_storage(dtype, values):
    coord = Coord(np.array(values, dtype=dtype), units="s")

    assert coord.dtype == np.dtype(float)
    expected = np.asarray(values, dtype=float)
    np.testing.assert_array_equal(coord._data, expected, strict=True)
    assert not coord.linear
    np.testing.assert_array_equal((coord - 1).data, expected - 1.0, strict=True)

    coord[1] = 1.5
    assert coord.data[1] == 1.5


def test_non_uniform_unsigned_float_storage_survives_reconstruction():
    expected = np.array([0.0, 1000.0, 2001.0])
    dataset = NDDataset(
        np.ones(3),
        coordset=[Coord(np.array([0, 1000, 2001], dtype=np.uint16), units="s")],
    )

    np.testing.assert_array_equal(dataset.x._data, expected, strict=True)
    assert not dataset.x.linear
    np.testing.assert_array_equal(dataset.x.to("s")._data, expected, strict=True)

    reassigned = Coord(np.array([0, 1000, 2001], dtype=np.uint16), units="s")
    reassigned.data = reassigned.data
    np.testing.assert_array_equal(reassigned._data, expected, strict=True)
    assert not reassigned.linear


@pytest.mark.parametrize(("units", "factor"), [("ms", 1000.0), ("min", 1 / 60)])
def test_non_uniform_unsigned_float_storage_survives_unit_conversion(units, factor):
    expected = np.array([0.0, 1000.0, 2001.0]) * factor
    converted = Coord(np.array([0, 1000, 2001], dtype=np.uint16), units="s").to(units)

    assert not converted.linear
    np.testing.assert_allclose(converted._data, expected, rtol=1e-15)

    inplace = Coord(np.array([0, 1000, 2001], dtype=np.uint16), units="s")
    inplace.ito(units)
    assert not inplace.linear
    np.testing.assert_allclose(inplace._data, expected, rtol=1e-15)


@pytest.mark.parametrize("rounding", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
def test_spectroscopy_conversion_reclassifies_integer_axis(rounding, inplace):
    coord = Coord([300, 400, 600], units="nm", rounding=rounding)
    if inplace:
        coord.ito("cm^-1")
    else:
        coord = coord.to("cm^-1")

    assert coord.linear
    assert coord.spacing.magnitude == pytest.approx(-25000 / 3, rel=1e-4)


@pytest.mark.parametrize(("units", "scale"), [("s", 1), ("ms", 1000)])
def test_conversion_keeps_fractionally_edited_integer_grid_irregular(units, scale):
    coord = Coord([0, 10001, 20002], units="s", rounding=False)
    coord[1] = 10001.25

    converted = coord.to(units)

    assert not converted.linear
    np.testing.assert_array_equal(
        converted.data, np.array([0, 10001.25, 20002]) * scale
    )
    np.testing.assert_array_equal(
        converted.spacing.magnitude, np.array([10000.75, 10001.25]) * scale
    )


def test_fractional_arithmetic_result_uses_historical_float_conversion_tolerance():
    coord = Coord([0, 1000, 2001, 3001], dtype=np.int64, units="s", rounding=False)

    converted = (coord / 3000).to("ms")

    assert converted.linear
    expected = np.linspace(0, 3001 / 3, 4)
    np.testing.assert_allclose(converted.data, expected)
    assert converted.spacing.magnitude == pytest.approx(expected[1])


@pytest.mark.parametrize("rounding", [False, True])
@pytest.mark.parametrize(("units", "scale"), [("s", 1), ("ms", 1000)])
def test_conversion_reclassifies_a_uniform_fractional_edit(rounding, units, scale):
    coord = Coord([0, 2, 4, 6], units="s", rounding=rounding)
    coord[:] = [0, 0.5, 1, 1.5]

    converted = coord.to(units)

    assert converted.linear
    assert converted.spacing.magnitude == 0.5 * scale
    dataset = NDDataset(np.ones(4), coordset=[converted])
    assert dataset.zf_size(size=6).shape == (6,)


@pytest.mark.parametrize("rounding", [False, True])
def test_affine_temperature_conversion_does_not_floor_floating_spacing(rounding):
    coord = Coord(2**52 + np.arange(3, 7), units="K", rounding=rounding)

    converted = coord.to("degF")

    if rounding:
        assert not converted.linear
    else:
        assert converted.linear
        assert converted.spacing.magnitude == pytest.approx(5 / 3)


@pytest.mark.parametrize("rounding", [False, True])
@pytest.mark.parametrize("dtype", [None, np.int64])
def test_constant_integer_axis_stays_linear_on_conversion(rounding, dtype):
    coord = Coord([3, 3, 3], units="s", rounding=rounding, dtype=dtype).to("ms")

    assert coord.linear
    assert coord.spacing.magnitude == 0
    dataset = NDDataset(np.ones(3), coordset=[coord])
    assert dataset.zf_size(size=5).shape == (5,)


def test_equivalent_unit_conversion_does_not_mark_collapsed_axis_linear():
    coord = Coord(np.arange(2**53, 2**53 + 3, dtype=np.int64), units="Hz")

    converted = coord.to("1/s")

    assert not converted.linear
    np.testing.assert_array_equal(converted.spacing.magnitude, [0, 2])


@pytest.mark.parametrize("rounding", [False, True])
def test_unit_conversion_of_large_unsigned_samples_does_not_wrap(rounding):
    values = np.uint64(2**53 + 1) + np.arange(3, dtype=np.uint64)
    coord = Coord(values, units="day", rounding=rounding)

    converted = coord.to("s")

    expected = np.asarray([int(value) * 86400 for value in values], dtype=float)
    np.testing.assert_allclose(converted.data, expected)


@pytest.mark.parametrize("rounding", [False, True])
def test_absorbance_conversion_does_not_negate_unsigned_samples_in_place(rounding):
    values = np.arange(2**53 - 2, 2**53 + 1, dtype=np.uint64)
    coord = Coord(values, units="absorbance", rounding=rounding)

    converted = coord.to("absolute_transmittance")

    np.testing.assert_array_equal(converted.data, np.zeros(3))


@pytest.mark.parametrize(("source", "target"), [("mW", "dBm"), ("", "decibel")])
def test_logarithmic_conversion_reclassifies_integer_axis(source, target):
    coord = Coord([1, 3, 10], units=source, rounding=False)

    converted = coord.to(target)

    assert not converted.linear
    np.testing.assert_allclose(converted.data, 10 * np.log10([1, 3, 10]))


def test_uniform_integer_axis_supports_zero_fill_after_unit_conversion():
    dataset = NDDataset(np.ones(3), coordset=[Coord([0, 1, 2], units="s")])

    dataset.x.ito("ms")

    assert dataset.x.linear
    np.testing.assert_array_equal(dataset.x._data, [0.0, 1000.0, 2000.0], strict=True)
    assert dataset.zf_size(size=6).shape == (6,)


@pytest.mark.parametrize(
    "values",
    [
        np.iinfo(np.int64).min + np.arange(5, dtype=np.int64),
        np.iinfo(np.int64).max - np.arange(5, dtype=np.int64),
    ],
)
def test_integer_bounds_are_preserved(values):
    coord = Coord(values, dtype=np.int64, rounding=False)

    np.testing.assert_array_equal(coord._data, values, strict=True)
    assert coord.linear
    assert np.sign(coord.spacing) == np.sign(values[-1] - values[0])


def test_integer_rounding_near_int64_max_does_not_warn():
    values = np.iinfo(np.int64).max - 10005 * np.arange(3, dtype=np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        coord = Coord(values, dtype=np.int64, rounding=True)

    np.testing.assert_array_equal(coord._data, values)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("rounding", [False, True])
def test_large_irregular_integer_axis_is_not_a_rounded_linspace(reverse, rounding):
    origin = 2**53
    values = origin + np.array([0, 4000, 8002], dtype=np.int64)
    if reverse:
        values = values[::-1].copy()

    coord = Coord(values, dtype=np.int64, units="Hz", rounding=rounding)

    assert coord.data.tolist() == values.tolist()
    assert not coord.linear
    assert coord._uniform_grid is None


def test_edited_signed_integer_grid_detects_wrapped_differences():
    values = 2**53 + 1 + 4000 * np.arange(3, dtype=np.int64)
    coord = Coord(values, dtype=np.int64, rounding=False)

    np.testing.assert_array_equal(coord.data, values)
    assert coord.linear
    assert coord._has_uniform_grid()

    limit = 2**63
    coord.data[:] = [-limit, 0, -limit]

    assert not coord.linear
    assert coord.spacing.tolist() == [-limit, limit]


def test_edited_signed_integer_grid_wrapped_spacing_retains_units():
    values = 2**53 + 1 + 4000 * np.arange(3, dtype=np.int64)
    coord = Coord(values, dtype=np.int64, units="Hz", rounding=False)

    np.testing.assert_array_equal(coord.data, values)
    assert coord.linear
    assert coord._has_uniform_grid()

    coord.data[:] = [1, -(2**63), 0]

    assert not coord.linear
    spacing = coord.spacing
    assert spacing.magnitude.tolist() == [-(2**63) - 1, 2**63]
    assert spacing.units == coord.units
    assert str(coord.units) == "Hz"


@pytest.mark.parametrize("reverse", [False, True])
def test_constructed_signed_axis_detects_wrapped_differences(reverse):
    limit = 2**63
    values = np.array([-limit, 0, -limit], dtype=np.int64)
    if reverse:
        values = np.array([0, -limit, 0], dtype=np.int64)

    coord = Coord(values, dtype=np.int64, rounding=False)

    np.testing.assert_array_equal(coord.data, values)
    assert not coord.linear
    assert coord._uniform_grid is None


@pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
@pytest.mark.parametrize("reverse", [False, True])
def test_unsigned_coordinate_native_roundtrip(tmp_path, dtype, reverse):
    values = np.array([0, 1, 3, 10], dtype=dtype)
    if reverse:
        values = values[::-1]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        dataset = NDDataset(
            np.arange(values.size, dtype=float),
            coordset=[Coord(values, units="s", rounding=False)],
        )
        filename = dataset.write(tmp_path / "unsigned.scp")
        restored = NDDataset.load(filename)
        np.testing.assert_array_equal(restored.x.data, values)
        assert restored.x.units == dataset.x.units


@pytest.mark.parametrize("start,stop", [(0.0, 21604.7051), (21604.7051, 0.0)])
def test_linspace_unrounded_time_axis(start, stop):
    coord = Coord.linspace(start, stop, 3554, rounding=False, units="s")
    assert coord.linear
    np.testing.assert_array_equal(coord.data, np.linspace(start, stop, 3554))
    assert coord.spacing.magnitude == (stop - start) / 3553


def test_coord_rounding_can_override_source_without_changing_it():
    values = np.array([0.123456789, 1.23456789, 5.67891234])
    rounded = Coord(values)
    exact = Coord(rounded, rounding=False)
    np.testing.assert_array_equal(exact.data, values)
    np.testing.assert_array_equal(Coord(exact).data, values)
    np.testing.assert_array_equal(Coord(exact, rounding=True).data, rounded.data)
    assert not np.array_equal(rounded.data, values)


def test_unrounded_spacing_after_item_assignment():
    coord = Coord.linspace(0, 6, 4, rounding=False, units="s")
    coord[1] = 0.5
    np.testing.assert_array_equal(np.sort(coord.spacing.magnitude), [0.5, 2.0, 3.5])


def test_unrounded_uniform_spacing_at_a_rounding_boundary():
    coord = Coord.linspace(0, 9.876, 9, rounding=False)
    assert coord.linear
    assert coord.spacing == 9.876 / 8


@pytest.mark.parametrize(
    "selection, sign", [(slice(1, None), 1), (slice(None, None, -1), -1)]
)
def test_unrounded_uniform_spacing_after_slicing(selection, sign):
    coord = Coord.linspace(0, 9.876, 9, rounding=False)[selection]
    assert coord.spacing == pytest.approx(sign * 9.876 / 8)


def test_unrounded_spacing_after_small_assignment_at_large_offset():
    coord = Coord.linspace(1e15, 1e15 + 6, 4, rounding=False)
    coord[1] = 1e15 + 2.25
    np.testing.assert_array_equal(np.sort(coord.spacing), [1.75, 2.0, 2.25])


@pytest.mark.parametrize(
    "selection", [slice(1, None), slice(None, None, 2), [1, 3, 5, 7]]
)
@pytest.mark.parametrize("span, size", [(21604.7051, 3554), (0.123456789, 1001)])
def test_unrounded_time_spacing_after_slicing_at_large_offset(selection, span, size):
    coord = Coord.linspace(1.7e9, 1.7e9 + span, size, rounding=False)[selection]
    assert coord.spacing == (coord.data[-1] - coord.data[0]) / (coord.size - 1)


def test_unrounded_grid_retains_one_ulp_assignment():
    coord = Coord.linspace(1e15, 1e15 + 0.75, 4, rounding=False)
    coord[1] = 1e15 + 0.375
    np.testing.assert_array_equal(np.sort(coord.spacing), [0.125, 0.25, 0.375])


def test_fine_time_grid_spacing_survives_copy_and_detects_direct_edits():
    start, stop = 1.7e9, 1.7e9 + 0.01
    coord = Coord.linspace(start, stop, 1001, rounding=False, units="s")
    for candidate in (coord, coord.copy(), Coord(coord)):
        assert candidate.spacing.magnitude == (stop - start) / 1000
    sliced = coord[1::2]
    copied = sliced.copy()
    assert copied.spacing == sliced.spacing
    copied.data[1] = copied.data[0]
    assert not copied.linear
    assert not Coord(copied).linear
    assert 0 in copied.spacing.magnitude
    assert sliced.spacing.magnitude == (sliced.data[-1] - sliced.data[0]) / 499


def test_direct_small_edit_is_preserved_in_unrounded_copy_construction():
    coord = Coord.linspace(0.0, 3.0, 4, rounding=False)
    coord.data[1] = np.nextafter(1.0, 2.0)
    expected = np.unique(np.diff(coord.data))
    assert expected.size == 3
    for candidate in (coord, coord.copy(), Coord(coord)):
        np.testing.assert_array_equal(candidate.spacing, expected)


def test_unrounded_grid_spacing_after_scalar_arithmetic():
    coord = Coord.linspace(0, 9.876, 9, rounding=False, units="s")
    doubled = coord * 2
    shifted = coord + 1 * coord.units
    for transformed in (doubled, shifted, np.negative(shifted), doubled / 3):
        data = transformed.data
        assert transformed.spacing.magnitude == (data[-1] - data[0]) / (data.size - 1)
    shifted *= 1.25
    data = shifted.data
    assert shifted.spacing.magnitude == (data[-1] - data[0]) / (data.size - 1)

    reciprocal = 1 / shifted
    np.testing.assert_array_equal(
        reciprocal.spacing.magnitude, np.unique(np.diff(reciprocal.data))
    )

    coord.data[1] = np.nextafter(coord.data[1], np.inf)
    changed = coord * 2
    np.testing.assert_array_equal(
        changed.spacing.magnitude, np.unique(np.diff(changed.data))
    )


@pytest.mark.parametrize(
    ("method", "args"),
    [("linspace", (3, 6)), ("geomspace", (1, 16)), ("logspace", (0, 2))],
)
def test_coordinate_spacing_factories_preserve_explicit_unsigned_dtype(method, args):
    coord = getattr(Coord, method)(*args, num=3, dtype=np.uint8, units="s")
    expected = getattr(np, method)(*args, num=3, dtype=np.uint8)

    np.testing.assert_array_equal(coord.data, expected, strict=True)
    assert not coord.linear
    coord.ito("ms")
    np.testing.assert_array_equal(coord.data, expected.astype(float) * 1000)


@pytest.mark.parametrize("inplace", [False, True])
def test_identical_data_assignment_keeps_exact_affine_spacing(inplace):
    coord = Coord([0, 1, 2], rounding=False)
    coord.data = coord.data

    if inplace:
        coord /= 3
    else:
        coord = coord / 3

    assert coord.spacing == 1 / 3


def test_single_linspace_sample_from_array_endpoints_keeps_actual_intervals():
    coord = Coord.linspace([0.0, 1.0, 10.0], [2.0, 3.0, 15.0], num=1, rounding=False)
    assert not coord.linear
    np.testing.assert_array_equal(coord.spacing, [1.0, 9.0])


def test_sum_of_unrounded_uniform_axes_preserves_spacing():
    coord = Coord.linspace(0, 1, 11, rounding=False)
    assert (coord + coord).spacing == (coord * 2).spacing == 0.2


@pytest.mark.parametrize("units", ["s", "ms"])
@pytest.mark.parametrize("inplace", [True, False])
def test_unrounded_time_grid_unit_conversion(units, inplace):
    coord = Coord.linspace(1.7e9, 1.7e9 + 0.01, 1001, rounding=False, units="s")
    expected = coord.data * (1000 if units == "ms" else 1)
    result = coord.to(units, inplace=inplace)
    result = coord if inplace else result
    assert result.linear
    np.testing.assert_array_equal(result.data, expected)
    assert result.spacing.magnitude == (expected[-1] - expected[0]) / (
        len(expected) - 1
    )


def test_collapsed_time_samples_after_unit_conversion_are_nonuniform():
    start = 1.7e9
    coord = Coord.linspace(
        start, start + 100 * np.spacing(start), 101, units="s", rounding=False
    )
    scaled = coord.to("ms")
    assert not scaled.linear
    assert 0 in scaled.spacing.magnitude


def test_uniform_unrounded_angles_in_radians():
    coord = Coord.linspace(1.7e9, 1.7e9 + 0.01, 1001, units="degree", rounding=False)
    radians = coord.to("radian")
    assert radians.linear
    assert radians.spacing.magnitude == (radians.data[-1] - radians.data[0]) / 1000


def test_irregular_selection_of_uniform_time_grid():
    coord = Coord.linspace(1.7e9, 1.7e9 + 0.01, 1001, units="s", rounding=False)
    assert not coord[[0, 5, 50]].linear


def test_uniform_temperature_grid_after_offset_conversion():
    coord = Coord.linspace(300, 300 + 1e-8, 1001, units="K", rounding=False)
    fahrenheit = coord.to("degF")
    assert fahrenheit.linear
    assert (
        fahrenheit.spacing.magnitude
        == (fahrenheit.data[-1] - fahrenheit.data[0]) / 1000
    )


def test_native_round_trip_preserves_uniform_spacing_and_fft(tmp_path):
    coord = Coord.linspace(1.7e9, 1.7e9 + 0.01, 1001, rounding=False, units="s")
    source = NDDataset(np.ones(coord.size), coordset=[coord])
    source.meta.td = [coord.size]
    restored = NDDataset.load(source.write(tmp_path / "uniform.scp"))
    np.testing.assert_array_equal(restored.x.data, source.x.data)
    assert restored.x.linear
    assert restored.x.spacing == source.x.spacing
    np.testing.assert_array_equal(restored.fft().x.data, source.fft().x.data)


def test_native_round_trip_preserves_edited_grid(tmp_path):
    coord = Coord.linspace(0, 3, 4, rounding=False)
    source = NDDataset(np.ones(coord.size), coordset=[coord])
    source.x.data[1] = np.nextafter(1.0, 2.0)
    restored = NDDataset.load(source.write(tmp_path / "edited.scp"))
    assert not restored.x.linear
    np.testing.assert_array_equal(restored.x.data, source.x.data)
    np.testing.assert_array_equal(restored.x.spacing, np.unique(np.diff(source.x.data)))
    restored.x.data[1] = 1.0
    assert restored.x.linear
    assert restored.x.spacing == 1.0


def test_edited_unsigned_grid_uses_signed_differences():
    coord = Coord(np.array([3, 2, 1], dtype=np.uint8), dtype=np.uint8, rounding=False)

    coord.data[:] = [254, 255, 0]

    assert not coord.linear
    np.testing.assert_array_equal(coord.spacing, [-255, 1])


@pytest.mark.parametrize("rounding", [False, True])
def test_descending_unsigned_grid_supports_arithmetic(rounding):
    coord = Coord(
        np.arange(7, -1, -1, dtype=np.int64).astype(np.uint64), rounding=rounding
    )

    assert coord.is_descendant
    assert (coord - 1).data[-1] == -1


@pytest.mark.parametrize("dtype", [np.int64, np.uint8, np.uint64])
def test_ordinary_integer_grid_keeps_writable_float_view(dtype):
    coord = Coord(np.array([3, 2, 1], dtype=dtype), rounding=False)

    assert coord.dtype == np.dtype(float)
    np.testing.assert_array_equal((coord[:2] - 5).data, [-2, -3])
    coord.data[1] = 1.5

    np.testing.assert_array_equal(coord.data, [3, 1.5, 1])
    assert not coord.linear


def test_explicit_integer_dtype_keeps_inplace_casting_rules():
    coord = Coord([1, 2, 3], dtype=np.int64, rounding=False)

    with pytest.raises(ArithmeticError):
        coord /= 2

    np.testing.assert_array_equal(coord.data, np.array([1, 2, 3]), strict=True)


def test_explicit_integer_dtype_casts_sequence_like_array():
    values = [254, 255, 256]
    coord = Coord(values, dtype=np.uint8, rounding=False)
    reference = Coord(np.array(values), dtype=np.uint8, rounding=False)

    np.testing.assert_array_equal(coord.data, reference.data, strict=True)


def test_descending_unsigned_coord_locates_nearest_point():
    coord = Coord([6, 3, 0], dtype=np.uint8)

    assert coord.loc2index(1) == 2
    assert coord.loc2index(7, return_error=True) == (0, "out_of_limits")
    assert coord.loc2index(-1) == 2


@pytest.mark.parametrize("dtype", [None, np.int64])
@pytest.mark.parametrize("sigdigits", [4, 6])
def test_relinearization_does_not_round_integer_spacing(dtype, sigdigits):
    values = np.array([1, 10002, 20003], dtype=np.int64)
    coord = Coord(values, dtype=dtype, sigdigits=sigdigits)
    assert coord.spacing == 10001

    coord.linearize()
    dataset = NDDataset(np.ones(3), coordset=[coord])

    np.testing.assert_array_equal(
        dataset.x.data, values.astype(dtype or float), strict=True
    )
    assert dataset.trapezoid().data.item() == 20002
    assert dataset.zf_size(size=4).x.data[-1] == 30004


def test_integer_grid_avoids_float_display_rounding_error():
    values = 2**53 + np.array([-23, -22, -21], dtype=np.int64)
    coord = Coord(values)

    np.testing.assert_array_equal(coord.data, values.astype(float), strict=True)


def test_explicit_integer_axis_allows_fractional_derived_coordinates():
    coord = Coord([1, 2, 3], dtype=np.uint8, units="s", rounding=False)

    np.testing.assert_array_equal((coord / 2).data, [0.5, 1, 1.5])
    np.testing.assert_allclose(coord.to("min").data, np.arange(1, 4) / 60)


def test_float_selection_checks_spacing_rounding():
    coord = Coord(np.array([0, 10005, 20010], dtype=np.uint64))
    dataset = NDDataset(np.ones(3), coordset=[coord])

    result = dataset.zf_size(size=4)

    assert result.x.spacing == 10005
    np.testing.assert_array_equal(
        result.x.data, [0.0, 10005.0, 20010.0, 30015.0], strict=True
    )
    assert (coord - 6).data[0] == -6
    coord[1] = 0.5
    assert coord.data[1] == 0.5


def test_large_unequal_integer_intervals_remain_distinct():
    coord = Coord([0, 2**53, 2**54 + 1], dtype=np.int64)

    assert not coord.linear
    assert coord.spacing.tolist() == [2**53, 2**53 + 1]


@pytest.mark.parametrize("dtype", [None, np.uint64])
def test_unsigned_list_does_not_pass_through_float(dtype):
    values = [2**63 - 1, 2**63, 2**63 + 1]

    coord = Coord(values, dtype=dtype)

    np.testing.assert_array_equal(
        coord.data, np.asarray(values, dtype=np.uint64), strict=True
    )


def test_reconstructed_integer_axis_allows_unit_conversion_in_place():
    coord = Coord(Coord([1, 2, 3], dtype=np.uint8, units="s"))

    coord.ito("ms")

    np.testing.assert_array_equal(coord.data, [1000, 2000, 3000])


def test_mixed_python_numpy_integer_list_is_exact():
    origin = 2**53
    coord = Coord([np.uint64(origin), origin + 1, origin + 2])

    np.testing.assert_array_equal(
        coord.data, origin + np.arange(3, dtype=np.int64), strict=True
    )


@pytest.mark.parametrize(
    "values", [[1, 10002, 20003], [2**53 - 23, 2**53 - 22, 2**53 - 21]]
)
def test_changing_rounding_rechecks_original_integer_grid(values):
    original = Coord(values, rounding=False)
    coord = Coord(original, rounding=True)

    np.testing.assert_array_equal(
        coord.data, np.asarray(values, dtype=float), strict=True
    )


def test_strided_integer_origin_axis_keeps_exact_spacing():
    coord = Coord([1, 3336, 6671, 10006, 13341, 16676, 20011])[::3]

    assert coord.spacing == 10005
    coord.linearize()
    np.testing.assert_array_equal(coord.data, [1.0, 10006.0, 20011.0], strict=True)


@pytest.mark.parametrize("rounding", [False, True])
def test_ordinary_integer_origin_keeps_float_spacing(rounding):
    coord = Coord([1, 2, 3], rounding=rounding)

    assert isinstance(coord.spacing, float)
    assert coord.spacing**-1 == 1.0


@pytest.mark.parametrize("selection", [slice(None, 2), [0, 1, 3]])
def test_changing_rounding_keeps_float_storage_for_selections(selection):
    original = Coord([0, 1, 2, 3])[selection]
    coord = Coord(original, rounding=False)
    coord.linearize()
    expected = coord.data.copy()
    expected[1] = 0.5

    coord.data[1] = 0.5

    assert coord.dtype == np.dtype(float)
    np.testing.assert_array_equal(coord.data, expected, strict=True)


@pytest.mark.parametrize("operation", ["same_units", "linearize"])
def test_edited_integral_grid_is_not_approximately_relinearized(operation):
    coord = Coord([0, 10001, 20002], units="s")
    coord[1] = 10002

    if operation == "same_units":
        coord = coord.to("s")
    else:
        coord.linearize()

    np.testing.assert_array_equal(coord.data, [0.0, 10002.0, 20002.0], strict=True)
    np.testing.assert_array_equal(coord.spacing.magnitude, [10000.0, 10002.0])
    assert not coord.linear


@pytest.mark.parametrize("dtype", [None, np.uint64])
def test_unsigned_range_does_not_pass_through_float(dtype):
    values = range(2**63 - 2, 2**63 + 3)
    coord = Coord(values, dtype=dtype)

    np.testing.assert_array_equal(
        coord.data, np.asarray(values, dtype=np.uint64), strict=True
    )
    assert coord.spacing == 1


@pytest.mark.parametrize("values", [range(0), range(3, 1)])
def test_empty_integer_range_keeps_empty_coordinate(values):
    assert Coord(values).is_empty


@pytest.mark.parametrize("unit", ["s", "ns"])
def test_duration_scalars_keep_numpy_time_dtype(unit):
    values = [np.timedelta64(0, unit), np.timedelta64(1, unit)]

    coord = Coord(values, rounding=False)

    np.testing.assert_array_equal(coord.data, np.asarray(values), strict=True)
