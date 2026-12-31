# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Focused characterization of NDDataset copy semantics."""

from __future__ import annotations

import copy
from collections import UserList
from contextlib import nullcontext
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from pathlib import Path

import numpy as np
import pytest
import scipy.integrate

import spectrochempy as scp
from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.utils.constants import MASKED
from spectrochempy.utils.testing import assert_array_equal
from spectrochempy.utils.testing import assert_units_equal


@pytest.fixture
def rich_dataset():
    """Small deterministic dataset carrying the mutable state copy must preserve."""
    y = Coord([0.0, 1.0], title="time", units="s")
    x = Coord(
        [4000.0, 3000.0, 2000.0],
        title="wavenumber",
        units="cm^-1",
        labels=["a", "b", "c"],
    )
    mask = np.zeros((2, 3), dtype=bool)
    mask[1, 2] = True

    dataset = NDDataset(
        np.arange(6.0, dtype="float64").reshape(2, 3),
        coordset=[y, x],
        units="absorbance",
        mask=mask,
        title="source spectrum",
        name="copy_source",
    )
    dataset.filename = Path("source.scp")
    dataset.author = "copy-audit"
    dataset.description = "copy semantics fixture"
    dataset.origin = "synthetic"
    dataset.meta.project = "copy-contract"
    dataset.meta.nested = {"steps": ["load", "copy"], "scale": {"factor": 1.0}}
    dataset.history = "initial processing"
    return dataset


COPY_SURFACES = [
    pytest.param(lambda dataset: dataset.copy(), id="copy_default"),
    pytest.param(lambda dataset: dataset.copy(deep=True), id="copy_deep_true"),
    pytest.param(lambda dataset: dataset.copy(deep=False), id="copy_deep_false"),
    pytest.param(copy.copy, id="copy_module"),
    pytest.param(copy.deepcopy, id="deepcopy_module"),
]


def _snapshot(dataset):
    return {
        "data": dataset.data.copy(),
        "mask": dataset.mask.copy(),
        "shape": dataset.shape,
        "dims": list(dataset.dims),
        "units": dataset.units,
        "y_data": dataset.y.data.copy(),
        "x_data": dataset.x.data.copy(),
        "y_units": dataset.y.units,
        "x_units": dataset.x.units,
        "x_labels": list(dataset.x.labels),
        "x_title": dataset.x.title,
        "meta_project": dataset.meta.project,
        "meta_nested": copy.deepcopy(dataset.meta.nested),
        "history": list(dataset.history),
        "name": dataset.name,
        "title": dataset.title,
        "filename": dataset.filename,
        "author": dataset.author,
        "description": dataset.description,
        "origin": dataset.origin,
    }


def _assert_matches_snapshot(dataset, snapshot):
    assert_array_equal(dataset.data, snapshot["data"])
    assert_array_equal(dataset.mask, snapshot["mask"])
    assert dataset.shape == snapshot["shape"]
    assert dataset.dims == snapshot["dims"]
    assert_units_equal(dataset.units, snapshot["units"])
    assert_array_equal(dataset.y.data, snapshot["y_data"])
    assert_array_equal(dataset.x.data, snapshot["x_data"])
    assert_units_equal(dataset.y.units, snapshot["y_units"])
    assert_units_equal(dataset.x.units, snapshot["x_units"])
    assert list(dataset.x.labels) == snapshot["x_labels"]
    assert dataset.x.title == snapshot["x_title"]
    assert dataset.meta.project == snapshot["meta_project"]
    assert dataset.meta.nested == snapshot["meta_nested"]
    assert dataset.history == snapshot["history"]
    assert dataset.name == snapshot["name"]
    assert dataset.title == snapshot["title"]
    assert dataset.filename == snapshot["filename"]
    assert dataset.author == snapshot["author"]
    assert dataset.description == snapshot["description"]
    assert dataset.origin == snapshot["origin"]


def _assert_public_copy_semantics(result, source):
    assert result is not source
    assert result == source
    assert result.shape == source.shape
    assert result.dims == source.dims
    assert_units_equal(result.units, source.units)
    assert_array_equal(result.data, source.data)
    assert_array_equal(result.mask, source.mask)
    assert_array_equal(result.y.data, source.y.data)
    assert_array_equal(result.x.data, source.x.data)
    assert_units_equal(result.y.units, source.y.units)
    assert_units_equal(result.x.units, source.x.units)
    assert list(result.x.labels) == list(source.x.labels)
    assert result.y.title == source.y.title
    assert result.x.title == source.x.title
    assert result.meta.project == source.meta.project
    assert result.meta.nested == source.meta.nested
    assert result.history == source.history
    assert result.name == source.name
    assert result.title == source.title
    assert result.filename == source.filename
    assert result.author == source.author
    assert result.description == source.description
    assert result.origin == source.origin


def _mutate_public_result_state(result):
    result[0, 0] = 99.0
    result[0, 1] = MASKED
    result.x.data[0] = 1234.0
    result.x.title = "changed coordinate"
    result.meta.project = "changed project"
    result.meta.nested["steps"].append("mutated")
    result.meta.nested["scale"]["factor"] = 2.0
    result.history = "mutation after copy"
    result.name = "changed_name"
    result.title = "changed title"
    result.filename = Path("changed.scp")
    result.author = "changed-author"
    result.description = "changed description"
    result.origin = "changed origin"


@pytest.mark.parametrize("copy_factory", COPY_SURFACES)
def test_copy_surfaces_preserve_public_dataset_semantics(
    rich_dataset,
    copy_factory,
):
    """All copy surfaces preserve documented identity and scientific content."""
    before = _snapshot(rich_dataset)

    result = copy_factory(rich_dataset)

    _assert_public_copy_semantics(result, rich_dataset)
    _assert_matches_snapshot(rich_dataset, before)


def test_default_copy_follows_deep_copy_observable_semantics(rich_dataset):
    """The documented default, deep=True, isolates public result mutations."""
    before = _snapshot(rich_dataset)

    result = rich_dataset.copy()
    _mutate_public_result_state(result)

    _assert_matches_snapshot(rich_dataset, before)


@pytest.mark.parametrize(
    "copy_factory",
    [
        pytest.param(lambda dataset: dataset.copy(deep=True), id="copy_deep_true"),
        pytest.param(copy.deepcopy, id="deepcopy_module"),
    ],
)
def test_deep_copy_surfaces_detach_mutable_scientific_state(
    rich_dataset,
    copy_factory,
):
    """Deep copy surfaces may assert targeted non-sharing for mutable payloads."""
    result = copy_factory(rich_dataset)

    assert not np.shares_memory(result.data, rich_dataset.data)
    assert not np.shares_memory(result.mask, rich_dataset.mask)
    assert result.coordset is not rich_dataset.coordset
    assert result.x is not rich_dataset.x
    assert not np.shares_memory(result.x.data, rich_dataset.x.data)
    assert result.meta is not rich_dataset.meta
    assert result.meta.nested is not rich_dataset.meta.nested
    assert result.meta.nested["steps"] is not rich_dataset.meta.nested["steps"]

    before = _snapshot(rich_dataset)
    _mutate_public_result_state(result)
    _assert_matches_snapshot(rich_dataset, before)


@pytest.mark.parametrize(
    "copy_factory",
    [
        pytest.param(lambda dataset: dataset.copy(deep=False), id="copy_deep_false"),
        pytest.param(copy.copy, id="copy_module"),
    ],
)
def test_shallow_copy_surfaces_preserve_source_under_public_result_mutations(
    rich_dataset,
    copy_factory,
):
    """Shallow copy must protect observable non-in-place mutation semantics."""
    before = _snapshot(rich_dataset)
    result = copy_factory(rich_dataset)

    _assert_public_copy_semantics(result, rich_dataset)
    _mutate_public_result_state(result)

    _assert_matches_snapshot(rich_dataset, before)


@pytest.mark.parametrize(
    "copy_factory",
    [
        pytest.param(lambda dataset: dataset.copy(), id="copy_default"),
        pytest.param(lambda dataset: dataset.copy(deep=True), id="copy_deep_true"),
        pytest.param(lambda dataset: dataset.copy(deep=False), id="copy_deep_false"),
        pytest.param(copy.copy, id="copy_module"),
        pytest.param(copy.deepcopy, id="deepcopy_module"),
    ],
)
def test_copy_surfaces_preserve_explicit_filename_none(copy_factory):
    """Explicit None filename state is preserved without normalizing on copy."""
    dataset = NDDataset([1.0, 2.0, 3.0], name="filename_none")
    dataset.filename = None
    before = _snapshot_minimal_filename(dataset)

    result = copy_factory(dataset)

    assert result is not dataset
    assert result.filename is None
    _assert_minimal_filename_snapshot(dataset, before)


def test_copy_and_out_of_place_arithmetic_preserve_acquisition_date(rich_dataset):
    """Derived datasets retain the exact aware acquisition datetime."""
    acquisition_date = datetime(
        2024,
        1,
        2,
        3,
        4,
        5,
        tzinfo=timezone(timedelta(hours=2)),
    )
    rich_dataset.acquisition_date = acquisition_date
    source_data = rich_dataset.data.copy()
    source_public_date = rich_dataset.acquisition_date

    copied = rich_dataset.copy()
    multiplied = rich_dataset * 2

    for result in (copied, multiplied):
        assert result._acquisition_date == acquisition_date
        assert result._acquisition_date.tzinfo == acquisition_date.tzinfo
        assert result.acquisition_date == source_public_date
    assert_array_equal(rich_dataset.data, source_data)
    assert rich_dataset._acquisition_date == acquisition_date
    assert rich_dataset.acquisition_date == source_public_date


def _snapshot_minimal_filename(dataset):
    return {
        "data": dataset.data.copy(),
        "name": dataset.name,
        "filename": dataset.filename,
    }


def _assert_minimal_filename_snapshot(dataset, snapshot):
    assert_array_equal(dataset.data, snapshot["data"])
    assert dataset.name == snapshot["name"]
    assert dataset.filename == snapshot["filename"]


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.longdouble])
@pytest.mark.parametrize("copy_factory", COPY_SURFACES)
def test_copy_surfaces_preserve_explicit_dtype(dtype, copy_factory):
    """Copying an NDDataset with an explicit dtype preserves that dtype."""
    dataset = NDDataset(np.array([[1, 2], [3, 4]], dtype=dtype), dtype=dtype)

    result = copy_factory(dataset)

    assert result is not dataset
    assert result.dtype == np.dtype(dtype)
    assert result == dataset


@pytest.mark.parametrize("dtype", [np.float32, np.int32, np.longdouble])
def test_derived_operations_preserve_explicit_dtype(dtype):
    """Slicing, transpose, wrapping, and same-dtype arithmetic preserve explicit dtype."""
    dataset = NDDataset(np.array([[1, 2], [3, 4]], dtype=dtype), dtype=dtype)
    expected = np.dtype(dtype)

    assert dataset[0].dtype == expected
    assert dataset[0:1].dtype == expected
    assert dataset[:, 1].dtype == expected
    assert dataset.T.dtype == expected
    assert (dataset + 0).dtype == expected
    assert (dataset * 2).dtype == expected
    assert NDDataset(dataset).dtype == expected
    assert NDDataset(dataset, dtype=np.float64).dtype == np.float64
    assert NDDataset(NDDataset(np.array([[1.5, 2.5]])), dtype=dtype).dtype == expected


def test_longdouble_overflow_avoided_on_copy_and_slice():
    """Extended-precision values beyond float64 range survive copy, slice, and arithmetic."""
    if np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
        pytest.skip("Platform longdouble is not wider than float64")

    big = np.longdouble("1e400")
    dataset = NDDataset(
        np.array([[1, 2], [3, 4]], dtype=np.longdouble) * big,
        dtype=np.longdouble,
    )

    for derived in (dataset.copy(), dataset[0], dataset[0:1], dataset.T, dataset + 0):
        assert derived.dtype == np.longdouble
        assert np.all(np.isfinite(derived.data))


def test_explicit_dtype_promotion_and_astype_and_complex_parts():
    """Arithmetic promotions, astype, complex real/imag/abs, and default float64 still work."""
    # Constructor without explicit dtype still defaults to float64
    default_ds = NDDataset(np.array([[1, 2], [3, 4]], dtype=np.float32))
    assert default_ds.dtype == np.float64

    # Narrow integer/float datasets promote naturally when required by arithmetic
    int_ds = NDDataset(np.array([[1, 2], [3, 4]], dtype=np.int32), dtype=np.int32)
    assert (int_ds + 0.5).dtype == np.float64
    assert_array_equal((int_ds + 0.5).data, np.array([[1.5, 2.5], [3.5, 4.5]]))
    assert (int_ds / 2).dtype == np.float64
    assert_array_equal((int_ds / 2).data, np.array([[0.5, 1.0], [1.5, 2.0]]))

    f32_ds = NDDataset(np.ones((2, 2), dtype=np.float32), dtype=np.float32)
    assert (f32_ds + np.float64(1.0)).dtype == np.float64
    assert np.iscomplexobj((f32_ds + 1j).data)

    # astype updates the stored dtype rather than being reverted by validation
    f32_ds.astype(np.float64)
    assert f32_ds.dtype == np.float64
    f32_ds.astype(np.float32)
    assert f32_ds.dtype == np.float32

    # Explicit-dtype complex datasets keep valid real/imag/abs results and formatting
    c128 = NDDataset(
        np.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=np.complex128), dtype=np.complex128
    )
    assert c128.copy().dtype == np.complex128
    assert c128.real.dtype == np.float64
    assert c128.imag.dtype == np.float64
    assert abs(c128).dtype == np.float64
    assert "R" in c128._str_value()

    c64 = NDDataset(
        np.array([1 + 2j, 3 + 4j, 5 + 6j], dtype=np.complex64), dtype=np.complex64
    )
    assert c64.copy().dtype == np.complex64
    assert c64.real.dtype == np.float32
    assert c64.imag.dtype == np.float32
    assert "R" in c64._str_value()


@pytest.mark.parametrize("dtype", [np.int32, np.float32])
@pytest.mark.parametrize("via_astype", [False, True])
def test_copy_then_assign_functions_promote_instead_of_downcasting(dtype, via_astype):
    """Copy-then-assign functions promote wider results instead of downcasting."""
    raw = np.array([[0, 10, 20, 30, 40, 50, 60]], dtype=dtype)
    if via_astype:
        dataset = NDDataset(raw.astype(np.float64))
        dataset.astype(dtype)
    else:
        dataset = NDDataset(raw, dtype=dtype)
    dataset.set_coordset(
        y=Coord([0.0]),
        x=Coord([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    )
    assert dataset.dtype == np.dtype(dtype)
    assert dataset.copy().dtype == np.dtype(dtype)

    # 1. Interpolation: fractional values and NaN fill_value promote to float64
    interp_in = scp.interpolate(dataset, dim="x", coord=np.array([0.5, 1.5]))
    assert interp_in.dtype == np.float64
    np.testing.assert_allclose(interp_in.data, np.array([[5.0, 15.0]]))

    interp_oob = scp.interpolate(dataset, dim="x", coord=np.array([0.5, 7.5]))
    assert interp_oob.dtype == np.float64
    assert interp_oob.data[0, 0] == pytest.approx(5.0)
    assert np.isnan(interp_oob.data[0, 1])

    interp_inplace = dataset.copy()
    scp.interpolate(interp_inplace, dim="x", coord=np.array([0.5, 7.5]), inplace=True)
    assert interp_inplace.dtype == np.float64
    assert interp_inplace.data[0, 0] == pytest.approx(5.0)
    assert np.isnan(interp_inplace.data[0, 1])

    # 2. Baseline: fitted baseline and corrected signal keep float64 precision
    bl = scp.Baseline(model="polynomial", order=1)
    bl.fit(dataset)
    assert bl.baseline.dtype == np.float64
    np.testing.assert_allclose(bl.baseline.data, raw.astype(np.float64), atol=1e-10)
    corrected = bl.transform()
    assert corrected.dtype == np.float64
    np.testing.assert_allclose(corrected.data, np.zeros((1, 7)), atol=1e-10)

    # 3. Smoothing: fractional moving-average and window outputs are not truncated
    smoothed_avg = scp.smooth(dataset, size=3, window="avg", dim="x")
    assert smoothed_avg.dtype == np.float64
    np.testing.assert_allclose(
        smoothed_avg.data[0, [0, 3, 6]],
        np.array([10.0 / 3.0, 30.0, 170.0 / 3.0]),
        rtol=1e-6,
    )

    smoothed_han = scp.smooth(dataset, size=3, window="han", dim="x")
    assert smoothed_han.dtype == np.float64
    np.testing.assert_allclose(smoothed_han.data[0, 3], 30.0, rtol=1e-6)

    # 4. Additional copy-then-assign functions (SNV, integration, reductions, in-place)
    snv_res = scp.snv(dataset)
    assert np.issubdtype(snv_res.dtype, np.floating)
    np.testing.assert_allclose(snv_res.data[0, [0, 3, 6]], [-1.5, 0.0, 1.5], rtol=1e-6)

    small = NDDataset(np.array([[0, 1]], dtype=dtype), dtype=dtype)
    small.set_coordset(y=Coord([0.0]), x=Coord([0.0, 1.0]))
    if via_astype:
        small = NDDataset(np.array([[0.0, 1.0]])).astype(dtype)
        small.set_coordset(y=Coord([0.0]), x=Coord([0.0, 1.0]))

    mean_res = small.mean(dim="x")
    assert np.issubdtype(mean_res.dtype, np.floating)
    assert mean_res.data[0] == pytest.approx(0.5)

    area_res = scp.trapezoid(small, dim="x")
    expected_area_dtype = scipy.integrate.trapezoid(
        small.data, x=small.x.data, axis=-1
    ).dtype
    assert area_res.dtype == expected_area_dtype
    assert area_res.data[0] == pytest.approx(0.5)

    # Reassigning wider data onto a copy promotes rather than downcasting
    reassigned = small.copy()
    reassigned._data = np.array([[0.5, 1.5]], dtype=np.float64)
    assert reassigned.dtype == np.float64
    np.testing.assert_allclose(reassigned.data, np.array([[0.5, 1.5]]))


@pytest.mark.parametrize(
    "dtype",
    [np.complex64, np.complex128, np.clongdouble, np.dtype("c8").newbyteorder("S")],
)
def test_interleaved_real_assignment_on_explicit_complex_dataset(dtype):
    """Repeated real assignments keep interleaved semantics and explicit precision."""
    dataset = NDDataset([1 + 2j, 3 + 4j], dtype=dtype)

    for offset in (0, 4):
        dataset.data = [1.0 + offset, 2.0 + offset, 3.0 + offset, 4.0 + offset]

        assert dataset.shape == (2,)
        assert dataset.dtype == dtype
        expected = np.array([1 + 2j, 3 + 4j], dtype=dtype) + offset * (1 + 1j)
        assert_array_equal(dataset.data, expected)


def test_mixed_dtype_inplace_arithmetic_on_original_and_copy():
    """Mixed-dtype in-place ops promote consistently on both the original and a copy."""
    original = NDDataset([1, 2], dtype="int32")
    copied = original.copy()

    original += 0.5
    copied += 0.5

    for result in (original, copied):
        assert result.dtype == np.float64
        np.testing.assert_allclose(result.data, np.array([1.5, 2.5]))

    int_div = NDDataset([1, 2], dtype="int32")
    int_div_copy = int_div.copy()
    int_div /= 2
    int_div_copy /= 2
    for result in (int_div, int_div_copy):
        assert result.dtype == np.float64
        np.testing.assert_allclose(result.data, np.array([0.5, 1.0]))

    # Same-dtype in-place arithmetic keeps the explicit dtype
    same_int = NDDataset([1, 2], dtype="int32")
    same_int *= 2
    assert same_int.dtype == np.int32
    assert_array_equal(same_int.data, np.array([2, 4], dtype=np.int32))

    same_f32 = NDDataset([1.0, 2.0], dtype="float32")
    same_f32 *= 2
    assert same_f32.dtype == np.float32
    same_f32 += np.float64(0.5)
    assert same_f32.dtype == np.float64
    np.testing.assert_allclose(same_f32.data, np.array([2.5, 4.5]))

    # Sequence (list/tuple) operands also promote in-place on integer datasets
    list_inpl = NDDataset([1, 2, 3], dtype="int32")
    list_inpl += [0.5, 0.5, 0.5]
    assert list_inpl.dtype == np.float64
    np.testing.assert_allclose(list_inpl.data, np.array([1.5, 2.5, 3.5]))


@pytest.mark.parametrize("defer_validation", [False, True])
def test_direct_data_assignment_preserves_explicit_float32(defer_validation):
    dataset = NDDataset([1, 2], dtype=np.float32)

    with dataset.hold_trait_notifications() if defer_validation else nullcontext():
        dataset.data = [0.1, 0.2]

    assert dataset.dtype == np.float32
    assert_array_equal(dataset.data, np.array([0.1, 0.2], dtype=np.float32))


@pytest.mark.parametrize("sequence", [list, tuple, UserList])
@pytest.mark.parametrize("dtype", [np.int64, np.longdouble])
def test_direct_assignment_preserves_large_integer(sequence, dtype):
    if dtype == np.longdouble and np.finfo(dtype).nmant <= np.finfo(np.float64).nmant:
        pytest.skip("Platform longdouble has no additional precision")

    dataset = NDDataset([1, 2], dtype=dtype)
    value = 2**53 + 1
    dataset.data = sequence([value, 0.5])

    assert dataset.dtype == dtype
    assert int(dataset.data[0]) == value
    assert dataset.data[1] == dtype(0.5)


@pytest.mark.parametrize(
    "divisor", [2, np.float32(0.3), np.array([0.3, 0.7], np.float32)]
)
def test_integer_inplace_true_division_matches_numpy(divisor):
    values = np.array([1, 2], dtype=np.int16)
    dataset = NDDataset(values, dtype=values.dtype)
    expected = np.true_divide(values, divisor)
    out_of_place = dataset / divisor

    dataset /= divisor

    assert dataset.dtype == out_of_place.dtype == expected.dtype
    assert_array_equal(dataset.data, expected)
    assert_array_equal(out_of_place.data, expected)
    assert_array_equal(values, [1, 2])


def test_integer_inplace_true_division_cannot_expand_shape():
    dataset = NDDataset([1, 2], dtype=np.int16)

    with pytest.raises(ArithmeticError, match="non-broadcastable output operand"):
        dataset /= np.ones((2, 2), dtype=np.float32)

    assert dataset.dtype == np.int16
    assert_array_equal(dataset.data, [1, 2])


@pytest.mark.parametrize("operation", ["std", "var"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("rows", [2, 3])
@pytest.mark.parametrize("explicit_dtype", [False, True])
def test_complex_reductions_preserve_real_results_and_geometry(
    operation, dtype, rows, explicit_dtype
):
    values = np.array([[1 + 2j, 3 + 6j]] * rows, dtype=dtype)
    mask = np.zeros(values.shape, dtype=bool)
    mask[-1] = True
    dataset = NDDataset(
        values, dtype=dtype if explicit_dtype else None, mask=mask, units="m"
    )
    dataset.set_coordset(y=Coord(np.arange(rows)), x=Coord([1, 2]))
    expected = getattr(np.ma, operation)(np.ma.array(values, mask=mask), axis=1)

    result = getattr(dataset, operation)(dim="x")

    assert result.dtype == expected.dtype
    assert result.dims == ["y"]
    assert_array_equal(result.y.data, dataset.y.data)
    assert_array_equal(result.data[:-1], expected.data[:-1])
    assert_array_equal(result.mask, expected.mask)
    assert result.units == (dataset.units**2 if operation == "var" else dataset.units)


@pytest.mark.parametrize("operation", ["mean", "sum"])
@pytest.mark.parametrize("rows", [2, 3])
def test_complex_reduction_with_requested_real_dtype(operation, rows):
    values = np.array([[1 + 2j, 3 + 6j]] * rows, dtype=np.complex64)
    dataset = NDDataset(values, dtype=values.dtype)
    dataset.set_coordset(y=Coord(np.arange(rows)), x=Coord([1, 2]))
    expected = getattr(np, operation)(values.real, axis=1, dtype=np.float32)

    with pytest.warns(np.exceptions.ComplexWarning):
        result = getattr(dataset, operation)(dim="x", dtype=np.float32)

    assert result.dtype == expected.dtype
    assert result.dims == ["y"]
    assert_array_equal(result.y.data, dataset.y.data)
    assert_array_equal(result.data, expected)


@pytest.mark.parametrize("operation", ["mean", "sum", "std", "var"])
def test_wide_reduction_honors_requested_float64(operation):
    values = np.array([[1, 2], [3, 4]], dtype=np.longdouble)
    dataset = NDDataset(values, dtype=values.dtype)
    expected = getattr(np, operation)(values, axis=1, dtype=np.float64)

    result = getattr(dataset, operation)(dim="x", dtype=np.float64)

    assert result.dtype == expected.dtype
    assert_array_equal(result.data, expected)


@pytest.mark.parametrize("operation", ["sum", "mean"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("rows", [2, 3])
def test_implicit_complex_reduction_allows_real_assignment(operation, dtype, rows):
    values = np.array([[1 + 2j, 3 + 4j]] * rows, dtype=dtype)
    dataset = NDDataset(values)
    result = getattr(dataset, operation)(dim="x")
    assert result.dtype == dtype

    assigned = list(range(rows))
    result.data = assigned

    assert result.shape == (rows,)
    assert result.dtype == np.float64
    assert_array_equal(result.data, assigned)


def test_interleaved_clongdouble_assignment_preserves_large_integer():
    if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
        pytest.skip("Platform longdouble has no additional precision")

    dataset = NDDataset([1 + 2j, 3 + 4j], dtype=np.clongdouble)
    value = 2**53 + 1
    dataset.data = [value, 0.5, value, 0.5]

    assert dataset.dtype == np.clongdouble
    assert dataset.shape == (2,)
    assert [int(number.real) for number in dataset.data] == [value, value]
    assert_array_equal(dataset.data.imag, [0.5, 0.5])


def test_mixed_dtype_derived_results_promote_float32():
    narrow = NDDataset([1, 2], dtype=np.float32)
    wide = NDDataset([0.1, 0.2], dtype=np.float64)

    added = narrow + wide
    concatenated = scp.concatenate(narrow, wide)

    assert added.dtype == concatenated.dtype == np.float64
    assert_array_equal(added.data, [1.1, 2.2])
    assert_array_equal(concatenated.data, [1.0, 2.0, 0.1, 0.2])


def test_negative_integer_power_inplace_leaves_dataset_unchanged():
    dataset = NDDataset([2, 4], dtype=np.int32)

    with pytest.raises(ValueError, match="negative integer powers"):
        dataset **= -1

    assert dataset.dtype == np.int32
    assert_array_equal(dataset.data, [2, 4])


@pytest.mark.parametrize("dtype", [None, np.float64, np.float32])
def test_numeric_string_reassignment_converts_to_numeric(dtype):
    """Assigning numeric strings converts to numeric rather than storing Unicode."""
    dataset = NDDataset([1, 2]) if dtype is None else NDDataset([1, 2], dtype=dtype)
    expected_dtype = np.float64 if dtype is None else np.dtype(dtype)

    dataset.data = ["3.4", "5.6"]

    assert dataset.dtype == expected_dtype
    np.testing.assert_allclose(dataset.data, np.array([3.4, 5.6], dtype=expected_dtype))
    plus_one = dataset + 1
    assert plus_one.dtype == expected_dtype
    np.testing.assert_allclose(
        plus_one.data, np.array([4.4, 6.6], dtype=expected_dtype)
    )


def test_longdouble_operand_order_symmetry_add_and_concatenate():
    """Addition and concatenation with default float64 preserve longdouble in both orders."""
    if np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
        pytest.skip("Platform longdouble is not wider than float64")

    a = NDDataset([1.0, 2.0])
    b = NDDataset(
        [np.longdouble("1e400"), np.longdouble("2e400")],
        dtype=np.longdouble,
    )

    for res in (a + b, b + a):
        assert res.dtype == np.longdouble
        assert np.all(np.isfinite(res.data))

    for res in (scp.concatenate(a, b), scp.concatenate(b, a)):
        assert res.dtype == np.longdouble
        assert np.all(np.isfinite(res.data))

    inpl = a.copy()
    inpl += b
    assert inpl.dtype == np.longdouble
    assert np.all(np.isfinite(inpl.data))


@pytest.mark.parametrize("dtype", [np.float16, np.longdouble])
def test_filter_and_baseline_handle_float16_and_longdouble(dtype):
    """Median/window filters and polynomial baseline fits accept float16 and longdouble."""
    values = np.array([0, 1, 2, 4, 8], dtype=dtype)
    dataset = NDDataset(values, dtype=dtype)
    dataset.set_coordset(x=Coord([0.0, 1.0, 2.0, 3.0, 4.0]))

    ref = NDDataset(values.astype(np.float64))
    ref.set_coordset(x=Coord([0.0, 1.0, 2.0, 3.0, 4.0]))

    # Median and smoothing filters (both default and split mask policy)
    for method in ("median", "avg", "han"):
        for mask_policy in ("default", "split"):
            result = scp.Filter(method=method, size=3, mask_policy=mask_policy)(dataset)
            expected = scp.Filter(method=method, size=3, mask_policy=mask_policy)(ref)
            np.testing.assert_allclose(result.data, expected.data)

    # First-order polynomial baseline fit
    bl = scp.Baseline(model="polynomial", order=1).fit(dataset)
    ref_bl = scp.Baseline(model="polynomial", order=1).fit(ref)
    np.testing.assert_allclose(bl.baseline.data, ref_bl.baseline.data)
    np.testing.assert_allclose(bl.transform().data, ref_bl.transform().data)


@pytest.mark.parametrize("method", ["avg", "han", "median"])
@pytest.mark.parametrize("mask_policy", ["default", "split"])
def test_filter_rejects_longdouble_overflow_on_narrowing(method, mask_policy):
    """Filters reject finite longdouble inputs that overflow when narrowed to float64."""
    if np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
        pytest.skip("Platform longdouble is not wider than float64")

    dataset = NDDataset(
        np.array([1, 2, 3, 4, 5], dtype=np.longdouble) * np.longdouble("1e400"),
        dtype=np.longdouble,
    )
    with pytest.raises(ValueError, match="exceeds the double-precision range"):
        scp.Filter(method=method, size=3, mask_policy=mask_policy)(dataset)


def test_baseline_rejects_longdouble_overflow_on_narrowing():
    """Baseline fitting rejects finite longdouble inputs that overflow float64."""
    if np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
        pytest.skip("Platform longdouble is not wider than float64")

    dataset = NDDataset(
        np.array([1, 2, 3, 4, 5], dtype=np.longdouble) * np.longdouble("1e400"),
        dtype=np.longdouble,
    )
    dataset.set_coordset(x=Coord([0.0, 1.0, 2.0, 3.0, 4.0]))
    with pytest.raises(ValueError, match="exceeds the double-precision range"):
        scp.Baseline(model="polynomial", order=1).fit(dataset)


def test_complex_and_longdouble_concatenate_and_inplace_add():
    """Promoted complex results are not reinterpreted as interleaved real data."""
    c = NDDataset([1 + 2j, 3 + 4j], dtype="complex128")
    ld = NDDataset([1, 2], dtype="longdouble")
    expected_dtype = np.result_type(np.complex128, np.longdouble)

    cl = scp.concatenate(c, ld)
    assert cl.shape == (4,)
    assert cl.dtype == expected_dtype
    assert_array_equal(
        cl.data,
        np.array([1 + 2j, 3 + 4j, 1 + 0j, 2 + 0j], dtype=expected_dtype),
    )

    lc = scp.concatenate(ld, c)
    assert lc.shape == (4,)
    assert lc.dtype == expected_dtype
    assert_array_equal(
        lc.data,
        np.array([1 + 0j, 2 + 0j, 1 + 2j, 3 + 4j], dtype=expected_dtype),
    )

    inpl_c = c.copy()
    inpl_c += ld
    assert inpl_c.shape == (2,)
    assert inpl_c.dtype == expected_dtype
    assert_array_equal(
        inpl_c.data,
        np.array([2 + 2j, 5 + 4j], dtype=expected_dtype),
    )

    inpl_l = ld.copy()
    inpl_l += c
    assert inpl_l.shape == (2,)
    assert inpl_l.dtype == expected_dtype
    assert_array_equal(
        inpl_l.data,
        np.array([2 + 2j, 5 + 4j], dtype=expected_dtype),
    )

    # Also exercise complex promotion unconditionally on platforms where longdouble == float64
    c64 = NDDataset([1 + 2j, 3 + 4j], dtype="complex64")
    f64 = NDDataset([1.0, 2.0], dtype="float64")
    c64_f64 = scp.concatenate(c64, f64)
    assert c64_f64.shape == (4,)
    assert c64_f64.dtype == np.complex128
    assert_array_equal(
        c64_f64.data,
        np.array([1 + 2j, 3 + 4j, 1 + 0j, 2 + 0j], dtype=np.complex128),
    )
    c64_inpl = c64.copy()
    c64_inpl += f64
    assert c64_inpl.shape == (2,)
    assert c64_inpl.dtype == np.complex128
    assert_array_equal(
        c64_inpl.data,
        np.array([2 + 2j, 5 + 4j], dtype=np.complex128),
    )


def test_datetime_coord_timedelta_arithmetic_preserves_dtype():
    """Adding or subtracting a timedelta on a datetime64 Coord preserves datetime64."""
    dates = np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]")
    x = Coord(dates, rounding=False)

    shifted = x + np.timedelta64(1, "D")
    assert shifted.dtype == np.dtype("datetime64[D]")
    assert_array_equal(
        shifted.data,
        np.array(["2026-01-02", "2026-01-03"], dtype="datetime64[D]"),
    )

    shifted_back = shifted - np.timedelta64(1, "D")
    assert shifted_back.dtype == np.dtype("datetime64[D]")
    assert_array_equal(shifted_back.data, dates)

    inpl = Coord(dates.copy(), rounding=False)
    inpl += np.timedelta64(1, "D")
    assert inpl.dtype == np.dtype("datetime64[D]")
    assert_array_equal(
        inpl.data,
        np.array(["2026-01-02", "2026-01-03"], dtype="datetime64[D]"),
    )


def test_butterworth_filter_preserves_longdouble_range():
    """Butterworth filtering preserves longdouble input without double-precision narrowing."""
    if np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
        pytest.skip("Platform longdouble is not wider than float64")

    values = np.arange(20, dtype=np.longdouble) * np.longdouble("1e400")
    dataset = NDDataset(values, dtype=np.longdouble)
    dataset.set_coordset(x=Coord(np.arange(20, dtype=np.float64), units="s"))

    result = scp.Filter(method="butterworth", cutoff=0.1)(dataset)

    assert result.dtype == np.longdouble
    assert result.shape == dataset.shape
    assert np.all(np.isfinite(result.data))


@pytest.mark.parametrize("complex_dtype", ["complex64", "complex128", np.clongdouble])
def test_real_reassignment_after_astype_complex_preserves_real_values(complex_dtype):
    """Assigning real data after astype(complex) stores real values instead of interleaving."""
    d_even = NDDataset([0, 1, 2, 3]).astype(complex_dtype)
    assert d_even.dtype == np.dtype(complex_dtype)
    assert d_even.copy().dtype == np.dtype(complex_dtype)

    d_even.data = np.arange(4, dtype=float)
    assert d_even.shape == (4,)
    assert d_even.dtype == np.float64
    assert_array_equal(d_even.data, np.arange(4, dtype=float))

    d_odd = NDDataset([0, 1, 2, 3]).astype(complex_dtype)
    d_odd.data = np.arange(3, dtype=float)
    assert d_odd.shape == (3,)
    assert d_odd.dtype == np.float64
    assert_array_equal(d_odd.data, np.arange(3, dtype=float))


def test_complex64_abs_is_numerically_stable_and_preserves_mask():
    """Complex64 abs() avoids float32 sum-of-squares overflow/underflow and keeps mask."""
    z = NDDataset(
        [1e20 + 1e20j, 1e-30 + 1e-30j, 3.0 + 4.0j],
        dtype="complex64",
        mask=[False, False, True],
    )
    expected = abs(z)

    for res in (z.abs(), scp.abs(z)):
        assert res.dtype == np.float32
        assert np.all(np.isfinite(res.data))
        assert np.all(res.data > 0)
        assert_array_equal(res.data, expected.data)
        assert_array_equal(res.mask, z.mask)


def test_promoted_clongdouble_preserves_complex_behavior():
    """Promoted clongdouble datasets retain complex detection, real/imag, and abs()."""
    if np.finfo(np.longdouble).max <= np.finfo(np.float64).max:
        pytest.skip("Platform longdouble is not wider than float64")

    c = NDDataset([1 + 2j, 3 + 4j], dtype="complex128")
    ld = NDDataset([1, 2], dtype="longdouble")
    promoted = c + ld

    assert promoted.dtype == np.clongdouble
    assert_array_equal(
        promoted.data,
        np.array([2 + 2j, 5 + 4j], dtype=np.clongdouble),
    )
    assert promoted.is_complex
    assert promoted.has_complex_dims

    assert promoted.real.dtype == np.longdouble
    assert_array_equal(promoted.real.data, np.array([2, 5], dtype=np.longdouble))
    assert promoted.imag is not None
    assert promoted.imag.dtype == np.longdouble
    assert_array_equal(promoted.imag.data, np.array([2, 4], dtype=np.longdouble))

    expected_mag = np.abs(np.array([2 + 2j, 5 + 4j], dtype=np.clongdouble))
    for mag in (promoted.abs(), scp.abs(promoted), abs(promoted)):
        assert mag.dtype == np.longdouble
        np.testing.assert_allclose(mag.data, expected_mag)


def test_split_median_filter_preserves_supported_integer_dtype():
    """Split median filter preserves supported integer input dtypes such as int32."""
    dataset = NDDataset([0, 3, 5, 1, 0], dtype="int32")

    result = scp.Filter(method="median", size=3, mask_policy="split")(dataset)

    assert result.dtype == np.int32
    assert_array_equal(result.data, np.array([0, 3, 3, 1, 0], dtype=np.int32))


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
@pytest.mark.parametrize("mask_policy", ["default", "split"])
@pytest.mark.parametrize("mode", ["interp", "constant"])
@pytest.mark.parametrize("masked", [False, True])
def test_median_preserves_large_integer_values(dtype, mask_policy, mode, masked):
    high = np.iinfo(dtype).max
    values = np.array(
        [[high, high - 2, high - 1, high - 3, high], [0, high, 1, high - 1, high - 2]],
        dtype=dtype,
    )
    mask = np.zeros(values.shape, dtype=bool)
    if masked:
        mask[1] = True
    dataset = NDDataset(values, dtype=dtype, mask=mask)
    dataset.set_coordset(y=Coord([1, 2]), x=Coord(np.arange(5)))
    padding = "symmetric" if mode == "interp" else "constant"
    padded = np.pad(values, ((0, 0), (1, 1)), mode=padding)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 3, axis=1)
    expected = np.sort(windows, axis=-1)[..., 1]

    result = scp.Filter(method="median", size=3, mode=mode, mask_policy=mask_policy)(
        dataset
    )

    assert result.dtype == dtype
    assert_array_equal(result.data[~mask], expected[~mask])
    assert_array_equal(np.broadcast_to(result.mask, result.shape), mask)


@pytest.mark.parametrize(("dtype", "cval"), [(np.int64, 1e20), (np.uint64, -1.0)])
@pytest.mark.parametrize("mask_policy", ["default", "split"])
def test_median_preserves_integer_ranks_with_out_of_range_padding(
    dtype, cval, mask_policy
):
    high = np.iinfo(dtype).max
    values = np.array([high, high - 2, high - 1, high - 3, high], dtype=dtype)
    dataset = NDDataset(values, dtype=dtype)
    padded = [int(cval), *(int(value) for value in values), int(cval)]
    expected = np.array(
        [sorted(padded[i : i + 3])[1] for i in range(len(values))], dtype=dtype
    )

    result = scp.Filter(
        method="median", size=3, mode="constant", cval=cval, mask_policy=mask_policy
    )(dataset)

    assert result.dtype == dtype
    assert_array_equal(result.data, expected)


@pytest.mark.parametrize("mask_policy", ["default", "split"])
def test_median_rejects_selected_padding_outside_integer_dtype(mask_policy):
    dataset = NDDataset([1, 2], dtype=np.uint64)
    median = scp.Filter(
        method="median", size=5, mode="constant", cval=-1, mask_policy=mask_policy
    )

    with pytest.raises(ValueError, match="uint64 cannot represent median padding"):
        median(dataset)

    assert dataset.dtype == np.uint64
    assert_array_equal(dataset.data, [1, 2])
