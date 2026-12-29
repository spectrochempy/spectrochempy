# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

import copy

import numpy as np
import pytest

from spectrochempy import Coord
from spectrochempy import NDDataset
from spectrochempy import ur


def _apodization_dataset():
    return NDDataset(
        np.arange(1.0, 16.0).reshape(3, 5),
        coordset=[Coord(np.arange(3.0)), Coord(np.arange(5.0))],
    )


def _phasing_dataset():
    dataset = NDDataset(
        (np.arange(1.0, 16.0).reshape(3, 5) + 1.0j).astype(complex),
        coordset=[
            Coord(np.arange(3.0), units="Hz"),
            Coord(np.arange(5.0), units="Hz"),
        ],
    )
    dataset.meta.phased = [True, True]
    dataset.meta.phc0 = [0 * ur.degree, 0 * ur.degree]
    dataset.meta.phc1 = [0 * ur.degree, 0 * ur.degree]
    dataset.meta.pivot = [0 * ur.Hz, 0 * ur.Hz]
    dataset.meta.exptc = [0 / ur.Hz, 0 / ur.Hz]
    return dataset


@pytest.mark.parametrize(("name", "alpha"), [("hamming", 0.54), ("hann", 0.5)])
def test_hamming_wrappers_forward_dimension_and_preserve_source(name, alpha):
    source = _apodization_dataset()
    source_data = source.data.copy()

    result = getattr(source, name)(dim="y")
    expected = source.general_hamming(alpha=alpha, dim="y")

    np.testing.assert_allclose(result.data, expected.data)
    np.testing.assert_array_equal(source.data, source_data)


def test_hann_forwards_axis_alias():
    source = _apodization_dataset()

    result = source.hann(axis=0)
    expected = source.general_hamming(alpha=0.5, axis=0)

    np.testing.assert_allclose(result.data, expected.data)


@pytest.mark.parametrize(("name", "alpha"), [("hamming", 0.54), ("hann", 0.5)])
def test_hamming_wrappers_forward_inplace_and_retapod(name, alpha):
    source = _apodization_dataset()
    original = source.data.copy()

    result = getattr(source, name)(dim="y", inplace=True)

    assert result is source
    assert not np.array_equal(source.data, original)

    dataset = _apodization_dataset()
    result, window = getattr(dataset, name)(dim="y", retapod=True)
    expected, expected_window = dataset.general_hamming(
        alpha=alpha, dim="y", retapod=True
    )
    np.testing.assert_allclose(result.data, expected.data)
    np.testing.assert_allclose(window.data, expected_window.data)


def test_pk_exp_forwards_dimension_and_preserves_source():
    source = _phasing_dataset()
    source_data = source.data.copy()

    result = source.pk_exp(phc0=30, exptc=1, dim="y")
    expected = source.pk(phc0=30, phc1=0, exptc=1, dim="y")

    np.testing.assert_allclose(result.data, expected.data)
    np.testing.assert_array_equal(source.data, source_data)


def test_pk_exp_forwards_axis_alias_and_inplace():
    axis_source = _phasing_dataset()
    axis_result = axis_source.pk_exp(phc0=30, exptc=1, axis=0)
    axis_expected = axis_source.pk(phc0=30, phc1=0, exptc=1, axis=0)
    np.testing.assert_allclose(axis_result.data, axis_expected.data)

    source = _phasing_dataset()
    original = source.data.copy()
    result = source.pk_exp(phc0=30, exptc=1, dim="y", inplace=True)

    assert result is source
    assert not np.array_equal(source.data, original)


@pytest.mark.parametrize(
    ("name", "alpha", "options"),
    [
        ("hamming", 0.54, {"inv": True}),
        ("hann", 0.5, {"rev": True}),
    ],
)
def test_hamming_wrappers_forward_window_options(name, alpha, options):
    source = _apodization_dataset()

    result = getattr(source, name)(**options)
    expected = source.general_hamming(alpha=alpha, **options)

    np.testing.assert_allclose(result.data, expected.data)


def test_pk_exp_inplace_preserves_buffer_isolation_and_single_history_entry():
    source = _phasing_dataset()
    source.annotate("Synthetic source")
    previous_history = source.history_entries
    data_alias = source.data
    original = data_alias.copy()
    data_alias.flags.writeable = False

    result = source.pk_exp(phc0=30, exptc=1, inplace=True)

    assert result is source
    np.testing.assert_array_equal(data_alias, original)
    assert not np.shares_memory(result.data, data_alias)
    assert result.data.flags.writeable
    assert result.history_entries[:-1] == previous_history
    assert len(result.history_entries) == len(previous_history) + 1
    assert result.history_entries[-1]["message"].startswith(
        "Applied pk phasing on dimension"
    )


@pytest.mark.parametrize("name", ["pk", "pk_exp"])
def test_phasing_rejects_inverse_before_mutating_source(name):
    source = _phasing_dataset()
    source.annotate("Synthetic source")
    source.meta.sample_name = "inverse rejection"
    original_data = source.data.copy()
    original_dims = list(source.dims)
    original_meta = copy.deepcopy(source.meta)
    original_history = source.history_entries

    with pytest.raises(NotImplementedError, match="Inverse phasing is not implemented"):
        getattr(source, name)(
            phc0=30,
            exptc=1,
            dim="y",
            inplace=True,
            inv=True,
        )

    np.testing.assert_array_equal(source.data, original_data)
    assert source.dims == original_dims
    assert source.meta == original_meta
    assert source.history_entries == original_history


@pytest.mark.parametrize("name", ["pk", "pk_exp"])
def test_phasing_inv_false_matches_default(name):
    source = _phasing_dataset()
    options = {"phc0": 30, "exptc": 1, "dim": "y"}

    default = getattr(source, name)(**options)
    explicit = getattr(source, name)(**options, inv=False)

    np.testing.assert_allclose(explicit.data, default.data)
    assert explicit.dims == default.dims
    assert explicit.meta == default.meta


def test_fft_leaves_phasing_to_pk():
    values = np.arange(8.0) + 1.0j
    source = NDDataset(values, coordset=[Coord(np.arange(8.0), units="s")])
    source.meta.phc0 = [30 * ur.degree]
    source.meta.td = [values.size]
    transformed = source.fft()
    expected = np.fft.fftshift(np.fft.fft(values))
    np.testing.assert_allclose(transformed.data, expected)
    assert all(entry["operation"] != "pk" for entry in transformed.history_entries)
    np.testing.assert_allclose(
        transformed.pk(phc0=30).data, expected * np.exp(1j * np.pi / 6)
    )
    assert source.meta.phc0 == [30 * ur.degree]


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("fft", {"size": 6}),
        ("fft", {"si": 6}),
        ("fft", {"size": 6, "sizeff": 6}),
        ("fft", {"si": 6, "tdeff": 6}),
        ("zf_size", {"size": 6}),
    ],
)
def test_short_target_preserves_inplace_input(name, options):
    data = np.ones((9, 4), dtype=complex)
    source = NDDataset(data.copy(), coordset=[Coord.arange(9), Coord.arange(4)])
    history = copy.deepcopy(source.history)
    with pytest.raises(ValueError, match=r"size \(6\).*9 points.*'y'.*slice"):
        getattr(source, name)(dim="y", inplace=True, **options)
    np.testing.assert_array_equal(source.data, data)
    assert source.dims == ["y", "x"]
    np.testing.assert_array_equal(source.y.data, np.arange(9))
    assert source.history == history


def test_forward_fft_effective_length_is_distinct_from_target_size():
    source = NDDataset(
        np.ones(9, dtype=complex), coordset=[Coord.arange(9, units="us")]
    )
    assert source.fft(size=9).size == 9
    expected = source[:6].fft(size=16)
    for options in ({"size": 16, "tdeff": 6}, {"si": 16, "sizeff": 6}):
        np.testing.assert_allclose(source.fft(**options).data, expected.data)


@pytest.mark.parametrize("axis", [np.arange(5) / 10, np.arange(4.0, -1.0, -1.0)])
def test_zero_fill_preserves_coordinates_without_td(axis):
    source = NDDataset(np.arange(5.0), coordset=[Coord(axis)])
    result = source.zf_size(size=6)
    assert result.x.size == result.size == 6
    np.testing.assert_allclose(result.x.data[:5], axis)
    np.testing.assert_allclose(result.x.data[-1], axis[-1] + axis[1] - axis[0])


@pytest.mark.parametrize("direction", [1, -1])
def test_zero_fill_extends_large_integer_coordinates_exactly(direction):
    origin = 2**53
    axis = origin + direction * np.arange(5, dtype=np.int64)
    source = NDDataset(
        np.arange(5.0), coordset=[Coord(axis, dtype=np.int64, rounding=False)]
    )

    result = source.zf_size(size=8)

    expected = origin + direction * np.arange(8, dtype=np.int64)
    np.testing.assert_array_equal(result.x._data, expected, strict=True)
    np.testing.assert_array_equal(result.x.data, expected, strict=True)


def test_zero_fill_extends_integer_coordinate_at_float_precision_boundary():
    origin = 2**53
    axis = np.array([origin - 6, origin - 3, origin], dtype=np.uint64)
    source = NDDataset(np.arange(3.0), coordset=[Coord(axis, rounding=False)])

    result = source.zf_size(size=4)

    expected = np.array([origin - 6, origin - 3, origin, origin + 3], dtype=np.uint64)
    np.testing.assert_array_equal(result.x._data, expected, strict=True)


def test_identical_factory_data_assignment_preserves_stored_integer_bounds():
    coord = Coord.linspace(252, 254, 3, dtype=np.uint8, rounding=False)
    coord.data = coord.data
    dataset = NDDataset(np.ones(3), coordset=[coord])

    assert dataset.x.dtype == np.dtype(np.uint8)
    with pytest.raises(ValueError, match="Cannot represent the coordinate spacing"):
        dataset.zf_size(size=5)


def test_zero_fill_rejects_overflowing_integer_coordinate():
    last = np.iinfo(np.int64).max
    axis = np.array([last - 20010, last - 10005, last], dtype=np.int64)
    source = NDDataset(np.arange(3.0), coordset=[Coord(axis, rounding=False)])

    with pytest.raises(ValueError, match="Cannot represent the coordinate spacing"):
        source.zf_size(size=4)

    np.testing.assert_array_equal(source.x._data, axis, strict=True)


@pytest.mark.parametrize("rounding", [False, True])
def test_inverse_fft_uses_exact_span_of_descending_unsigned_coord(rounding):
    axis = np.arange(7, -1, -1, dtype=np.int64).astype(np.uint64)
    source = NDDataset(
        np.ones(8, dtype=complex), coordset=[Coord(axis, rounding=rounding)]
    )

    result = source.ifft()

    assert result.x.units == ur.us
    np.testing.assert_allclose(result.x.data, np.linspace(0, 1, 8), atol=5e-4)


def test_inverse_fft_preserves_warning_for_zero_span_float_coord():
    source = NDDataset(
        [1.0 + 0j, 0, 0, 0], coordset=[Coord(np.zeros(4), rounding=False)]
    )

    with pytest.warns(RuntimeWarning, match="divide by zero"):
        source.ifft(inplace=True)

    assert source.x.units == ur.us
    assert np.isnan(source.x.data[0])
    assert np.all(np.isposinf(source.x.data[1:]))


@pytest.mark.parametrize("rounding", [False, True])
@pytest.mark.parametrize("operation", ["subtract", "negative_add"])
def test_large_unsigned_axis_can_be_centered_before_zero_fill(rounding, operation):
    origin = 2**53
    axis = Coord.arange(origin, origin + 6, 2, dtype=np.uint64, rounding=rounding)
    centered = (
        axis - (origin + 4) if operation == "subtract" else axis + (-(origin + 4))
    )

    np.testing.assert_array_equal(centered.data, [-4, -2, 0])
    padded = NDDataset(np.ones(3), coordset=[centered]).zf_size(size=4)
    np.testing.assert_array_equal(padded.x.data, [-4, -2, 0, 2])


@pytest.mark.parametrize("shift", [-3, 260])
def test_explicit_unsigned_axis_keeps_inplace_shift_casting_rules(shift):
    coord = Coord([1, 2, 3], dtype=np.uint8, rounding=False)

    with pytest.raises(OverflowError):
        coord += shift

    np.testing.assert_array_equal(
        coord.data, np.array([1, 2, 3], dtype=np.uint8), strict=True
    )
    assert coord.spacing == 1


@pytest.mark.parametrize("dtype", [None, np.uint64])
def test_reflected_origin_subtraction_preserves_large_unsigned_differences(dtype):
    origin = 2**53
    axis = Coord(
        np.array([origin, origin + 1, origin + 2], dtype=np.uint64),
        dtype=dtype,
        rounding=False,
    )

    np.testing.assert_array_equal((1 - axis).data, [1 - origin, -origin, -origin - 1])
    np.testing.assert_array_equal((np.uint64(origin + 3) - axis).data, [3, 2, 1])
    np.testing.assert_array_equal(
        np.subtract(np.uint64(origin + 3), axis).data, [3, 2, 1]
    )


@pytest.mark.parametrize("scalar_type", [float, np.array])
@pytest.mark.parametrize("units", [None, "s"])
def test_reflected_scalar_subtraction_does_not_pre_negate_unsigned_axis(
    scalar_type, units
):
    origin = 2**53
    axis = Coord.arange(
        origin, origin + 6, 2, dtype=np.uint64, rounding=False, units=units
    )
    scalar = scalar_type(origin + 4)

    np.testing.assert_array_equal((scalar - axis).data, [4, 2, 0])
    reflected = np.subtract(scalar, axis)
    np.testing.assert_array_equal(reflected.data, [4, 2, 0])
    assert reflected.units == axis.units


def test_negating_inferred_unsigned_coordinates_produces_signed_values():
    origin = 2**53
    axis = Coord.arange(origin, origin + 6, 2, dtype=np.uint64, rounding=False)
    expected = [-origin, -origin - 2, -origin - 4]

    np.testing.assert_array_equal((-axis).data, expected)
    np.testing.assert_array_equal(np.negative(axis).data, expected)
    np.testing.assert_array_equal((axis * -1).data, expected)


def test_unitful_unsigned_origin_shift_can_exceed_signed_integer_range():
    origin = 2**63 + 5
    axis = Coord(
        np.array([origin, origin + 1, origin + 2], dtype=np.uint64),
        units="m",
        rounding=False,
    )

    forward = axis - origin * ur.m
    reflected = origin - axis
    reflected_ufunc = np.subtract(origin, axis)

    np.testing.assert_array_equal(forward.data, [0, 1, 2])
    assert forward.units == ur.m
    for result in (reflected, reflected_ufunc):
        np.testing.assert_array_equal(result.data, [0, -1, -2])
        assert result.units == ur.m


def test_scaling_signed_axis_can_cross_signed_integer_range_before_padding():
    axis = Coord([2**62, 2**62 + 1024, 2**62 + 2048], rounding=False)
    scaled = axis * 2
    expected = np.uint64(2**63) + np.arange(4, dtype=np.uint64) * 2048

    np.testing.assert_array_equal(scaled.data, expected[:3], strict=True)
    padded = NDDataset(np.ones(3), coordset=[scaled]).zf_size(size=4)
    np.testing.assert_array_equal(padded.x.data, expected, strict=True)


def test_reflected_origin_subtraction_does_not_pre_negate_signed_minimum():
    origin = np.iinfo(np.int64).min
    axis = Coord([origin, origin + 1, origin + 2], rounding=False)

    np.testing.assert_array_equal((origin - axis).data, [0, -1, -2])
    np.testing.assert_array_equal(np.subtract(origin, axis).data, [0, -1, -2])


@pytest.mark.parametrize("rounding", [False, True])
def test_long_padding_promotes_float32_grid_at_integer_precision_boundary(rounding):
    start = 2**24 - 3
    coord = Coord(start + np.arange(3), rounding=rounding)
    coord.astype(np.float32)
    dataset = NDDataset(np.ones(3), coordset=[coord])

    padded = dataset.zf_size(size=6)

    np.testing.assert_array_equal(
        padded.x.data, (start + np.arange(6)).astype(np.float64), strict=True
    )
    assert padded.x.spacing == 1


def test_long_padding_promotes_float_grid_at_integer_precision_boundary():
    origin = 2**53
    axis = np.array([origin - 12, origin - 9, origin - 6], dtype=np.int64)
    source = NDDataset(np.arange(3.0), coordset=[Coord(axis, rounding=False)])

    assert source.x.dtype == np.dtype(float)
    result = source.zf_size(size=6)

    np.testing.assert_array_equal(
        result.x.data, origin - 12 + 3 * np.arange(6, dtype=np.int64), strict=True
    )
    assert result.x.spacing == 3


@pytest.mark.parametrize("rounding", [False, True])
def test_copied_explicit_unsigned_dtype_limits_zero_filling(rounding, tmp_path):
    source = NDDataset(
        np.ones(3),
        coordset=[Coord([253, 254, 255], dtype=np.uint8, rounding=rounding)],
    )

    restored = NDDataset.load(source.write(tmp_path / "uint8-limits.scp"))
    for dataset in (source, source.copy(), restored):
        dataset.x.linearize()
        with pytest.raises(ValueError, match="Cannot represent the coordinate spacing"):
            dataset.zf_size(size=4, inplace=True)

        np.testing.assert_array_equal(
            dataset.x.data, np.array([253, 254, 255], dtype=np.uint8), strict=True
        )
        assert dataset.shape == (3,)


def test_padding_through_zero_preserves_large_integer_offsets():
    step = 2**51 - 1
    source = NDDataset(
        np.ones(3), coordset=[Coord([-3 * step, -2 * step, -step], rounding=False)]
    )

    result = source.zf_size(size=8)

    np.testing.assert_array_equal(
        result.x.data, np.arange(-3, 5, dtype=np.int64) * step
    )


@pytest.mark.parametrize("step", [1e18, 1e19])
def test_zero_filling_preserves_large_float_grid(step):
    source = NDDataset(np.ones(3), coordset=[Coord(np.arange(3) * step)])

    result = source.zf_size(size=4)

    np.testing.assert_array_equal(result.x.data, np.arange(4) * step, strict=True)


def test_padded_point_is_not_rounded_onto_previous_point():
    origin = 2**53
    source = NDDataset(
        np.ones(3), coordset=[Coord(origin - np.arange(24, 21, -1, dtype=np.int64))]
    )

    result = source.zf_size(size=4)

    np.testing.assert_array_equal(
        result.x.data, origin - np.arange(24, 20, -1, dtype=float), strict=True
    )


def test_successive_padding_remains_exact_across_float_limit():
    origin = 2**53
    source = NDDataset(
        np.ones(3),
        coordset=[Coord([origin - 10, origin - 7, origin - 4], rounding=False)],
    )

    staged = source.zf_size(size=5).zf_size(size=6)
    direct = source.zf_size(size=6)

    np.testing.assert_array_equal(staged.x.data, direct.x.data, strict=True)
    assert staged.x.data[-1] == origin + 5


@pytest.mark.parametrize("size", [4, 32])
def test_large_float_axis_remains_float_when_its_grid_is_not_integer_exact(size):
    step = 1e18 + 128
    source = NDDataset(
        np.ones(3), coordset=[Coord(np.arange(3) * step, rounding=False)]
    )

    result = source.zf_size(size=size)

    assert result.x.dtype == np.dtype(float)
    np.testing.assert_allclose(result.x.data, np.arange(size) * step)


@pytest.mark.parametrize("size", [12, 20000])
def test_integral_float_input_keeps_long_padding_float(size):
    step = 1e15
    source = NDDataset(
        np.ones(3), coordset=[Coord(np.arange(3) * step, rounding=False)]
    )

    result = source.zf_size(size=size)

    np.testing.assert_array_equal(result.x.data, np.arange(size) * step, strict=True)
    result.x.data[0] = 0.5
    assert result.x.data[0] == 0.5


def test_native_roundtrip_keeps_exact_padding_of_float_stored_integer_grid(tmp_path):
    origin = 2**53
    source = NDDataset(
        np.ones(3),
        coordset=[Coord([origin - 10, origin - 7, origin - 4], rounding=False)],
    )
    restored = NDDataset.load(source.write(tmp_path / "integer-grid-as-float.scp"))

    result = restored.zf_size(size=6)

    np.testing.assert_array_equal(
        result.x.data, origin - 10 + 3 * np.arange(6, dtype=np.int64), strict=True
    )


@pytest.mark.parametrize("change", ["arithmetic", "direct"])
@pytest.mark.parametrize(("step", "size"), [(1e15, 12), (1e15, 20000), (1e18, 32)])
def test_changed_float_axis_does_not_inherit_integer_padding_policy(change, step, size):
    axis = Coord([0, 1, 2], rounding=False)
    if change == "arithmetic":
        axis = axis * step
    else:
        axis.data[:] = np.arange(3) * step
    source = NDDataset(np.ones(3), coordset=[axis])

    result = source.zf_size(size=size)

    np.testing.assert_array_equal(result.x.data, np.arange(size) * step, strict=True)
    result.x.data[0] = 0.5
    assert result.x.data[0] == 0.5


@pytest.mark.parametrize("selection", [[0, 1, 3], [3, 1, 0], [2, 1, 3]])
def test_irregular_selection_of_integer_origin_axis_cannot_be_padded(selection):
    source = NDDataset(np.ones(4), coordset=[Coord([0, 1, 2, 3])])
    selected = source[selection]

    assert not selected.x.linear
    assert selected.zf_size(size=4) is selected


def test_default_rounded_integer_origin_data_is_a_copy():
    source = NDDataset(np.ones(3), coordset=[Coord([1, 2, 3])])

    displayed = source.x.data
    displayed[1] = 0.5
    result = source.zf_size(size=4)

    np.testing.assert_array_equal(source.x.data, [1.0, 2.0, 3.0], strict=True)
    np.testing.assert_array_equal(result.x.data, [1.0, 2.0, 3.0, 4.0], strict=True)


def test_successive_padding_is_exact_with_large_span_inside_float_bounds():
    step = 2**53 // 5 - 1
    source = NDDataset(
        np.ones(3), coordset=[Coord([-4 * step, -3 * step, -2 * step], rounding=False)]
    )

    staged = source.zf_size(size=8).zf_size(size=10)
    direct = source.zf_size(size=10)

    np.testing.assert_array_equal(staged.x.data, direct.x.data, strict=True)
    np.testing.assert_array_equal(staged.x.data, np.arange(-4, 6) * step)


def test_reconstructing_edited_integer_origin_does_not_replace_the_samples(tmp_path):
    coord = Coord([0, 10001, 20002])
    coord[1] = 10002

    dataset = NDDataset(np.ones(3), coordset=[coord])
    restored = NDDataset.load(dataset.write(tmp_path / "edited-axis.scp"))

    for candidate in (coord, Coord(Coord(coord)), dataset.x, Coord(restored.x)):
        assert not candidate.linear
        np.testing.assert_array_equal(
            candidate.data, [0.0, 10002.0, 20002.0], strict=True
        )
    assert dataset.zf_size(size=4) is dataset
    assert restored.zf_size(size=4) is restored


@pytest.mark.parametrize("inplace", [False, True])
def test_rescaled_integer_origin_keeps_ordinary_float_linearity(inplace):
    coord = Coord([0, 1, 2, 3])
    if inplace:
        coord *= 0.1
    else:
        coord = coord * 0.1
    dataset = NDDataset(np.ones(4), coordset=[coord])

    assert coord.linear
    assert dataset.x.linear
    np.testing.assert_allclose(dataset.zf_size(size=6).x.data, np.arange(6) * 0.1)


def test_restoring_edited_grid_reestablishes_linearity_after_copy(tmp_path):
    coord = Coord([0, 1, 2], rounding=False)
    coord[1] = 1.25
    source = NDDataset(np.ones(3), coordset=[coord])
    restored = NDDataset.load(source.write(tmp_path / "recover-grid.scp"))

    for dataset in (source, restored):
        assert not dataset.x.linear
        dataset.x[1] = 1
        assert dataset.x.linear
        np.testing.assert_array_equal(dataset.zf_size(size=4).x.data, np.arange(4))


@pytest.mark.parametrize("rounding", [False, True])
def test_restoring_irregular_selection_does_not_make_it_linear(rounding):
    coord = Coord([0, 1, 2, 3], rounding=rounding)[[0, 1, 3]]
    coord[2] = 2
    restored = Coord(coord, copy=True)
    restored[2] = 3

    assert not restored.linear


@pytest.mark.parametrize("inplace", [False, True])
def test_integral_shift_keeps_exact_axis_after_reconstruction(inplace):
    coord = Coord([1, 10002, 20003])
    if inplace:
        coord += 1
    else:
        coord = coord + 1
    dataset = NDDataset(np.ones(3), coordset=[coord])

    np.testing.assert_array_equal(dataset.x.data, [2.0, 10003.0, 20004.0], strict=True)
    assert dataset.trapezoid().data.item() == 20002
    assert dataset.zf_size(size=4).x.data[-1] == 30005


@pytest.mark.parametrize("size", [8, 16])
def test_laser_calibration_clears_precalibration_integer_reference(size):
    coord = Coord(range(size))
    coord.set_laser_frequency()
    dataset = NDDataset(np.ones(size), coordset=[coord])

    assert coord.linear
    assert dataset.zf_size(size=size * 2).size == size * 2


@pytest.mark.parametrize("rounding", [False, True])
def test_fractional_edit_can_be_linearized_as_floats(rounding):
    coord = Coord(range(4), rounding=rounding)
    coord[:] = np.arange(4) / 10
    coord.linearize()
    dataset = NDDataset(np.ones(4), coordset=[coord])

    assert coord.linear
    np.testing.assert_allclose(dataset.zf_size(size=6).x.data, np.arange(6) / 10)


def test_integral_edit_undergoes_exact_padding_after_relinearization():
    origin = 2**53
    coord = Coord([0, 3, 6], rounding=False)
    coord.data[:] = [origin - 10, origin - 7, origin - 4]
    coord.linearize()
    dataset = NDDataset(np.ones(3), coordset=[coord])

    result = dataset.zf_size(size=6)

    np.testing.assert_array_equal(
        result.x.data, origin - 10 + 3 * np.arange(6, dtype=np.int64), strict=True
    )


@pytest.mark.parametrize("inplace", [False, True])
def test_arithmetic_does_not_make_an_edited_integer_grid_trusted(inplace):
    origin = 2**53
    coord = Coord([0, 3, 6], rounding=False)
    coord[:] = [origin - 10, origin - 7, origin - 4]
    reference = NDDataset(np.ones(3), coordset=[coord]).zf_size(size=6)

    if inplace:
        coord += 0
    else:
        coord = coord + 0
    result = NDDataset(np.ones(3), coordset=[coord]).zf_size(size=6)

    np.testing.assert_array_equal(result.x.data, reference.x.data, strict=True)


def test_unit_conversion_does_not_make_an_edited_integer_grid_trusted():
    coord = Coord([0, 1, 2], units="week", rounding=False)
    last = 2**53 // 7
    coord[:] = [last - 2, last - 1, last]

    converted = coord.to("day")
    padded = NDDataset(np.ones(3), coordset=[converted]).zf_size(size=6)

    assert padded.x.dtype == np.dtype(float)
    np.testing.assert_array_equal(padded.x.data, np.arange(last - 2, last + 4) * 7.0)


def test_same_unit_conversion_does_not_make_an_edited_slice_trusted():
    origin = 2**53
    coord = Coord([0, 3, 6, 9], units="s", rounding=False)
    coord[:] = [origin - 10, origin - 7, origin - 4, 0]
    converted = coord.to("s")[:3]

    padded = NDDataset(np.ones(3), coordset=[converted]).zf_size(size=6)

    assert padded.x.dtype == np.dtype(float)


@pytest.mark.parametrize("rounding", [False, True])
def test_padding_reestablishes_reference_after_repairing_irregular_selection(rounding):
    coord = Coord([0, 1, 2, 3], rounding=rounding)[[0, 1, 3]]
    coord[2] = 2
    dataset = NDDataset(np.ones(3), coordset=[coord])

    first = dataset.zf_size(size=4)
    second = first.zf_size(size=5)

    assert first.x.linear
    np.testing.assert_array_equal(second.x.data, np.arange(5))


@pytest.mark.parametrize("size", [3, 4])
def test_fractional_edit_keeps_rounded_padding_and_can_be_padded_twice(size):
    coord = Coord(range(size))
    coord[:] = np.arange(size) / 10
    dataset = NDDataset(np.ones(size), coordset=[coord])

    assert dataset.x.linear
    padded = dataset.zf_size(size=6)
    assert padded.x.linear
    np.testing.assert_allclose(padded.zf_size(size=8).x.data, np.arange(8) / 10)


def test_unit_conversion_can_be_padded_twice_with_rounding_enabled():
    original = Coord([0, 1, 2], rounding=False, units="s")
    coord = Coord(original, rounding=True).to("min")
    dataset = NDDataset(np.ones(3), coordset=[coord])

    padded = dataset.zf_size(size=6)
    assert padded.x.linear
    assert padded.zf_size(size=8).size == 8


def test_single_point_slice_keeps_zero_fill_validation():
    coord = Coord([0, 1, 2], rounding=False)[:1]
    dataset = NDDataset([1.0], coordset=[coord])

    assert dataset.x.linear
    with pytest.raises(ValueError, match="at least two coordinate samples"):
        dataset.zf_size(size=3)


def test_edited_single_point_slice_preserves_linearity_on_load(tmp_path):
    coord = Coord([0, 1, 2])[:1]
    dataset = NDDataset([1.0], coordset=[coord])
    dataset.x[0] = 0.1
    assert dataset.x.linear

    restored = NDDataset.load(dataset.write(tmp_path / "edited-singleton.scp"))

    assert restored.x.linear
    np.testing.assert_array_equal(restored.x.data, dataset.x.data)
    with pytest.raises(ValueError, match="at least two coordinate samples"):
        restored.zf_size(size=3)


@pytest.mark.parametrize("rounding", [False, True])
def test_slice_excluding_edited_point_recovers_exact_padding(rounding):
    origin = 2**53
    coord = Coord([origin - 13, origin - 10, origin - 7, origin - 4], rounding=rounding)
    coord[0] = 0
    dataset = NDDataset(np.ones(3), coordset=[coord[1:]])

    result = dataset.zf_size(size=6)

    np.testing.assert_array_equal(
        result.x.data, origin - 10 + 3 * np.arange(6, dtype=np.int64), strict=True
    )


def test_fractional_edit_keeps_other_integer_samples_exact_when_sliced():
    values = 2**49 - 40013 + 10001 * np.arange(5, dtype=np.int64)
    coord = Coord(values)
    coord[0] = 0.5

    np.testing.assert_array_equal(coord.data[1:], values[1:])
    dataset = NDDataset(np.ones(4), coordset=[coord[1:]])

    np.testing.assert_array_equal(dataset.x.data, values[1:])
    assert dataset.x.spacing == 10001


def test_fractional_edit_uses_historical_float_tolerance_on_reconstruction():
    coord = Coord([0, 1, 2])
    coord[1] = 1.0006
    dataset = NDDataset(np.ones(3), coordset=[coord])

    assert dataset.x.linear
    np.testing.assert_array_equal(dataset.x.data, [0.0, 1.0, 2.0], strict=True)
    assert dataset.zf_size(size=4).size == 4
