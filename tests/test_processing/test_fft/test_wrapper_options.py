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


def test_zero_fill_rejects_overflowing_integer_coordinate():
    last = np.iinfo(np.int64).max
    axis = np.array([last - 20010, last - 10005, last], dtype=np.int64)
    source = NDDataset(np.arange(3.0), coordset=[Coord(axis, rounding=False)])

    with pytest.raises(ValueError, match="Cannot represent the coordinate spacing"):
        source.zf_size(size=4)

    np.testing.assert_array_equal(source.x._data, axis, strict=True)
