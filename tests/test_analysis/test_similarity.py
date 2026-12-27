# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
import warnings

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis import similarity
from spectrochempy.analysis.similarity import angle
from spectrochempy.analysis.similarity import cosine
from spectrochempy.utils.exceptions import CoordinatesMismatchError

SQRT1_2 = np.sqrt(0.5)


def _spectra(data=None, **kwargs):
    data = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]] if data is None else data
    data = np.asarray(data, dtype=float)
    return scp.NDDataset(
        data,
        coordset=[
            scp.Coord(10.0 * np.arange(1, data.shape[0] + 1), title="time", units="s"),
            scp.Coord(
                np.arange(1.0, data.shape[1] + 1), title="wavenumber", units="cm^-1"
            ),
        ],
        **kwargs,
    )


def _tensor():
    rng = np.random.default_rng(7)
    data = rng.normal(size=(4, 3, 5))
    return scp.NDDataset(
        data,
        coordset=[
            scp.Coord([1.0, 2.0, 3.0, 4.0], title="cycle"),
            scp.Coord([0.0, 0.5, 1.0], title="phase"),
            scp.Coord.linspace(1000.0, 2000.0, 5, title="wavenumber", units="cm^-1"),
        ],
        name="tensor",
    )


def _reference_cosine(a, b):
    a = np.ravel(a)
    b = np.ravel(b)
    return a @ b / np.sqrt((a @ a) * (b @ b))


def test_cosine_and_angle_are_exposed_at_the_package_root():
    assert scp.cosine is cosine
    assert scp.angle is angle
    assert {"cosine", "angle"} <= set(dir(scp))


def test_all_pairs_without_y_hand_values_and_coordinates():
    X = _spectra()
    result = cosine(X)

    expected = [[1.0, SQRT1_2, 0.0], [SQRT1_2, 1.0, 0.5], [0.0, 0.5, 1.0]]
    np.testing.assert_allclose(result.data, expected, atol=1e-12)
    assert result.dims == ["y", "x"]
    for dim in ("y", "x"):
        coord = result.coordset[dim]
        np.testing.assert_array_equal(coord.data, [10.0, 20.0, 30.0])
        assert coord.title == "time"
        assert coord.units == scp.ur.s
    assert result.units is None
    assert not result.is_masked


def test_all_pairs_with_y_uses_y_items_on_columns():
    X = _spectra()
    Y = scp.NDDataset(
        [[0.0, 0.0, 2.0], [3.0, 0.0, 0.0]],
        coordset=[
            scp.Coord(labels=["c1", "c2"], title="component"),
            X.coordset["x"].copy(),
        ],
    )
    result = cosine(X, Y, pairs="all")

    expected = [[0.0, 1.0], [0.0, SQRT1_2], [SQRT1_2, 0.0]]
    np.testing.assert_allclose(result.data, expected, atol=1e-12)
    assert result.shape == (3, 2)
    np.testing.assert_array_equal(result.coordset["y"].data, [10.0, 20.0, 30.0])
    assert list(result.coordset["x"].labels) == ["c1", "c2"]


def test_paired_hand_values_and_item_coordinates():
    X = _spectra()
    Y = _spectra([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    result = cosine(X, Y)

    np.testing.assert_allclose(result.data, [1.0, SQRT1_2, SQRT1_2], atol=1e-12)
    assert result.dims == ["y"]
    np.testing.assert_array_equal(result.coordset["y"].data, [10.0, 20.0, 30.0])


def test_consecutive_hand_values_carry_coordinates_of_later_items():
    result = cosine(_spectra(), pairs="consecutive")

    np.testing.assert_allclose(result.data, [SQRT1_2, 0.5], atol=1e-12)
    np.testing.assert_array_equal(result.coordset["y"].data, [20.0, 30.0])


def test_whole_cycles_of_a_tensor_with_tuple_dim():
    T = _tensor()
    data = T.data

    consecutive = cosine(T, dim=("y", "x"), pairs="consecutive")
    expected = [_reference_cosine(data[k], data[k + 1]) for k in range(3)]
    np.testing.assert_allclose(consecutive.data, expected, rtol=1e-12)
    assert consecutive.dims == ["z"]
    np.testing.assert_array_equal(consecutive.coordset["z"].data, [2.0, 3.0, 4.0])

    matrix = cosine(T, dim=("y", "x"))
    expected = [
        [_reference_cosine(data[i], data[j]) for j in range(4)] for i in range(4)
    ]
    np.testing.assert_allclose(matrix.data, expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(matrix.coordset["x"].data, [1.0, 2.0, 3.0, 4.0])

    # Mixed names and positions describe the same flattened vectors.
    np.testing.assert_allclose(
        cosine(T, axis=(1, -1), pairs="consecutive").data, consecutive.data
    )


def test_tuple_order_applies_to_datasets_stored_in_another_dim_order():
    T = _tensor()
    other = T.copy()
    other.data = np.random.default_rng(5).normal(size=T.shape)
    Y = other.transpose()
    assert Y.dims == ["x", "y", "z"]

    result = cosine(T, Y, dim=("y", "x"))
    expected = [_reference_cosine(T.data[k], other.data[k]) for k in range(4)]
    np.testing.assert_allclose(result.data, expected, rtol=1e-12)
    ignored_order = [_reference_cosine(T.data[k], other.data[k].T) for k in range(4)]
    assert not np.allclose(expected, ignored_order)
    np.testing.assert_array_equal(result.coordset["z"].data, [1.0, 2.0, 3.0, 4.0])


def test_tensor_spectra_keep_other_item_dimensions():
    T = _tensor()
    data = T.data

    consecutive = cosine(T, pairs="consecutive")
    assert consecutive.dims == ["z", "y"]
    assert consecutive.shape == (3, 3)
    np.testing.assert_allclose(
        consecutive.data[1, 2], _reference_cosine(data[1, 2], data[2, 2]), rtol=1e-12
    )
    np.testing.assert_array_equal(consecutive.coordset["y"].data, [0.0, 0.5, 1.0])

    Y = T * 3.0 + 1.0
    paired = cosine(T, Y)
    assert paired.dims == ["z", "y"]
    np.testing.assert_allclose(
        paired.data[3, 0], _reference_cosine(data[3, 0], Y.data[3, 0]), rtol=1e-12
    )


def test_all_requires_a_single_item_dimension():
    with pytest.raises(ValueError, match="exactly one item dimension"):
        cosine(_tensor())
    with pytest.raises(ValueError, match="exactly one item dimension"):
        cosine(
            scp.NDDataset(np.ones((3, 5))),
            scp.NDDataset(np.ones((2, 3, 5))),
            pairs="all",
        )


def test_reductions_of_per_item_values():
    X = _spectra()
    distinct = np.array([SQRT1_2, 0.0, 0.5])
    assert cosine(X, reduce="mean") == pytest.approx(distinct.mean())
    assert cosine(X, reduce="median") == pytest.approx(0.5)
    assert cosine(X, reduce="max") == pytest.approx(SQRT1_2)
    assert cosine(X, reduce="min") == pytest.approx(0.0, abs=1e-12)

    consecutive = cosine(X, pairs="consecutive", reduce="mean")
    assert isinstance(consecutive, float)
    assert consecutive == pytest.approx((SQRT1_2 + 0.5) / 2)

    Y = _spectra([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert cosine(X, Y, pairs="all", reduce="max") == pytest.approx(1.0)


def test_global_reduction_weights_items_by_their_norm():
    X = scp.NDDataset([[10.0, 0.0], [0.0, 1.0]])
    Y = scp.NDDataset([[10.0, 0.0], [1.0, 0.0]])

    assert cosine(X, Y, reduce="mean") == pytest.approx(0.5)
    assert cosine(X, Y, reduce="global") == pytest.approx(100.0 / 101.0)
    assert angle(X, Y, reduce="global").m == pytest.approx(
        np.degrees(np.arccos(100.0 / 101.0))
    )

    T = _tensor()
    assert cosine(T, pairs="consecutive", reduce="global") == pytest.approx(
        _reference_cosine(T.data[:-1], T.data[1:])
    )
    with pytest.raises(ValueError, match="global"):
        cosine(X, reduce="global")


def test_mean_angle_is_not_angle_of_mean_cosine():
    X = scp.NDDataset([[1.0, 0.0], [1.0, 0.0]])
    Y = scp.NDDataset([[1.0, 0.0], [0.0, 1.0]])
    assert angle(X, Y, reduce="mean").m == pytest.approx(45.0)
    assert np.degrees(np.arccos(cosine(X, Y, reduce="mean"))) == pytest.approx(60.0)


def test_invariance_to_positive_scaling():
    X = _tensor()
    Y = X * np.array([2.0, 0.5, 7.0])[np.newaxis, :, np.newaxis]
    Y = scp.NDDataset(Y.data * 1e-150, coordset=X.coordset.copy())
    np.testing.assert_allclose(cosine(X, Y).data, 1.0, rtol=1e-12)
    np.testing.assert_allclose(
        cosine(Y, pairs="consecutive").data,
        cosine(X, pairs="consecutive").data,
        rtol=1e-12,
    )


def test_absolute_ignores_the_sign():
    X = _spectra()
    flipped = X.copy()
    flipped.data = flipped.data * np.array([[-1.0], [1.0], [-3.0]])
    assert cosine(X, flipped).data[0] == pytest.approx(-1.0)
    np.testing.assert_allclose(cosine(X, flipped, absolute=True).data, 1.0)
    np.testing.assert_allclose(
        cosine(flipped, absolute=True).data, cosine(X).data, atol=1e-12
    )
    np.testing.assert_allclose(angle(X, flipped, absolute=True).data, 0.0, atol=1e-5)
    assert angle(X, -X).data[0] == pytest.approx(180.0)


def test_centered_equals_numpy_corrcoef():
    rng = np.random.default_rng(3)
    data = rng.normal(size=(5, 12)) + 4.0
    X = scp.NDDataset(data)
    Y = scp.NDDataset(rng.normal(size=(5, 12)) - 2.0)

    np.testing.assert_allclose(
        cosine(X, centered=True).data, np.corrcoef(data), rtol=1e-12, atol=1e-14
    )
    expected = [np.corrcoef(data[k], Y.data[k])[0, 1] for k in range(5)]
    np.testing.assert_allclose(cosine(X, Y, centered=True).data, expected, rtol=1e-12)
    assert cosine(X, centered=True).title == "correlation coefficient"
    assert cosine(X, centered=True, absolute=True).title == (
        "absolute correlation coefficient"
    )


def test_dim_and_axis_are_equivalent_and_exclusive():
    X = _spectra()
    np.testing.assert_array_equal(cosine(X, dim="x").data, cosine(X, axis=-1).data)
    np.testing.assert_array_equal(cosine(X, axis="x").data, cosine(X, dim=1).data)
    np.testing.assert_allclose(cosine(X, dim="y").data, cosine(X.T).data)
    with pytest.raises(TypeError, match="only one of dim and axis"):
        cosine(X, dim="x", axis=-1)
    with pytest.raises(ValueError, match="not a dimension"):
        cosine(X, dim="z")
    with pytest.raises(ValueError, match="out of range"):
        cosine(X, axis=5)
    with pytest.raises(TypeError, match="Duplicate"):
        cosine(_tensor(), dim=("x", -1))


def test_masked_channels_are_excluded_pair_by_pair():
    rng = np.random.default_rng(11)
    data = rng.normal(size=(4, 8))
    mask = np.zeros((4, 8), dtype=bool)
    mask[1, 2] = mask[3, 5] = True
    X = scp.NDDataset(data.copy(), mask=mask.copy())

    def expected_cos(i, j, centered=False):
        keep = ~(mask[i] | mask[j])
        a, b = data[i, keep], data[j, keep]
        if centered:
            return np.corrcoef(a, b)[0, 1]
        return _reference_cosine(a, b)

    for centered in (False, True):
        matrix = cosine(X, centered=centered)
        expected = [[expected_cos(i, j, centered) for j in range(4)] for i in range(4)]
        np.testing.assert_allclose(matrix.data, expected, rtol=1e-10, atol=1e-12)

        drift = cosine(X, pairs="consecutive", centered=centered)
        expected = [expected_cos(k, k + 1, centered) for k in range(3)]
        np.testing.assert_allclose(drift.data, expected, rtol=1e-12)

    y_mask = np.zeros((4, 8), dtype=bool)
    y_mask[0, 7] = True
    Y = scp.NDDataset(rng.normal(size=(4, 8)), mask=y_mask)
    paired = cosine(X, Y)
    keep = np.ones(8, dtype=bool)
    keep[7] = False
    assert paired.data[0] == pytest.approx(
        _reference_cosine(data[0, keep], Y.data[0, keep])
    )
    keep = ~mask[1]
    assert paired.data[1] == pytest.approx(
        _reference_cosine(data[1, keep], Y.data[1, keep])
    )


def test_matching_coordinates_follow_arithmetic_tolerance():
    X = _spectra()
    Y = _spectra([[1.0, 2.0, 3.0]] * 3)
    Y.coordset["x"].data = Y.coordset["x"].data + 1.0e-4
    cosine(X, Y)

    Y.coordset["x"].data = Y.coordset["x"].data + 0.5
    with pytest.raises(
        CoordinatesMismatchError,
        match=r"^Coordinates \['x' of X\] and \['x' of Y\] mismatch\. The "
        r"coordinates of compared dimensions must match as in dataset arithmetic; "
        r"interpolate or align the datasets first\.$",
    ):
        cosine(X, Y)
    with pytest.raises(CoordinatesMismatchError):
        cosine(X, Y, pairs="all")


def test_compared_dimension_sizes_must_match():
    X = _spectra()
    Y = scp.NDDataset(np.ones((3, 4)))
    with pytest.raises(ValueError, match="same size"):
        cosine(X, Y)
    with pytest.raises(ValueError, match="same shape"):
        cosine(X, scp.NDDataset(np.ones((2, 3))))


def test_zero_norm_vectors_give_nan_with_a_warning():
    X = _spectra([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    with pytest.warns(RuntimeWarning, match="zero norm"):
        result = cosine(X)
    assert np.isnan(result.data[1]).all()
    assert np.isnan(result.data[:, 1]).all()
    assert result.data[0, 2] == pytest.approx(0.0)

    constant = _spectra([[0.1, 0.1, 0.1], [1.0, 2.0, 0.0], [0.0, 1.0, 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cosine(constant)
    with pytest.warns(RuntimeWarning, match="zero norm"):
        assert np.isnan(cosine(constant, centered=True).data[0, 1])

    masked = _spectra()
    masked[2] = scp.MASKED
    with pytest.warns(RuntimeWarning, match="zero norm"):
        assert np.isnan(cosine(masked, pairs="consecutive").data[1])
    with pytest.warns(RuntimeWarning, match="zero norm"):
        assert np.isnan(cosine(X, reduce="mean"))


def test_size_guard_for_all_pairs(monkeypatch):
    monkeypatch.setattr(similarity, "_MAX_ALL_PAIRS", 8)
    with pytest.raises(ValueError, match="3 x 3 matrix"):
        cosine(_spectra())
    np.testing.assert_allclose(
        cosine(_spectra(), pairs="consecutive").data, [SQRT1_2, 0.5]
    )


def test_angle_units_and_consistency_with_cosine():
    T = _tensor()
    cos_values = cosine(T, dim=("y", "x")).data
    degrees = angle(T, dim=("y", "x"))
    radians = angle(T, dim=("y", "x"), unit="rad")

    assert degrees.units == scp.ur.degree
    assert radians.units == scp.ur.radian
    assert degrees.title == "angle"
    np.testing.assert_allclose(
        degrees.data, np.degrees(np.arccos(np.clip(cos_values, -1, 1))), atol=1e-6
    )
    np.testing.assert_allclose(radians.data, np.radians(degrees.data), rtol=1e-12)

    reduced = angle(T, dim=("y", "x"), pairs="consecutive", reduce="max", unit="rad")
    assert reduced.units == scp.ur.radian
    assert reduced.m == pytest.approx(
        angle(T, dim=("y", "x"), pairs="consecutive", unit="rad").data.max()
    )
    with pytest.raises(ValueError, match="unit"):
        angle(T, unit="degree")


def test_two_single_vectors_return_a_scalar():
    a = scp.NDDataset([1.0, 1.0, 0.0])
    b = scp.NDDataset([0.0, 2.0, 0.0])
    assert cosine(a, b) == pytest.approx(SQRT1_2)
    assert angle(a, b).m == pytest.approx(45.0)


def test_argument_validation():
    X = _spectra()
    with pytest.raises(TypeError, match="NDDataset"):
        cosine(X.data)
    with pytest.raises(TypeError, match="NDDataset"):
        cosine(X, X.data)
    with pytest.raises(TypeError, match="complex"):
        cosine(scp.NDDataset([[1.0 + 1j, 2.0]]))
    with pytest.raises(ValueError, match="pairs must be"):
        cosine(X, pairs="pairwise")
    with pytest.raises(ValueError, match="reduce must be"):
        cosine(X, reduce="sum")
    with pytest.raises(ValueError, match="requires Y"):
        cosine(X, pairs="paired")
    with pytest.raises(ValueError, match="Y must be None"):
        cosine(X, X, pairs="consecutive")
    with pytest.raises(ValueError, match="at least two items"):
        cosine(scp.NDDataset([[1.0, 2.0]]), pairs="consecutive")


def test_output_metadata_and_input_preservation():
    X = _spectra(name="spectra", author="alice", origin="lab")
    X.meta.sample = "A"
    Y = _spectra([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], name="ref")
    Y.author = "bob"
    X_before = X.copy()

    single = cosine(X)
    assert single.name == "spectra_cosine"
    assert single.title == "cosine"
    assert single.filename is None
    assert single.author == "alice"
    assert single.origin == "lab"
    assert single.meta.sample == "A"
    assert single.description == "Cosine between vectors along 'x' of spectra."
    assert len(single.history) == 1
    assert single.history[0].endswith(
        "Created cosine from spectra along 'x' (pairs='all')."
    )

    pair = angle(X, Y, absolute=True)
    assert pair.name == "angle"
    assert pair.author == "alice & bob"
    assert "sample" not in pair.meta
    assert pair.history[0].endswith(
        "Created angle from spectra + ref along 'x' (pairs='paired', absolute=True)."
    )

    single.meta.sample = "changed"
    assert X.meta.sample == "A"
    np.testing.assert_array_equal(X.data, X_before.data)
    assert X.name == "spectra"
    assert X.history == X_before.history


def _corrcoef_pairs(data, mask, rows, columns):
    result = np.empty((len(rows), len(columns)))
    for i, row in enumerate(rows):
        for j, column in enumerate(columns):
            keep = ~(mask[row] | mask[column])
            result[i, j] = np.corrcoef(data[row, keep], data[column, keep])[0, 1]
    return result


@pytest.mark.parametrize(
    ("offset", "atol"), [(1e7, 1e-14), (1e8, 1e-14), (1e10, 1e-11)]
)
def test_centered_handles_large_offsets(offset, atol):
    rng = np.random.default_rng(1)
    data = rng.normal(size=(3, 50)) + offset
    mask = np.zeros(data.shape, dtype=bool)
    mask[0, 3] = True
    mask[2, 10:14] = True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        unmasked = cosine(scp.NDDataset(data), centered=True)
        paired = cosine(scp.NDDataset(data[:2]), scp.NDDataset(data[1:]), centered=True)
        masked = cosine(scp.NDDataset(data, mask=mask), centered=True)
    np.testing.assert_allclose(unmasked.data, np.corrcoef(data), atol=atol)
    np.testing.assert_allclose(
        paired.data,
        [np.corrcoef(data[k], data[k + 1])[0, 1] for k in range(2)],
        atol=atol,
    )
    np.testing.assert_allclose(
        masked.data, _corrcoef_pairs(data, mask, range(3), range(3)), atol=atol
    )


def test_centered_small_variation_on_a_large_offset():
    x = np.linspace(0.0, 6.0, 40)
    data = np.array([1000 + 1e-4 * np.sin(x), 1000 + 1e-4 * np.sin(x + 0.3)])
    mask = np.eye(2, 40, dtype=bool)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = cosine(scp.NDDataset(data), centered=True)
        masked = cosine(scp.NDDataset(data, mask=mask), centered=True)
    assert result.data[0, 1] == pytest.approx(np.corrcoef(data)[0, 1], abs=1e-8)
    assert masked.data[0, 1] == pytest.approx(
        _corrcoef_pairs(data, mask, [0], [1])[0, 0], abs=1e-8
    )


def test_masked_centered_pairs_with_a_step_are_computed_exactly():
    rng = np.random.default_rng(4)
    step = np.r_[np.zeros(20), 1e7 + rng.normal(size=20)]
    noise = rng.normal(size=40)
    mask = np.zeros((2, 40), dtype=bool)
    mask[1, :20] = True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = cosine(
            scp.NDDataset(np.vstack([step, noise]), mask=mask), centered=True
        )
    assert result.data[0, 1] == pytest.approx(
        np.corrcoef(step[20:], noise[20:])[0, 1], abs=1e-8
    )


def test_masks_in_x_and_y_for_all_pairs_and_global():
    rng = np.random.default_rng(12)
    x_data = rng.normal(size=(3, 7))
    y_data = rng.normal(size=(4, 7))
    x_mask = np.zeros(x_data.shape, dtype=bool)
    y_mask = np.zeros(y_data.shape, dtype=bool)
    x_mask[0, 1] = x_mask[2, 4] = True
    y_mask[1, 1] = y_mask[3, 6] = y_mask[3, 0] = True
    X = scp.NDDataset(x_data, mask=x_mask)
    Y = scp.NDDataset(y_data, mask=y_mask)

    expected = np.empty((3, 4))
    expected_centered = np.empty((3, 4))
    for i in range(3):
        for j in range(4):
            keep = ~(x_mask[i] | y_mask[j])
            expected[i, j] = _reference_cosine(x_data[i, keep], y_data[j, keep])
            expected_centered[i, j] = np.corrcoef(x_data[i, keep], y_data[j, keep])[
                0, 1
            ]
    np.testing.assert_allclose(cosine(X, Y, pairs="all").data, expected, rtol=1e-12)
    np.testing.assert_allclose(
        cosine(X, Y, pairs="all", centered=True).data,
        expected_centered,
        rtol=1e-10,
        atol=1e-12,
    )

    Y3 = scp.NDDataset(y_data[:3], mask=y_mask[:3])
    keep = ~(x_mask | y_mask[:3])
    assert cosine(X, Y3, reduce="global") == pytest.approx(
        _reference_cosine(x_data[keep], y_data[:3][keep])
    )


def test_integer_input():
    X = scp.NDDataset(np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1]], dtype=np.int8))
    np.testing.assert_allclose(cosine(X).data, cosine(_spectra()).data, atol=1e-12)
    big = scp.NDDataset(np.array([[100, 120], [120, 100]], dtype=np.uint8))
    assert cosine(big, centered=True).data[0, 1] == pytest.approx(-1.0)


def test_non_finite_values_give_nan_consistently_across_modes():
    data = np.array([[1.0, np.nan, 3.0, 4.0], [2.0, 5.0, 1.0, 0.0]])
    mask = np.zeros(data.shape, dtype=bool)
    mask[1, 1] = True
    X = scp.NDDataset(data, mask=mask)
    expected = _reference_cosine(data[0, [0, 2, 3]], data[1, [0, 2, 3]])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        matrix = cosine(X)
        drift = cosine(X, pairs="consecutive")
        paired = cosine(X[0:1], X[1:2])
    assert matrix.data[0, 1] == pytest.approx(expected)
    assert drift.data[0] == pytest.approx(expected)
    assert paired.data[0] == pytest.approx(expected)
    assert np.isnan(matrix.data[0, 0])
    messages = [str(warning.message) for warning in caught]
    assert len(messages) == 1
    assert "NaN or infinite" in messages[0]

    infinite = scp.NDDataset([[1.0, np.inf, 3.0], [1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    for kwargs in ({}, {"pairs": "consecutive"}, {"centered": True}):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = cosine(infinite, **kwargs)
        assert np.isnan(result.data[0]).all()
        assert [type(warning.message) for warning in caught] == [RuntimeWarning]
        assert "NaN or infinite" in str(caught[0].message)


def test_size_one_compared_dimension_coordinates_are_checked():
    rng = np.random.default_rng(6)
    x = scp.Coord.arange(4.0)
    first = scp.NDDataset(
        rng.random((3, 1, 4)), coordset=[None, scp.Coord([5.0]), x.copy()]
    )
    second = scp.NDDataset(
        rng.random((3, 1, 4)), coordset=[None, scp.Coord([99.0]), x.copy()]
    )
    with pytest.raises(CoordinatesMismatchError, match="'y' of X"):
        cosine(first, second, dim=("y", "x"))
    assert cosine(first, first.copy(), dim=("y", "x")).shape == (3,)


def _grouped(values, default_values):
    return scp.CoordSet(
        scp.Coord(np.asarray(values, dtype=float), title="secondary"),
        scp.Coord(np.asarray(default_values, dtype=float), title="default"),
    )


def test_grouped_coordinates_compare_their_default_in_both_orders():
    group = _grouped([0, 1, 2, 3], [0, 2, 4, 6])
    assert group.default.title == "default"

    def dataset(coord):
        return scp.NDDataset(np.arange(8.0).reshape(2, 4) + 1, coordset=[None, coord])

    grouped = dataset(group)
    equal_default = dataset(scp.Coord([0.0, 2.0, 4.0, 6.0]))
    equal_secondary = dataset(scp.Coord([0.0, 1.0, 2.0, 3.0]))
    different = dataset(scp.Coord([10.0, 11.0, 12.0, 13.0]))
    other_group = dataset(_grouped([5, 6, 7, 8], [0, 2, 4, 6]))
    shifted_group = dataset(_grouped([0, 1, 2, 3], [10, 12, 14, 16]))

    for first, second in ((grouped, equal_default), (grouped, other_group)):
        assert cosine(first, second).shape == (2,)
        assert cosine(second, first).shape == (2,)
    for first, second in (
        (grouped, equal_secondary),
        (grouped, different),
        (grouped, shifted_group),
    ):
        with pytest.raises(CoordinatesMismatchError):
            cosine(first, second)
        with pytest.raises(CoordinatesMismatchError):
            cosine(second, first)


def test_datasets_without_coordinates():
    X = scp.NDDataset([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    Y = scp.NDDataset([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert X.coordset is None
    matrix = cosine(X)
    assert matrix.coordset is None
    np.testing.assert_allclose(matrix.data, cosine(_spectra()).data, atol=1e-12)
    np.testing.assert_allclose(cosine(X, Y).data, [1.0, SQRT1_2, SQRT1_2])
    np.testing.assert_allclose(cosine(_spectra(), Y).data, [1.0, SQRT1_2, SQRT1_2])


def test_explicit_y_equal_to_x_is_a_second_dataset_for_reduce():
    X = _spectra()
    assert cosine(X, X, pairs="all", reduce="mean") == pytest.approx(
        cosine(X, X, pairs="all").data.mean()
    )
    assert cosine(X, reduce="mean") == pytest.approx((SQRT1_2 + 0.0 + 0.5) / 3)


def _ill_conditioned_data(rng, rows):
    data = rng.normal(size=(rows, 30))
    data[:, 0] = 1.0e9
    return data


def _recompute_counter(monkeypatch):
    calls = []
    original = similarity._recompute

    def counting(values, zero, pairs, *args):
        calls.append(int(np.count_nonzero(pairs)))
        return original(values, zero, pairs, *args)

    monkeypatch.setattr(similarity, "_recompute", counting)
    return calls


@pytest.mark.parametrize("chunk_values", [2**22, 30, 90])
def test_ill_conditioned_pairs_are_recomputed_exactly(monkeypatch, chunk_values):
    monkeypatch.setattr(similarity, "_CHUNK_VALUES", chunk_values)
    calls = _recompute_counter(monkeypatch)
    rng = np.random.default_rng(8)
    x_data = _ill_conditioned_data(rng, 4)
    y_data = rng.normal(size=(3, 30))
    y_mask = np.zeros(y_data.shape, dtype=bool)
    y_mask[:, 0] = True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = cosine(
            scp.NDDataset(x_data),
            scp.NDDataset(y_data, mask=y_mask),
            pairs="all",
            centered=True,
        )
    expected = np.array(
        [
            [np.corrcoef(x_data[i, 1:], y_data[j, 1:])[0, 1] for j in range(3)]
            for i in range(4)
        ]
    )
    np.testing.assert_allclose(result.data, expected, atol=1e-12)
    assert calls == [12]


def test_ill_conditioned_pairs_without_y_are_recomputed_once(monkeypatch):
    monkeypatch.setattr(similarity, "_CHUNK_VALUES", 60)
    calls = _recompute_counter(monkeypatch)
    rng = np.random.default_rng(9)
    data = _ill_conditioned_data(rng, 6)
    mask = np.zeros(data.shape, dtype=bool)
    mask[::2, 0] = True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = cosine(scp.NDDataset(data, mask=mask), centered=True)
    expected = _corrcoef_pairs(data, mask, range(6), range(6))
    np.testing.assert_allclose(result.data, expected, atol=1e-12)
    np.testing.assert_allclose(result.data, result.data.T, atol=1e-15)
    np.testing.assert_array_equal(result.data[1::2, ::2], result.data[::2, 1::2].T)
    assert calls == [9]


def test_constant_within_rounding_agrees_between_all_and_paired():
    ulp = np.spacing(1.0)
    rng = np.random.default_rng(10)
    a = np.r_[1.0 + ulp * rng.integers(-3, 4, size=30), 1.5, 0.5]
    b = rng.normal(size=32)
    mask = np.zeros((2, 32), dtype=bool)
    mask[1, 30:] = True
    with pytest.warns(RuntimeWarning, match="zero norm"):
        matrix = cosine(scp.NDDataset(np.vstack([a, b]), mask=mask), centered=True)
    with pytest.warns(RuntimeWarning, match="zero norm"):
        paired = cosine(
            scp.NDDataset(a[np.newaxis, :30]),
            scp.NDDataset(b[np.newaxis, :30]),
            centered=True,
        )
    assert np.isnan(matrix.data[0, 1])
    assert np.isnan(paired.data[0])


def test_angle_resolution_near_zero_and_half_turn():
    rng = np.random.default_rng(11)
    X = scp.NDDataset(rng.normal(size=(300, 50)))
    assert angle(X, 3.7 * X).data.max() <= 2e-6
    assert angle(X, -3.7 * X).data.min() >= 180.0 - 2e-6


def test_warnings_point_to_the_calling_line():
    X = _spectra([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cosine(X)
        angle(scp.NDDataset([[1.0, np.nan], [1.0, 2.0]]))
    assert len(caught) == 2
    assert all(warning.filename == __file__ for warning in caught)


def _unit_group(default, secondary):
    return scp.CoordSet(secondary, default)


_WAVENUMBERS = np.array([4000.0, 3000.0, 2000.0, 1000.0])


def _wavenumber(values=_WAVENUMBERS):
    return scp.Coord(np.asarray(values, dtype=float), title="wavenumber", units="cm^-1")


def _wavelength():
    return scp.Coord(1.0e7 / _WAVENUMBERS, title="wavelength", units="nm")


def _seconds(scale=1.0, units="s"):
    return scp.Coord(scale * np.arange(4.0), title="time", units=units)


def _on_x(coord):
    return scp.NDDataset(np.arange(8.0).reshape(2, 4) + 1, coordset=[None, coord])


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (_unit_group(_wavenumber(), _seconds()), _wavenumber()),
        (_unit_group(_wavenumber(), _seconds()), _wavelength()),
        (
            _unit_group(_wavenumber(), _seconds()),
            _unit_group(_wavelength(), _seconds()),
        ),
        (
            _unit_group(_wavenumber(), _seconds()),
            _unit_group(_wavenumber(), _seconds(1000.0, "ms")),
        ),
    ],
    ids=["simple-equal", "simple-equivalent", "group-equivalent", "same-default"],
)
def test_groups_mixing_units_are_rejected_in_both_orders(first, second):
    X, Y = _on_x(first), _on_x(second)
    for data in (X, Y):
        with pytest.raises(CoordinatesMismatchError):
            _ = data - (Y if data is X else X)
    with pytest.raises(CoordinatesMismatchError, match=r"'x' of X have different"):
        cosine(X, Y)
    with pytest.raises(
        CoordinatesMismatchError, match=r"'x' of [XY] have different units"
    ):
        cosine(Y, X)
    with pytest.raises(CoordinatesMismatchError, match="different units"):
        angle(Y, X)


def test_groups_with_uniform_units_compare_their_default():
    group = _unit_group(_wavenumber(), _wavenumber(_WAVENUMBERS + 1.0))
    X = _on_x(group)
    for other in (_wavenumber(), _wavelength()):
        Y = _on_x(other)
        np.testing.assert_allclose(cosine(X, Y).data, [1.0, 1.0])
        np.testing.assert_allclose(cosine(Y, X).data, [1.0, 1.0])
    with pytest.raises(CoordinatesMismatchError):
        cosine(X, _on_x(_wavenumber(_WAVENUMBERS + 1.0)))


def test_single_reference_is_compared_with_every_item():
    X = _spectra()
    reference = scp.NDDataset(
        [1.0, 1.0, 0.0],
        coordset=[scp.Coord([1.0, 2.0, 3.0], title="wavenumber", units="cm^-1")],
        name="reference",
    )

    result = cosine(X, reference)
    np.testing.assert_allclose(result.data, [SQRT1_2, 1.0, 0.5], atol=1e-12)
    assert result.dims == ["y"]
    np.testing.assert_array_equal(result.coordset["y"].data, [10.0, 20.0, 30.0])
    assert result.coordset["y"].title == "time"
    np.testing.assert_array_equal(
        cosine(X, reference, pairs="paired").data, result.data
    )
    np.testing.assert_allclose(angle(X, reference).data, [45.0, 0.0, 60.0], atol=1e-5)
    assert angle(X, reference).units == scp.ur.degree
    assert "reference" in result.history[-1]

    mean = cosine(X, reference, reduce="mean")
    np.testing.assert_allclose(mean, (SQRT1_2 + 1.0 + 0.5) / 3)
    tiled = np.tile([1.0, 1.0, 0.0], 3)
    np.testing.assert_allclose(
        cosine(X, reference, reduce="global"), _reference_cosine(X.data, tiled)
    )
    expected = [np.corrcoef(row, [1.0, 1.0, 0.0])[0, 1] for row in X.data]
    np.testing.assert_allclose(
        cosine(X, reference, centered=True).data, expected, atol=1e-12
    )


def test_single_reference_with_three_dimensional_data():
    T = _tensor()
    reference = T[0, 0].squeeze()
    assert reference.dims == ["x"]
    result = cosine(T, reference)
    assert result.dims == ["z", "y"]
    expected = [
        [_reference_cosine(T.data[i, j], reference.data) for j in range(3)]
        for i in range(4)
    ]
    np.testing.assert_allclose(result.data, expected, atol=1e-12)
    np.testing.assert_array_equal(result.coordset["z"].data, [1.0, 2.0, 3.0, 4.0])

    cycle = T[0].squeeze()
    assert cycle.dims == ["y", "x"]
    result = cosine(T, cycle, dim=("y", "x"))
    assert result.dims == ["z"]
    expected = [_reference_cosine(T.data[i], cycle.data) for i in range(4)]
    np.testing.assert_allclose(result.data, expected, atol=1e-12)


def test_single_reference_masks():
    mask = np.zeros((3, 3), dtype=bool)
    mask[0, 1] = True
    X = _spectra(mask=mask)
    reference = scp.NDDataset(
        [1.0, 1.0, 5.0],
        mask=[False, False, True],
        coordset=[scp.Coord([1.0, 2.0, 3.0], title="wavenumber", units="cm^-1")],
    )
    # Channel 2 is masked in the reference, hence in every pair; channel 1 is
    # masked for item 0 only.
    np.testing.assert_allclose(
        cosine(X, reference).data, [1.0, 1.0, SQRT1_2], atol=1e-12
    )


def test_single_reference_errors():
    X = _spectra()
    reference = scp.NDDataset(
        [1.0, 1.0, 0.0],
        coordset=[scp.Coord([1.0, 2.0, 3.0], title="wavenumber", units="cm^-1")],
    )
    with pytest.raises(ValueError, match="pass the single reference vector as Y"):
        cosine(reference, X)
    with pytest.raises(ValueError, match="squeeze"):
        cosine(X, X[1])
    with pytest.raises(ValueError, match="single reference vector Y"):
        cosine(X, reference, pairs="all")
    shifted = reference.copy()
    shifted.x = scp.Coord([2.0, 3.0, 4.0], title="wavenumber", units="cm^-1")
    with pytest.raises(CoordinatesMismatchError):
        cosine(X, shifted)
