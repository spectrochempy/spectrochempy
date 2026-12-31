# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
import itertools
import warnings

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis import similarity
from spectrochempy.analysis.similarity import cosine_similarity
from spectrochempy.analysis.similarity import vector_angle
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


def test_similarity_functions_are_exposed_at_the_package_root():
    assert scp.cosine_similarity is cosine_similarity
    assert scp.vector_angle is vector_angle
    assert {"cosine_similarity", "vector_angle"} <= set(dir(scp))
    # the names used before the first release are not kept as aliases
    assert not hasattr(scp, "cosine")
    assert not hasattr(scp, "angle")


def test_all_pairs_without_y_hand_values_and_coordinates():
    X = _spectra()
    result = cosine_similarity(X)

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
    result = cosine_similarity(X, Y, pairs="all")

    expected = [[0.0, 1.0], [0.0, SQRT1_2], [SQRT1_2, 0.0]]
    np.testing.assert_allclose(result.data, expected, atol=1e-12)
    assert result.shape == (3, 2)
    np.testing.assert_array_equal(result.coordset["y"].data, [10.0, 20.0, 30.0])
    assert list(result.coordset["x"].labels) == ["c1", "c2"]


def test_paired_hand_values_and_item_coordinates():
    X = _spectra()
    Y = _spectra([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    result = cosine_similarity(X, Y)

    np.testing.assert_allclose(result.data, [1.0, SQRT1_2, SQRT1_2], atol=1e-12)
    assert result.dims == ["y"]
    np.testing.assert_array_equal(result.coordset["y"].data, [10.0, 20.0, 30.0])


def test_consecutive_hand_values_carry_coordinates_of_later_items():
    result = cosine_similarity(_spectra(), pairs="consecutive")

    np.testing.assert_allclose(result.data, [SQRT1_2, 0.5], atol=1e-12)
    np.testing.assert_array_equal(result.coordset["y"].data, [20.0, 30.0])


def test_whole_cycles_of_a_tensor_with_tuple_dim():
    T = _tensor()
    data = T.data

    consecutive = cosine_similarity(T, dim=("y", "x"), pairs="consecutive")
    expected = [_reference_cosine(data[k], data[k + 1]) for k in range(3)]
    np.testing.assert_allclose(consecutive.data, expected, rtol=1e-12)
    assert consecutive.dims == ["z"]
    np.testing.assert_array_equal(consecutive.coordset["z"].data, [2.0, 3.0, 4.0])

    matrix = cosine_similarity(T, dim=("y", "x"))
    expected = [
        [_reference_cosine(data[i], data[j]) for j in range(4)] for i in range(4)
    ]
    np.testing.assert_allclose(matrix.data, expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(matrix.coordset["x"].data, [1.0, 2.0, 3.0, 4.0])

    # Mixed names and positions describe the same flattened vectors.
    np.testing.assert_allclose(
        cosine_similarity(T, axis=(1, -1), pairs="consecutive").data, consecutive.data
    )


def test_tuple_order_applies_to_datasets_stored_in_another_dim_order():
    T = _tensor()
    other = T.copy()
    other.data = np.random.default_rng(5).normal(size=T.shape)
    Y = other.transpose()
    assert Y.dims == ["x", "y", "z"]

    result = cosine_similarity(T, Y, dim=("y", "x"))
    expected = [_reference_cosine(T.data[k], other.data[k]) for k in range(4)]
    np.testing.assert_allclose(result.data, expected, rtol=1e-12)
    ignored_order = [_reference_cosine(T.data[k], other.data[k].T) for k in range(4)]
    assert not np.allclose(expected, ignored_order)
    np.testing.assert_array_equal(result.coordset["z"].data, [1.0, 2.0, 3.0, 4.0])


def test_tensor_spectra_keep_other_item_dimensions():
    T = _tensor()
    data = T.data

    consecutive = cosine_similarity(T, pairs="consecutive")
    assert consecutive.dims == ["z", "y"]
    assert consecutive.shape == (3, 3)
    np.testing.assert_allclose(
        consecutive.data[1, 2], _reference_cosine(data[1, 2], data[2, 2]), rtol=1e-12
    )
    np.testing.assert_array_equal(consecutive.coordset["y"].data, [0.0, 0.5, 1.0])

    Y = T * 3.0 + 1.0
    paired = cosine_similarity(T, Y)
    assert paired.dims == ["z", "y"]
    np.testing.assert_allclose(
        paired.data[3, 0], _reference_cosine(data[3, 0], Y.data[3, 0]), rtol=1e-12
    )


def test_all_requires_a_single_item_dimension():
    with pytest.raises(ValueError, match="exactly one item dimension"):
        cosine_similarity(_tensor())
    with pytest.raises(ValueError, match="exactly one item dimension"):
        cosine_similarity(
            scp.NDDataset(np.ones((3, 5))),
            scp.NDDataset(np.ones((2, 3, 5))),
            pairs="all",
        )


def test_reductions_of_per_item_values():
    X = _spectra()
    distinct = np.array([SQRT1_2, 0.0, 0.5])
    assert cosine_similarity(X, reduce="mean") == pytest.approx(distinct.mean())
    assert cosine_similarity(X, reduce="median") == pytest.approx(0.5)
    assert cosine_similarity(X, reduce="max") == pytest.approx(SQRT1_2)
    assert cosine_similarity(X, reduce="min") == pytest.approx(0.0, abs=1e-12)

    consecutive = cosine_similarity(X, pairs="consecutive", reduce="mean")
    assert isinstance(consecutive, float)
    assert consecutive == pytest.approx((SQRT1_2 + 0.5) / 2)

    Y = _spectra([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert cosine_similarity(X, Y, pairs="all", reduce="max") == pytest.approx(1.0)


def test_global_reduction_weights_items_by_their_norm():
    X = scp.NDDataset([[10.0, 0.0], [0.0, 1.0]])
    Y = scp.NDDataset([[10.0, 0.0], [1.0, 0.0]])

    assert cosine_similarity(X, Y, reduce="mean") == pytest.approx(0.5)
    assert cosine_similarity(X, Y, reduce="global") == pytest.approx(100.0 / 101.0)
    assert vector_angle(X, Y, reduce="global").m == pytest.approx(
        np.degrees(np.arccos(100.0 / 101.0))
    )

    T = _tensor()
    assert cosine_similarity(T, pairs="consecutive", reduce="global") == pytest.approx(
        _reference_cosine(T.data[:-1], T.data[1:])
    )
    with pytest.raises(ValueError, match="global"):
        cosine_similarity(X, reduce="global")


def test_mean_angle_is_not_angle_of_mean_cosine():
    X = scp.NDDataset([[1.0, 0.0], [1.0, 0.0]])
    Y = scp.NDDataset([[1.0, 0.0], [0.0, 1.0]])
    assert vector_angle(X, Y, reduce="mean").m == pytest.approx(45.0)
    assert np.degrees(
        np.arccos(cosine_similarity(X, Y, reduce="mean"))
    ) == pytest.approx(60.0)


def test_invariance_to_positive_scaling():
    X = _tensor()
    Y = X * np.array([2.0, 0.5, 7.0])[np.newaxis, :, np.newaxis]
    Y = scp.NDDataset(Y.data * 1e-150, coordset=X.coordset.copy())
    np.testing.assert_allclose(cosine_similarity(X, Y).data, 1.0, rtol=1e-12)
    np.testing.assert_allclose(
        cosine_similarity(Y, pairs="consecutive").data,
        cosine_similarity(X, pairs="consecutive").data,
        rtol=1e-12,
    )


def test_absolute_ignores_the_sign():
    X = _spectra()
    flipped = X.copy()
    flipped.data = flipped.data * np.array([[-1.0], [1.0], [-3.0]])
    assert cosine_similarity(X, flipped).data[0] == pytest.approx(-1.0)
    np.testing.assert_allclose(cosine_similarity(X, flipped, absolute=True).data, 1.0)
    np.testing.assert_allclose(
        cosine_similarity(flipped, absolute=True).data,
        cosine_similarity(X).data,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        vector_angle(X, flipped, absolute=True).data, 0.0, atol=1e-5
    )
    assert vector_angle(X, -X).data[0] == pytest.approx(180.0)


def test_centered_equals_numpy_corrcoef():
    rng = np.random.default_rng(3)
    data = rng.normal(size=(5, 12)) + 4.0
    X = scp.NDDataset(data)
    Y = scp.NDDataset(rng.normal(size=(5, 12)) - 2.0)

    np.testing.assert_allclose(
        cosine_similarity(X, centered=True).data,
        np.corrcoef(data),
        rtol=1e-12,
        atol=1e-14,
    )
    expected = [np.corrcoef(data[k], Y.data[k])[0, 1] for k in range(5)]
    np.testing.assert_allclose(
        cosine_similarity(X, Y, centered=True).data, expected, rtol=1e-12
    )
    assert cosine_similarity(X, centered=True).title == "correlation coefficient"
    assert cosine_similarity(X, centered=True, absolute=True).title == (
        "absolute correlation coefficient"
    )


def test_dim_and_axis_are_equivalent_and_exclusive():
    X = _spectra()
    np.testing.assert_array_equal(
        cosine_similarity(X, dim="x").data, cosine_similarity(X, axis=-1).data
    )
    np.testing.assert_array_equal(
        cosine_similarity(X, axis="x").data, cosine_similarity(X, dim=1).data
    )
    np.testing.assert_allclose(
        cosine_similarity(X, dim="y").data, cosine_similarity(X.T).data
    )
    with pytest.raises(TypeError, match="only one of dim and axis"):
        cosine_similarity(X, dim="x", axis=-1)
    with pytest.raises(ValueError, match="not a dimension"):
        cosine_similarity(X, dim="z")
    with pytest.raises(ValueError, match="out of range"):
        cosine_similarity(X, axis=5)
    with pytest.raises(TypeError, match="Duplicate"):
        cosine_similarity(_tensor(), dim=("x", -1))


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
        matrix = cosine_similarity(X, centered=centered)
        expected = [[expected_cos(i, j, centered) for j in range(4)] for i in range(4)]
        np.testing.assert_allclose(matrix.data, expected, rtol=1e-10, atol=1e-12)

        drift = cosine_similarity(X, pairs="consecutive", centered=centered)
        expected = [expected_cos(k, k + 1, centered) for k in range(3)]
        np.testing.assert_allclose(drift.data, expected, rtol=1e-12)

    y_mask = np.zeros((4, 8), dtype=bool)
    y_mask[0, 7] = True
    Y = scp.NDDataset(rng.normal(size=(4, 8)), mask=y_mask)
    paired = cosine_similarity(X, Y)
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
    cosine_similarity(X, Y)

    Y.coordset["x"].data = Y.coordset["x"].data + 0.5
    with pytest.raises(
        CoordinatesMismatchError,
        match=r"^Coordinates \['x' of X\] and \['x' of Y\] mismatch\. The "
        r"coordinates of compared dimensions must be compatible as in dataset "
        r"arithmetic, in both operand orders; they are not interpolated, and "
        r"grouped coordinates are not converted to other units\.$",
    ):
        cosine_similarity(X, Y)
    with pytest.raises(CoordinatesMismatchError):
        cosine_similarity(X, Y, pairs="all")


def test_compared_dimension_sizes_must_match():
    X = _spectra()
    Y = scp.NDDataset(np.ones((3, 4)))
    with pytest.raises(ValueError, match="same size"):
        cosine_similarity(X, Y)
    with pytest.raises(ValueError, match="same shape"):
        cosine_similarity(X, scp.NDDataset(np.ones((2, 3))))


def test_zero_norm_vectors_give_nan_with_a_warning():
    X = _spectra([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    with pytest.warns(RuntimeWarning, match="zero norm"):
        result = cosine_similarity(X)
    assert np.isnan(result.data[1]).all()
    assert np.isnan(result.data[:, 1]).all()
    assert result.data[0, 2] == pytest.approx(0.0)

    constant = _spectra([[0.1, 0.1, 0.1], [1.0, 2.0, 0.0], [0.0, 1.0, 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cosine_similarity(constant)
    with pytest.warns(RuntimeWarning, match="zero norm"):
        assert np.isnan(cosine_similarity(constant, centered=True).data[0, 1])

    masked = _spectra()
    masked[2] = scp.MASKED
    with pytest.warns(RuntimeWarning, match="zero norm"):
        assert np.isnan(cosine_similarity(masked, pairs="consecutive").data[1])
    with pytest.warns(RuntimeWarning, match="zero norm"):
        assert np.isnan(cosine_similarity(X, reduce="mean"))


def test_size_guard_for_all_pairs(monkeypatch):
    monkeypatch.setattr(similarity, "_MAX_ALL_PAIRS", 8)
    with pytest.raises(ValueError, match="3 x 3 matrix"):
        cosine_similarity(_spectra())
    np.testing.assert_allclose(
        cosine_similarity(_spectra(), pairs="consecutive").data, [SQRT1_2, 0.5]
    )


def test_angle_units_and_consistency_with_cosine():
    T = _tensor()
    cos_values = cosine_similarity(T, dim=("y", "x")).data
    degrees = vector_angle(T, dim=("y", "x"))
    radians = vector_angle(T, dim=("y", "x"), unit="rad")

    assert degrees.units == scp.ur.degree
    assert radians.units == scp.ur.radian
    assert degrees.title == "angle"
    np.testing.assert_allclose(
        degrees.data, np.degrees(np.arccos(np.clip(cos_values, -1, 1))), atol=1e-6
    )
    np.testing.assert_allclose(radians.data, np.radians(degrees.data), rtol=1e-12)

    reduced = vector_angle(
        T, dim=("y", "x"), pairs="consecutive", reduce="max", unit="rad"
    )
    assert reduced.units == scp.ur.radian
    assert reduced.m == pytest.approx(
        vector_angle(T, dim=("y", "x"), pairs="consecutive", unit="rad").data.max()
    )
    with pytest.raises(ValueError, match="unit"):
        vector_angle(T, unit="degree")


def test_two_single_vectors_return_a_scalar():
    a = scp.NDDataset([1.0, 1.0, 0.0])
    b = scp.NDDataset([0.0, 2.0, 0.0])
    assert cosine_similarity(a, b) == pytest.approx(SQRT1_2)
    assert vector_angle(a, b).m == pytest.approx(45.0)


def test_argument_validation():
    X = _spectra()
    with pytest.raises(TypeError, match="NDDataset"):
        cosine_similarity(X.data)
    with pytest.raises(TypeError, match="NDDataset"):
        cosine_similarity(X, X.data)
    with pytest.raises(TypeError, match="complex"):
        cosine_similarity(scp.NDDataset([[1.0 + 1j, 2.0]]))
    with pytest.raises(ValueError, match="pairs must be"):
        cosine_similarity(X, pairs="pairwise")
    with pytest.raises(ValueError, match="reduce must be"):
        cosine_similarity(X, reduce="sum")
    with pytest.raises(ValueError, match="requires Y"):
        cosine_similarity(X, pairs="paired")
    with pytest.raises(ValueError, match="Y must be None"):
        cosine_similarity(X, X, pairs="consecutive")
    with pytest.raises(ValueError, match="at least two items"):
        cosine_similarity(scp.NDDataset([[1.0, 2.0]]), pairs="consecutive")


def test_output_metadata_and_input_preservation():
    X = _spectra(name="spectra", author="alice", origin="lab")
    X.meta.sample = "A"
    Y = _spectra([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], name="ref")
    Y.author = "bob"
    X_before = X.copy()

    single = cosine_similarity(X)
    assert single.name == "spectra_cosine_similarity"
    assert single.title == "cosine"
    assert single.filename is None
    assert single.author == "alice"
    assert single.origin == "lab"
    assert single.meta.sample == "A"
    assert single.description == "Cosine between vectors along 'x' of spectra."
    assert len(single.history) == 1
    assert single.history[0].endswith(
        "Created cosine_similarity from spectra along 'x' (pairs='all')."
    )

    pair = vector_angle(X, Y, absolute=True)
    assert pair.name == "vector_angle"
    assert pair.author == "alice & bob"
    assert "sample" not in pair.meta
    assert pair.history[0].endswith(
        "Created vector_angle from spectra + ref along 'x' (pairs='paired', absolute=True)."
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
        unmasked = cosine_similarity(scp.NDDataset(data), centered=True)
        paired = cosine_similarity(
            scp.NDDataset(data[:2]), scp.NDDataset(data[1:]), centered=True
        )
        masked = cosine_similarity(scp.NDDataset(data, mask=mask), centered=True)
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
        result = cosine_similarity(scp.NDDataset(data), centered=True)
        masked = cosine_similarity(scp.NDDataset(data, mask=mask), centered=True)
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
        result = cosine_similarity(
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
    np.testing.assert_allclose(
        cosine_similarity(X, Y, pairs="all").data, expected, rtol=1e-12
    )
    np.testing.assert_allclose(
        cosine_similarity(X, Y, pairs="all", centered=True).data,
        expected_centered,
        rtol=1e-10,
        atol=1e-12,
    )

    Y3 = scp.NDDataset(y_data[:3], mask=y_mask[:3])
    keep = ~(x_mask | y_mask[:3])
    assert cosine_similarity(X, Y3, reduce="global") == pytest.approx(
        _reference_cosine(x_data[keep], y_data[:3][keep])
    )


def test_integer_input():
    X = scp.NDDataset(np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1]], dtype=np.int8))
    np.testing.assert_allclose(
        cosine_similarity(X).data, cosine_similarity(_spectra()).data, atol=1e-12
    )
    big = scp.NDDataset(np.array([[100, 120], [120, 100]], dtype=np.uint8))
    assert cosine_similarity(big, centered=True).data[0, 1] == pytest.approx(-1.0)


def test_non_finite_values_give_nan_consistently_across_modes():
    data = np.array([[1.0, np.nan, 3.0, 4.0], [2.0, 5.0, 1.0, 0.0]])
    mask = np.zeros(data.shape, dtype=bool)
    mask[1, 1] = True
    X = scp.NDDataset(data, mask=mask)
    expected = _reference_cosine(data[0, [0, 2, 3]], data[1, [0, 2, 3]])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        matrix = cosine_similarity(X)
        drift = cosine_similarity(X, pairs="consecutive")
        paired = cosine_similarity(X[0:1], X[1:2])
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
            result = cosine_similarity(infinite, **kwargs)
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
        cosine_similarity(first, second, dim=("y", "x"))
    assert cosine_similarity(first, first.copy(), dim=("y", "x")).shape == (3,)


def test_datasets_without_coordinates():
    X = scp.NDDataset([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    Y = scp.NDDataset([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert X.coordset is None
    matrix = cosine_similarity(X)
    assert matrix.coordset is None
    np.testing.assert_allclose(
        matrix.data, cosine_similarity(_spectra()).data, atol=1e-12
    )
    np.testing.assert_allclose(cosine_similarity(X, Y).data, [1.0, SQRT1_2, SQRT1_2])
    np.testing.assert_allclose(
        cosine_similarity(_spectra(), Y).data, [1.0, SQRT1_2, SQRT1_2]
    )


def test_explicit_y_equal_to_x_is_a_second_dataset_for_reduce():
    X = _spectra()
    assert cosine_similarity(X, X, pairs="all", reduce="mean") == pytest.approx(
        cosine_similarity(X, X, pairs="all").data.mean()
    )
    assert cosine_similarity(X, reduce="mean") == pytest.approx(
        (SQRT1_2 + 0.0 + 0.5) / 3
    )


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
        result = cosine_similarity(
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
        result = cosine_similarity(scp.NDDataset(data, mask=mask), centered=True)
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
        matrix = cosine_similarity(
            scp.NDDataset(np.vstack([a, b]), mask=mask), centered=True
        )
    with pytest.warns(RuntimeWarning, match="zero norm"):
        paired = cosine_similarity(
            scp.NDDataset(a[np.newaxis, :30]),
            scp.NDDataset(b[np.newaxis, :30]),
            centered=True,
        )
    assert np.isnan(matrix.data[0, 1])
    assert np.isnan(paired.data[0])


def test_angle_resolution_near_zero_and_half_turn():
    rng = np.random.default_rng(11)
    X = scp.NDDataset(rng.normal(size=(300, 50)))
    assert vector_angle(X, 3.7 * X).data.max() <= 2e-6
    assert vector_angle(X, -3.7 * X).data.min() >= 180.0 - 2e-6


def test_warnings_point_to_the_calling_line():
    X = _spectra([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cosine_similarity(X)
        vector_angle(scp.NDDataset([[1.0, np.nan], [1.0, 2.0]]))
    assert len(caught) == 2
    assert all(warning.filename == __file__ for warning in caught)


_WAVENUMBERS = np.array([4000.0, 3000.0, 2000.0, 1000.0])


def _coord(values, units=None, title="c"):
    return scp.Coord(np.asarray(values, dtype=float), units=units, title=title)


def _group(default, secondary):
    group = scp.CoordSet(secondary, default)
    assert group.default is not None
    return group


def _coordinate_cases():
    wn = _WAVENUMBERS
    seconds = np.arange(4.0)
    return {
        "none": None,
        "cm": _coord(wn, "cm^-1"),
        "cm shifted": _coord(wn + 10.0, "cm^-1"),
        "nm": _coord(1.0e7 / wn, "nm"),
        "unitless": _coord(wn),
        "G(cm|s)": _group(_coord(wn, "cm^-1"), _coord(seconds, "s")),
        "G(cm|s other)": _group(_coord(wn, "cm^-1"), _coord(seconds + 5.0, "s")),
        "G(cm|ms)": _group(_coord(wn, "cm^-1"), _coord(1000.0 * seconds, "ms")),
        "G(nm|s)": _group(_coord(1.0e7 / wn, "nm"), _coord(seconds, "s")),
        "G(cm|cm)": _group(_coord(wn, "cm^-1"), _coord(wn + 1.0, "cm^-1")),
        "G(cm|cm other)": _group(_coord(wn, "cm^-1"), _coord(wn + 7.0, "cm^-1")),
        "G(nm|nm)": _group(_coord(1.0e7 / wn, "nm"), _coord(1.0e7 / wn + 1.0, "nm")),
        "G(unitless)": _group(_coord(wn), _coord(seconds)),
    }


# Pairs of different cases accepted by both X - Y and Y - X, hence by cosine_similarity.
_ACCEPTED_PAIRS = {frozenset(("cm", "nm")), frozenset(("cm", "unitless"))}


def _on_x(coord):
    # Stand-in carrying only the coordinate of the compared (last) dimension.
    coordset = None if coord is None else [None, coord]
    return scp.NDDataset(np.arange(8.0).reshape(2, 4) + 1, coordset=coordset)


def _arithmetic_accepts(first, second):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _ = first - second
    except (CoordinatesMismatchError, AttributeError):
        # Core arithmetic raises a raw AttributeError, instead of a
        # CoordinatesMismatchError, for some comparisons of a group with a
        # different coordinate; cosine_similarity rejects these comparisons explicitly.
        return False
    return True


def _cosine_accepts(first, second, **kwargs):
    try:
        cosine_similarity(first, second, **kwargs)
    except CoordinatesMismatchError:
        return False
    return True


def test_coordinates_are_accepted_exactly_as_in_arithmetic_in_both_orders():
    cases = _coordinate_cases()
    one_order_only = []
    for first_name, second_name in itertools.combinations_with_replacement(cases, 2):
        first = _on_x(cases[first_name])
        second = _on_x(cases[second_name])
        expected = (
            first_name == second_name
            or "none" in (first_name, second_name)
            or frozenset((first_name, second_name)) in _ACCEPTED_PAIRS
        )
        arithmetic = (
            _arithmetic_accepts(first, second),
            _arithmetic_accepts(second, first),
        )
        pair = (first_name, second_name)
        assert all(arithmetic) is expected, pair
        if any(arithmetic) and not all(arithmetic):
            one_order_only.append(pair)
        assert _cosine_accepts(first, second) is expected, pair
        assert _cosine_accepts(second, first) is expected, pair
    # A simple coordinate minus a group whose members share one unit is
    # accepted by arithmetic in that order only: cosine_similarity rejects it.
    assert ("cm", "G(cm|cm)") in one_order_only
    assert ("nm", "G(nm|nm)") in one_order_only


def test_mismatch_message_gives_the_arithmetic_reason():
    cases = _coordinate_cases()
    X, Y = _on_x(cases["G(cm|s)"]), _on_x(cases["nm"])
    with pytest.raises(
        CoordinatesMismatchError, match=r"'x' of X\] and \['x' of Y\] mismatch"
    ) as error:
        cosine_similarity(X, Y)
    message = str(error.value)
    assert "as in dataset arithmetic, in both operand orders" in message
    assert "Automatic conversion of grouped" in message
    with pytest.raises(CoordinatesMismatchError, match="identical group"):
        vector_angle(_on_x(cases["G(cm|cm)"]), _on_x(cases["cm"]))


def _cycles():
    rng = np.random.default_rng(3)
    y = _group(
        _coord([300.0, 310.0, 320.0], "K", "temperature"),
        _coord([0.0, 60.0, 120.0], "s", "time"),
    )
    return scp.NDDataset(
        rng.random((2, 3, 4)) + 0.5,
        coordset=[None, y, _coord(_WAVENUMBERS, "cm^-1", "wavenumber")],
    )


def test_mixed_unit_group_on_a_compared_dimension_of_a_tuple_dim():
    Z = _cycles()
    vectors = Z.data.reshape(2, -1)
    np.testing.assert_allclose(cosine_similarity(Z, Z, dim=("y", "x")).data, [1.0, 1.0])
    np.testing.assert_allclose(
        cosine_similarity(Z, Z.copy(), dim=("y", "x")).data, [1.0, 1.0]
    )
    np.testing.assert_allclose(
        cosine_similarity(Z[1:], Z[:1], dim=("y", "x")).data,
        [_reference_cosine(vectors[1], vectors[0])],
    )
    cycle = Z[0].squeeze()
    assert cycle.dims == ["y", "x"]
    _ = Z - Z[0]
    np.testing.assert_allclose(
        cosine_similarity(Z, cycle, dim=("y", "x")).data,
        [_reference_cosine(row, vectors[0]) for row in vectors],
    )

    without_y = Z.copy()
    without_y.set_coordset(z=None, y=None, x=Z.x.copy())
    assert cosine_similarity(Z, without_y, dim=("y", "x")).shape == (2,)
    assert cosine_similarity(without_y, Z, dim=("y", "x")).shape == (2,)

    other_units = Z.copy()
    other_units.set_coordset(
        z=None,
        y=_group(
            _coord([300.0, 310.0, 320.0], "K", "temperature"),
            _coord([0.0, 60000.0, 120000.0], "ms", "time"),
        ),
        x=Z.x.copy(),
    )
    simple = Z.copy()
    simple.set_coordset(
        z=None, y=_coord([300.0, 310.0, 320.0], "K", "temperature"), x=Z.x.copy()
    )
    for other in (other_units, simple):
        for first, second in ((Z, other), (other, Z)):
            with pytest.raises(CoordinatesMismatchError, match="'y' of"):
                cosine_similarity(first, second, dim=("y", "x"))
            with pytest.raises(CoordinatesMismatchError, match="'y' of"):
                cosine_similarity(first, second[0].squeeze(), dim=("y", "x"))


def test_empty_coordinate_counts_as_no_coordinate():
    # Only the compared dimension is checked. Arithmetic on these whole
    # datasets rejects X - Y, because the empty x placeholder sits next to a
    # populated y coordinate; on the stand-in for x alone it accepts.
    X = scp.NDDataset(np.ones((2, 4)), coordset=[_coord([0.0, 1.0], title="row"), None])
    Y = _on_x(_coord(_WAVENUMBERS, "cm^-1"))
    assert _arithmetic_accepts(_on_x(None), Y)
    assert cosine_similarity(X, Y).shape == (2,)
    assert cosine_similarity(Y, X).shape == (2,)


def test_reference_to_another_coordinate_is_compared_as_that_coordinate():
    time = _coord([1.0, 2.0, 3.0], "s", "time")
    X = scp.NDDataset(np.arange(9.0).reshape(3, 3) + 1)
    X.set_coordset(x=time, y="x")
    Y = scp.NDDataset(
        np.arange(9.0).reshape(3, 3) + 2, coordset=[time.copy(), time.copy()]
    )
    assert cosine_similarity(X, Y, dim="y").shape == (3,)
    assert cosine_similarity(Y, X, dim="y").shape == (3,)
    shifted = Y.copy()
    shifted.y = _coord([5.0, 6.0, 7.0], "s", "time")
    with pytest.raises(CoordinatesMismatchError):
        cosine_similarity(X, shifted, dim="y")


def test_positions_are_resolved_in_each_dataset():
    X = _spectra()
    reference = scp.NDDataset(
        [1.0, 1.0, 0.0],
        coordset=[scp.Coord([1.0, 2.0, 3.0], title="wavenumber", units="cm^-1")],
    )
    expected = [SQRT1_2, 1.0, 0.5]
    for selector in ("x", -1):
        np.testing.assert_allclose(
            cosine_similarity(X, reference, dim=selector).data, expected, atol=1e-12
        )
    with pytest.raises(ValueError, match="out of range for Y"):
        cosine_similarity(X, reference, dim=1)

    T = _tensor()
    cycle = T[0].squeeze()
    for selector in (("y", "x"), (-2, -1)):
        assert cosine_similarity(T, cycle, dim=selector).shape == (4,)
    with pytest.raises(ValueError, match="out of range for Y"):
        cosine_similarity(T, cycle, dim=(1, 2))


def test_single_reference_is_compared_with_every_item():
    X = _spectra()
    reference = scp.NDDataset(
        [1.0, 1.0, 0.0],
        coordset=[scp.Coord([1.0, 2.0, 3.0], title="wavenumber", units="cm^-1")],
        name="reference",
    )

    result = cosine_similarity(X, reference)
    np.testing.assert_allclose(result.data, [SQRT1_2, 1.0, 0.5], atol=1e-12)
    assert result.dims == ["y"]
    np.testing.assert_array_equal(result.coordset["y"].data, [10.0, 20.0, 30.0])
    assert result.coordset["y"].title == "time"
    np.testing.assert_array_equal(
        cosine_similarity(X, reference, pairs="paired").data, result.data
    )
    np.testing.assert_allclose(
        vector_angle(X, reference).data, [45.0, 0.0, 60.0], atol=1e-5
    )
    assert vector_angle(X, reference).units == scp.ur.degree
    assert "reference" in result.history[-1]

    mean = cosine_similarity(X, reference, reduce="mean")
    np.testing.assert_allclose(mean, (SQRT1_2 + 1.0 + 0.5) / 3)
    tiled = np.tile([1.0, 1.0, 0.0], 3)
    np.testing.assert_allclose(
        cosine_similarity(X, reference, reduce="global"),
        _reference_cosine(X.data, tiled),
    )
    expected = [np.corrcoef(row, [1.0, 1.0, 0.0])[0, 1] for row in X.data]
    np.testing.assert_allclose(
        cosine_similarity(X, reference, centered=True).data, expected, atol=1e-12
    )


def test_single_reference_with_three_dimensional_data():
    T = _tensor()
    reference = T[0, 0].squeeze()
    assert reference.dims == ["x"]
    result = cosine_similarity(T, reference)
    assert result.dims == ["z", "y"]
    expected = [
        [_reference_cosine(T.data[i, j], reference.data) for j in range(3)]
        for i in range(4)
    ]
    np.testing.assert_allclose(result.data, expected, atol=1e-12)
    np.testing.assert_array_equal(result.coordset["z"].data, [1.0, 2.0, 3.0, 4.0])

    cycle = T[0].squeeze()
    assert cycle.dims == ["y", "x"]
    result = cosine_similarity(T, cycle, dim=("y", "x"))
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
        cosine_similarity(X, reference).data, [1.0, 1.0, SQRT1_2], atol=1e-12
    )


def test_single_reference_errors():
    X = _spectra()
    reference = scp.NDDataset(
        [1.0, 1.0, 0.0],
        coordset=[scp.Coord([1.0, 2.0, 3.0], title="wavenumber", units="cm^-1")],
    )
    with pytest.raises(ValueError, match="pass the single reference vector as Y"):
        cosine_similarity(reference, X)
    with pytest.raises(ValueError, match="squeeze"):
        cosine_similarity(X, X[1])
    with pytest.raises(ValueError, match="single reference vector Y"):
        cosine_similarity(X, reference, pairs="all")
    shifted = reference.copy()
    shifted.x = scp.Coord([2.0, 3.0, 4.0], title="wavenumber", units="cm^-1")
    with pytest.raises(CoordinatesMismatchError):
        cosine_similarity(X, shifted)


@pytest.mark.parametrize("centered", [False, True])
def test_all_scales_each_pair_on_its_common_channels(centered):
    # The values kept on the common channels are tiny compared with the masked
    # channel of the same row: "all" must agree with "paired" (no underflow).
    x = scp.NDDataset([[2.5e-162, 3.5e-162, 1.0e-162, 1.0]])
    y = scp.NDDataset([[2.5, 3.5, 1.5, 0.0]], mask=[[False, False, False, True]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for func in (cosine_similarity, vector_angle):
            matrix = func(x, y, pairs="all", centered=centered)
            paired = func(x, y, pairs="paired", centered=centered)
            np.testing.assert_allclose(matrix.data[0, 0], paired.data[0], atol=1e-12)
    a, b = np.array([2.5, 3.5, 1.0]), np.array([2.5, 3.5, 1.5])
    if centered:
        expected = np.corrcoef(a, b)[0, 1]
    else:
        expected = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    np.testing.assert_allclose(
        cosine_similarity(x, y, pairs="all", centered=centered).data[0, 0],
        expected,
        rtol=1e-12,
    )


def test_all_without_common_channel_stays_zero_norm():
    x = scp.NDDataset([[1.0e-170, 0.0, 1.0]], mask=[[False, True, True]])
    y = scp.NDDataset([[0.0, 2.0, 3.0]], mask=[[True, False, False]])
    with pytest.warns(RuntimeWarning, match="zero norm"):
        matrix = cosine_similarity(x, y, pairs="all")
    assert np.isnan(matrix.data[0, 0])


def test_centered_constant_check_uses_the_common_channels():
    # Nearly constant over all its channels, but not over the two channels it
    # shares with y: "all" must not reject it before looking at the pair.
    x = scp.NDDataset([[1.0, 1.0 + 4e-14, 1.0 + 2e-14, 1.0 + 2e-14, 1.0 + 2e-14]])
    y = scp.NDDataset(
        [[1.0, 2.0, 0.0, 0.0, 0.0]], mask=[[False, False, True, True, True]]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        matrix = cosine_similarity(x, y, pairs="all", centered=True)
        paired = cosine_similarity(x, y, pairs="paired", centered=True)
    np.testing.assert_allclose(matrix.data[0, 0], paired.data[0], atol=1e-12)
    np.testing.assert_allclose(matrix.data[0, 0], 1.0, atol=1e-6)


@pytest.mark.parametrize("centered", [False, True])
def test_all_agrees_with_paired_on_masked_rows_of_mixed_scales(centered):
    rng = np.random.default_rng(11)
    n, m = 12, 40
    scales = 10.0 ** rng.integers(-160, 160, size=(n, 1))
    offsets = rng.choice([0.0, 1.0e6], size=(n, 1))
    x_data = scales * (rng.normal(size=(n, m)) + offsets)
    y_data = rng.normal(size=(n, m)) * 10.0 ** rng.integers(-160, 160, size=(n, 1))
    x_mask = rng.random((n, m)) < 0.2
    y_mask = rng.random((n, m)) < 0.2
    # a huge value on a channel masked in y only
    x_data[:, 0] = 1.0e300
    y_mask[:, 0] = True
    x = scp.NDDataset(x_data, mask=x_mask)
    y = scp.NDDataset(y_data, mask=y_mask)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        matrix = cosine_similarity(x, y, pairs="all", centered=centered)
        paired = cosine_similarity(x, y, pairs="paired", centered=centered)
    np.testing.assert_allclose(np.diag(matrix.data), paired.data, atol=1e-10)


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.float64(np.finfo(float).max),
    reason="longdouble has no wider range than float64 on this platform",
)
@pytest.mark.parametrize("value", ["1e400", "1e-400"])
def test_extended_precision_values_are_kept(value):
    v = np.longdouble(value)

    def dataset(rows):
        return scp.NDDataset(np.array(rows, dtype=np.longdouble), dtype=np.longdouble)

    data = dataset([[v, 2 * v], [2 * v, v]])
    first, second = dataset([[v, 2 * v]]), dataset([[2 * v, v]])
    assert data.data.dtype == np.longdouble
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        matrix = cosine_similarity(data)
        paired = cosine_similarity(first, second, pairs="paired")
        degrees = vector_angle(first, first, pairs="paired")
    np.testing.assert_allclose(matrix.data, [[1.0, 0.8], [0.8, 1.0]], rtol=1e-12)
    np.testing.assert_allclose(paired.data, [0.8], rtol=1e-12)
    np.testing.assert_allclose(degrees.data, [0.0], atol=1e-6)


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.float64(np.finfo(float).max),
    reason="longdouble has no wider range than float64 on this platform",
)
@pytest.mark.parametrize("swap", [False, True])
def test_mixed_precision_pair_is_scaled_on_its_common_channels(swap):
    x = scp.NDDataset(
        np.array([[2.5, 3.5, 1.0, 0.0]], dtype=np.longdouble),
        dtype=np.longdouble,
        mask=[[False, False, False, True]],
    )
    y = scp.NDDataset(np.array([[2.5, 3.5, 1.5, 1.0e160]]) * 3e-162)
    if swap:
        x, y = y, x
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        matrix = cosine_similarity(x, y, pairs="all")
        paired = cosine_similarity(x, y, pairs="paired")
    np.testing.assert_allclose(matrix.data[0, 0], paired.data[0], atol=1e-12)
    a, b = np.array([2.5, 3.5, 1.0]), np.array([2.5, 3.5, 1.5])
    np.testing.assert_allclose(
        paired.data[0], a @ b / np.linalg.norm(a) / np.linalg.norm(b), rtol=1e-12
    )


@pytest.mark.parametrize("centered", [False, True])
def test_zero_or_constant_rows_are_not_recomputed_pair_by_pair(monkeypatch, centered):
    calls = _recompute_counter(monkeypatch)
    rng = np.random.default_rng(12)
    data = rng.normal(size=(8, 20))
    data[2] = 0.0
    data[5] = 3.0 if centered else 0.0
    mask = rng.random(data.shape) < 0.2
    with pytest.warns(RuntimeWarning, match="zero norm"):
        result = cosine_similarity(scp.NDDataset(data, mask=mask), centered=centered)
    assert np.all(np.isnan(result.data[[2, 5], :]))
    assert np.all(np.isnan(result.data[:, [2, 5]]))
    assert not np.any(np.isnan(np.delete(np.delete(result.data, [2, 5], 0), [2, 5], 1)))
    assert sum(calls) == 0


def test_rows_constant_within_rounding_are_decided_once(monkeypatch):
    calls = _recompute_counter(monkeypatch)
    rng = np.random.default_rng(13)
    data = rng.normal(size=(10, 30))
    ulp = np.spacing(1.0)
    data[:4] = 1.0 + ulp * rng.integers(-1, 2, size=(4, 30))
    mask = rng.random(data.shape) < 0.2
    with pytest.warns(RuntimeWarning, match="zero norm"):
        matrix = cosine_similarity(scp.NDDataset(data, mask=mask), centered=True)
    assert np.all(np.isnan(matrix.data[:4]))
    assert sum(calls) == 0
    # the same decision as "paired" on the common channels
    for i, j in [(0, 5), (2, 7)]:
        common = ~(mask[i] | mask[j])
        with pytest.warns(RuntimeWarning, match="zero norm"):
            paired = cosine_similarity(
                scp.NDDataset(data[i][np.newaxis, common]),
                scp.NDDataset(data[j][np.newaxis, common]),
                centered=True,
            )
        assert np.isnan(paired.data[0])


def test_pairs_zero_on_their_common_channels_are_not_recomputed(monkeypatch):
    calls = _recompute_counter(monkeypatch)
    rng = np.random.default_rng(14)
    data = rng.normal(size=(8, 30))
    mask = np.zeros(data.shape, dtype=bool)
    data[:4, 10:] = 0.0  # zero outside the first ten channels
    mask[4:, :10] = True  # masked on the first ten channels
    with pytest.warns(RuntimeWarning, match="zero norm"):
        matrix = cosine_similarity(scp.NDDataset(data, mask=mask))
    assert np.all(np.isnan(matrix.data[:4, 4:]))
    assert not np.any(np.isnan(matrix.data[:4, :4]))
    assert not np.any(np.isnan(matrix.data[4:, 4:]))
    assert sum(calls) == 0


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.float64(np.finfo(float).max),
    reason="longdouble has no wider range than float64 on this platform",
)
def test_masked_out_of_range_values_are_ignored_silently():
    data = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 3.0]], dtype=np.longdouble)
    data[1, 2] = np.longdouble("1e400")
    mask = np.zeros(data.shape, dtype=bool)
    mask[1, 2] = True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = cosine_similarity(scp.NDDataset(data, dtype=np.longdouble, mask=mask))
    np.testing.assert_allclose(result.data[0, 1], 0.8, rtol=1e-12)


def test_rows_near_the_largest_float_do_not_warn():
    x = scp.NDDataset(
        [[1.7e308, -1.7e308, 1.0, 2.0], [1.0, 3.0, 2.0, 5.0]],
        mask=[[False, False, False, False], [False, False, False, True]],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        matrix = cosine_similarity(x, centered=True)
        paired = cosine_similarity(x[0:1], x[1:2], pairs="paired", centered=True)
    np.testing.assert_allclose(matrix.data[0, 1], paired.data[0], atol=1e-12)
