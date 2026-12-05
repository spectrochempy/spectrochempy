"""Closure targets follow original observation indices through masking (#2013)."""

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis import constraints as ct


@pytest.mark.parametrize("api", ["legacy", "public"])
@pytest.mark.parametrize("method", ["constantSum", "scaling"])
@pytest.mark.parametrize("target_kind", ["default", "array"])
@pytest.mark.parametrize("mask_column", [False, True])
def test_closure_masked_observations(api, method, target_kind, mask_column):
    X = scp.NDDataset(
        [
            [1.0, 0.0, 0.0, 0.20],
            [0.0, 1.0, 0.0, 0.30],
            [0.0, 0.0, 1.0, 0.50],
            [0.2, 0.3, 0.5, 0.38],
            [0.5, 0.2, 0.3, 0.31],
            [0.1, 0.4, 0.5, 0.39],
        ],
        units="absorbance",
    )
    X.set_coordset(
        y=scp.Coord([0, 1, 2, 3, 4, 5], units="s"),
        x=scp.Coord([100, 200, 300, 400], units="cm^-1"),
    )
    initial = X[:3].copy()
    concentrations = X[:, :3].copy()
    target = np.array([1.0, 7.0, 2.0, 3.0, 9.0, 4.0])
    before = target.copy()
    rows = np.array([True, False, True, True, False, True])
    X[[1, 4], :] = scp.MASKED
    if mask_column:
        X[:, -1] = scp.MASKED
    source = X.copy()

    def estimator(values=None):
        options = {"solver_C": "nnls", "solver_St": "nnls", "max_iter": 5}
        if api == "legacy":
            options.update(unimodConc=[], closureConc="all", closureMethod=method)
            if target_kind == "array":
                options["closureTarget"] = (
                    target if values is None else values
                ).tolist()
        else:
            value = (
                (target if values is None else values)
                if target_kind == "array"
                else 1.0
            )
            options["constraints"] = [ct.Closure("C", method=method, target=value)]
        return scp.MCRALS(**options)

    fitted = estimator().fit(X, (concentrations, initial))
    compressed = X[rows].copy()
    if mask_column:
        compressed = compressed[:, :3]
        initial = initial[:, :3]
    reference = estimator(target[rows]).fit(compressed, (concentrations[rows], initial))
    np.testing.assert_allclose(fitted.C.data[rows], reference.C.data, atol=1e-12)
    np.testing.assert_array_equal(np.all(fitted.C.mask, axis=1), ~rows)
    assert fitted.C.shape == (6, 3)
    assert fitted.C.y == X.y
    restored = fitted.inverse_transform()
    assert restored.shape == X.shape
    np.testing.assert_array_equal(restored.mask, X.mask)
    assert restored.units == X.units
    assert restored.x == X.x
    assert restored.y == X.y
    if method == "constantSum":
        expected = target[rows] if target_kind == "array" else np.ones(4)
        np.testing.assert_allclose(
            fitted.C.data[rows].sum(axis=1), expected, atol=1e-12
        )
    np.testing.assert_array_equal(target, before)
    assert source == X


@pytest.mark.parametrize("target", [[1, 1, 1, 1], [[1], [1], [1], [1], [1]]])
def test_public_closure_rejects_misaligned_target(target):
    X = scp.NDDataset(
        [
            [1, 0, 0, 0.2],
            [0, 1, 0, 0.3],
            [0, 0, 1, 0.5],
            [0.2, 0.3, 0.5, 0.38],
            [0.5, 0.2, 0.3, 0.31],
        ]
    )
    initial = X[:3].copy()
    X[-1, :] = scp.MASKED
    with pytest.raises(ValueError, match="one value per original observation"):
        scp.MCRALS(constraints=[ct.Closure("C", target=target)]).fit(X, initial)


def test_legacy_default_closure_masked_row_issue_2013():
    X = scp.NDDataset(
        [
            [1, 0, 0, 0.2],
            [0, 1, 0, 0.3],
            [0, 0, 1, 0.5],
            [0.2, 0.3, 0.5, 0.38],
            [0.5, 0.2, 0.3, 0.31],
        ]
    )
    initial = X[:3].copy()
    X[-1, :] = scp.MASKED
    mcr = scp.MCRALS(
        solver_C="nnls",
        solver_St="nnls",
        unimodConc=[],
        closureConc="all",
        closureMethod="constantSum",
    )
    mcr.fit(X, initial)
    np.testing.assert_allclose(mcr.C.data[:-1].sum(axis=1), 1.0)
    assert np.all(mcr.C.mask[-1])


@pytest.mark.parametrize("blocks", [None, [0], [1]])
@pytest.mark.parametrize("method", ["constantSum", "scaling"])
def test_augmented_closure_preserves_block_local_target(blocks, method):
    X = scp.NDDataset(
        [
            [1, 0, 0, 0.2],
            [0, 1, 0, 0.3],
            [0, 0, 1, 0.5],
            [0.2, 0.3, 0.5, 0.38],
            [0.5, 0.2, 0.3, 0.31],
        ]
    )
    target = np.ones(5)
    closure = ct.Closure("C", target=target, method=method, blocks=blocks)
    mcr = scp.MCRALS(constraints=[closure], max_iter=5)
    mcr.fit([X, X.copy()], X[:3], augmentation="vertical")
    assert mcr.C.shape == (10, 3)
    if method == "constantSum":
        for block in range(2) if blocks is None else blocks:
            np.testing.assert_allclose(mcr.C_blocks[block].data.sum(axis=1), target)
    np.testing.assert_array_equal(target, np.ones(5))
