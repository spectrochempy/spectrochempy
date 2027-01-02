# ======================================================================================
# Copyright (c) 2026-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Tests for formatting NDDataset values as plain text."""

import numpy as np
import pytest

import spectrochempy as scp


def test_to_string_fixed_significant_and_scientific():
    dataset = scp.NDDataset([12.34567, 0.000012345], units="percent")

    assert dataset.to_string(".3f") == "[12.346 0.000] %"
    assert dataset.to_string(".3g") == "[12.3 1.23e-05] %"
    assert dataset.to_string(".3e") == "[1.235e+01 1.234e-05] %"


def test_coord_to_string_formats_values_and_units():
    coord = scp.Coord([12.34567, 0.000012345], units="m")

    assert coord.to_string(".3f") == "[12.346 0.000] m"


def test_to_string_mask_and_nonfinite_data_without_mutation():
    dataset = scp.NDDataset(
        [[1.23456, 2.34567], [np.nan, np.inf]],
        mask=[[False, True], [False, False]],
        units="m",
        coordset=[scp.Coord([1, 2]), scp.Coord([3, 4], units="s")],
    )
    before = dataset.copy()

    assert dataset.to_string(".2f") == "[[1.23 --]\n [nan inf]] m"
    np.testing.assert_array_equal(dataset.data, before.data)
    np.testing.assert_array_equal(dataset.mask, before.mask)
    assert dataset.shape == before.shape
    assert dataset.units == before.units
    assert dataset.coordset == before.coordset


def test_to_string_displays_all_values_with_local_options():
    dataset = scp.NDDataset([0.125] * 8)

    with np.printoptions(threshold=1, linewidth=8, formatter={"all": str}):
        before = np.get_printoptions()
        assert dataset.to_string(".2f") == "[" + " ".join(["0.12"] * 8) + "]"
        with pytest.raises(ValueError):
            dataset.to_string(".2q")
        assert np.get_printoptions() == before


def test_to_string_empty_scalar_and_complex():
    assert scp.NDDataset().to_string(".3f") == "[]"
    scalar = scp.NDDataset(1.25, units="s")
    assert scalar.to_string() == "1.25 s"
    scalar.mask = True
    assert scalar.to_string(".3f") == "-- s"
    assert scp.NDDataset([1 + 2j]).to_string(".1f") == "[1.0+2.0j]"
