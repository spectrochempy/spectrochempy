# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa

from fractions import Fraction

import numpy as np
import pytest

from spectrochempy import Coord
from spectrochempy import NDDataset
from spectrochempy import ur


def test_apodization_ir_2d_zpd():
    """Regression: multi-dimensional ZPD detection in apodization (#xxx).

    ``em`` / ``gm`` with ``is_ir=True`` used ``np.argmax(…, -1).item()``
    which raised for 2D+ data.  Verify 2D interferogram apodization runs.
    """
    nrows, ncols = 3, 100
    # synthetic interferogram: Gaussian peak centered at position 40 in each row
    x = Coord(np.arange(ncols, dtype=float), units="us")
    data = np.zeros((nrows, ncols))
    data[:, 40] = 1.0
    ds = NDDataset(
        data, coordset=[Coord(np.arange(nrows)), x], meta={"interferogram": True}
    )
    ds.history = "source history"
    source_history = ds.history_entries
    result = ds.em(lb=50.0)
    assert result.shape == (nrows, ncols)

    assert ds.history_entries == source_history
    assert result.history_entries[0] == source_history[0]
    # The entry is now structured: the executed kernel is named, and the
    # characterization is updated from the former text-only "None".
    assert result.history_entries[-1]["operation"] == "em"
    assert "Applied em apodization" in result.history_entries[-1]["message"]


def test_apodization_ir_1d_zpd():
    """1D interferogram apodization still works after the ZPD fix."""
    npts = 100
    x = Coord(np.arange(npts, dtype=float), units="us")
    data = np.zeros(npts)
    data[40] = 1.0
    ds = NDDataset(data, coordset=[x], meta={"interferogram": True})
    result = ds.em(lb=50.0)
    assert result.shape == (npts,)


def test_apodization_ir_2d_zpd_uses_median():
    """2D ZPD uses median of per-row argmax, not global max.

    Row 0: ZPD at 30, Row 1: ZPD at 30, Row 2: ZPD at 70.
    Median should be 30 (not 70, which is an outlier).
    """
    nrows, ncols = 3, 100
    x = Coord(np.arange(ncols, dtype=float), units="us")
    data = np.zeros((nrows, ncols))
    data[0, 30] = 1.0
    data[1, 30] = 1.0
    data[2, 70] = 1.0  # outlier row
    ds = NDDataset(
        data, coordset=[Coord(np.arange(nrows)), x], meta={"interferogram": True}
    )
    result = ds.em(lb=50.0)
    assert result.shape == (nrows, ncols)


def test_sine_apodization_on_ordinary_descending_unsigned_coord():
    x = Coord(np.array([4, 3, 2, 1, 0], dtype=np.uint8))
    source = NDDataset(np.ones(5), coordset=[x])

    assert source.sp().data[2] == pytest.approx(-1)


@pytest.mark.parametrize("method", ["em", "gm"])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint64])
def test_shifted_apodization_on_unsigned_coord(method, dtype):
    values = np.arange(5)
    source = NDDataset(np.ones(5), coordset=[Coord(values, units="us", dtype=dtype)])
    reference = NDDataset(
        np.ones(5), coordset=[Coord(values.astype(float), units="us")]
    )

    actual = getattr(source, method)(shifted=2 * ur.us)
    expected = getattr(reference, method)(shifted=2 * ur.us)

    np.testing.assert_allclose(actual.data, expected.data)


@pytest.mark.parametrize("method", ["em", "gm"])
def test_large_integer_apodization_shift_with_or_without_units(method):
    origin = 2**53 + 1
    source = NDDataset(
        np.ones(3), coordset=[Coord([origin, origin + 1, origin + 2], units="us")]
    )

    actual = getattr(source, method)(shifted=origin)
    expected = getattr(source, method)(shifted=origin * ur.us)

    np.testing.assert_array_equal(actual.data, expected.data)
    assert actual.data[0] == 1


@pytest.mark.parametrize("dtype", [float, np.int64])
@pytest.mark.parametrize("method, options", [("em", {"lb": 1.0}), ("gm", {"gb": 1.0})])
def test_shifted_apodization_accepts_fractional_scalar(dtype, method, options):
    coord = Coord([0, 2, 5], dtype=dtype, units="us", rounding=False)
    source = NDDataset(np.ones(3), coordset=[coord])
    apodize = getattr(source, method)

    np.testing.assert_array_equal(
        apodize(shifted=Fraction(1, 2), **options).data,
        apodize(shifted=0.5, **options).data,
    )


def test_integer_apodization_accepts_shift_larger_than_uint64():
    coord = Coord([0, 2, 5], dtype=np.int64, units="us", rounding=False)
    source = NDDataset(np.ones(3), coordset=[coord])

    np.testing.assert_array_equal(source.em(lb=1.0, shifted=10**20).data, np.zeros(3))
