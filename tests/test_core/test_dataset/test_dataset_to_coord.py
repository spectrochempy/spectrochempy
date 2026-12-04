"""Conversion of measured dataset values to coordinates."""

import numpy as np
import pytest
from pint.errors import DimensionalityError

import spectrochempy as scp


@pytest.mark.parametrize("shape", [(3,), (1, 3), (3, 1), (1, 3, 1)])
@pytest.mark.parametrize("values", [[0.0, 1.000001, 2.0], [2.0, 1.000001, 0.0]])
def test_to_coord_preserves_exact_values_order_and_units(shape, values):
    ds = scp.NDDataset(np.array(values).reshape(shape), title="pressure", units="torr")
    coord = ds.to_coord()
    assert isinstance(coord, scp.Coord)
    assert coord.shape == (3,)
    assert coord.title == "pressure"
    assert coord.units == scp.ur.torr
    np.testing.assert_array_equal(coord.data, values)
    np.testing.assert_array_equal(coord.copy().data, values)
    np.testing.assert_array_equal(ds.data, np.array(values).reshape(shape))


@pytest.mark.parametrize("shape", [(1,), (1, 1), (1, 1, 1)])
def test_to_coord_accepts_one_value(shape):
    ds = scp.NDDataset(np.full(shape, 0.000123456789))
    coord = ds.to_coord(title="pressure", units="torr")
    assert coord.shape == (1,)
    assert coord.title == "pressure"
    assert coord.units == scp.ur.torr
    np.testing.assert_array_equal(coord.data, [0.000123456789])
    assert ds.units is None


@pytest.mark.parametrize("units", ["Pa", scp.ur.Pa])
def test_to_coord_converts_units_without_mutating_source(units):
    ds = scp.NDDataset([[1.0, 2.0]], title="original", units="kPa")
    coord = ds.to_coord(title="pressure", units=units)
    np.testing.assert_array_equal(coord.data, [1000.0, 2000.0])
    assert coord.units == scp.ur.Pa
    assert coord.title == "pressure"
    assert ds.title == "original"
    assert ds.units == scp.ur.kPa
    np.testing.assert_array_equal(ds.data, [[1.0, 2.0]])


def test_to_coord_incompatible_units_raise_without_mutation():
    ds = scp.NDDataset([1.0, 2.0], units="torr")
    with pytest.raises(DimensionalityError):
        ds.to_coord(units="s")
    assert ds.units == scp.ur.torr
    np.testing.assert_array_equal(ds.data, [1.0, 2.0])


def test_to_coord_does_not_share_data_or_transfer_axis_context():
    ds = scp.NDDataset([0.1, 0.2], title="pressure", units="torr")
    ds.x = scp.Coord([10, 20], units="s", labels=["a", "b"])
    ds.meta.operator = "Ada"
    coord = ds.to_coord()
    np.testing.assert_array_equal(coord.data, [0.1, 0.2])
    assert coord.units == scp.ur.torr
    assert coord.labels is None
    assert "operator" not in coord.meta
    assert not np.shares_memory(coord.data, ds.data)
    ds[0] = 9
    np.testing.assert_array_equal(coord.data, [0.1, 0.2])
    coord[1] = 8
    np.testing.assert_array_equal(ds.data, [9, 0.2])


@pytest.mark.parametrize("shape", [(2, 2), (1, 2, 2), (2, 1, 2)])
def test_to_coord_rejects_genuinely_multidimensional_data(shape):
    ds = scp.NDDataset(np.ones(shape))
    with pytest.raises(ValueError, match="one-dimensional"):
        ds.to_coord()


def test_to_coord_rejects_empty_data():
    with pytest.raises(ValueError, match="empty"):
        scp.NDDataset().to_coord()


def test_to_coord_rejects_masked_values():
    ds = scp.NDDataset([0.1, 0.2], mask=[False, True])
    with pytest.raises(ValueError, match="masked"):
        ds.to_coord()
    np.testing.assert_array_equal(ds.mask, [False, True])


def test_to_coord_accepts_all_false_mask():
    ds = scp.NDDataset([0.1, 0.2], mask=[False, False])
    np.testing.assert_array_equal(ds.to_coord().data, [0.1, 0.2])
