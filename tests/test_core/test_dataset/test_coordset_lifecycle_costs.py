# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

"""
Regression tests for avoidable work in CoordSet construction and lookups.

Creating a CoordSet must not resolve its own storage through the coordinate
lookup machinery, and read-only lookups must not copy the stored coordinates.
These paths run for every dataset creation, copy, slice and coordinate access.
The tests also check that the copies that remain keep coordinates independent,
and that the construction keeps its historical behaviour.
"""

import numpy as np
import pytest

from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.coordset import CoordSet
from spectrochempy.core.dataset.nddataset import NDDataset


@pytest.fixture
def count_copies(monkeypatch):
    """Count calls to ``Coord.copy`` made while the fixture is active."""
    calls = []
    original = Coord.copy

    def counting_copy(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Coord, "copy", counting_copy)
    return calls


def _dataset():
    y = Coord(np.arange(5.0), title="time", units="s")
    x = Coord(np.linspace(400.0, 500.0, 6), title="wavelength", units="nm")
    return NDDataset(np.arange(30.0).reshape(5, 6), coordset=[y, x])


class TestCoordSetConstructionCost:
    def test_construction_does_not_resolve_storage_as_coordinate(self, monkeypatch):
        # Assigning the storage list used to go through the coordinate
        # resolver, which looked up the storage it was creating and recursed
        # until a RecursionError that was silently caught.
        lookups = []
        original = CoordSet.__getattr__

        def recording_getattr(self, item):
            lookups.append(item)
            return original(self, item)

        monkeypatch.setattr(CoordSet, "__getattr__", recording_getattr)
        CoordSet(Coord([1.0, 2.0, 3.0], title="t"))
        assert "_storage" not in lookups

    def test_stored_coordinate_is_independent_of_input(self):
        coord = Coord([1.0, 2.0, 3.0], title="t")
        cs = CoordSet(coord)
        coord.title = "changed"
        coord._data[0] = 100.0
        assert cs[0].title == "t"
        assert cs[0].data[0] == 1.0


class TestCoordSetConstructionBehaviour:
    # The second copy made when a coordinate is stored normalises it; these
    # cases changed when that copy was skipped.
    def test_coordinate_list_with_keepnames_is_accepted(self):
        a = Coord([1.0, 2.0, 3.0], title="a")
        b = Coord([4.0, 5.0, 6.0], title="b")
        cs = CoordSet([a, b], keepnames=True)
        assert cs[0].titles == ["a", "b"]

    def test_set_on_a_nested_group_keeps_the_default_coordinate(self):
        a = Coord([1.0, 2.0, 3.0], title="a")
        b = Coord([4.0, 5.0, 6.0], title="b")
        cs = CoordSet([a, b])
        cs.x.set(Coord([1.0, 2.0, 3.0], title="d"), Coord([4.0, 5.0, 6.0], title="e"))
        assert cs.x.names == ["x", "y"]
        assert cs.x.default.title == "e"

    def test_assigned_coordinate_data_keeps_its_sharing(self):
        target = CoordSet(Coord([0, 3, 10])).x
        source = Coord([0, 5, 11], rounding=False)
        target.data = source
        source[1] = 4
        assert target[1].data.item() == 4


class TestCoordSetLookupCost:
    @pytest.mark.parametrize("key", ["x", "y", 0, 1, "time", "wavelength"])
    def test_lookup_does_not_copy_coordinates(self, key, count_copies):
        cs = _dataset().coordset
        count_copies.clear()
        assert isinstance(cs[key], Coord)
        assert count_copies == []

    def test_lookup_returns_the_stored_coordinate(self):
        cs = _dataset().coordset
        assert cs["x"] is cs["wavelength"]
        assert cs.y is cs["time"]
        assert cs[cs.names.index("x")] is cs["x"]

    def test_same_dim_lookup_does_not_copy_coordinates(self, count_copies):
        a = Coord([1.0, 2.0, 3.0], title="a")
        b = Coord([10.0, 20.0, 30.0], title="b")
        cs = CoordSet([a, b], Coord([5.0, 6.0], title="w"))
        count_copies.clear()
        assert cs["a"].title == "a"
        assert cs["b"].title == "b"
        assert cs["y"] is not None
        assert count_copies == []


class TestDatasetSlicingKeepsCoordinatesIndependent:
    def test_slice_leaves_source_coordinates_unchanged(self):
        ds = _dataset()
        before = ds.x.data.copy()
        sub = ds[1:3, 2:5]
        sub.x.title = "changed"
        sub.x._data[0] = -1.0
        assert ds.x.title == "wavelength"
        np.testing.assert_array_equal(ds.x.data, before)
        np.testing.assert_array_equal(sub.y.data, [1.0, 2.0])

    def test_slice_of_same_dim_coordinates_keeps_source(self):
        ds = _dataset()
        ds.x = [
            Coord(np.linspace(400.0, 500.0, 6), title="wavelength", units="nm"),
            Coord(np.linspace(1.0, 6.0, 6), title="channel"),
        ]
        sub = ds[:, 1:4]
        np.testing.assert_array_equal(sub.x.channel.data, [2.0, 3.0, 4.0])
        sub.x.channel.title = "changed"
        assert ds.x.channel.title == "channel"
        assert ds.x.channel.size == 6
        # the dimension that is not sliced is copied too
        assert sub.y is not ds.y
        sub.y.title = "changed"
        sub.y._data[0] = -1.0
        assert ds.y.title == "time"
        assert ds.y.data[0] == 0.0

    def test_storage_title_assignment_is_unchanged(self):
        # ``cs.storage = ...`` still assigns by title, as before
        cs = CoordSet(
            Coord(np.arange(5.0), title="storage"),
            Coord(np.arange(3.0), title="w"),
        )
        cs.storage = Coord(np.arange(5.0) + 10.0, title="new")
        assert cs.y.title == "new"
