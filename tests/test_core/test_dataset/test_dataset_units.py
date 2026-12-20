# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa

import numpy as np
import pytest
from pint.errors import UndefinedUnitError

import spectrochempy as scp
from spectrochempy.core.units import ur
from spectrochempy.utils.testing import assert_array_almost_equal


def test_nddataset_invalid_units():
    with pytest.raises(UndefinedUnitError):
        scp.NDDataset(np.ones((5, 5)), units="NotAValidUnit")


def test_nddataset_units(nd1d):
    nd = nd1d.copy()
    nd = np.fabs(nd)
    nd.units = "m"
    nd2 = np.sqrt(nd)
    assert isinstance(nd2, type(nd))
    assert nd2.data[1] == np.sqrt(nd.data[1])
    assert nd2.units == ur.m**0.5
    nd.ito("cm")
    nd2 = np.sqrt(nd)
    nd.ito("m")
    nd2 = np.sqrt(nd)
    assert isinstance(nd2, type(nd))
    assert nd2.data[1] == np.sqrt(nd.data[1])
    assert nd2.units == ur.m**0.5


@pytest.mark.parametrize("cls", [scp.NDDataset, scp.Coord])
def test_units_assignment_conversion_and_relabel(cls):
    obj = cls([1.0, 2.0], units="V")
    with pytest.raises(TypeError, match="to\\(\\) or ito\\(\\)"):
        obj.units = "mV"
    np.testing.assert_array_equal(obj.data, [1.0, 2.0])
    assert obj.units == ur.V
    converted = obj.to("mV")
    np.testing.assert_allclose(converted.data, [1000.0, 2000.0])
    obj.units = None
    obj.units = "mV"
    np.testing.assert_array_equal(obj.data, [1.0, 2.0])
    assert obj.units == ur.mV


@pytest.mark.parametrize("cls", [scp.NDDataset, scp.Coord])
def test_units_inherited_on_construction(cls):
    original = cls([1.0, 2.0], units="V")
    assert cls(original).units == ur.V
    assert cls(np.array([1.0, 2.0]) * ur.V).units == ur.V
    assert cls(original, units=None).units == ur.V


def test_coordinate_show_datapoints_after_removing_units():
    coordinate = scp.Coord([0.0, 1.0, 2.0])
    coordinate.set_laser_frequency()
    coordinate.units = None
    assert coordinate.show_datapoints is False


@pytest.mark.parametrize("cls", [scp.NDDataset, scp.Coord])
def test_constructor_relabels_compatible_inherited_units(cls):
    original = cls([1.0, 2.0], units="m")
    result = cls(original, units="cm")
    np.testing.assert_array_equal(result.data, [1.0, 2.0])
    assert result.units == ur.cm
    assert original.units == ur.m
    quantity = np.array([1.0, 2.0]) * ur.m
    if cls is scp.NDDataset:
        with pytest.raises(TypeError):
            cls(quantity, units="cm")
    else:
        quantity_result = cls(quantity, units="cm")
        np.testing.assert_array_equal(quantity_result.data, [1.0, 2.0])
        assert quantity_result.units == ur.cm
    with pytest.raises(TypeError):
        cls(original, units="s")


def test_constructor_relabels_coordinate_units():
    coord = scp.Coord([1.0, 2.0], units="m")
    result = scp.NDDataset([3.0, 4.0], coordset=[coord], coordunits=["cm"])
    assert result.x.units == ur.cm
    np.testing.assert_array_equal(result.x.data, [1.0, 2.0])
    assert coord.units == ur.m


def test_label_only_coordinate_relabel_preserves_historical_error():
    source = scp.Coord(labels=["a", "b"], units="m")
    with pytest.raises(TypeError):
        scp.Coord(source, units="cm")


def test_constructor_relabels_with_applicable_plugin_context(monkeypatch):
    import pint
    from spectrochempy.core.dataset.basearrays import ndarray

    context = pint.Context("test_constructor_context")

    def transform(registry, value, **kwargs):
        assert value.magnitude[0] == 100
        return (value.magnitude - value.magnitude[0]) * registry.s

    context.add_transformation("[length]", "[time]", transform)
    ur.add_context(context)

    def setup_context(obj):
        assert isinstance(obj, scp.Coord)
        assert obj.title == "requested"
        obj._data[0] = 100
        obj.meta["changed"] = True
        return context.name

    monkeypatch.setattr(ndarray, "_setup_applicable_unit_context", setup_context)
    try:
        source = scp.Coord([1.0, 2.0], units="m")
        result = scp.Coord(source, units="s", title="requested")
        np.testing.assert_array_equal(result.data, [1.0, 2.0])
        assert result.units == ur.s
        np.testing.assert_array_equal(source.data, [1.0, 2.0])
        assert "changed" not in source.meta
        dataset_source = scp.NDDataset([1.0, 2.0], units="m")
        cross_class = scp.Coord(dataset_source, units="s", title="requested")
        np.testing.assert_array_equal(cross_class.data, [1.0, 2.0])
        np.testing.assert_array_equal(dataset_source.data, [1.0, 2.0])
        source.title = "requested"
        dataset = scp.NDDataset([3.0, 4.0], coordset=[source], coordunits=["s"])
        np.testing.assert_array_equal(dataset.x.data, [1.0, 2.0])
        assert dataset.x.units == ur.s
    finally:
        ur.remove_context(context.name)


def test_nddataset_bugs_units_change():
    # check for bug on transmittance conversion
    X = scp.NDDataset([0.0, 0.3, 1.3, 5.0], units="absorbance")

    # A to T
    X1 = X.to("transmittance")
    assert_array_almost_equal(X1.data, 10 ** -np.array([0.0, 0.3, 1.3, 5.0]) * 100)
    assert X1.title == "transmittance"
    # T to abs T
    X2 = X1.to("absolute_transmittance")
    assert_array_almost_equal(X2.data, 10 ** -np.array([0.0, 0.3, 1.3, 5.0]))
    assert X2.title == "transmittance"
    # A to abs T
    X2b = X.to("absolute_transmittance")
    assert_array_almost_equal(X2b, X2)
    assert X2b.title == "transmittance"
    # abs T to T
    X3 = X2.to("transmittance")
    assert_array_almost_equal(X3, X1)
    assert X3.title == "transmittance"
    # T to A
    X4 = X3.to("absorbance")
    assert_array_almost_equal(X4, X)
    assert X4.title == "absorbance"
    # abs T to A
    X5 = X2.to("absorbance")
    assert_array_almost_equal(X5, X)
    assert X5.title == "absorbance"


if __name__ == "__main__":
    pytest.main([__file__])
