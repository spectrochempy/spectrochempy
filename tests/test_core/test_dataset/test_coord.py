# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa

from copy import copy

import numpy as np
import pytest
from pint import Context

from spectrochempy.application.application import debug_
from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.core.units import Quantity, ur
import spectrochempy.plugins.manager as manager_module
from spectrochempy.plugins.manager import ENTRY_POINT_GROUP
from spectrochempy.plugins.manager import PluginManager
from spectrochempy.plugins.registry import PluginRegistry
from spectrochempy.utils.testing import (
    assert_approx_equal,
    assert_array_equal,
    assert_units_equal,
)
# --------------------------------------------------------------------------------------
# Coord
# --------------------------------------------------------------------------------------


def test_coord():
    # simple coords
    # init with invalid data
    with pytest.raises(ValueError):
        # value must be iterable
        Coord(1)

    # init with a list of values
    a = Coord([1, 2, 3], name="x")
    assert_array_equal(a.data, np.array([1, 2, 3]))
    assert a.dtype == np.dtype(np.int64)
    assert a.is_1d
    assert not a.is_descendant
    assert a.id is not None
    assert not a.is_empty
    assert not a.is_masked
    assert a.size == 3
    assert a.ndim == 1
    assert a.shape == (3,)
    assert a.is_labeled is False
    assert a.units is None
    assert a.unitless is True
    assert not a.meta
    assert a.name == "x"
    assert a.title == "<untitled>"

    # reversed for ppm
    a = Coord([1, 2, 3], name="x", units="ppm")
    a.meta["acquisition_frequency"] = 104.7 * ur.MHz
    assert a.reversed is True
    assert a.units == ur.ppm

    # init with size 1
    a = Coord([1.001], name="x")
    assert a.data[0] == 1.001, "signdigit default=4"

    a = Coord([1.0001])
    assert a.data[0] == 1.0, "signdigit default=4"

    # init with size 0 object
    a = Coord([])
    assert np.all(a.data == np.array([]))

    # set properties
    a.title = "xxxx"
    assert a.title == "xxxx"
    a.name = "y"
    assert a.name == "y"
    a.meta = None
    a.meta = {"val": 125}
    assert a.meta["val"] == 125

    # init now with labels and values
    x = np.arange(10)
    y = list("abcdefghij")
    a = Coord(x, labels=y, title="processors", name="x")
    assert a.title == "processors"
    assert isinstance(a.data, np.ndarray)
    assert isinstance(a.labels, np.ndarray)

    # any kind of object can be a label
    assert a.labels.dtype == "O"
    # even an array
    a._labels[3] = x
    assert a._labels[3][2] == 2

    # coords can be defined only with labels
    y = list("abcdefghij")
    a = Coord(labels=y, title="processors")
    assert a.title == "processors"
    assert isinstance(a.labels, np.ndarray)
    assert_array_equal(a.values, a.labels)
    # any kind of object can be a label
    assert a.labels.dtype == "O"
    # even an array
    a._labels[3] = range(10)
    assert a._labels[3][2] == 2

    # coords with datetime

    from datetime import datetime

    x = np.arange(10)
    y = [datetime(2017, 6, 2 * (i + 1)) for i in x]

    a = Coord(x, labels=y, title="time")
    assert a.title == "time"
    assert isinstance(a.data, np.ndarray)
    assert isinstance(a.labels, np.ndarray)
    a._sort(by="label", descend=True)

    # but coordinates must be 1D

    with pytest.raises(ValueError):
        # should raise an error as coords must be 1D
        Coord(data=np.ones((2, 10)))

    # unitless coordinates
    coord0 = Coord(
        data=np.linspace(4000, 1000, 10),
        labels=list("abcdefghij"),
        mask=None,
        units=None,
        title="wavelength",
    )
    assert coord0.units is None
    assert coord0.data[0] == 4000.0
    assert repr(coord0) == "Coord: [float64] unitless (size: 10)"

    # dimensionless coordinates
    coord0 = Coord(
        data=np.linspace(4000, 1000, 10),
        labels=list("abcdefghij"),
        mask=None,
        units=ur.dimensionless,
        title="wavelength",
    )
    assert coord0.units.dimensionless
    #   assert coord0.units.scaling == 1.0
    assert coord0.data[0] == 4000.0
    assert repr(coord0) == "Coord: [float64] dimensionless (size: 10)"

    # scaled dimensionless coordinates

    coord0 = Coord(
        data=np.linspace(4000, 1000, 10),
        labels=list("abcdefghij"),
        mask=None,
        units="m/km",
        title="wavelength",
    )
    assert coord0.units.dimensionless
    assert (
        coord0.data[0] == 4000.0
    )  # <- displayed data to be multiplied by the scale factor
    # assert repr(coord0) == "Coord: [float64] scaled-dimensionless (0.001) (size: 10)"

    coord0 = Coord(
        data=np.linspace(4000, 1000, 10),
        labels=list("abcdefghij"),
        mask=None,
        units=ur.m / ur.km,
        title="wavelength",
    )

    assert coord0.units.dimensionless
    assert (
        coord0.data[0] == 4000.0
    )  # <- displayed data to be multiplied by the scale factor
    #  assert repr(coord0) == "Coord: [float64] scaled-dimensionless (0.001) (size: 10)"

    coord0 = Coord(
        data=np.linspace(4000, 1000, 10),
        labels=list("abcdefghij"),
        mask=None,
        units="m^2/s",
        title="wavelength",
    )
    assert not coord0.units.dimensionless
    # assert coord0.units.scaling == 1.0
    assert coord0.data[0] == 4000.0
    assert repr(coord0) == "Coord: [float64] m²⋅s⁻¹ (size: 10)"

    # comparison

    coord0 = Coord(
        data=np.linspace(4000, 1000, 10),
        labels=list("abcdefghij"),
        mask=None,
        title="wavelength",
    )
    coord0b = Coord(
        data=np.linspace(4000, 1000, 10),
        labels="a b c d e f g h i j".split(),
        mask=None,
        title="wavelength",
    )
    coord1 = Coord(
        data=np.linspace(4000, 1000, 10),
        labels="a b c d e f g h i j".split(),
        mask=None,
        title="titi",
    )
    coord2 = Coord(
        data=np.linspace(4000, 1000, 10),
        labels="b c d e f g h i j a".split(),
        mask=None,
        title="wavelength",
    )
    coord3 = Coord(
        data=np.linspace(4000, 1000, 10), labels=None, mask=None, title="wavelength"
    )

    assert coord0 == coord0b
    assert coord0 != coord1  # different title
    assert coord0 != coord2  # different labels
    assert coord0 != coord3  # one coord has no label

    # init from another coord

    coord0 = Coord(
        data=np.linspace(4000, 1000, 10),
        labels=list("abcdefghij"),
        units="s",
        mask=None,
        title="wavelength",
    )

    coord1 = Coord(coord0)
    assert coord1._data is not coord0._data  # data are always copied in this case
    assert_array_equal(coord1._data, coord0._data)
    assert isinstance(coord0, Coord)
    assert isinstance(coord1, Coord)

    # sort

    coord0 = Coord(
        data=np.linspace(4000, 1000, 10),
        labels=list("abcdefghij"),
        units="s",
        mask=None,
        title="wavelength",
    )
    assert coord0.is_labeled
    ax = coord0._sort()
    assert ax.data[0] == 1000
    coord0._sort(descend=True, inplace=True)
    assert coord0.data[0] == 4000
    ax1 = coord0._sort(by="label", descend=True)
    assert ax1.labels[0] == "j"

    # copy

    coord0 = Coord(
        data=np.linspace(4000, 1000, 10),
        labels=list("abcdefghij"),
        units="s",
        mask=None,
        title="wavelength",
    )

    coord1 = coord0.copy()
    assert coord1 is not coord0

    assert_array_equal(coord1.data, coord0.data)
    assert_array_equal(coord1.labels, coord0.labels)
    assert coord1.units == coord0.units

    coord2 = copy(coord0)
    assert coord2 is not coord0

    assert_array_equal(coord2.data, coord0.data)
    assert_array_equal(coord2.labels, coord0.labels)
    assert coord2.units == coord0.units

    # automatic reversing for wavenumbers

    coord0 = Coord(
        data=np.linspace(4000, 1000, 10), units="cm^-1", mask=None, title="wavenumbers"
    )
    assert coord0.reversed

    assert not coord0.is_complex
    assert not coord0.is_empty
    assert coord0.T == coord0
    assert_array_equal(coord0.masked_data, coord0.data)

    # test default
    assert a.default is a

    # loc2index
    coord0 = Coord(
        data=np.linspace(4000, 1000, 10),
        labels=list("abcdefghij"),
        units="s",
        mask=None,
        title="wavelength",
    )
    assert coord0.loc2index(3500.0) == 1

    # check few additional methods

    # transpose (no effect)
    coord1 = coord0.T
    assert coord1 is coord0
    coord1 = coord0.transpose()
    assert coord1 is coord0

    # default and coord attributes (when they are call but it is not a CoordSet
    assert coord1 is coord1.default
    assert coord1 is coord1.coords

    # related to issue #643
    ### The following code works perfectly

    c0 = Coord.linspace(
        start=8000.0, stop=1250.0, num=6, labels=None, units="cm^-1", title="wavenumber"
    )

    from spectrochempy import NDDataset

    ds = NDDataset(np.random.random((6,)), coords=[c0])
    ds.x = c0
    assert ds.x.linear == True

    ds.x.ito("nm")  # check ito works
    assert ds.x.linear == False, "ito should have changed the coord to non-linear"

    assert ds.x.units == ur.nm, "ito should have changed the coord units to nm"
    assert (
        ds.x[0].value == 1250.0 * ur.nm
    ), "ito should have changed the coord values to nm"

    x = ds.x.to("cm^-1")  # check to works  (back to linear)
    assert x.linear == True, "to should have changed the coord to linear"
    assert x.units == ur.cm**-1, "to should have changed the coord units to cm^-1"
    assert (
        x[0].value == 8000.0 * ur.cm**-1
    ), "to should have changed the coord values to cm^-1"

    # slicing by index
    coord0 = Coord(data=np.linspace(4000, 1000, 10), mask=None, title="wavelength")
    assert coord0[0] == 4000.0
    coord1 = Coord(
        data=np.linspace(4000, 1000, 10), units="cm^-1", mask=None, title="wavelength"
    )
    c1 = coord1[0]
    assert isinstance(c1.values, Quantity)
    assert coord1[0].values == 4000.0 * (1.0 / ur.cm)

    # slicing with labels
    labs = list("abcdefghij")
    coord0 = Coord(
        data=np.linspace(4000, 1000, 10),
        labels=labs,
        units="cm^-1",
        mask=None,
        title="wavelength",
    )

    assert coord0[0].values == 4000.0 * (1.0 / ur.cm)
    assert isinstance(coord0[0].values, Quantity)

    assert coord0[2] == coord0["c"]
    assert coord0["c":"d"] == coord0[2:4]  # label included

    # slicing only-labels coordinates
    a = Coord(labels=labs, name="x")
    assert a.name == "x"
    assert isinstance(a.labels, np.ndarray)
    assert_array_equal(a.values, a.labels)

    # fancy indexing
    c = coord0[[0, 2, 4]]
    assert isinstance(c, Coord)
    assert c.shape == (3,)
    assert c[0] == coord0[0]
    assert c[1] == coord0[2]
    assert c[2] == coord0[4]

    #  slicing result to None (when the resulting coord is empty)
    c = coord0[5000.0:5500.0]
    assert c is None

    # axis reversed?
    coord0.units = "cm^-1"
    assert coord0.reversed

    # printing
    s = str(coord0)
    assert "Coord: [float64] cm" in s or "Coord: [float64] 1/cm" in s
    assert "(size: 10)" in s

    s = coord0._repr_html_()
    assert 'class="label"' in s
    assert "[  a   b ...   i   j]" in s

    c = Coord()
    assert "Undefined" in c._repr_html_()

    # several row of label
    coord0.labels = list("klmnopqrst")
    s = coord0._repr_html_()
    assert 'class="label"' in s
    assert "[  k   l ...   s   t]" in s

    # spacing
    sp = coord0.spacing
    assert sp == -333.3 * ur.cm**-1


def test_coord_unit_conversion_uses_plugin_context(monkeypatch):
    registry = PluginRegistry()
    plugin_manager = PluginManager(registry=registry)
    monkeypatch.setattr(
        manager_module.importlib.metadata,
        "entry_points",
        lambda group=None: [] if group == ENTRY_POINT_GROUP else [],
    )
    monkeypatch.setattr(manager_module, "plugin_manager", plugin_manager)

    context_name = "coord_test_context"

    def setup(scale):
        if context_name not in ur._contexts:
            context = Context(context_name)
            context.add_transformation(
                "[length]",
                "[time]",
                lambda _ur, value, **_kwargs: value.magnitude * scale * ur.second,
            )
            ur.add_context(context)

    registry.register_unit_context(
        context_name,
        setup,
        predicate=lambda obj: getattr(obj, "name", None) == "contextual",
        argument_extractor=lambda _obj: (2.0,),
    )

    coord = Coord([3.0], units="m", name="contextual")
    converted = coord.to("s")

    assert converted.units == ur.s
    np.testing.assert_allclose(converted.data, [6.0])


# Math
# --------------------------------------------------------------------------------------
# first operand has units km, second is a scalar with units m
@pytest.mark.parametrize(
    ("operation", "result_units"),
    [
        ("__add__", ur.km),
        ("__sub__", ur.km),
        ("__mul__", ur.km * ur.m),
        ("__truediv__", ur.km / ur.m),
    ],
)
def test_coord_unit_conversion_operators_a(operation, result_units):
    print(operation, result_units)
    in_km = Coord(
        data=np.linspace(4000, 1000, 10), units="km", mask=None, title="something"
    )

    scalar_in_m = 2.0 * ur.m

    operator_km = in_km.__getattribute__(operation)

    combined = operator_km(scalar_in_m)

    assert_units_equal(combined.units, result_units)


UNARY_MATH = [
    "fabs",
    "ceil",
    "floor",
    "negative",
    "reciprocal",
    "rint",
    "sqrt",
    "square",
]


@pytest.mark.parametrize("name", UNARY_MATH)
def test_coord_unary_ufuncs_simple_data(name):
    coord0 = Coord(
        data=np.linspace(4000, 1000, 10), units="km", mask=None, title="something"
    )

    f = getattr(np, name)
    r = f(coord0)
    assert isinstance(r, Coord)


# first operand has units km, second is a scalar unitless
@pytest.mark.parametrize(
    ("operation", "result_units"), [("__mul__", ur.km), ("__truediv__", ur.km)]
)
def test_coord_unit_conversion_operators(operation, result_units):
    in_km = Coord(
        data=np.linspace(4000, 1000, 10), units="km", mask=None, title="something"
    )

    scalar = 2.0

    operator_km = in_km.__getattribute__(operation)

    combined = operator_km(scalar)
    debug_(f"{operation}, {combined}")
    assert_units_equal(combined.units, result_units)


NOTIMPL = [
    "average",
    "clip",
    "mean",
    "pipe",
    "remove_masks",
    "std",
    "cumsum",
    "sum",
    "swapdims",
    "swapaxes",
    "squeeze",
    "random",
    "empty",
    "empty_like",
    "var",
    "ones",
    "ones_like",
    "full",
    "diag",
    "diagonal",
    "full_like",
    "identity",
    "eye",
    "zeros",
    "zeros_like",
    "coordmin",
    "coordmax",
    "conjugate",
    "conj",
    "abs",
    "absolute",
    "all",
    "any",
    "argmax",
    "argmin",
    "asfortranarray",
    "get_axis",
]


@pytest.mark.parametrize("name", NOTIMPL)
def test_coord_not_implemented(name):
    coord0 = Coord(
        data=np.linspace(4000, 1000, 10), units="cm^-1", mask=None, title="wavelength"
    )
    with pytest.raises(NotImplementedError):
        getattr(coord0, name)()


def test_coord_mask():
    c = Coord([1, 2, 3])
    from spectrochempy.utils.constants import NOMASK

    assert c.mask is NOMASK
    c.mask = [True, False, True]
    assert c.mask is NOMASK


def test_coord_dims():
    c = Coord([1, 2, 3])
    assert c.dims == ["x"]


def test_coord_sigdigits():
    c = Coord([1, 2, 3])
    assert c.sigdigits == 4
    c.sigdigits = 6
    assert c.sigdigits == 6


def test_coord_deepcopy_isolation():
    import copy

    c0 = Coord(np.linspace(4000, 1000, 10), units="cm^-1", title="wavenumber")
    c1 = copy.deepcopy(c0)

    assert c1 is not c0
    assert_array_equal(c1.data, c0.data)
    assert c1.units == c0.units
    assert c1.title == c0.title
    assert c1.name == c0.name

    # modifying deepcopy must not affect original
    c1.name = "new_name"
    assert c0.name != c1.name
    c1.title = "new_title"
    assert c0.title == "wavenumber"
    c1._data[0] = 9999
    assert c0.data[0] == 4000.0


def test_coord_set_laser_frequency_sample_spacing():
    """OPD step honors the native sample spacing: step = ss / (2 * nu).

    The default path (no sample spacing given, as used by the SPC and SRS
    readers) must keep the legacy ``1 / nu`` step.
    """
    nu = 15798.26 * ur("cm^-1")

    # default: 1 / nu step (legacy behavior preserved for SPC/SRS callers)
    a = Coord(np.zeros(10))
    a._zpd = 3
    a.set_laser_frequency(frequency=nu)
    step = a._data[1] - a._data[0]
    assert a.units == ur("mm")
    assert a.title == "optical path difference"
    assert step == pytest.approx(1.0 / 15798.26 * 10.0, rel=1e-5)

    # explicit sample spacing 2.0 gives the same 1 / nu step
    b = Coord(np.zeros(10))
    b._zpd = 3
    b.set_laser_frequency(frequency=nu, sample_spacing=2.0)
    assert b._data[1] - b._data[0] == pytest.approx(step, rel=1e-12)

    # explicit sample spacing 1.0 halves the step
    c = Coord(np.zeros(10))
    c._zpd = 3
    c.set_laser_frequency(frequency=nu, sample_spacing=1.0)
    assert c._data[1] - c._data[0] == pytest.approx(0.5 * step, rel=1e-12)


@pytest.mark.parametrize("copy_method", ["deep", "shallow", "copy", "deepcopy", "init"])
@pytest.mark.parametrize("use_time", [False, True])
def test_coord_copy_preserves_laser_calibration(copy_method, use_time):
    import copy

    coord = Coord(np.zeros(10), rounding=False)
    coord._zpd = 3
    coord.set_laser_frequency(15798.26, sample_spacing=1.0)
    coord._use_time_axis = use_time
    before = coord.data.copy()
    if copy_method in ("deep", "shallow"):
        copied = coord.copy(deep=copy_method == "deep")
    elif copy_method == "init":
        copied = Coord(coord, copy=True)
    else:
        copied = getattr(copy, copy_method)(coord)

    assert copied._zpd == 3
    assert copied._use_time_axis is use_time
    assert copied.meta.sample_spacing == 1.0
    copied.set_laser_frequency(15798.26)
    np.testing.assert_allclose(copied.data, before, rtol=1e-14, atol=0)
    assert copied.units == coord.units
    assert copied.title == coord.title

    copied.set_laser_frequency(2 * 15798.26)
    np.testing.assert_allclose(copied.data, before / 2, atol=0)
    assert_array_equal(coord.data, before)
    assert coord.laser_frequency.to("cm^-1").m == pytest.approx(15798.26)
    if not use_time:
        assert copied.data[3] == 0.0


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("sign", [1, -1])
def test_nonlinear_rounding_preserves_small_coordinates(descending, sign):
    values = sign * np.geomspace(1e-10, 10.0, 12)
    if descending:
        values = values[::-1]
    coord = Coord(values)
    raw = coord._data.copy()
    assert not coord.linear
    np.testing.assert_allclose(coord.data, values, rtol=1e-12, atol=0)
    np.testing.assert_array_equal(coord._data, raw)
    np.testing.assert_array_equal(coord.copy().data, coord.data)


def test_geomspace_rounding_preserves_small_coordinates():
    coord = Coord.geomspace(1e-4, 10.0, 6)
    np.testing.assert_allclose(coord.data, np.geomspace(1e-4, 10.0, 6), atol=0)


def test_nonlinear_rounding_uses_significant_digits_per_value():
    values = np.array([0.0, 1.234567e-8, -2.345678e-4, 1.234567e5])
    coord = Coord(values, sigdigits=4)
    np.testing.assert_array_equal(coord.data, [0.0, 1.235e-8, -2.346e-4, 1.234567e5])
    coord.sigdigits = 6
    np.testing.assert_array_equal(
        coord.data, [0.0, 1.23457e-8, -2.34568e-4, 1.234567e5]
    )
    np.testing.assert_array_equal(Coord(values, rounding=False).data, values)


def test_nonlinear_rounding_preserves_extreme_finite_values():
    values = [np.nextafter(0.0, 1.0), 1e-300, 1.234567e300]
    coord = Coord(values)
    assert np.all(np.isfinite(coord.data))
    np.testing.assert_allclose(coord.data, values, rtol=1e-12, atol=0)


@pytest.mark.parametrize("values", [[1234.5678], [0.0014, 1.0014]])
def test_short_coordinates_preserve_common_decimal_rounding(values):
    coord = Coord(values)
    np.testing.assert_array_equal(coord.data, np.around(values, 3))


def test_nonlinear_rounding_retains_at_least_three_decimal_places():
    coord = Coord([1000.0, 1001.0, 1002.01])
    assert not coord.linear
    np.testing.assert_array_equal(coord.data, [1000.0, 1001.0, 1002.01])


def test_linear_construction_does_not_round_values_individually(monkeypatch):
    def unexpected_format(*args, **kwargs):
        pytest.fail("Linear construction should not format each coordinate value")

    monkeypatch.setattr(np, "format_float_positional", unexpected_format)
    values = np.linspace(0.0, 100.0, 1000)
    coord = Coord(values)
    assert coord.linear
    np.testing.assert_allclose(coord.data, np.around(values, 3))


@pytest.mark.parametrize(
    "make",
    [
        lambda: Coord(np.arange(3.0) + 1j),
        lambda: Coord(np.arange(3.0).astype(complex)),
        lambda: Coord([1j, 2.0, 3.0]),
        lambda: Coord([complex(0.0, np.nan), complex(1.0, np.nan)]),
        lambda: Coord((np.arange(3.0) + 1j) * ur.s),
        lambda: Coord(np.ma.array(np.arange(3.0) + 1j)),
        lambda: Coord(NDDataset(np.arange(3.0) + 1j)),
        lambda: Coord([1.0, 2.0, 5.0], dtype=complex),
        lambda: Coord([1.0, 2.0], dtype=complex),
        lambda: Coord([1.0, 2.0, 5.0]).astype(complex),
        lambda: Coord(np.arange(3.0) + 1j, dtype=float),
        lambda: Coord.linspace(0, 1j, 5),
        lambda: Coord(size=3, increment=1j),
        lambda: Coord([1.0, 2.0, 3.0]) * 1j,
        lambda: np.sqrt(-Coord([1.0, 2.0, 3.0])),
    ],
    ids=[
        "array",
        "zero-imaginary",
        "list",
        "imaginary-nan",
        "quantity",
        "masked",
        "dataset",
        "complex-dtype",
        "complex-dtype-two-points",
        "astype",
        "float-dtype",
        "linspace",
        "linear",
        "operation",
        "ufunc",
    ],
)
def test_coord_rejects_complex_values(make):
    with pytest.raises(TypeError, match="Coordinates must be real"):
        make()


def test_coord_complex_assignment_keeps_previous_state():
    coord = Coord([1.0, 2.0, 3.0], units="s", title="time")
    with pytest.raises(TypeError, match="Coordinates must be real"):
        coord.data = [1j, 2.0, 3.0]
    assert_array_equal(coord.data, [1.0, 2.0, 3.0])
    assert coord.units == ur.s
    assert coord.title == "time"
    assert not coord.is_complex

    with pytest.raises(TypeError, match="Coordinates must be real"):
        coord.data = (np.arange(3.0) + 1j) * ur.m
    assert_array_equal(coord.data, [1.0, 2.0, 3.0])
    assert coord.units == ur.s


def test_dataset_complex_coordinate_assignment_keeps_previous_coordinate():
    dataset = NDDataset(np.ones(3), coordset=[Coord([1.0, 2.0, 3.0], units="s")])
    with pytest.raises(TypeError, match="Coordinates must be real"):
        dataset.x = np.arange(3.0) + 1j
    assert_array_equal(dataset.x.data, [1.0, 2.0, 3.0])
    assert dataset.x.units == ur.s


@pytest.mark.parametrize(
    "index, value",
    [
        (0, np.complex128(1j)),
        (slice(None), np.array([3 + 1j, 5 + 2j])),
        (slice(None), np.array([3 + 0j, 5 + 0j], dtype=object) * ur.s),
    ],
)
def test_coord_rejects_complex_indexed_assignment(index, value):
    coord = Coord([1.0, 2.0], units="s")
    with pytest.raises(TypeError, match="Coordinates must be real"):
        coord[index] = value
    np.testing.assert_array_equal(coord.data, [1.0, 2.0])


@pytest.mark.parametrize("alias", ["m", "magnitude"])
def test_coord_magnitude_alias_rejects_complex_before_cast(alias):
    coord = Coord([1.0, 2.0], rounding=False)
    values = np.array([np.complex128(8 + 9j), 2.0], dtype=object)
    with pytest.raises(TypeError, match="Coordinates must be real"):
        setattr(coord, alias, values)
    np.testing.assert_array_equal(coord.data, [1.0, 2.0])


@pytest.mark.parametrize("wrap", [np.asarray, np.ma.array, lambda x: x * ur.s])
def test_coord_rejects_object_arrays_containing_complex_values(wrap):
    with pytest.raises(TypeError, match="Coordinates must be real"):
        Coord(wrap(np.array([np.complex128(1j), 2.0], dtype=object)))


@pytest.mark.parametrize(
    "factory",
    [
        lambda: Coord.linspace(1 + 2j, 3 + 4j, 3, dtype=float),
        lambda: Coord.geomspace(1 + 2j, 3 + 4j, 3, dtype=float),
        lambda: Coord.logspace(0, 3, 5, base=1j, dtype=float),
        lambda: Coord.arange(0, 3, step=np.complex128(1 + 1j), dtype=float),
    ],
)
def test_coord_factory_checks_values_before_numpy_cast(factory):
    with pytest.raises(TypeError, match="Coordinates must be real"):
        factory()


def test_coord_fromiter_checks_only_consumed_elements():
    values = iter([1.0, 2.0, np.complex128(1 + 2j)])
    coord = Coord.fromiter(values, count=2)
    np.testing.assert_array_equal(coord.data, [1.0, 2.0])
    with pytest.raises(TypeError, match="Coordinates must be real"):
        Coord.fromiter(values)
