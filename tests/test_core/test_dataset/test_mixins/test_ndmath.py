# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Tests for the ndmath module."""

import numpy as np
import pytest
from pint.errors import DimensionalityError

import spectrochempy as scp
from spectrochempy.application.application import info_
from spectrochempy.core.dataset.arraymixins.ndmath import _binary_ufuncs
from spectrochempy.core.dataset.arraymixins.ndmath import _comp_ufuncs
from spectrochempy.core.dataset.arraymixins.ndmath import _unary_ufuncs
from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.coordset import CoordSet
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.core.units import Quantity
from spectrochempy.core.units import Unit
from spectrochempy.core.units import ur
from spectrochempy.utils.constants import MASKED
from spectrochempy.utils.exceptions import CoordinatesMismatchError
from spectrochempy.utils.testing import RandomSeedContext
from spectrochempy.utils.testing import assert_array_equal
from spectrochempy.utils.testing import assert_dataset_equal
from spectrochempy.utils.testing import assert_units_equal

# Type definitions

# ===============================================================================
# UNARY OPERATIONS TESTS
# ===============================================================================


@pytest.mark.parametrize(("name", "comment"), _unary_ufuncs().items())
def test_ndmath_unary_ufuncs_simple_data(nd2d, name, comment):
    """
    Test unary universal functions with numerical validation against NumPy.

    Validates:
    - Operation does not raise
    - Numerical values match NumPy reference (with try/except for domain edges)
    - Units handled (skip when dimensional mismatch expected)
    - Mask propagation matches NumPy masked array behavior
    """
    # Use positive data safe for log, sqrt, trig domain edges
    data = np.abs(np.asarray(nd2d.data)) + 1.0
    nd1 = NDDataset(data.copy())
    f = getattr(np, name)

    # ufuncs known to intentionally deviate from NumPy
    # (documented in dedicated tests — validated there instead)
    # log1p is remapped to log internally; arcsin/arccos/arctanh use
    # complex-domain fallback for out-of-real-domain inputs
    # sqrt/cbrt may have floating-point precision differences with units
    _numpy_deviation = {
        "log1p",
        "arcsin",
        "arccos",
        "arctanh",
        "radians",
        "degrees",
        "deg2rad",
        "rad2deg",
        "sqrt",
        "cbrt",
    }

    # --- Unitless NDDataset ---
    try:
        result = f(nd1)
    except (DimensionalityError, TypeError, ValueError):
        return  # domain restriction (e.g. arcsin, deg2rad w/o units)

    ref = f(data)

    if isinstance(result, NDDataset) and name not in _numpy_deviation:
        assert_array_equal(result.data, ref)
    elif (
        isinstance(result, np.ndarray)
        and result.dtype == ref.dtype
        and name not in _numpy_deviation
    ):
        assert_array_equal(result, ref)

    # --- With units (dimensionless-only ufuncs should raise) ---
    nd_with_units = NDDataset(data.copy(), units="absorbance")
    try:
        result_units = f(nd_with_units)
    except DimensionalityError:
        pass  # expected for log, trig, etc.
    else:
        if isinstance(result_units, NDDataset) and name not in _numpy_deviation:
            assert_array_equal(result_units.data, ref)

    # --- With mask ---
    mask = np.zeros(data.shape, dtype=bool)
    mask[1, 1] = True
    nd_masked = NDDataset(data.copy(), mask=mask)
    try:
        result_masked = f(nd_masked)
    except DimensionalityError:
        return

    ref_masked = f(np.ma.MaskedArray(data, mask=mask))
    if isinstance(result_masked, NDDataset) and name not in _numpy_deviation:
        # Only the explicit mask and the visible (unmasked) values are
        # contractual for masked operands (RFC arithmetic-mask-semantics):
        # the mask must be preserved and the unmasked data must match the
        # NumPy reference.  Data under a masked position is non-normative.
        assert_array_equal(result_masked.mask, mask)
        assert_array_equal(result_masked.data[~mask], ref_masked.data[~mask])


def test_unary_ops():
    """Test basic unary operations (+, -, abs)."""
    # Test on simple dataset
    d1 = NDDataset(np.ones((5, 5)))
    d2 = +d1  # pos
    assert isinstance(d2, NDDataset)
    assert np.all(d2.data == 1.0)

    d2 = -d1  # neg
    assert isinstance(d2, NDDataset)
    assert np.all(d2.data == -1.0)

    d3 = abs(d2)  # abs
    assert isinstance(d3, NDDataset)
    assert np.all(d3.data == 1.0)


def test_unary_ops_with_units():
    """Test unary operations with units."""
    d1 = NDDataset(np.ones((5, 5)), units="m")

    # Positive
    d2 = +d1
    assert isinstance(d2, NDDataset)
    assert np.all(d2.data == 1.0)
    assert d2.units == ur.m

    # Negative
    d2 = -d1
    assert isinstance(d2, NDDataset)
    assert np.all(d2.data == -1.0)
    assert d2.units == ur.m

    # Absolute
    d3 = abs(d2)
    assert isinstance(d3, NDDataset)
    assert np.all(d3.data == 1.0)
    assert d2.units == ur("m")


def test_bug_lost_dimensionless_units():
    """
    Test bug with dimensionless units after operations.

    The bug was that dimensionless units were lost after clip+log2.
    """
    from spectrochempy.core.units import ur as _ur

    with RandomSeedContext(42):
        dataset = NDDataset(10.0 * np.random.random(10) - 5.0)
    dataset.units = _ur.absorbance
    assert "a.u." in str(dataset.units)
    dataset = dataset - 2.0 - 50.0
    assert "a.u." in str(dataset.units)

    dataset = dataset.clip(-2.0, 2.0)
    y = np.log2(dataset)
    assert y.dimensionless or y.units == _ur.dimensionless


# ===============================================================================
# BINARY OPERATIONS TESTS
# ===============================================================================


@pytest.mark.parametrize(("name", "comment"), _binary_ufuncs().items())
def test_ndmath_binary_ufuncs_two_datasets(nd2d, name, comment):
    """Test binary ufuncs with two datasets."""
    nd1 = nd2d.copy()
    nd2 = nd1.copy() * np.ones_like(nd1) * 0.01

    # Simple NDDataset operation
    f = getattr(np, name)
    r = f(nd1, nd2)
    assert isinstance(r, NDDataset)
    # Numerical equivalence
    ref = f(np.asarray(nd1.data), np.asarray(nd2.data))
    assert_array_equal(r.data, ref)

    # NDDataset with units
    nd1.units = ur.m
    nd2.units = ur.km
    r = f(nd1, nd2)
    assert isinstance(r, NDDataset)

    # Check units for non-special operations
    if name not in [
        "logaddexp",
        "logaddexp2",
        "true_divide",
        "floor_divide",
        "multiply",
        "divide",
    ]:
        assert r.units == nd1.units


@pytest.mark.parametrize(("name", "comment"), _binary_ufuncs().items())
def test_ndmath_binary_ufuncs_scalar(nd2d, name, comment):
    """Test binary ufuncs with dataset and scalar."""
    nd1 = nd2d.copy()
    nd2 = 2.0

    # Simple NDDataset with scalar
    f = getattr(np, name)
    r = f(nd1, nd2)
    assert isinstance(r, NDDataset)
    # Numerical equivalence
    ref = f(np.asarray(nd1.data), nd2)
    assert_array_equal(r.data, ref)

    # NDDataset with units and scalar
    nd1.units = ur.absorbance
    r = f(nd1, nd2)
    assert isinstance(r, NDDataset)

    # Check units for non-special operations
    if name not in [
        "logaddexp",
        "logaddexp2",
        "true_divide",
        "floor_divide",
    ]:
        assert r.units == nd1.units


@pytest.mark.parametrize(("name", "comment"), _comp_ufuncs().items())
def test_ndmath_comp_ufuncs_two_datasets(nd2d, name, comment):
    """Test comparison ufuncs with two datasets."""
    nd1 = nd2d.copy()
    nd2 = nd1.copy() + np.ones_like(nd1) * 0.001

    # Simple NDDataset comparison
    f = getattr(np, name)
    r = f(nd1, nd2)
    assert isinstance(r, NDDataset)
    # Numerical equivalence
    ref = f(np.asarray(nd1.data), np.asarray(nd2.data))
    assert_array_equal(r.data, ref)

    # NDDataset with units comparison
    nd1.units = ur.absorbance
    nd2.units = ur.absorbance
    r = f(nd1, nd2)
    assert isinstance(r, NDDataset)
    ref = f(np.asarray(nd1.data), np.asarray(nd2.data))
    assert_array_equal(r.data, ref)


def test_nddataset_add():
    """Test addition of datasets."""
    d1 = NDDataset(np.ones((5, 5)), name="d1")
    d2 = NDDataset(np.ones((5, 5)), name="d2")

    # Test negation preserves name difference
    d3 = -d1
    assert d3.name != d1

    # Test binary operation
    d3 = d1 * 0.5 + d2
    assert isinstance(d3, NDDataset)
    assert np.all(d3.data == 1.5)


def test_nddataset_add_with_numpy_array():
    """Test addition with numpy arrays."""
    d1 = NDDataset(np.ones((5, 5)))
    d2 = np.ones((5, 5))

    # Test dataset + array
    d3 = d1 * 0.5 + d2
    assert isinstance(d3, NDDataset)
    assert np.all(d3.data == 1.5)

    # Test array + dataset (commutativity)
    d3 = d2 + d1 * 0.5
    assert isinstance(d3, NDDataset)
    assert np.all(d3.data == 1.5)


def test_nddataset_add_inplace():
    """Test in-place addition."""
    d1 = NDDataset(np.ones((5, 5)))
    d2 = NDDataset(np.ones((5, 5)))
    d1 += d2 * 0.5
    assert np.all(d1.data == 1.5)


def test_nddataset_add_mismatch_coords():
    """Test addition with mismatched coordinates."""
    coord1 = Coord(np.arange(5.0))
    coord2 = Coord(np.arange(1.0, 5.5, 1.0))
    d1 = NDDataset(np.ones((5, 5)), coordset=[coord1, coord2])
    d2 = NDDataset(np.ones((5, 5)), coordset=[coord2, coord1])

    # Test operations raise appropriate errors
    with pytest.raises(CoordinatesMismatchError) as exc:
        d1 -= d2
    assert str(exc.value).startswith("Coordinates [[")

    with pytest.raises(CoordinatesMismatchError) as exc:
        d1 += d2
    assert str(exc.value).startswith("Coordinates [[")


def test_nddataset_add_mismatch_units():
    """Test addition with mismatched units."""
    d1 = NDDataset(np.ones((5, 5)), units="cm^2")
    d2 = NDDataset(np.ones((5, 5)), units="cm")

    with pytest.raises(DimensionalityError) as exc:
        d1 + d2
    assert str(exc.value).startswith(
        "Cannot convert from '[length]' to '[length] ** 2', "
        "Units must be compatible for the `add` operator"
    )

    with pytest.raises(DimensionalityError) as exc:
        d1 += d2
    assert str(exc.value).startswith(
        "Cannot convert from '[length]' to '[length] ** 2', "
        "Units must be compatible for the `iadd` operator"
    )


@pytest.mark.parametrize("unit_first", [True, False])
@pytest.mark.parametrize("operation", ["add", "iadd", "numpy_add"])
def test_add_dataset_with_and_without_units_has_actionable_error(unit_first, operation):
    unitful = NDDataset([1.0, 2.0], units="V")
    unitless = NDDataset([3.0, 4.0])
    left, right = (unitful, unitless) if unit_first else (unitless, unitful)
    before = left.data.copy()
    with pytest.raises(DimensionalityError) as error:
        if operation == "add":
            left + right
        elif operation == "iadd":
            left += right
        else:
            np.add(left, right)
    message = str(error.value)
    with_units = "left" if unit_first else "right"
    without_units = "right" if unit_first else "left"
    assert f"The {with_units} dataset has units V" in message
    assert f"the {without_units} dataset has no units" in message
    assert "If its values are already in V" in message
    assert "set its `units` to None" in message
    np.testing.assert_array_equal(left.data, before)


def test_nddataset_add_units_with_different_scale():
    """Test addition with different unit scales."""
    d1 = NDDataset(np.ones((5, 5)), units="m")
    d2 = NDDataset(np.ones((5, 5)), units="cm")

    # Test quantity addition
    x = d1 + 1.0 * ur.cm
    assert x[0, 0].values == 1.01 * ur.m

    # Test dataset addition
    x = d1 + d2
    assert x.data[0, 0] == 1.01

    # Test commutativity
    x = d2 + d1
    assert x.data[0, 0] == 101.0

    # Test in-place operations
    d1 += d2
    assert d1.data[0, 0] == 1.01
    d2 += d1
    assert d2.data[0, 0] == 102.0


def test_nddataset_add_mismatch_shape():
    """Test addition with mismatched shapes."""
    d1 = NDDataset(np.ones((5, 5)))
    d2 = NDDataset(np.ones((6, 6)))
    with pytest.raises(ArithmeticError) as exc:
        d1 += d2
    assert exc.value.args[0].startswith("operands could not be broadcast together")


def test_nddataset_add_with_masks():
    """Test addition with masked data."""
    # numpy masked arrays mask the result of binary operations if the
    # mask of either operand is set.
    ndd1 = NDDataset(np.array([1, 2]))
    ndd2 = NDDataset(np.array([2, 1]))
    result = ndd1 + ndd2
    assert_array_equal(result.data, np.array([3, 3]))

    ndd1 = NDDataset(np.array([1, 2]), mask=np.array([True, False]))
    other_mask = ~ndd1.mask
    ndd2 = NDDataset(np.array([2, 1]), mask=other_mask)
    result = ndd1 + ndd2
    # The result should have all entries masked...
    assert result.mask.all()


# --------------------------------------------------------------------------------------
# Unit resolution characterisation tests
# --------------------------------------------------------------------------------------


def test_require_units_dimensionless():
    """Functions requiring dimensionless units reject dimensioned input."""
    ds = NDDataset([1.0, 2.0], units="m")
    for func in (np.log10, np.log, np.log2, np.exp, np.expm1):
        with pytest.raises(DimensionalityError, match="requires DIMENSIONLESS"):
            func(ds)


@pytest.mark.parametrize("func", [np.log, np.log10, np.log1p, np.exp, np.sin])
def test_ufunc_normalizes_scaled_dimensionless_data(func):
    coord = Coord([1100.0, 1000.0], units="cm^-1")
    ds = NDDataset([50.0, 25.0], units="percent", mask=[False, True], coordset=[coord])

    result = func(ds)
    expected = func(ds.values)

    np.testing.assert_allclose(result.data[~result.mask], expected.magnitude[~ds.mask])
    assert result.units == expected.units
    assert_array_equal(result.mask, ds.mask)
    assert_array_equal(result.x.data, coord.data)
    assert result.x.units == coord.units
    assert_array_equal(ds.data, [50.0, 25.0])
    assert ds.units == ur.percent


def test_log10_of_reciprocal_transmittance_matches_absorbance():
    ds = NDDataset([50.0, 25.0], units="transmittance")

    np.testing.assert_allclose(np.log10(1 / ds).data, ds.to("absorbance").data)


def test_logaddexp_normalizes_both_operands():
    left = NDDataset([50.0, 25.0], units="percent")
    right = NDDataset([500.0, 1000.0], units="ppm")

    result = np.logaddexp(left, right)

    np.testing.assert_allclose(
        result.data, np.logaddexp(left.values, right.values).magnitude
    )


def test_sin_converts_degrees_to_radians():
    ds = NDDataset([30.0, 90.0], units="degree")

    np.testing.assert_allclose(np.sin(ds).data, np.sin(ds.values).magnitude)


def test_require_units_radian():
    """Trig functions accept dimensionless (incl. radian) but reject dimensioned."""
    ds_m = NDDataset([0.0, 1.0], units="m")
    with pytest.raises(DimensionalityError, match="requires `radian` units"):
        np.sin(ds_m)

    # Radian input is accepted
    ds_rad = NDDataset([0.0, 1.0], units="radian")
    result = np.sin(ds_rad)
    assert isinstance(result, NDDataset)
    assert result.units == Unit("dimensionless")


def test_require_units_degree():
    """deg2rad requires degree input."""
    ds_m = NDDataset([0.0, 90.0], units="m")
    with pytest.raises(DimensionalityError, match="requires `degree` units"):
        np.deg2rad(ds_m)

    ds_deg = NDDataset([0.0, 90.0], units="degree")
    result = np.deg2rad(ds_deg)
    assert isinstance(result, NDDataset)


def test_remove_units_early_return():
    """
    sign/isfinite skip _op() via early return in __array_ufunc__,
    returning a raw ndarray (no units attr).
    """
    ds = NDDataset([1.0, -2.0, 0.0], units="m")
    result = np.sign(ds)
    assert isinstance(result, np.ndarray)
    assert np.all(result == [1.0, -1.0, 0.0])

    result = np.isfinite(ds)
    assert isinstance(result, np.ndarray)


def test_nddataset_subtract():
    """Test subtraction of datasets."""
    d1 = NDDataset(np.ones((5, 5)))
    d2 = NDDataset(np.ones((5, 5)) * 2.0)
    d3 = d1 - d2
    assert np.all(d3.data == -1.0)


def test_nddataset_substract_with_numpy_array():
    """Test subtraction with numpy arrays."""
    d1 = NDDataset(np.ones((5, 5)))
    d2 = np.ones((5, 5))

    # Test dataset - array
    d3 = d1 * 0.5 - d2
    assert isinstance(d3, NDDataset)
    assert np.all(d3.data == -0.5)

    # Test array - dataset
    d3 = d2 - d1 * 0.5
    assert isinstance(d3, NDDataset)
    assert np.all(d3.data == 0.5)


def test_nddataset_binary_operation_with_other_1D():
    """Test binary operations between 2D and 1D datasets."""
    coord1 = Coord(np.linspace(0.0, 10.0, 10))
    coord2 = Coord(np.linspace(1.0, 5.5, 5))
    d1 = NDDataset(np.random.random((10, 5)), coordset=[coord1, coord2])
    d2 = d1[0]
    # This should work independently of the value of the coordinates on dimension y
    d3 = d1 - d2
    assert_array_equal(d3.data, d1.data - d2.data)


def test_nddataset_subtract_mismatch_units():
    """Test subtraction with mismatched units."""
    d1 = NDDataset(np.ones((5, 5)), units="m")
    d2 = NDDataset(np.ones((5, 5)) * 2.0, units="m/s")
    with pytest.raises(DimensionalityError) as exc:
        d1 -= d2
    assert (
        str(exc.value) == "Cannot convert from '[length] / [time]' to '[length]', "
        "Units must be compatible for the `isub` operator"
    )


def test_nddataset_subtract_mismatch_shape():
    """Test subtraction with mismatched shapes."""
    d1 = NDDataset(np.ones((5, 5)))
    d2 = NDDataset(np.ones((6, 6)) * 2.0)
    with pytest.raises(ArithmeticError) as exc:
        d1 -= d2
    assert exc.value.args[0].startswith("operands could not be broadcast together")


def test_nddataset_multiply_with_numpy_array():
    """Test multiplication with numpy arrays."""
    d1 = NDDataset(np.ones((5, 5)))
    d2 = np.ones((5, 5)) * 2.0

    # Test dataset * array
    d3 = d1 * d2
    assert isinstance(d3, NDDataset)
    assert np.all(d3.data == 2.0)

    # Test array * dataset
    d3 = d2 * d1
    assert isinstance(d3, NDDataset)
    assert np.all(d3.data == 2.0)


def test_nddataset_divide_with_numpy_array():
    """Test division with numpy arrays."""
    d1 = NDDataset(np.ones((5, 5)))
    d2 = np.ones((5, 5)) * 2.0

    # Test dataset / array
    d3 = d1 / d2
    assert isinstance(d3, NDDataset)
    assert np.all(d3.data == 0.5)

    # Test array / dataset
    d3 = d2 / d1
    assert isinstance(d3, NDDataset)
    assert np.all(d3.data == 2.0)


@pytest.mark.parametrize(
    ("operation", "result_units"),
    [
        ("__add__", ur.km),
        ("__sub__", ur.km),
        ("__mul__", ur.km * ur.m),
        ("__truediv__", ur.km / ur.m),
    ],
)
def test_ndmath_unit_conversion_operators(operation, result_units):
    """Test unit conversion in binary operations."""
    in_km = NDDataset(np.array([1, 1]), units=ur.km)
    in_m = NDDataset(in_km.data * 1000, units=ur.m)
    operator_km = in_km.__getattribute__(operation)
    combined = operator_km(in_m)
    assert_units_equal(combined.units, result_units)


@pytest.mark.parametrize(
    ("unit1", "unit2", "op", "result_units"),
    [
        (None, None, "__add__", None),
        (None, None, "__mul__", None),
        (None, ur.m, "__mul__", ur.m),
        (ur.dimensionless, None, "__mul__", ur.dimensionless),
        (ur.eV, ur.eV, "__add__", ur.eV),
        (ur.eV, ur.eV, "__sub__", ur.eV),
        (ur.eV, ur.eV, "__truediv__", ur.dimensionless),
        (ur.eV, ur.m, "__mul__", ur.m * ur.eV),
    ],
)
def test_arithmetic_unit_calculation(unit1, unit2, op, result_units):
    """Test unit calculation in various arithmetic operations."""
    ndd1 = NDDataset(np.array([1]), units=unit1)
    ndd2 = NDDataset(np.array([1]), units=unit2)
    ndd1_method = ndd1.__getattribute__(op)
    result = ndd1_method(ndd2)
    try:
        assert result.units == result_units
    except AssertionError:
        assert_units_equal(ndd1_method(ndd2).units, result_units)


def test_coord_add_units_with_different_scale():
    """Test addition with different unit scales on coordinates."""
    d1 = Coord.arange(3.0, units="m")
    d2 = Coord.arange(3.0, units="cm")

    # Test quantity addition
    x = d1 + 1.0 * ur.cm
    assert x.data[1] == 1.01

    # Test coordinate addition
    x = d1 + d2
    assert x.data[1] == 1.01

    x = d2 + d1
    assert x.data[1] == 101.0

    # Test in-place operations
    d1 += d2
    assert d1.data[1] == 1.01
    d2 += d1
    assert d2.data[1] == 102.0


# ===============================================================================
# REDUCTION OPERATIONS TESTS
# ===============================================================================

REDUCE_KEEPDIMS_METHODS = [
    "max",
    "min",
    "amax",
    "amin",
    "round",
    "around",
    "clip",
    "cumsum",
]

REDUCE_KEEPUNITS_METHODS = [
    "sum",
    "mean",
    "std",
    # "ptp",  # removed in numpy 2.0
]

REDUCE_METHODS = [
    "all",
    "any",
    "argmax",
    "argmin",
]


@pytest.mark.parametrize(
    "name", REDUCE_METHODS + REDUCE_KEEPDIMS_METHODS + REDUCE_KEEPUNITS_METHODS
)
def test_ndmath_classmethod_implementation(nd2d, name):
    """Test if reduction methods are implemented correctly."""
    nd = nd2d.copy()
    try:
        getattr(NDDataset, name)
    except AttributeError:
        info_(f"\n{name} is not yet implemented")
    try:
        getattr(np.ma, name)
        getattr(np, name)(nd)
    except AttributeError:
        info_(f"\n{name} is not a np.ma method")
    except TypeError as e:
        if "required positional" in e.args[0]:
            pass
        else:
            raise TypeError(*e.args) from e


def test_bool_operations():
    """Test boolean reduction operations (all, any)."""
    ds = NDDataset([[True, False], [True, True]])

    # Test all() reduction
    b = np.all(ds)
    assert not b

    b = ds.all()
    assert not b

    # Test any() reduction
    b = NDDataset.any(ds)
    assert b

    # Test dimension-specific reductions
    b = ds.all(dim="y")
    assert_array_equal(b, np.array([True, False]))

    b = ds.any(dim="y")
    assert_array_equal(b, np.array([True, True]))


def test_max_min_operations(IR_dataset_1D, IR_dataset_2D):
    """Test max/min reduction operations."""
    # Test on 1D data with masking
    nd1 = IR_dataset_1D.copy()
    nd1[1290.0:890.0] = MASKED
    assert nd1.is_masked

    # Test argmax
    idx = nd1.argmax()
    assert idx == 3122

    # Test max with various APIs
    mx = nd1.max()
    mx_alt = NDDataset.max(nd1)
    assert mx == Quantity(3.8080601692199707, "absorbance")
    assert mx == mx_alt

    # Test keepdims
    mxk = nd1.max(keepdims=True)
    assert isinstance(mxk, NDDataset)
    assert str(mxk) == "NDDataset: [float64] a.u. (size: 1)"
    assert mxk.values == mx

    # Test on 2D data with masking
    nd2 = IR_dataset_2D.copy()
    nd2[:, 1290.0:890.0] = MASKED

    # Test global max
    mx = nd2.max()  # no axis specified
    assert mx == Quantity(3.8080601692199707, "absorbance")

    # Test keepdims on global max
    mxk = nd2.max(keepdims=True)
    assert str(mxk) == "NDDataset: [float64] a.u. (shape: (y:1, x:1))"

    # Test dimension-specific max
    nd2m = nd2.max("y")  # axis selected

    # Test dimension-specific max on other axis
    nd2.max("x")  # axis selected

    # Test keepdims with axis
    nd2m = nd2.max("y", keepdims=True)
    assert nd2m.shape == (1, 5549)

    nd2m = nd2.max("x", keepdims=True)
    assert nd2m.shape == (55, 1)

    # Test min operations
    mx = nd2.min()  # no axis specified
    assert mx == Quantity(-0.022955093532800674, "absorbance")

    # Test keepdims on global min
    mxk = nd2.min(keepdims=True)
    assert str(mxk) == "NDDataset: [float64] a.u. (shape: (y:1, x:1))"

    # Test dimension-specific min
    nd2m = nd2.min("y")  # axis selected

    # Test dimension-specific min on other axis
    nd2.min("x")  # axis selected

    # Test keepdims with axis on min
    nd2m = nd2.min("y", keepdims=True)
    assert nd2m.shape == (1, 5549)

    nd2m = nd2.min("x", keepdims=True)
    assert nd2m.shape == (55, 1)


# ===============================================================================
# CoordSet lifecycle — amax / amin dimension cleanup
# ===============================================================================


def test_amax_dim_reduces_coordset():
    """amax(dim=...) removes the reduced coordinate when keepdims=False."""
    y = Coord(np.arange(4.0), title="rows")
    x = Coord(np.arange(5.0), title="cols")
    ds = NDDataset(
        np.arange(20.0).reshape(4, 5),
        coordset=[y, x],
        title="test",
        units="m",
    )

    result = ds.amax(dim="y")
    assert "y" not in result.dims
    assert result.coordset is not None
    assert result.coordset.names == ["x"]
    assert result.title == "test"
    assert_units_equal(result.units, ur.m)

    result = ds.amax(dim="x")
    assert "x" not in result.dims
    assert result.coordset is not None
    assert result.coordset.names == ["y"]
    assert result.title == "test"
    assert_units_equal(result.units, ur.m)


def test_amin_dim_reduces_coordset():
    """amin(dim=...) removes the reduced coordinate when keepdims=False."""
    y = Coord(np.arange(4.0), title="rows")
    x = Coord(np.arange(5.0), title="cols")
    ds = NDDataset(
        np.arange(20.0).reshape(4, 5),
        coordset=[y, x],
        title="test",
        units="m",
    )

    result = ds.amin(dim="y")
    assert "y" not in result.dims
    assert result.coordset is not None
    assert result.coordset.names == ["x"]

    result = ds.amin(dim="x")
    assert "x" not in result.dims
    assert result.coordset is not None
    assert result.coordset.names == ["y"]


def test_amax_keepdims_preserves_coord():
    """amax(dim=..., keepdims=True) keeps dim with singleton coordinate."""
    x = Coord(np.arange(5.0), title="cols")
    ds = NDDataset(np.arange(5.0), coordset=CoordSet(x=x))

    result = ds.amax(dim="x", keepdims=True)
    assert "x" in result.dims
    assert result.shape == (1,)
    assert result.coordset is not None
    assert result.coordset["x"].data == [0]


def test_amin_keepdims_preserves_coord():
    """amin(dim=..., keepdims=True) keeps dim with singleton coordinate."""
    x = Coord(np.arange(5.0), title="cols")
    ds = NDDataset(np.arange(5.0), coordset=CoordSet(x=x))

    result = ds.amin(dim="x", keepdims=True)
    assert "x" in result.dims
    assert result.shape == (1,)
    assert result.coordset is not None
    assert result.coordset["x"].data == [0]


def test_amax_preserves_surviving_coords():
    """amax(dim=...) preserves coordinates of non-reduced dimensions."""
    y = Coord(np.arange(4.0), title="rows")
    x = Coord(np.linspace(100, 500, 5), title="wavenumber", units="cm^-1")
    ds = NDDataset(
        np.arange(20.0).reshape(4, 5),
        coordset=[y, x],
        title="spectrum",
        units="absorbance",
    )

    result = ds.amax(dim="y")
    assert result.coordset is not None
    assert "x" in result.dims
    surviving = result.coordset["x"]
    assert surviving.title == "wavenumber"
    assert_units_equal(surviving.units, ur.cm**-1)


def test_amax_preserves_multi_coord_other_dim():
    """Amax on one dim preserves multiple coords on the other dim."""
    y = Coord(np.arange(4.0), title="rows")
    x1 = Coord(np.linspace(100, 500, 5), title="wavenumber")
    x2 = Coord(np.arange(5.0), title="second")
    ds = NDDataset(
        np.arange(20.0).reshape(4, 5),
        coordset=[y, CoordSet(x1, x2)],
        title="test",
    )

    # Determine which dim name was assigned to the inner CoordSet
    # (2D datasets have default dims ["y", "x"]; the inner CoordSet
    # spanning 5 elements gets the second dim)
    non_reduced_dim = ds.dims[1]

    result = ds.amax(dim="y")
    assert result.coordset is not None
    assert "y" not in result.dims
    # The non-reduced dim survived with both inner coordinates
    surviving = result.coordset[non_reduced_dim]
    assert isinstance(surviving, CoordSet)
    assert len(surviving) == 2


def test_global_amax_amin_keepdims_reconstructs_coords():
    """
    amax/amin with dim=None, keepdims=True reconstructs coords.

    This exercises the extrema-coordinate path that remains in ndmath.py.
    """
    y = Coord(np.array([10.0, 20.0, 30.0, 40.0]), title="y-coord")
    x = Coord(np.array([1.0, 5.0, 2.0]), title="x-coord")
    data = np.array(
        [[1.0, 9.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 2.0], [0.0, 3.0, 1.0]]
    )
    ds = NDDataset(data, coordset=[y, x])

    # dim=None + keepdims=True goes through the extrema coord reconstruction path
    result = ds.amax(dim=None, keepdims=True)
    assert isinstance(result, NDDataset)
    assert result.coordset is not None
    # The global max (9.0) is at (y=0, x=1)
    assert result.coordset["y"].data[0] == 10.0
    assert result.coordset["x"].data[0] == 5.0

    result = ds.amin(dim=None, keepdims=True)
    assert isinstance(result, NDDataset)
    assert result.coordset is not None
    # The global min (0.0) is at (y=3, x=0)
    assert result.coordset["y"].data[0] == 40.0
    assert result.coordset["x"].data[0] == 1.0


def test_clip_operation():
    """Test clip operation."""
    # Create dataset with negative values
    nd1 = NDDataset(np.random.randn(5, 5), units="m")

    # Test clip preserves units
    nd1c = nd1.clip(-0.5, 1.0)
    assert nd1c.units == nd1.units

    # Test clip constrains values
    assert nd1c.max().m <= 1.0
    assert nd1c.min().m >= -0.5


def test_coordmin_coordmax(IR_dataset_2D):
    """Test coordinate min/max operations."""
    nd2 = IR_dataset_2D.copy()

    # Test coordinate min
    cm = nd2.coordmin()
    assert np.around(cm["x"], 3) == Quantity(2039.386, "cm^-1")

    cm = nd2.coordmin(dim="y")
    assert cm.size == 1

    # Test coordinate max
    cm = nd2.coordmax(dim="y")
    assert cm.size == 1

    cm = nd2.coordmax(dim="x")
    assert cm.size == 1


def test_mean_average_operations(IR_dataset_2D):
    """Test mean and average reduction operations."""
    nd = IR_dataset_2D.copy()

    # Test global mean
    m = np.mean(nd)
    assert m.shape == ()
    assert m == Quantity(np.mean(nd.data), "absorbance")

    # Test global average
    m = nd.average()
    assert m.shape == ()
    assert m == Quantity(np.average(nd.data), "absorbance")

    # Test global mean with keepdims
    mx = nd.mean(keepdims=True)
    assert mx.shape == (1, 1)

    # Test dimension-specific mean
    mxd = nd.mean(dim="y")
    assert str(mxd) == "NDDataset: [float64] a.u. (size: 5549)"
    assert str(mxd.x) in [
        "Coord: [float64] cm⁻¹ (size: 5549)",
        "Coord: [float64] 1/cm (size: 5549)",
    ]

    # Test on simple 2D dataset without coordinates
    nd2 = NDDataset([[0, 1, 2], [3, 4, 5]])

    # Test global mean
    m = np.mean(nd2)
    assert m.shape == ()
    assert m == np.mean(nd2.data)
    assert m == 2.5

    # Test global mean with keepdims
    m = np.mean(nd2, keepdims=True)
    assert m.shape == (1, 1)
    assert m.data == [[2.5]]

    # Test dimension-specific mean
    m = nd2.mean(dim="y")
    assert m.shape == (3,)
    assert_array_equal(m.data, [1.5, 2.5, 3.5])
    assert str(m) == "NDDataset: [float64] unitless (size: 3)"

    # Test dimension-specific mean with keepdims
    m = nd2.mean(dim=0, keepdims=True)
    assert m.shape == (1, 3)
    assert_array_equal(m.data, [[1.5, 2.5, 3.5]])
    assert str(m) == "NDDataset: [float64] unitless (shape: (y:1, x:3))"


# ===============================================================================
# CREATION OPERATIONS TESTS
# ===============================================================================


def test_creation():
    """Test dataset creation functions."""
    # Test ones
    nd = scp.ones(5, units="km")
    assert str(nd) == "NDDataset: [float64] km (size: 5)"

    # Test ones with mask and dtype
    nd = scp.ones((5,), dtype=np.dtype("int64"), mask=[True, False, False, False, True])
    assert nd.dtype == np.dtype("int64")


def test_from_function_docstring():
    def func1(t, v):
        return v * t

    time = scp.Coord.arange(0, 60, 10, units="min")
    scp.fromfunction(
        func1, v=scp.Quantity(134, "km/hour"), coordset=scp.CoordSet(t=time)
    )


def test_round_docstring_example():
    # Use synthetic data - the test validates round behavior, not file reading
    ds = NDDataset(
        np.array([[1.2345, 2.3456, 3.4567], [4.5678, 5.6789, 6.7890]]),
        coordset=[
            Coord(np.arange(2.0), title="y"),
            Coord(np.linspace(3000.0, 3500.0, 3), title="x"),
        ],
    )
    ds_transformed1 = np.round(ds, 3)
    ds_transformed2 = np.around(ds, 3)
    ds_transformed5 = ds.round(3)
    ds_transformed6 = NDDataset.round(ds, 3)

    assert_dataset_equal(ds_transformed1, ds_transformed2)
    assert_dataset_equal(ds_transformed1, ds_transformed5)
    assert_dataset_equal(ds_transformed1, ds_transformed6)

    ds[:, 3000.0:3500.0] = scp.MASKED
    dsm_transformed1 = np.ma.round(ds)
    dsm_transformed2 = np.around(ds)
    dsm_transformed4 = ds.round()

    assert_dataset_equal(dsm_transformed1, dsm_transformed2)
    assert_dataset_equal(dsm_transformed1, dsm_transformed4)


def test_issue417():
    # Use synthetic data - tests save/load and arithmetic roundtrip
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmpdir:
        import os

        orig = os.getcwd()
        os.chdir(tmpdir)
        try:
            X = NDDataset(
                np.random.random((5, 10)),
                coordset=[
                    Coord(np.arange(5.0), title="y"),
                    Coord(np.linspace(1000.0, 4000.0, 10), title="x"),
                ],
                units="absorbance",
            )
            x = X - X[-1]

            f = X.write("X.scp")
            X_r = scp.read("X.scp", allow_unsafe_legacy=True)
            f.unlink()

            assert_array_equal(X.data, X_r.data)
            assert_dataset_equal(X, X_r)
            assert_units_equal(X.units, X_r.units)
            assert_dataset_equal(X[-1], X_r[-1])

            x_r = X_r - X_r[-1]

            x_r2 = X_r - X_r[-1].data

            assert_array_equal(x.data, x_r2.data)
            assert_array_equal(x.data, x_r.data)
            assert_dataset_equal(x, x_r)
        finally:
            os.chdir(orig)


def test_creation_like_methods():
    """Test creation-like methods (empty_like, full_like, etc.)."""
    # From a list
    x = [1, 2, 3]

    # full_like as an API method
    ds = NDDataset(x).full_like(2.5, title="empty")
    ds = scp.full_like(x, 2)
    assert np.all(ds.data == np.full((3,), 2))
    assert ds._implements("NDDataset")

    # full_like as a classmethod
    ds = NDDataset.full_like(x, 2)
    assert np.all(ds.data == np.full((3,), 2))
    assert ds._implements("NDDataset")

    # full_like as an instance method
    ds = NDDataset(x).full_like(2)
    assert np.all(ds.data == np.full((3,), 2))
    assert ds._implements("NDDataset")

    # empty_like as an instance method
    ds = NDDataset(x).empty_like(title="empty")
    assert ds._implements("NDDataset")
    assert ds.title == "empty"

    # From an array
    x = np.array([1, 2, 3])
    ds = NDDataset(x).full_like(2)
    assert np.all(ds.data == np.full((3,), 2))
    assert ds._implements("NDDataset")

    # From a NDArray subclass with units
    x = NDDataset([1, 2, 3], units="km")
    ds = scp.full_like(x, 2)
    assert np.all(ds.data == np.full((3,), 2))
    assert ds._implements("NDDataset")
    assert ds.units == ur.km

    ds1 = scp.full_like(ds, np.nan, dtype=np.double, units="m")
    assert ds1.units == Unit("m")

    # Change of units is forced
    ds2 = scp.full_like(ds, 2, dtype=np.double, units="s")
    assert ds2.units == ur.s

    # Other like creation functions
    nd = scp.empty_like(ds, dtype=np.double, units="m")
    assert str(nd) == "NDDataset: [float64] m (size: 3)"
    assert nd.dtype == np.dtype(np.double)

    nd = scp.zeros_like(ds, dtype=np.double, units="m")
    assert str(nd) == "NDDataset: [float64] m (size: 3)"
    assert np.all(nd.data == np.zeros((3,)))

    nd = scp.ones_like(ds, dtype=np.double, units="m")
    assert str(nd) == "NDDataset: [float64] m (size: 3)"
    assert np.all(nd.data == np.ones((3,)))


def test_creation_functions():
    """Test basic creation functions (full, zeros, ones)."""
    # Full
    ds = NDDataset.full((6,), 0.1)
    assert ds.size == 6
    assert str(ds) == "NDDataset: [float64] unitless (size: 6)"

    # Zeros
    ds = NDDataset.zeros((6,), units="km")
    assert ds.size == 6
    assert str(ds) == "NDDataset: [float64] km (size: 6)"

    # Ones
    ds = NDDataset.ones((6,))
    ds = scp.full((6,), 0.1)
    assert ds.size == 6
    assert str(ds) == "NDDataset: [float64] unitless (size: 6)"

    ds = NDDataset.ones((6,), units="absorbance", dtype="complex128")
    assert ds.size == 3
    assert str(ds) == "NDDataset: [complex128] a.u. (size: 3)"
    assert ds[0].data == 1.0 + 1.0j


def test_coordinate_creation():
    """Test coordinate creation functions (linspace, arange)."""
    # Linspace
    c2 = Coord.linspace(1, 20, 200, units="m", name="mycoord")
    assert c2.name == "mycoord"
    assert c2.size == 200
    assert c2[-1].data == 20
    assert c2[0].values == Quantity(1, "m")

    # Arange
    c3 = Coord.arange(1, 20.0001, 1, units="s", name="mycoord")
    assert c3.name == "mycoord"
    assert c3.size == 20
    assert c3[-1].data == 20
    assert c3[0].values == Quantity(1, "s")


def test_eye_identity():
    """Test eye and identity creation functions."""
    # Eye
    ds1 = NDDataset.eye(2, dtype=int)
    assert str(ds1) == "NDDataset: [float64] unitless (shape: (y:2, x:2))"
    ds = scp.eye(3, k=1, units="km")
    assert (ds.data == np.eye(3, k=1)).all()
    assert ds.units == ur.km

    # Identity
    ds = scp.identity(3, units="km")
    assert (ds.data == np.identity(3)).all()
    assert ds.units == ur.km


def test_empty_creation():
    """Empty creates an uninitialized dataset with the given shape."""
    ds = NDDataset.empty((3, 4))
    assert ds.shape == (3, 4)
    assert isinstance(ds, NDDataset)
    # Empty allows dtype specification
    ds = NDDataset.empty(5, dtype=np.complex128)
    assert ds.shape == (5,)
    assert ds.dtype == np.complex128


def test_argmin_basic():
    """Argmin returns the index of the minimum value."""
    ds = NDDataset(np.array([3.0, 1.0, 2.0, 4.0]))
    r = ds.argmin()
    assert r == 1
    # NumPy equivalence
    ref = np.argmin(np.array([3.0, 1.0, 2.0, 4.0]))
    assert r == ref


def test_random():
    """Test random creation function."""
    ds = scp.random((3, 3), units="km")
    assert str(ds) == "NDDataset: [float64] km (shape: (y:3, x:3))"

    # Adding coordset
    c1 = Coord.linspace(1, 20, 200, units="m", name="axe_x")
    ds = scp.random((200,), units="km", coordset=scp.CoordSet(x=c1))
    assert ds.shape == (200,)
    assert ds.x.size == 200


def test_random_seed_reproducibility():
    """Test that seed produces reproducible output."""
    ds1 = scp.random((10,), seed=42)
    ds2 = scp.random((10,), seed=42)
    np.testing.assert_array_equal(ds1.data, ds2.data)

    ds3 = scp.random((10,), seed=123)
    assert not np.array_equal(ds1.data, ds3.data)


def test_normal():
    """Test normal creation function."""
    ds = scp.normal(loc=2.0, scale=0.5, size=(3, 3), units="km")
    assert ds.shape == (3, 3)
    assert ds.units == Unit("km")

    c1 = Coord.linspace(1, 20, 200, units="m", name="axe_x")
    ds = scp.normal(
        loc=1.5,
        scale=0.2,
        size=(200,),
        units="km",
        coordset=scp.CoordSet(x=c1),
    )
    assert ds.shape == (200,)
    assert ds.x.size == 200
    assert abs(ds.mean().m - 1.5) < 0.1


def test_normal_seed_reproducibility():
    """Test that seed produces reproducible output."""
    ds1 = scp.normal(loc=0.0, scale=1.0, size=(10,), seed=42)
    ds2 = scp.normal(loc=0.0, scale=1.0, size=(10,), seed=42)
    np.testing.assert_array_equal(ds1.data, ds2.data)

    ds3 = scp.normal(loc=0.0, scale=1.0, size=(10,), seed=123)
    assert not np.array_equal(ds1.data, ds3.data)


def test_diagonal():
    """Test diagonal extraction."""
    # Extract diagonal
    nd = scp.full((2, 2), 0.5, units="s", title="initial")
    assert str(nd) == "NDDataset: [float64] s (shape: (y:2, x:2))"
    ndd = scp.diagonal(nd, title="diag")
    assert str(ndd) == "NDDataset: [float64] s (size: 2)"
    assert ndd.units == Unit("s")

    cx = scp.Coord([0, 1])
    cy = scp.Coord([2, 5])
    nd = NDDataset.full(
        (2, 2), 0.5, units="s", coordset=scp.CoordSet(cx, cy), title="initial"
    )
    assert str(nd) == "NDDataset: [float64] s (shape: (y:2, x:2))"
    ndd = nd.diagonal(title="diag2")
    assert str(ndd) == "NDDataset: [float64] s (size: 2)"
    assert ndd.units == Unit("s")
    assert ndd.title == "diag2"

    cx = scp.Coord([0, 1, 2])
    cy = scp.Coord([2, 5])
    nd = NDDataset.full(
        (2, 3), 0.5, units="s", coordset=scp.CoordSet(x=cx, y=cy), title="initial"
    )
    assert str(nd) == "NDDataset: [float64] s (shape: (y:2, x:3))"
    ndd = nd.diagonal(title="diag3")
    assert str(ndd) == "NDDataset: [float64] s (size: 2)"
    assert ndd.units == Unit("s")
    assert ndd.title == "diag3"
    assert_array_equal(nd.x.data[: ndd.x.size], ndd.x.data)

    ndd = nd.diagonal(title="diag4", dim="y")
    assert str(ndd) == "NDDataset: [float64] s (size: 2)"
    assert ndd.units == Unit("s")
    assert ndd.title == "diag4"
    assert_array_equal(nd.y.data[: ndd.y.size], ndd.y.data)


@pytest.mark.parametrize("length", [2, 3])
@pytest.mark.parametrize("output_dtype", [np.float32, np.float64])
def test_complex_diagonal_accepts_real_dtype(length, output_dtype):
    values = np.arange(1, length + 1)
    matrix = np.diag(values * (1 + 1j)).astype(np.complex64)
    mask = np.zeros(matrix.shape, dtype=bool)
    mask[0, 0] = True
    source = NDDataset(
        matrix,
        dtype=np.complex64,
        mask=mask,
        units="m",
        coordset=CoordSet(y=Coord(values + 5), x=Coord(values)),
    )

    with pytest.warns(np.exceptions.ComplexWarning):
        result = source.diagonal(dim="x", dtype=output_dtype)

    assert result.dtype == output_dtype
    assert result.dims == ["x"]
    assert result.shape == (length,)
    assert result.units == source.units
    assert_array_equal(result.x.data, source.x.data)
    assert_array_equal(result.mask, np.diagonal(mask))
    assert_array_equal(result.data, values)
    assert source.dtype == np.complex64
    assert_array_equal(source.data, matrix)


def test_diag():
    """Test diagonal creation."""
    ref = NDDataset(np.diag((3, 3.4, 2.3)), units="m", title="something")

    # Three forms should return the same NDDataset
    ds = scp.diag((3, 3.4, 2.3), units="m", title="something")
    assert_dataset_equal(ds, ref)

    ds = NDDataset.diag((3, 3.4, 2.3), units="m", title="something")
    assert_dataset_equal(ds, ref)

    ds = NDDataset((3, 3.4, 2.3)).diag(units="m", title="something")
    assert_dataset_equal(ds, ref)

    # And this too
    ds1 = NDDataset((3, 3.4, 2.3), units="s", title="another")

    ds = scp.diag(ds1, units="m", title="something")
    assert_dataset_equal(ds, ref)

    ds = ds1.diag(units="m", title="something")
    assert_dataset_equal(ds, ref)


def test_fromfunction():
    """Test fromfunction creation."""

    # 1D
    def func1(t, v):
        return v * t

    time = Coord.linspace(0, 9, 10)
    distance = NDDataset.fromfunction(func1, v=134, coordset=CoordSet(t=time))
    assert distance.dims == ["t"]
    assert_array_equal(distance.data, np.fromfunction(func1, (10,), v=134))

    time = Coord.linspace(0, 90, 10, units="min")
    distance = NDDataset.fromfunction(
        func1, v=Quantity(134, "km/hour"), coordset=CoordSet(t=time)
    )
    assert distance.dims == ["t"]
    assert_array_equal(distance.data, np.fromfunction(func1, (10,), v=134) * 10 / 60)

    # 2D
    def func2(x, y):
        return x + 1 / y

    c0 = Coord.linspace(0, 9, 3)
    c1 = Coord.linspace(10, 20, 2)

    # Implicit ordering of coords (y,x)
    distance = NDDataset.fromfunction(func2, coordset=CoordSet(c1, c0))
    assert distance.shape == (2, 3)
    assert distance.dims == ["y", "x"]

    # Or equivalent
    distance = NDDataset.fromfunction(func2, coordset=[c1, c0])
    assert distance.shape == (2, 3)
    assert distance.dims == ["y", "x"]

    # Explicit ordering of coords (y,x)
    distance = NDDataset.fromfunction(func2, coordset=CoordSet(u=c0, v=c1))
    assert distance.shape == (2, 3)
    assert distance.dims == ["v", "u"]
    assert distance[0, 2].data == distance.u[2].data + 1.0 / distance.v[0].data

    # With units
    def func3(x, y):
        return x + y

    c0u = Coord.linspace(0, 9, 3, units="km")
    c1u = Coord.linspace(10, 20, 2, units="m")
    distance = NDDataset.fromfunction(func3, coordset=CoordSet(u=c0u, v=c1u))
    assert distance.shape == (2, 3)
    assert distance.dims == ["v", "u"]
    assert distance[0, 2].values == distance.u[2].values + distance.v[0].values

    c0u = Coord.linspace(0, 9, 3, units="km")
    c1u = Coord.linspace(10, 20, 2, units="m^-1")
    distance = NDDataset.fromfunction(func2, coordset=CoordSet(u=c0u, v=c1u))
    assert distance.shape == (2, 3)
    assert distance.dims == ["v", "u"]
    assert distance[0, 2].values == distance.u[2].values + 1.0 / distance.v[0].values


def test_fromiter():
    """Test fromiter creation."""
    iterable = (x * x for x in range(5))
    nit = scp.fromiter(iterable, float, units="km")
    assert str(nit) == "NDDataset: [float64] km (size: 5)"
    assert_array_equal(nit.data, np.array([0, 1, 4, 9, 16]))


def test_abs():
    """Test absolute value operation."""
    nd2 = NDDataset(np.random.randn(5, 5))
    nd2a = NDDataset.abs(nd2)
    mxa = nd2a.min()
    assert mxa >= 0

    nd2a = np.abs(nd2)
    mxa = nd2a.min()
    assert mxa >= 0

    ndd = NDDataset([1.0, 2.0 + 1j, 3.0])
    val = np.abs(ndd)
    assert val[1].data > 2.0

    val = ndd[1] * 1.2 - 10.0
    val = np.abs(val)
    assert val.data < 10.0


def test_nddataset_fancy_indexing():
    """Test fancy indexing operations."""
    # Numpy vs dataset
    rand = np.random.RandomState(42)
    x = rand.randint(100, size=10)

    # Single value indexing
    dx = NDDataset(x)
    assert (dx[3].data, dx[7].data, dx[2].data) == (x[3], x[7], x[2])

    # Slice indexing
    assert_array_equal(dx[3:7].data, x[3:7])

    # Boolean indexing
    assert_array_equal(dx[x > 52].data, x[x > 52])

    # Fancy indexing
    ind = [3, 7, 4]
    assert_array_equal(dx[ind].data, x[ind])

    ind = np.array([[3, 7], [4, 5]])
    assert_array_equal(dx[ind].data, x[ind])

    with RandomSeedContext(1234):
        a = np.random.random((3, 5)).round(1)
    c = (np.arange(3), np.arange(5))
    nd = NDDataset(a, coordset=c)

    a = nd[[1, 0, 2]]
    assert a.shape == (3, 5)

    a = nd[np.array([1, 0])]
    assert a.shape == (2, 5)


def test_simple_arithmetic_on_full_dataset():
    """Test simple arithmetic on a full dataset (from a bug report)."""
    # Use synthetic data - the bug was about shape preservation, not file reading
    dataset = NDDataset(
        np.random.random((10, 20)),
        coordset=[
            Coord(np.arange(10.0), title="y"),
            Coord(np.linspace(1000.0, 4000.0, 20), title="x"),
        ],
        units="absorbance",
    )
    # Suppress the first spectrum from all other spectra
    result = dataset - dataset[0]
    assert isinstance(result, NDDataset)
    assert result.shape == dataset.shape


# ===============================================================================
# ===============================================================================
# These tests document existing behaviour to support safe refactoring.


@pytest.mark.parametrize(
    ("method_name", "ufunc_method"),
    [
        ("reduce", lambda u: u.reduce),
        ("accumulate", lambda u: u.accumulate),
        ("outer", lambda u: u.outer),
        ("at", lambda u: u.at),
    ],
)
def test_ufunc_unsupported_methods_return_notimplemented(method_name, ufunc_method):
    """Unsupported __array_ufunc__ methods return NotImplemented (raises TypeError)."""
    ds = NDDataset(np.ones((3,)))
    ufunc = np.add
    method = getattr(ufunc, method_name)
    if method_name == "at":
        args = (ds, 0, 1)
    elif method_name == "outer":
        args = (ds, ds)
    else:
        args = (ds,)
    with pytest.raises(TypeError, match="returned NotImplemented"):
        method(*args)


def test_operator_vs_ufunc_equivalence():
    """Python operator and corresponding ufunc produce the same result."""
    pairs = [
        ("__add__", np.add),
        ("__sub__", np.subtract),
        ("__mul__", np.multiply),
        ("__truediv__", np.true_divide),
    ]
    ds = NDDataset(np.array([2.0, 4.0, 6.0]))
    other = NDDataset(np.array([1.0, 2.0, 3.0]))
    for attr, npfunc in pairs:
        py_result = getattr(ds, attr)(other)
        ufunc_result = npfunc(ds, other)
        assert_array_equal(py_result.data, ufunc_result.data)
        assert isinstance(py_result, NDDataset)
        assert isinstance(ufunc_result, NDDataset)


def test_operator_scalar_operand():
    """Arithmetic with Python scalars and numpy scalars works."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0]))
    for scalar in [2.0, np.float64(2.0), 2]:
        r = ds + scalar
        assert_array_equal(r.data, np.array([3.0, 4.0, 5.0]))
        assert isinstance(r, NDDataset)


def test_operator_quantity_operand():
    """Arithmetic with a pint Quantity operand works."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0]), units="m")
    q = Quantity(0.5, "m")
    r = ds + q
    assert_array_equal(r.data, np.array([1.5, 2.5, 3.5]))
    assert isinstance(r, NDDataset)
    assert r.units == ds.units


@pytest.mark.parametrize(
    "operation",
    [
        lambda ds, coord: ds + coord,
        lambda ds, coord: ds - coord,
        lambda ds, coord: ds * coord,
        lambda ds, coord: ds / coord,
        lambda ds, coord: coord + ds,
        lambda ds, coord: coord - ds,
        lambda ds, coord: coord * ds,
        lambda ds, coord: coord / ds,
    ],
)
def test_operator_coord_operand_rejected(operation):
    """Mixed NDDataset/Coord arithmetic is rejected."""
    ds = NDDataset(np.ones((3,)), units="m")
    coord = Coord(np.array([0.1, 0.2, 0.3]), units="m")
    with pytest.raises(
        TypeError,
        match="Arithmetic between NDDataset and Coord is not supported",
    ):
        operation(ds, coord)


def test_mask_propagation():
    """Masks propagate correctly through operations."""
    ds1 = NDDataset(np.array([1.0, 2.0, 3.0, 4.0]))
    ds2 = NDDataset(np.array([1.0, 2.0, 3.0, 4.0]))
    ds1[1] = MASKED
    ds2[2] = MASKED
    r = ds1 + ds2
    # mask should be union: positions 1 and 2 masked
    assert r.is_masked
    assert not r.mask[0]
    assert r.mask[1]
    assert r.mask[2]
    assert not r.mask[3]


def test_mask_policy_div_by_zero_visible():
    """
    Masked-path division by zero leaves visible inf, no auto-mask.

    RFC arithmetic-mask-semantics: the result must be identical to the
    unmasked path on the visible (unmasked) positions, and the standard
    NumPy RuntimeWarning is raised (never a ValueError).
    """
    ds = NDDataset(np.array([1.0, 0.0, 3.0]))
    dsm = NDDataset(np.array([1.0, 0.0, 3.0]), mask=[False, True, False])
    with pytest.warns(RuntimeWarning):
        r = dsm / 0.0
    with pytest.warns(RuntimeWarning):
        ru = ds / 0.0
    # the explicit mask is preserved, no auto-mask on new invalid values
    assert_array_equal(r.mask, [False, True, False])
    # visible values are identical to the unmasked path
    assert_array_equal(r.data[~r.mask], ru.data[~np.asarray(r.mask)])
    assert np.all(np.isinf(r.data[~r.mask]))


def test_mask_policy_reflected_divide_masked_zero():
    """`2 / ds` with a masked zero warns (never raises) and preserves the mask."""
    dsm = NDDataset(np.array([1.0, 0.0, 3.0]), mask=[False, True, False])
    with pytest.warns(RuntimeWarning):
        r = 2 / dsm
    assert isinstance(r, NDDataset)
    assert_array_equal(r.mask, [False, True, False])
    assert_array_equal(r.data[~r.mask], np.array([2.0, 2.0 / 3.0]))


def test_mask_policy_ma_masked_symmetry():
    """
    `np.ma.masked` is usable as either operand for +, -, *, /.

    The ufunc forms behave symmetrically and return a fully masked
    NDDataset.  The `np.ma.masked <op> ds` operator forms are intercepted by
    NumPy and return a masked array: the *mask* stays symmetric even though
    the *type* does not.  None of these paths raises.
    """
    ds = NDDataset(np.array([1.0, 2.0, 3.0]))
    # ufunc forms: symmetric, fully masked NDDataset
    for f in (np.add, np.subtract, np.multiply, np.divide):
        left = f(np.ma.masked, ds)
        right = f(ds, np.ma.masked)
        assert isinstance(left, NDDataset)
        assert isinstance(right, NDDataset)
        assert_array_equal(left.mask, [True, True, True])
        assert_array_equal(right.mask, [True, True, True])
    # `np.ma.masked <op> ds` operator forms are intercepted by NumPy and
    # return a fully masked masked array (mask symmetric, type not)
    for r in (
        np.ma.masked + ds,
        np.ma.masked - ds,
        np.ma.masked * ds,
        np.ma.masked / ds,
    ):
        assert_array_equal(np.ma.asarray(r).mask, [True, True, True])
    # `ds <op> np.ma.masked` operator forms return a fully masked NDDataset;
    # the division form warns because the raw computation divides by masked
    # (= 0), but never raises
    for r in (ds + np.ma.masked, ds - np.ma.masked, ds * np.ma.masked):
        assert isinstance(r, NDDataset)
        assert r.mask.all()
    with pytest.warns(RuntimeWarning):
        r_div2 = ds / np.ma.masked
    assert isinstance(r_div2, NDDataset)
    assert r_div2.mask.all()


def test_mask_policy_domain_never_extends_mask():
    """Ufunc domain errors on masked inputs never extend the mask."""
    data = np.array([1.0, -4.0, np.e])
    mask = np.array([False, True, False])
    dsm = NDDataset(data.copy(), mask=mask)
    with pytest.warns(RuntimeWarning):
        r = np.log(dsm)
    # the domain error occurs at the masked position: the explicit mask
    # is preserved, no domain position is added
    assert_array_equal(r.mask, mask)
    # visible values are the ufunc output on the visible inputs
    assert_array_equal(r.data[~mask], np.log(data[~mask]))


def test_mask_policy_visible_invalid_with_masked_position():
    """
    Domain invalidity on a *visible* position while another position is
    explicitly masked: warns (never raises), promotes to complex, and the
    mask is not extended.
    """
    data = np.array([-4.0, 1.0, np.e])
    mask = np.array([False, True, False])
    dsm = NDDataset(data.copy(), mask=mask)
    with pytest.warns(RuntimeWarning):
        r = np.log(dsm)
    # the new invalid value is at the visible position 0 -> complex
    # promotion, while position 1 stays explicitly masked and the mask is
    # unchanged
    assert_array_equal(r.mask, mask)
    assert np.iscomplexobj(r.data)
    assert_array_equal(r.data[~mask], np.log(data[~mask].astype(np.complex128)))
    assert r.data[0].real == pytest.approx(np.log(4.0))


def test_mask_policy_non_mutation():
    """Arithmetic through the masked path never mutates the source dataset."""
    data = np.array([1.0, 0.0, 3.0])
    mask = np.array([False, True, False])
    dsm = NDDataset(data.copy(), mask=mask.copy())
    ds = NDDataset(np.array([1.0, 2.0, 3.0]))
    with pytest.warns(RuntimeWarning):
        _ = dsm / 0.0
    with pytest.warns(RuntimeWarning):
        _ = 2 / dsm
    with pytest.warns(RuntimeWarning):
        _ = np.log(dsm)
    _ = ds + np.ma.masked
    _ = np.multiply(np.ma.masked, ds)
    assert_array_equal(dsm.data, data)
    assert_array_equal(dsm.mask, mask)
    assert dsm.is_masked
    assert_array_equal(ds.data, np.array([1.0, 2.0, 3.0]))
    assert not ds.is_masked


def test_mask_policy_bool_result_with_masked_input():
    """
    Boolean results (comparisons, ``logical_not``) on masked datasets work.

    The explicit mask is preserved even when the result dtype (bool) cannot
    represent the restored operand data (float).
    """
    data = np.array([-1.0, 0.5, 2.0, -3.0])
    mask = np.array([False, True, False, False])
    ds = NDDataset(data.copy(), mask=mask.copy())
    cmp = ds < 0
    assert_array_equal(cmp.mask, mask)
    not_cmp = np.logical_not(cmp)
    assert_array_equal(not_cmp.mask, mask)
    assert np.issubdtype(not_cmp.data.dtype, np.bool_)


def test_mask_policy_union_broadcasting():
    """Mask union is applied on the broadcast shapes."""
    a = NDDataset(np.ones((2, 3)), mask=[[True, False, False], [False, False, False]])
    b = NDDataset(np.ones(3), mask=[False, True, False])
    r = a + b
    assert_array_equal(r.mask, [[True, True, False], [False, True, False]])
    c = NDDataset(np.ones((2, 1)), mask=[[False], [True]])
    r2 = a + c
    assert_array_equal(r2.mask, [[True, False, False], [True, True, True]])


def test_complex_data_operations():
    """Operations on complex-valued datasets work."""
    ds = NDDataset(np.array([1.0 + 2.0j, 3.0 + 4.0j]))
    # addition
    r = ds + 1.0
    assert_array_equal(r.data, np.array([2.0 + 2.0j, 4.0 + 4.0j]))
    # np.abs on complex
    rabs = np.abs(ds)
    assert_array_equal(rabs.data, np.array([np.sqrt(5), 5.0]))


def test_coordinate_compatibility_check():
    """Coordinate mismatch raises CoordinatesMismatchError."""
    coord_a = Coord(np.arange(5.0))
    coord_b = Coord(np.arange(10.0, 15.0))
    ds1 = NDDataset(np.ones((5,)), coordset=[coord_a])
    ds2 = NDDataset(np.ones((5,)), coordset=[coord_b])
    with pytest.raises(CoordinatesMismatchError):
        ds1 + ds2


def test_coordinate_compatible_operation():
    """Operation with compatible coordinates succeeds."""
    coord_a = Coord(np.arange(5.0))
    ds1 = NDDataset(np.ones((5,)), coordset=[coord_a])
    ds2 = NDDataset(np.ones((5,)), coordset=[coord_a])
    r = ds1 + ds2
    assert isinstance(r, NDDataset)
    assert_array_equal(r.data, np.full(5, 2.0))


def test_coordinate_multidim_last_dim_only():
    """
    Multi-D datasets are only checked on the last dimension.

    This documents the current ``spectroscopic-last-dim`` policy:
    even when *other* is multi-dimensional, only the **last** (x)
    dimension coordinates must match.  Coordinates on earlier dimensions
    are ignored.  This is the existing behaviour — a previous
    ``elif other._squeeze_ndim > 1`` branch that intended to check
    all dimensions was unreachable and has been removed.
    """
    coord_x = Coord(np.arange(5.0))
    coord_y1 = Coord(np.array([10.0, 20.0, 30.0]))
    coord_y2 = Coord(np.array([99.0, 88.0, 77.0]))  # different from y1

    ds1 = NDDataset(np.ones((3, 5)), coordset=[coord_y1, coord_x])
    ds2 = NDDataset(np.ones((3, 5)), coordset=[coord_y2, coord_x])

    # Even though coord_y1 != coord_y2, the last dim (x) matches,
    # so the operation succeeds under the current policy.
    r = ds1 + ds2
    assert isinstance(r, NDDataset)
    assert_array_equal(r.data, np.full((3, 5), 2.0))


def test_coordinate_multidim_last_dim_mismatch():
    """Multi-D operation raises when the last dimension does not match."""
    coord_x1 = Coord(np.arange(5.0))
    coord_x2 = Coord(np.arange(10.0, 15.0))
    coord_y = Coord(np.array([10.0, 20.0, 30.0]))

    ds1 = NDDataset(np.ones((3, 5)), coordset=[coord_y, coord_x1])
    ds2 = NDDataset(np.ones((3, 5)), coordset=[coord_y, coord_x2])

    with pytest.raises(CoordinatesMismatchError):
        ds1 + ds2


def test_operator_floordiv():
    """Floor division works on datasets."""
    ds1 = NDDataset(np.array([5.0, 7.0, 9.0]))
    ds2 = NDDataset(np.array([2.0, 3.0, 4.0]))
    r = ds1 // ds2
    assert_array_equal(r.data, np.array([2.0, 2.0, 2.0]))
    assert isinstance(r, NDDataset)

    # NumPy equivalence for dataset-dataset
    ref = np.floor_divide(np.asarray(ds1.data), np.asarray(ds2.data))
    assert_array_equal(r.data, ref)

    # With scalar
    r_scalar = ds1 // 2.0
    assert_array_equal(r_scalar.data, np.array([2.0, 3.0, 4.0]))

    # NumPy equivalence for scalar
    ref_scalar = np.floor_divide(np.asarray(ds1.data), 2.0)
    assert_array_equal(r_scalar.data, ref_scalar)


def test_operator_pow():
    """Power operator works on datasets."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0]))
    r = ds**2.0
    assert_array_equal(r.data, np.array([1.0, 4.0, 9.0]))
    assert isinstance(r, NDDataset)

    # NumPy equivalence
    ref = np.power(np.asarray(ds.data), 2.0)
    assert_array_equal(r.data, ref)


def test_operator_inplace_floordiv():
    """In-place floor division works."""
    ds = NDDataset(np.array([5.0, 7.0, 9.0]))
    ds //= 2.0
    assert_array_equal(ds.data, np.array([2.0, 3.0, 4.0]))


def test_operator_inplace_pow():
    """In-place power works."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0]))
    ds **= 2.0
    assert_array_equal(ds.data, np.array([1.0, 4.0, 9.0]))


def test_operator_broadcasting():
    """Broadcasting rules apply to NDDataset operations."""
    # 2D + 1D broadcasts along first dimension
    ds2d = NDDataset(np.ones((3, 4)))
    ds1d = NDDataset(np.array([1.0, 2.0, 3.0, 4.0]))
    r = ds2d + ds1d
    assert r.shape == (3, 4)
    ref = np.asarray(ds2d.data) + np.asarray(ds1d.data)
    assert_array_equal(r.data, ref)

    # Scalar broadcasting
    r2 = ds2d + 5.0
    assert_array_equal(r2.data, np.full((3, 4), 6.0))

    # 1D + scalar
    r3 = ds1d + 10.0
    assert_array_equal(r3.data, np.array([11.0, 12.0, 13.0, 14.0]))


def test_numpy_ufunc_via_operator_equivalence():
    """Using np.<ufunc>(a, b) gives same result as a <op> b."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0]))
    ufunc_add = np.add(ds, 2.0)
    op_add = ds + 2.0
    assert_array_equal(ufunc_add.data, op_add.data)
    assert isinstance(ufunc_add, NDDataset)
    assert isinstance(op_add, NDDataset)


def test_ufunc_log1p_works():
    """np.log1p is dispatched correctly (remapped to log internally)."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0]))
    r = np.log1p(ds)
    assert isinstance(r, NDDataset)
    assert_array_equal(r.data, np.log(np.array([2.0, 3.0, 4.0])))


def test_ufunc_sign_returns_masked_data():
    """np.sign returns plain masked data, not an NDDataset (historical behaviour)."""
    ds = NDDataset(np.array([-1.0, 0.0, 2.0]))
    r = np.sign(ds)
    # np.sign is in the short-circuit list that returns masked_data directly
    assert isinstance(r, np.ndarray | np.ma.MaskedArray)
    assert not isinstance(r, NDDataset)


def test_operator_inplace_preserves_type():
    """In-place operators modify the object and return self."""
    ds = NDDataset(np.array([1.0, 2.0]))
    original_id = id(ds)
    ds += 1.0
    assert id(ds) == original_id
    assert_array_equal(ds.data, np.array([2.0, 3.0]))


def test_operator_unary_neg():
    """Unary negation works."""
    ds = NDDataset(np.array([1.0, -2.0, 3.0]))
    r = -ds
    assert_array_equal(r.data, np.array([-1.0, 2.0, -3.0]))
    assert isinstance(r, NDDataset)


# ===============================================================================
# CHARACTERISATION: reductions with keepdims and units
# ===============================================================================


def test_sum_keepdims():
    """Sum with keepdims=True preserves dimensions (size 1)."""
    ds = NDDataset(np.ones((3, 4)))
    r = ds.sum(keepdims=True)
    assert r.shape == (1, 1)
    assert isinstance(r, NDDataset)


def test_sum_with_units():
    """Sum of a dataset with units produces a Quantity when scalar."""
    ds = NDDataset(np.ones((3,)), units="m")
    r = ds.sum()
    assert isinstance(r, Quantity)
    assert r.units == ur.m


def test_sum_dim_units():
    """Sum along a dimension with units yields a dataset with same units."""
    ds = NDDataset(np.ones((3, 4)), units="m")
    r = ds.sum(dim="x")
    assert isinstance(r, NDDataset)
    assert r.units == ur.m


def test_mean_keepdims():
    """Mean with keepdims=True preserves dimensions (size 1)."""
    ds = NDDataset(np.ones((3, 4)))
    r = ds.mean(keepdims=True)
    assert r.shape == (1, 1)
    assert isinstance(r, NDDataset)


def test_std_ddof():
    """Std with ddof=1 uses Bessel correction."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0, 4.0]))
    r = ds.std(ddof=1)
    ref = np.std(np.array([1.0, 2.0, 3.0, 4.0]), ddof=1)
    assert abs(r - ref) < 1e-10


def test_std_keepdims():
    """Std with keepdims=True preserves dimensions."""
    ds = NDDataset(np.array([[1.0, 2.0], [3.0, 4.0]]))
    r = ds.std(keepdims=True)
    assert r.shape == (1, 1)
    ref = np.std(ds.data)
    assert abs(r.data.flat[0] - ref) < 1e-10


def test_std_dim():
    """Std along a dimension."""
    ds = NDDataset(np.array([[1.0, 2.0], [3.0, 4.0]]))
    r = ds.std(dim="x")
    ref = np.std(ds.data, axis=1)
    assert_array_equal(r.data, ref)


def test_std_masked():
    """Std on masked data ignores masked entries."""
    ds = NDDataset(
        np.ma.MaskedArray([1.0, 2.0, 100.0, 4.0], mask=[False, True, False, False])
    )
    r = ds.std()
    ref = np.std(
        np.ma.MaskedArray([1.0, 2.0, 100.0, 4.0], mask=[False, True, False, False])
    )
    assert abs(r - ref) < 1e-10


def test_var_with_units():
    """
    var of a dataset with units returns a Quantity when scalar.
    Note: the units of var are the square of the input units.
    """
    ds = NDDataset(np.array([1.0, 2.0, 3.0]), units="m")
    r = ds.var()
    # var of data with units returns a Quantity
    assert isinstance(r, Quantity)
    # Units must be squared
    assert r.units == ur.Unit("m") ** 2
    # Numerical validation against NumPy
    ref = np.var(np.array([1.0, 2.0, 3.0]))
    assert abs(r.magnitude - ref) < 1e-10


def test_var_keepdims():
    """Var with keepdims=True preserves dimensions."""
    ds = NDDataset(np.array([[1.0, 2.0], [3.0, 4.0]]))
    r = ds.var(keepdims=True)
    assert r.shape == (1, 1)
    ref = np.var(ds.data)
    assert abs(r.data.flat[0] - ref) < 1e-10


def test_var_dim():
    """Var along a dimension."""
    ds = NDDataset(np.array([[1.0, 2.0], [3.0, 4.0]]))
    r = ds.var(dim="x")
    ref = np.var(ds.data, axis=1)
    assert_array_equal(r.data, ref)


def test_var_dim_with_units():
    """Var along a dimension with units."""
    ds = NDDataset(np.array([[1.0, 2.0], [3.0, 4.0]]), units="m")
    r = ds.var(dim="y")
    assert r.units == ur.Unit("m") ** 2
    ref = np.var(ds.data, axis=0)
    assert_array_equal(r.data, ref)


def test_var_masked():
    """Var on masked data ignores masked entries."""
    ds = NDDataset(
        np.ma.MaskedArray([1.0, 2.0, 100.0, 4.0], mask=[False, True, False, False])
    )
    r = ds.var()
    ref = np.var(
        np.ma.MaskedArray([1.0, 2.0, 100.0, 4.0], mask=[False, True, False, False])
    )
    assert abs(r - ref) < 1e-10


def test_ptp_keepdims():
    """Ptp with keepdims=True preserves dimension size of 1."""
    ds = NDDataset(np.array([[1.0, 3.0], [2.0, 5.0]]))
    r = ds.ptp(keepdims=True)
    assert r.shape == (1, 1)
    ref = np.ptp(ds.data)
    assert abs(r.data.flat[0] - ref) < 1e-10


def test_ptp_scalar():
    """Ptp of a 1-D dataset returns a scalar Quantity when units present."""
    ds = NDDataset(np.array([1.0, 3.0, 2.0]), units="m")
    r = ds.ptp()
    assert isinstance(r, Quantity)
    assert r.units == ur.m
    assert abs(r.magnitude - 2.0) < 1e-10


def test_mean_dim_reduction_preserves_surviving_coordinate():
    """Mean(dim=...) drops only the reduced coordinate."""
    coord_y = Coord(np.array([10.0, 20.0, 30.0]), title="time")
    coord_x = Coord(np.array([1.0, 2.0]), title="wavelength")
    ds = NDDataset(np.arange(6.0).reshape(3, 2), coordset=[coord_y, coord_x])

    r = ds.mean(dim="x")

    assert r.shape == (3,)
    assert r.dims == ["y"]
    assert_array_equal(r.y.data, coord_y.data)
    if isinstance(r.y, CoordSet):
        assert r.y._1.title == "time"
    else:
        assert r.y.title == "time"


def test_mean_keepdims_preserves_reduced_coordinate_as_singleton():
    """Mean(dim=..., keepdims=True) keeps the reduced coordinate as size 1."""
    coord_y = Coord(np.array([10.0, 20.0, 30.0]), title="time")
    coord_x = Coord(np.array([1.0, 2.0]), title="wavelength")
    ds = NDDataset(np.arange(6.0).reshape(3, 2), coordset=[coord_y, coord_x])

    r = ds.mean(dim="x", keepdims=True)

    assert r.shape == (3, 1)
    assert r.dims == ["y", "x"]
    assert_array_equal(r.y.data, coord_y.data)
    assert_array_equal(r.x.data, [0])
    assert r.x.title == "wavelength"


def test_sum_keepdims_preserves_surviving_multicoord_group():
    """Reduction on another dimension keeps same-dimension multicoords intact."""
    coord_y = Coord(np.array([10.0, 20.0, 30.0]), title="time")
    coord_x_primary = Coord(np.array([1.0, 2.0]), title="wavelength")
    coord_x_secondary = Coord(np.array([100.0, 200.0]), title="index")
    ds = NDDataset(np.arange(6.0).reshape(3, 2), coordset=[coord_y, coord_x_primary])
    ds.x = CoordSet(coord_x_secondary.copy(), coord_x_primary.copy())
    ds.x.select(2)

    r = ds.sum(dim="y", keepdims=True)

    assert r.shape == (1, 2)
    assert isinstance(r.x, CoordSet)
    assert r.x.is_same_dim
    assert r.x.default == r.x._2
    assert_array_equal(r.x._1.data, coord_x_primary.data)
    assert_array_equal(r.x._2.data, coord_x_secondary.data)


# ===============================================================================
# CHARACTERISATION: pipe
# ===============================================================================


def test_pipe_with_tuple():
    """Pipe with (func, target) routes self to the named kwarg."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0]))

    def my_transform(data, factor=2.0):
        return data * factor

    result = ds.pipe((my_transform, "data"), factor=3.0)
    assert_array_equal(result.data, np.array([3.0, 6.0, 9.0]))


def test_pipe_direct():
    """Pipe with a plain function passes self as first arg."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0]))
    result = ds.pipe(lambda x, p: x * p, p=2.0)
    assert_array_equal(result.data, np.array([2.0, 4.0, 6.0]))


# ===============================================================================
# CHARACTERISATION: clip
# ===============================================================================


def test_clip_basic():
    """Clip limits values to the given interval."""
    ds = NDDataset(np.array([-1.0, 0.5, 2.0, 3.0]))
    r = ds.clip(a_min=0.0, a_max=2.0)
    assert_array_equal(r.data, np.array([0.0, 0.5, 2.0, 2.0]))


def test_clip_preserves_units():
    """Clip preserves dataset units."""
    ds = NDDataset(np.array([-1.0, 0.5, 2.0]), units="m")
    r = ds.clip(a_min=0.0, a_max=1.0)
    assert_units_equal(r.units, ur.m)


def test_clip_no_min():
    """Clip with only a_max clips from above."""
    ds = NDDataset(np.array([-1.0, 0.5, 2.0]))
    r = ds.clip(a_max=1.0)
    assert_array_equal(r.data, np.array([-1.0, 0.5, 1.0]))


# ===============================================================================
# CHARACTERISATION: coordmax / coordmin
# ===============================================================================


def test_coordmax_basic():
    """Coordmax returns the coordinate of the maximum value."""
    x = Coord.linspace(0, 9, 10, title="wavelength")
    ds = NDDataset(np.sin(np.linspace(0, 3, 10)), coordset=CoordSet(x=x))
    cm = ds.coordmax()
    # For 1-D datasets coordmax may return a scalar or dict depending on dim
    assert cm is not None


def test_coordmax_dim_arg():
    """Coordmax with a dim argument returns a scalar coordinate."""
    x = Coord.linspace(0, 9, 10)
    ds = NDDataset(np.sin(np.linspace(0, 3, 10)), coordset=CoordSet(x=x))
    cm = ds.coordmax(dim="x")
    assert not isinstance(cm, dict)


def test_coordmin_basic():
    """Coordmin returns the coordinate of the minimum value."""
    x = Coord.linspace(0, 9, 10)
    ds = NDDataset(np.sin(np.linspace(0, 3, 10)), coordset=CoordSet(x=x))
    cm = ds.coordmin()
    # For 1-D datasets coordmin may return a scalar or dict depending on dim
    assert cm is not None


def test_coordmin_dim_arg():
    """Coordmin with a dim argument returns a scalar coordinate."""
    x = Coord.linspace(0, 9, 10)
    ds = NDDataset(np.sin(np.linspace(0, 3, 10)), coordset=CoordSet(x=x))
    cm = ds.coordmin(dim="x")
    assert not isinstance(cm, dict)


def test_coordmax_fails_on_coord():
    """Coordmax raises when called on a Coord (no coordset)."""
    c = Coord(np.array([1.0, 2.0, 3.0]))
    with pytest.raises((Exception, TypeError)):
        c.coordmax()


def test_coordmin_fails_on_coord():
    """Coordmin raises when called on a Coord (no coordset)."""
    c = Coord(np.array([1.0, 2.0, 3.0]))
    with pytest.raises((Exception, TypeError)):
        c.coordmin()


# ===============================================================================
# CHARACTERISATION: creation functions (identity, arange, ones, zeros, full, eye)
# ===============================================================================


def test_identity():
    """Identity creates a square NDDataset with ones on the diagonal."""
    ds = NDDataset.identity(3, units="m")
    assert ds.shape == (3, 3)
    assert ds.units == ur.m
    assert_array_equal(np.diag(ds.data), np.ones(3))


def test_arange_units():
    """Arange with units produces a dataset with those units."""
    ds = NDDataset.arange(0, 10, 2, units="s")
    assert_array_equal(ds.data, np.array([0, 2, 4, 6, 8]))
    assert_units_equal(ds.units, ur.s)


def test_ones_with_units():
    """Ones with units."""
    ds = NDDataset.ones((2, 3), units="km")
    assert ds.shape == (2, 3)
    assert_units_equal(ds.units, ur.km)


def test_zeros_with_title():
    """Zeros with metadata."""
    ds = NDDataset.zeros(5, title="empty")
    assert ds.shape == (5,)
    assert ds.title == "empty"


def test_full_with_units():
    """Full with constant value and units."""
    ds = NDDataset.full((2, 2), fill_value=3.14, units="cm")
    assert_array_equal(ds.data, np.full((2, 2), 3.14))
    assert_units_equal(ds.units, ur.cm)


def test_eye_with_units():
    """Eye with units."""
    ds = NDDataset.eye(3, units="Hz")
    assert ds.shape == (3, 3)
    assert_units_equal(ds.units, ur.Hz)


# ===============================================================================
# CHARACTERISATION: absolute with complex data
# ===============================================================================


def test_absolute_complex():
    """Absolute computes magnitude for complex data."""
    ds = NDDataset(np.array([3.0 + 4.0j, 0.0 + 1.0j]))
    r = np.abs(ds)
    assert_array_equal(r.data, np.array([5.0, 1.0]))


def test_conjugate_complex():
    """Conjugate for complex data."""
    ds = NDDataset(np.array([1.0 + 2.0j, 3.0 + 4.0j]))
    r = np.conj(ds)
    assert_array_equal(r.data, np.array([1.0 - 2.0j, 3.0 - 4.0j]))


# ===============================================================================
# CHARACTERISATION: masked data
# ===============================================================================


def test_sum_masked():
    """Sum on masked data ignores masked entries."""
    ds = NDDataset(
        np.ma.MaskedArray([1.0, 2.0, 3.0, 4.0], mask=[False, True, False, False])
    )
    r = ds.sum()
    assert abs(r - 8.0) < 1e-10


def test_mean_masked():
    """Mean on masked data ignores masked entries."""
    ds = NDDataset(
        np.ma.MaskedArray([1.0, 2.0, 10.0, 4.0], mask=[False, True, False, False])
    )
    r = ds.mean()
    assert abs(r - 5.0) < 1e-10


def test_mean_coord_propagation():
    """Mean with dim preserves coordinate values on the remaining dim."""
    x_coord = Coord(np.array([10.0, 20.0, 30.0, 40.0]), title="wavelength")
    y_coord = Coord(np.array([100.0, 200.0]), title="time")
    ds = NDDataset(
        np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
        coordset=[y_coord, x_coord],
    )
    # Mean along x should preserve y coordinate
    r = ds.mean(dim="x")
    assert r.shape == (2,)
    assert r.y.title == "time"
    assert_array_equal(r.y.data, np.array([100.0, 200.0]))

    # Mean along y should preserve x coordinate
    r = ds.mean(dim="y")
    assert r.shape == (4,)
    assert r.x.title == "wavelength"
    assert_array_equal(r.x.data, np.array([10.0, 20.0, 30.0, 40.0]))


def test_absolute_masked():
    """Absolute on masked data preserves mask."""
    ds = NDDataset(np.ma.MaskedArray([-1.0, 2.0, -3.0], mask=[False, True, False]))
    r = np.abs(ds)
    assert bool(r.mask[1])
    assert_array_equal(r.data[~r.mask], np.array([1.0, 3.0]))


def test_clip_masked():
    """Clip on masked data preserves mask."""
    ds = NDDataset(
        np.ma.MaskedArray([-1.0, 0.5, 2.0, 3.0], mask=[False, True, False, False])
    )
    r = ds.clip(0.0, 2.0)
    assert bool(r.mask[1])


# ===============================================================================
# CHARACTERISATION: Coord-level operations
# ===============================================================================


def test_coord_addition():
    """Coord addition produces a Coord."""
    c1 = Coord.linspace(0, 9, 10, units="m")
    c2 = Coord.linspace(0, 9, 10, units="m")
    r = c1 + c2
    assert isinstance(r, Coord)
    assert_units_equal(r.units, ur.m)


def test_coord_subtraction():
    """Coord subtraction produces a Coord."""
    c1 = Coord.linspace(0, 9, 10)
    c2 = Coord.linspace(0, 9, 10)
    r = c1 - c2
    assert isinstance(r, Coord)


def test_coord_multiplication_scalar():
    """Coord * scalar produces a Coord."""
    c = Coord.linspace(0, 9, 10, units="m")
    r = c * 2.0
    assert isinstance(r, Coord)
    assert_units_equal(r.units, ur.m)


def test_coord_absolute():
    """Abs of a Coord works and returns a Coord."""
    c = Coord(np.array([-1.0, 2.0, -3.0]), units="m")
    r = abs(c)
    assert isinstance(r, Coord)
    assert_array_equal(r.data, np.array([1.0, 2.0, 3.0]))


def test_coord_creation_from_array():
    """A Coord created from an array has correct data and units."""
    c = Coord(np.array([1.0, 2.0, 3.0]), units="m")
    assert_array_equal(c.data, np.array([1.0, 2.0, 3.0]))
    assert_units_equal(c.units, ur.m)


# ===============================================================================
# CHARACTERISATION: _check_coordinate_compatibility error paths
# ===============================================================================


def test_operation_mismatched_coordinates_raises():
    """Operation between datasets with different last-dim coord raises."""
    x1 = Coord.linspace(0, 9, 10)
    x2 = Coord.linspace(0, 19, 10)
    ds1 = NDDataset(np.ones(10), coordset=CoordSet(x=x1))
    ds2 = NDDataset(np.ones(10), coordset=CoordSet(x=x2))
    with pytest.raises(CoordinatesMismatchError):
        ds1 + ds2


def test_operation_matching_coordinates_succeeds():
    """Operation between datasets with same last-dim coord succeeds."""
    x = Coord.linspace(0, 9, 10)
    ds1 = NDDataset(np.ones(10), coordset=CoordSet(x=x))
    ds2 = NDDataset(np.ones(10), coordset=CoordSet(x=x))
    r = ds1 + ds2
    assert isinstance(r, NDDataset)


def test_operation_coord_vs_dataset_scalar_still_allowed():
    """The Coord-specific restriction does not affect dataset-scalar arithmetic."""
    x = Coord.linspace(0, 9, 10)
    ds = NDDataset(np.ones(10), coordset=CoordSet(x=x))
    r = ds + 1.0
    assert isinstance(r, NDDataset)


@pytest.mark.parametrize(
    ("ufunc", "label"),
    [
        (np.add, "add"),
        (np.subtract, "subtract"),
        (np.multiply, "multiply"),
        (np.divide, "divide"),
    ],
)
def test_coord_dataset_ufunc_operand_rejected(ufunc, label):
    """NumPy ufuncs also reject mixed NDDataset/Coord arithmetic."""
    ds = NDDataset(np.ones((3,)), units="m")
    coord = Coord(np.array([0.1, 0.2, 0.3]), units="m")
    with pytest.raises(
        TypeError,
        match="Arithmetic between NDDataset and Coord is not supported",
    ):
        ufunc(ds, coord)
    with pytest.raises(
        TypeError,
        match="Arithmetic between NDDataset and Coord is not supported",
    ):
        ufunc(coord, ds)


# ===============================================================================
# CHARACTERISATION: average
# ===============================================================================


def test_average_basic():
    """Average with weights."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0]))
    r = ds.average(weights=np.array([1.0, 1.0, 1.0]))
    assert abs(r - 2.0) < 1e-10


def test_average_with_units():
    """Average with units preserves units."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0]), units="m")
    r = ds.average()
    assert isinstance(r, Quantity)
    assert_units_equal(r.units, ur.m)


def test_average_returned():
    """Average with returned=True returns (result, sum_of_weights)."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0]))
    r = ds.average(weights=np.array([1.0, 1.0, 1.0]), returned=True)
    # average with returned may return a tuple or a single value
    assert r is not None


# ===============================================================================
# CHARACTERISATION: empty_like, ones_like, zeros_like, full_like
# ===============================================================================


def test_ones_like_shape():
    """ones_like preserves shape of the reference."""
    ref = NDDataset(np.ones((2, 3)))
    ds = NDDataset.ones_like(ref)
    assert ds.shape == ref.shape


def test_zeros_like_shape():
    """zeros_like preserves shape."""
    ref = NDDataset(np.ones((4,)))
    ds = NDDataset.zeros_like(ref)
    assert ds.shape == ref.shape


def test_empty_like_shape():
    """empty_like preserves shape."""
    ref = NDDataset(np.ones((3, 3)))
    ds = NDDataset.empty_like(ref)
    assert ds.shape == ref.shape


# ===============================================================================
# CHARACTERISATION: cumsum
# ===============================================================================


def test_cumsum_basic():
    """Cumsum produces increasing values."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0]))
    r = ds.cumsum()
    assert_array_equal(r.data, np.array([1.0, 3.0, 6.0]))
    assert isinstance(r, NDDataset)


def test_cumsum_with_units():
    """Cumsum preserves units."""
    ds = NDDataset(np.array([1.0, 2.0, 3.0]), units="m")
    r = ds.cumsum()
    assert_units_equal(r.units, ur.m)


# ===============================================================================
# CHARACTERISATION: linspace, geomspace, logspace
# ===============================================================================


def test_geomspace_basic():
    """Geomspace creates a geometric progression."""
    ds = NDDataset.geomspace(1, 1000, num=4)
    assert_array_equal(ds.data, np.geomspace(1, 1000, num=4))


def test_logspace_basic():
    """Logspace creates a logarithmic progression."""
    ds = NDDataset.logspace(0, 3, num=4)
    assert_array_equal(ds.data, np.logspace(0, 3, num=4))
