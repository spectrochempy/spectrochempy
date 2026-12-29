# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

import numpy as np
import pytest

from spectrochempy.utils.numutils import get_n_decimals
from spectrochempy.utils.numutils import gt_eps
from spectrochempy.utils.numutils import largest_power_of_2
from spectrochempy.utils.numutils import spacings


def test_spacings_retains_signed_integer_precision_below_power_of_ten():
    axis = np.array([0, 999999999999999999, 1999939999999999999], dtype=np.int64)

    assert set(spacings(axis)) == {999900000000000000, 1000000000000000000}


class TestGetNDecimals:
    def test_positive_number(self):
        assert get_n_decimals(123.456, sigdigits=3) == 0
        assert get_n_decimals(12.345, sigdigits=3) == 1
        assert get_n_decimals(1.2345, sigdigits=3) == 2
        assert get_n_decimals(0.12345, sigdigits=3) == 3
        assert get_n_decimals(0.012345, sigdigits=3) == 4

    def test_negative_number(self):
        assert get_n_decimals(-123.456, sigdigits=3) == 0
        assert get_n_decimals(-1.2345, sigdigits=3) == 2

    def test_different_sigdigits(self):
        assert get_n_decimals(123.456, sigdigits=4) == 1
        assert get_n_decimals(123.456, sigdigits=5) == 2
        assert get_n_decimals(123.456, sigdigits=6) == 3

    def test_overflow(self):
        # Testing very small numbers that might cause overflow
        assert get_n_decimals(1e-500) == 2  # OverflowError case

    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            (np.int8, 0),
            (np.int16, -2),
            (np.int32, -7),
            (np.int64, -16),
        ],
    )
    def test_signed_integer_minimum(self, dtype, expected):
        value = np.asarray(np.iinfo(dtype).min, dtype=dtype)[()]
        assert isinstance(value, np.signedinteger)
        assert get_n_decimals(value, sigdigits=3) == expected

    @pytest.mark.parametrize("sign", [1, -1])
    @pytest.mark.parametrize(("value", "expected"), [(10**18 - 1, -15), (10**18, -16)])
    def test_signed_integer_decimal_boundary(self, value, expected, sign):
        assert get_n_decimals(np.int64(sign * value), sigdigits=3) == expected

    def test_timedelta_decimal_boundary_keeps_logarithmic_behavior(self):
        value = np.timedelta64(10**18 - 1, "ns")
        assert get_n_decimals(value, sigdigits=3) == -16


class TestSpacings:
    @pytest.mark.parametrize("dtype", [np.uint32, np.uint64])
    @pytest.mark.parametrize("offset", [0, 2**32 - 11])
    def test_unsigned_descending_spacings(self, dtype, offset):
        values = np.array([10 + offset, 3 + offset, 1 + offset, offset], dtype=dtype)
        assert sorted(spacings(values)) == [-7.0, -2.0, -1.0]

    def test_uint64_spacings_above_float_precision(self):
        offset = 2**64 - 11
        values = np.array(
            [offset + 10, offset + 3, offset + 1, offset], dtype=np.uint64
        )
        assert sorted(spacings(values)) == [-7.0, -2.0, -1.0]

    def test_uniform_spacing(self):
        arr = np.array([1, 2, 3, 4, 5])
        assert spacings(arr) == 1.0

        arr = np.array([0, 0.1, 0.2, 0.3])
        assert spacings(arr) == 0.1

    def test_non_uniform_spacing(self):
        arr = np.array([1, 2, 4, 7])
        result = spacings(arr)
        assert isinstance(result, list)
        assert 1.0 in result and 2.0 in result and 3.0 in result

    def test_edge_cases(self):
        with pytest.raises(ValueError):
            spacings(np.array([]))

        assert spacings(np.array([5])) == 0

    def test_significant_digits(self):
        arr = np.array([0, 0.1001, 0.2002, 0.3003])
        assert spacings(arr, sd=3) == 0.1

        # Create an array with actually different spacings at higher precision
        arr_diff = np.array([0, 0.1001, 0.2005, 0.3010])
        assert isinstance(
            spacings(arr_diff, sd=5), list
        )  # With higher precision, spacing is not uniform


class TestGtEps:
    def test_greater_than_epsilon(self):
        from spectrochempy.utils.constants import EPSILON

        arr = np.array([EPSILON * 2, EPSILON * 3])
        assert gt_eps(arr)

    def test_not_greater_than_epsilon(self):
        from spectrochempy.utils.constants import EPSILON

        arr = np.array([EPSILON * 0.5, EPSILON * 0.9])
        assert not gt_eps(arr)

    def test_mixed_values(self):
        from spectrochempy.utils.constants import EPSILON

        arr = np.array([EPSILON * 0.5, EPSILON * 2])
        assert gt_eps(arr)


class TestLargestPowerOf2:
    def test_exact_powers(self):
        assert largest_power_of_2(1) == 1
        assert largest_power_of_2(2) == 2
        assert largest_power_of_2(4) == 4
        assert largest_power_of_2(8) == 8
        assert largest_power_of_2(16) == 16

    def test_non_exact_powers(self):
        assert largest_power_of_2(3) == 4
        assert largest_power_of_2(5) == 8
        assert largest_power_of_2(10) == 16
        assert largest_power_of_2(33) == 64

    def test_large_values(self):
        assert largest_power_of_2(1023) == 1024
        assert largest_power_of_2(1025) == 2048

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (2**53, 2**53),
            (2**53 + 1, 2**54),
            (np.int64(2**53 + 1), 2**54),
            (np.uint64(2**63 + 1), 2**64),
        ],
    )
    def test_integer_precision_boundaries(self, value, expected):
        assert largest_power_of_2(value) == expected

    def test_timedelta_uses_historical_behavior(self):
        with pytest.raises(TypeError):
            largest_power_of_2(np.timedelta64(1, "ns"))
