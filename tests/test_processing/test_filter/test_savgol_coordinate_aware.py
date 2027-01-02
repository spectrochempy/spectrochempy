"""
Tests for coordinate-aware Savitzky-Golay derivatives (PR 2, issue #1091).

Covers:
- analytic accuracy on y = 3x² (deriv=1 → 6x, deriv=2 → 6)
- ascending / descending uniform coordinates
- unit-independent sign (cm⁻¹, ppm, unitless)
- delta=None auto-detect vs explicit delta
- irregular coordinate warning
- missing / degenerate / non-finite / non-numeric coordinate fallback
- deriv=0 invariance
- invariants (non-mutation, shape, coords, title)
- API equivalence after PR 1 dim fix
- Filter object reuse (no delta leak)
- explicit delta + _reversed interaction (cm⁻¹/ppm)
"""

import warnings

import numpy as np
import pytest
import scipy.signal

import spectrochempy as scp
from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.processing.filter.filter import Filter
from spectrochempy.processing.filter.filter import _detect_uniform_spacing

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("api", ["savgol", "differentiate"])
@pytest.mark.parametrize("deriv", [1, 2])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("layout", ["1d", "2d", "transposed"])
@pytest.mark.parametrize("mask_pattern", ["block", "thinning"])
def test_masked_derivative_preserves_physical_scaling(
    api, deriv, descending, layout, mask_pattern
):
    x = np.linspace(10.0, 130.0, 61)
    if descending:
        x = x[::-1]
    ds = NDDataset(3.0 * x**2, coordset=[Coord(x, units="cm^-1")], units="volt")
    if layout != "1d":
        ds = scp.stack([ds, ds])
    masked = ds.copy()
    if mask_pattern == "block":
        masked[..., 25:30] = scp.MASKED
    else:
        masked[..., 1::2] = scp.MASKED
    if layout == "transposed":
        ds = ds.T
        masked = masked.T
    dim = "x"
    kwargs = {"deriv": deriv} if api == "savgol" else {"derivative_order": deriv}
    original = masked.copy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = getattr(masked, api)(size=7, dim=dim, **kwargs)
    assert not any("Falling back" in str(w.message) for w in caught)
    reference = getattr(ds, api)(size=7, dim=dim, **kwargs)
    delta = (x[1] - x[0]) * (2 if mask_pattern == "thinning" else 1)
    explicit = getattr(masked, api)(size=7, dim=dim, delta=delta, **kwargs)
    assert result.units == reference.units == ds.units / ds.coord(dim).units ** deriv
    np.testing.assert_array_equal(result.mask, masked.mask)
    np.testing.assert_allclose(result.data[~result.mask], explicit.data[~result.mask])
    actual = result.data.T if layout == "transposed" else result.data
    expected = 6.0 * x if deriv == 1 else np.full_like(x, 6.0)
    expected = np.broadcast_to(expected, actual.shape)
    if mask_pattern == "block":
        np.testing.assert_allclose(actual[..., :22], expected[..., :22], atol=1e-9)
        np.testing.assert_allclose(actual[..., 33:], expected[..., 33:], atol=1e-9)
    else:
        np.testing.assert_allclose(actual[..., ::2], expected[..., ::2], atol=1e-9)
    assert result.coordset == masked.coordset
    np.testing.assert_array_equal(masked.data, original.data)
    np.testing.assert_array_equal(masked.mask, original.mask)


@pytest.mark.parametrize("survivors_uniform", [False, True])
def test_masked_derivative_original_irregular_coordinate(survivors_uniform):
    x = np.arange(61, dtype=float)
    x[1::2] += 0.5
    if not survivors_uniform:
        x[20] += 0.25
    ds = NDDataset(3.0 * x**2, coordset=[Coord(x, units="s")], units="volt")
    ds[1::2] = scp.MASKED
    if survivors_uniform:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = ds.savgol(size=7, deriv=1)
        assert not any("Falling back" in str(w.message) for w in caught)
        assert result.units == ds.units / ds.x.units
        expected = 6.0 * x[::2]
    else:
        with pytest.warns(UserWarning, match="not uniformly spaced"):
            result = ds.savgol(size=7, deriv=1)
        assert result.units == ds.units
        expected = scipy.signal.savgol_filter(ds.data[::2], 7, 2, deriv=1, delta=1.0)
    np.testing.assert_allclose(result.data[::2], expected, atol=1e-9)
    np.testing.assert_array_equal(result.mask, ds.mask)


H = 0.18367346938775511  # (10-1)/49  — spacing of linspace(1, 10, 50)


def _make_2d(data_1d, coord_values, unit=None, title="wavenumber"):
    ds = NDDataset(data_1d.reshape(1, -1))
    c = Coord(coord_values, title=title)
    if unit:
        c.units = unit
    ds.set_coordset(x=c)
    return ds


@pytest.fixture
def ds_asc():
    """Ascending uniform coordinate, y = 3x², no unit."""
    x = np.linspace(1, 10, 50)
    return _make_2d(3.0 * x**2, x, unit=None, title="x"), x


@pytest.fixture
def ds_desc():
    """Descending uniform coordinate, y = 3x², no unit."""
    x = np.linspace(10, 1, 50)
    return _make_2d(3.0 * x**2, x, unit=None, title="x"), x


@pytest.fixture
def ds_asc_cm1():
    """Ascending uniform coordinate with wavenumber unit."""
    x = np.linspace(1, 10, 50)
    return _make_2d(3.0 * x**2, x, unit="1/centimeter"), x


@pytest.fixture
def ds_desc_cm1():
    """Descending uniform coordinate with wavenumber unit."""
    x = np.linspace(10, 1, 50)
    return _make_2d(3.0 * x**2, x, unit="1/centimeter"), x


@pytest.fixture
def ds_asc_ppm():
    """Ascending uniform coordinate with ppm unit."""
    x = np.linspace(1, 10, 50)
    return _make_2d(3.0 * x**2, x, unit="ppm"), x


@pytest.fixture
def ds_irreg():
    """Irregular coordinate."""
    x = np.sort(np.random.default_rng(42).uniform(1, 10, 50))
    return _make_2d(3.0 * x**2, x, title="x"), x


MID = 25  # midpoint index for 50-point arrays (away from edges)


# ---------------------------------------------------------------------------
# Analytic accuracy — deriv=1
# ---------------------------------------------------------------------------


class TestDerivative1Analytic:
    """y = 3x² → y' = 6x."""

    @pytest.mark.parametrize(
        "fixture_name",
        ["ds_asc", "ds_desc", "ds_asc_cm1", "ds_desc_cm1", "ds_asc_ppm"],
    )
    def test_deriv1_auto_delta(self, fixture_name, request):
        ds, x = request.getfixturevalue(fixture_name)
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        expected = 6.0 * x[MID]
        actual = float(r.data[0, MID])
        # With _data precision the auto-detected delta is exact to ~1e-14.
        assert (
            abs(actual - expected) < 1e-12
        ), f"{fixture_name}: deriv=1 auto: actual={actual:.10f}, expected={expected:.10f}"

    def test_deriv1_sign_ascending(self, ds_asc):
        ds, x = ds_asc
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.data[0, MID] > 0, "ascending deriv=1 should be positive"

    def test_deriv1_sign_descending(self, ds_desc):
        ds, x = ds_desc
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.data[0, MID] > 0, "descending deriv=1 should be positive (6x > 0)"

    def test_deriv1_sign_cm1_ascending(self, ds_asc_cm1):
        ds, x = ds_asc_cm1
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.data[0, MID] > 0, "ascending cm-1 deriv=1 should be positive"

    def test_deriv1_sign_cm1_descending(self, ds_desc_cm1):
        ds, x = ds_desc_cm1
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.data[0, MID] > 0, "descending cm-1 deriv=1 should be positive"

    def test_deriv1_explicit_delta_matches_scipy(self, ds_asc):
        ds, x = ds_asc
        r = scp.savgol(ds, size=7, order=3, deriv=1, delta=H)
        sp = Filter(method="savgol", size=7, order=3, deriv=1, delta=H).transform(ds)
        np.testing.assert_allclose(r.data, sp.data, atol=1e-14)


# ---------------------------------------------------------------------------
# Analytic accuracy — deriv=2
# ---------------------------------------------------------------------------


class TestDerivative2Analytic:
    """y = 3x² → y'' = 6."""

    @pytest.mark.parametrize(
        "fixture_name",
        ["ds_asc", "ds_desc", "ds_asc_cm1", "ds_desc_cm1", "ds_asc_ppm"],
    )
    def test_deriv2_auto_delta(self, fixture_name, request):
        ds, x = request.getfixturevalue(fixture_name)
        r = scp.savgol(ds, size=7, order=3, deriv=2)
        actual = float(r.data[0, MID])
        assert (
            abs(actual - 6.0) < 1e-10
        ), f"{fixture_name}: deriv=2 auto: actual={actual:.10f}, expected=6.0000000000"


# ---------------------------------------------------------------------------
# deriv=0 invariance
# ---------------------------------------------------------------------------


class TestDeriv0Invariance:
    """deriv=0 must be bit-identical to the input (no delta detection triggered)."""

    def test_deriv0_unchanged(self, ds_asc):
        ds, x = ds_asc
        r = scp.savgol(ds, size=7, order=3, deriv=0)
        np.testing.assert_allclose(r.data, ds.data, atol=1e-14)

    def test_deriv0_no_warning(self, ds_asc):
        ds, x = ds_asc
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            scp.savgol(ds, size=7, order=3, deriv=0)
            coord_warnings = [
                x for x in w if "uniformly spaced" in str(x.message).lower()
            ]
            assert len(coord_warnings) == 0


# ---------------------------------------------------------------------------
# Delta priority
# ---------------------------------------------------------------------------


class TestDeltaPriority:
    """Explicit delta must take precedence over auto-detection."""

    def test_explicit_delta_overrides_auto(self, ds_asc):
        ds, x = ds_asc
        r_auto = scp.savgol(ds, size=7, order=3, deriv=1)
        r_explicit = scp.savgol(ds, size=7, order=3, deriv=1, delta=1.0)
        # auto uses h, explicit uses 1.0 → different numerical results
        assert not np.allclose(r_auto.data, r_explicit.data, atol=1e-6)

    def test_explicit_delta_h_matches_scipy(self, ds_asc):
        ds, x = ds_asc
        r = scp.savgol(ds, size=7, order=3, deriv=1, delta=H)
        import scipy.signal

        expected = scipy.signal.savgol_filter(ds.data, 7, 3, axis=-1, deriv=1, delta=H)
        np.testing.assert_allclose(r.data, expected, atol=1e-14)

    def test_filter_reuse_no_delta_leak(self):
        """Single Filter object reused on two datasets with different coords."""
        x1 = np.linspace(1, 10, 50)
        x2 = np.linspace(1, 20, 50)
        ds1 = _make_2d(3.0 * x1**2, x1)
        ds2 = _make_2d(3.0 * x2**2, x2)

        f = Filter(method="savgol", size=7, order=3, deriv=1)
        r1 = f.transform(ds1)
        r2 = f.transform(ds2)

        expected1 = 6.0 * x1[MID]
        expected2 = 6.0 * x2[MID]
        assert (
            abs(float(r1.data[0, MID]) - expected1) < 1e-12
        ), f"ds1: actual={float(r1.data[0,MID]):.6f}, expected={expected1:.6f}"
        assert (
            abs(float(r2.data[0, MID]) - expected2) < 1e-12
        ), f"ds2: actual={float(r2.data[0,MID]):.6f}, expected={expected2:.6f}"


# ---------------------------------------------------------------------------
# Irregular coordinate
# ---------------------------------------------------------------------------


class TestIrregularCoordinate:
    """Non-uniform coordinate must trigger a warning and fall back to delta=1.0."""

    def test_warning_emitted(self, ds_irreg):
        ds, x = ds_irreg
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            scp.savgol(ds, size=7, order=3, deriv=1)
            coord_warnings = [
                x for x in w if "uniformly spaced" in str(x.message).lower()
            ]
            assert len(coord_warnings) >= 1

    def test_fallback_to_index_based(self, ds_irreg):
        ds, x = ds_irreg
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("ignore")
            r_auto = scp.savgol(ds, size=7, order=3, deriv=1)
        r_explicit = scp.savgol(ds, size=7, order=3, deriv=1, delta=1.0)
        np.testing.assert_allclose(r_auto.data, r_explicit.data, atol=1e-14)

    def test_explicit_delta_suppresses_warning(self, ds_irreg):
        ds, x = ds_irreg
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            scp.savgol(ds, size=7, order=3, deriv=1, delta=1.0)
            coord_warnings = [
                x for x in w if "uniformly spaced" in str(x.message).lower()
            ]
            assert len(coord_warnings) == 0


# ---------------------------------------------------------------------------
# Missing / degenerate / non-finite / non-numeric coordinate
# ---------------------------------------------------------------------------


class TestEdgeCoordinateCases:
    """Missing, degenerate, non-finite, or non-numeric coordinates trigger fallback."""

    def test_no_coord(self):
        ds = NDDataset(np.random.rand(1, 50))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            scp.savgol(ds, size=7, order=3, deriv=1)
            coord_warnings = [x for x in w if "falling back" in str(x.message).lower()]
            assert len(coord_warnings) >= 1

    def test_degenerate_coord(self):
        ds = NDDataset(np.random.rand(1, 50))
        ds.set_coordset(x=Coord(np.ones(50), title="x"))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            scp.savgol(ds, size=7, order=3, deriv=1)
            coord_warnings = [x for x in w if "degenerate" in str(x.message).lower()]
            assert len(coord_warnings) >= 1

    def test_nan_in_coord(self):
        x = np.linspace(1, 10, 50)
        x[25] = np.nan
        ds = NDDataset(np.random.rand(1, 50))
        ds.set_coordset(x=Coord(x, title="x"))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            scp.savgol(ds, size=7, order=3, deriv=1)
            coord_warnings = [x for x in w if "non-finite" in str(x.message).lower()]
            assert len(coord_warnings) >= 1

    def test_repeated_values_giving_zero_diff(self):
        x = np.ones(50)
        x[0] = 1.0
        x[-1] = 2.0
        ds = NDDataset(np.random.rand(1, 50))
        ds.set_coordset(x=Coord(x, title="x"))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            scp.savgol(ds, size=7, order=3, deriv=1)
            # non-uniform → must warn about falling back
            coord_warnings = [x for x in w if "falling back" in str(x.message).lower()]
            assert len(coord_warnings) >= 1

    def test_non_numeric_coord(self):
        """
        A non-numeric coord triggers a fallback warning.

        String coords cannot be created through the normal Coord API, so
        this tests the helper directly with a mock whose _data is string.
        """
        from unittest.mock import MagicMock

        mock_ds = MagicMock()
        mock_coord = MagicMock()
        mock_coord.is_masked = False
        mock_coord._mask = False
        mock_coord._data = np.array(["a", "b", "c", "d", "e"])
        mock_ds.coord.return_value = mock_coord
        delta, msg = _detect_uniform_spacing(mock_ds, -1)
        assert delta is None
        assert "not numeric" in msg.lower()


# ---------------------------------------------------------------------------
# Explicit delta + _reversed interaction (cm⁻¹/ppm)
# ---------------------------------------------------------------------------


class TestExplicitDeltaReversed:
    """
    Explicit delta + coordinate unit interaction.

    Since #1552, an explicit delta is passed to SciPy with its sign and
    the ``_reversed`` correction is no longer applied.  All tests pass
    without xfail.
    """

    def test_explicit_delta_cm1_ascending_positive(self, ds_asc_cm1):
        ds, x = ds_asc_cm1
        r = scp.savgol(ds, size=7, order=3, deriv=1, delta=H)
        expected = scipy.signal.savgol_filter(3.0 * x**2, 7, 3, deriv=1, delta=H)[MID]
        assert abs(float(r.data[0, MID]) - expected) < 1e-10

    def test_explicit_delta_cm1_descending_positive(self, ds_desc_cm1):
        ds, x = ds_desc_cm1
        r = scp.savgol(ds, size=7, order=3, deriv=1, delta=H)
        expected = scipy.signal.savgol_filter(3.0 * x**2, 7, 3, deriv=1, delta=H)[MID]
        assert abs(float(r.data[0, MID]) - expected) < 1e-10

    def test_explicit_delta_cm1_negative(self, ds_asc_cm1):
        ds, x = ds_asc_cm1
        r = scp.savgol(ds, size=7, order=3, deriv=1, delta=-H)
        expected = scipy.signal.savgol_filter(3.0 * x**2, 7, 3, deriv=1, delta=-H)[MID]
        assert abs(float(r.data[0, MID]) - expected) < 1e-10
        assert float(r.data[0, MID]) < 0

    def test_auto_delta_cm1_ascending_positive(self, ds_asc_cm1):
        """Auto-detected delta with ascending cm-1 → correct positive sign."""
        ds, x = ds_asc_cm1
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert float(r.data[0, MID]) > 0

    def test_auto_delta_cm1_descending_positive(self, ds_desc_cm1):
        """Auto-detected delta with descending cm-1 → correct positive sign."""
        ds, x = ds_desc_cm1
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        # descending coord → negative auto-delta → y=3x², 6x > 0
        assert float(r.data[0, MID]) > 0


# ---------------------------------------------------------------------------
# Explicit delta sign matrix (#1552)
# ---------------------------------------------------------------------------


class TestExplicitDeltaSignMatrix:
    """
    Explicit delta is authoritative: sign, magnitude, and unit-independence.

    For every (direction, unit, delta_sign) combination, the result must
    match ``scipy.signal.savgol_filter`` with the same delta.
    """

    @pytest.mark.parametrize(
        "unit",
        [None, "1/centimeter", "ppm", "meter"],
        ids=["none", "cm-1", "ppm", "meter"],
    )
    @pytest.mark.parametrize(
        "direction",
        ["ascending", "descending"],
        ids=["asc", "desc"],
    )
    def test_positive_delta_matches_scipy(self, direction, unit):
        x = (
            np.linspace(1, 10, 50)
            if direction == "ascending"
            else np.linspace(10, 1, 50)
        )
        y = 3.0 * x**2
        ds = _make_2d(y, x, unit=unit)
        r = scp.savgol(ds, size=7, order=3, deriv=1, delta=H)
        expected = scipy.signal.savgol_filter(y, 7, 3, deriv=1, delta=H)[MID]
        assert abs(float(r.data[0, MID]) - expected) < 1e-10

    @pytest.mark.parametrize(
        "unit",
        [None, "1/centimeter", "ppm", "meter"],
        ids=["none", "cm-1", "ppm", "meter"],
    )
    @pytest.mark.parametrize(
        "direction",
        ["ascending", "descending"],
        ids=["asc", "desc"],
    )
    def test_negative_delta_matches_scipy(self, direction, unit):
        x = (
            np.linspace(1, 10, 50)
            if direction == "ascending"
            else np.linspace(10, 1, 50)
        )
        y = 3.0 * x**2
        ds = _make_2d(y, x, unit=unit)
        r = scp.savgol(ds, size=7, order=3, deriv=1, delta=-H)
        expected = scipy.signal.savgol_filter(y, 7, 3, deriv=1, delta=-H)[MID]
        assert abs(float(r.data[0, MID]) - expected) < 1e-10

    def test_positive_delta_ascending_sign(self):
        x = np.linspace(1, 10, 50)
        ds = _make_2d(3.0 * x**2, x, unit="1/centimeter")
        r = scp.savgol(ds, size=7, order=3, deriv=1, delta=H)
        assert float(r.data[0, MID]) > 0

    def test_negative_delta_ascending_sign(self):
        x = np.linspace(1, 10, 50)
        ds = _make_2d(3.0 * x**2, x, unit="1/centimeter")
        r = scp.savgol(ds, size=7, order=3, deriv=1, delta=-H)
        assert float(r.data[0, MID]) < 0

    def test_deriv2_unaffected_by_sign_convention(self):
        x = np.linspace(1, 10, 50)
        y = 3.0 * x**2
        ds = _make_2d(y, x, unit="1/centimeter")
        r = scp.savgol(ds, size=7, order=3, deriv=2, delta=H)
        expected = scipy.signal.savgol_filter(y, 7, 3, deriv=2, delta=H)[MID]
        assert abs(float(r.data[0, MID]) - expected) < 1e-10


# ---------------------------------------------------------------------------
# Invariants
# ---------------------------------------------------------------------------


class TestInvariants:
    """Non-mutation, shape, coords, title preservation."""

    def test_source_not_mutated(self, ds_asc):
        ds, x = ds_asc
        original_data = ds.data.copy()
        scp.savgol(ds, size=7, order=3, deriv=1)
        np.testing.assert_array_equal(ds.data, original_data)

    def test_coord_not_mutated(self, ds_asc):
        ds, x = ds_asc
        original_coord = ds.coord(-1).data.copy()
        scp.savgol(ds, size=7, order=3, deriv=1)
        np.testing.assert_array_equal(ds.coord(-1).data, original_coord)

    def test_shape_preserved(self, ds_asc):
        ds, x = ds_asc
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.shape == ds.shape

    def test_dims_preserved(self, ds_asc):
        ds, x = ds_asc
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.dims == ds.dims


# ---------------------------------------------------------------------------
# API equivalence
# ---------------------------------------------------------------------------


class TestAPIEquivalence:
    """All entry points produce identical results for coordinate-aware path."""

    def test_function_method_alias(self, ds_asc):
        ds, x = ds_asc
        r_func = scp.savgol(ds, size=7, order=3, deriv=1)
        r_method = ds.savgol(size=7, order=3, deriv=1)
        r_alias = scp.savgol_filter(ds, size=7, order=3, deriv=1)
        np.testing.assert_allclose(r_func.data, r_method.data, atol=1e-14)
        np.testing.assert_allclose(r_func.data, r_alias.data, atol=1e-14)

    def test_transformer_default_delta(self, ds_asc):
        """Filter(method='savgol') with default delta=None must match savgol()."""
        ds, x = ds_asc
        r_func = scp.savgol(ds, size=7, order=3, deriv=1)
        r_trans = Filter(method="savgol", size=7, order=3, deriv=1).transform(ds)
        np.testing.assert_allclose(r_func.data, r_trans.data, atol=1e-14)

    def test_dim_string(self, ds_asc):
        ds, x = ds_asc
        r_int = scp.savgol(ds, size=7, order=3, deriv=1, dim=-1)
        r_str = scp.savgol(ds, size=7, order=3, deriv=1, dim="x")
        np.testing.assert_allclose(r_int.data, r_str.data, atol=1e-14)


# ---------------------------------------------------------------------------
# _detect_uniform_spacing helper
# ---------------------------------------------------------------------------


class TestDetectUniformSpacing:
    """Direct tests on the module-level helper function."""

    def test_uniform_ascending(self):
        x = np.linspace(1, 10, 50)
        ds = _make_2d(np.ones(50), x)
        delta, msg = _detect_uniform_spacing(ds, -1)
        assert delta is not None
        assert delta > 0
        assert abs(delta - H) < 1e-14
        assert msg is None

    def test_uniform_descending(self):
        x = np.linspace(10, 1, 50)
        ds = _make_2d(np.ones(50), x)
        delta, msg = _detect_uniform_spacing(ds, -1)
        assert delta is not None
        assert delta < 0
        assert abs(delta - (-H)) < 1e-14
        assert msg is None

    def test_returns_mean_not_first(self):
        """Return value must be the mean signed delta, not diffs[0]."""
        x = np.linspace(1, 10, 50)
        ds = _make_2d(np.ones(50), x)
        delta, msg = _detect_uniform_spacing(ds, -1)
        # mean of raw diffs = H exactly
        assert delta == pytest.approx(H, abs=1e-14)

    def test_irregular(self):
        x = np.sort(np.random.default_rng(42).uniform(1, 10, 50))
        ds = _make_2d(np.ones(50), x)
        delta, msg = _detect_uniform_spacing(ds, -1)
        assert delta is None
        assert "not uniformly spaced" in msg

    def test_no_coord(self):
        ds = NDDataset(np.ones((1, 50)))
        delta, msg = _detect_uniform_spacing(ds, -1)
        assert delta is None
        assert "no coordinate" in msg.lower() or "none" in msg.lower()

    def test_nan_coord(self):
        x = np.linspace(1, 10, 50)
        x[10] = np.nan
        ds = _make_2d(np.ones(50), x)
        delta, msg = _detect_uniform_spacing(ds, -1)
        assert delta is None
        assert "non-finite" in msg.lower()

    def test_single_point_coord(self):
        ds = NDDataset(np.ones((1, 1)))
        ds.set_coordset(x=Coord(np.array([5.0]), title="x"))
        delta, msg = _detect_uniform_spacing(ds, -1)
        assert delta is None
        assert "fewer than 2" in msg.lower()

    def test_non_numeric_coord(self):
        from unittest.mock import MagicMock

        mock_ds = MagicMock()
        mock_coord = MagicMock()
        mock_coord.is_masked = False
        mock_coord._mask = False
        mock_coord._data = np.array(["a", "b", "c", "d", "e"])
        mock_ds.coord.return_value = mock_coord
        delta, msg = _detect_uniform_spacing(mock_ds, -1)
        assert delta is None
        assert "not numeric" in msg.lower()

    def test_masked_coord(self):
        """A coordinate with masked values triggers fallback."""
        from unittest.mock import MagicMock

        mock_ds = MagicMock()
        mock_coord = MagicMock()
        mock_coord.is_masked = True
        mock_coord._mask = np.array([False, False, True, False, False])
        mock_ds.coord.return_value = mock_coord
        delta, msg = _detect_uniform_spacing(mock_ds, -1)
        assert delta is None
        assert "masked" in msg.lower()

    def test_data_precision_vs_raw(self):
        """
        coord.data truncates float64; coord._data preserves it.

        This test justifies using the private _data attribute:
        the public .data property rounds values to ~4 significant digits,
        which destroys the uniform-spacing signal for linspace coords.
        """
        x = np.linspace(1, 10, 50)
        c = Coord(x, title="x")
        data_rounded = np.asarray(c.data, dtype=float)
        data_raw = np.asarray(c._data, dtype=float)
        max_err_rounded = np.max(np.abs(data_rounded - x))
        max_err_raw = np.max(np.abs(data_raw - x))
        # rounded has ~0.5% error, raw has machine-precision error
        assert max_err_rounded > 1e-4, "expected coord.data to truncate"
        assert max_err_raw < 1e-14, "expected coord._data to preserve precision"


# ---------------------------------------------------------------------------
# Unit propagation (PR 4)
# ---------------------------------------------------------------------------


class TestUnitPropagation:
    """
    Physical units are propagated for derivative paths that claim a coordinate
    scale, and preserved for smoothing and index-based fallbacks.

    Policy matrix:
    - U0  deriv=0               → keep source units
    - U1  auto, physical coord  → source / coord_units**deriv
    - U2  explicit, coord unit  → source / coord_units**deriv
    - U3  explicit, no coord u  → keep source units
    - U4  fallback              → keep source units
    - U5  source units=None     → result units=None
    - U6  source dimensionless  → 1 / coord_units**deriv
    - U7  coord dimensionless   → keep source units
    - U8  ppm                   → source / ppm**deriv (symbolic, dimensionless)
    """

    @pytest.fixture
    def ds_abs_cm1(self):
        x = np.linspace(1, 10, 50)
        ds = _make_2d(3.0 * x**2, x, unit="1/centimeter", title="wavenumber")
        ds.units = "absorbance"
        return ds, x

    @pytest.fixture
    def ds_volt_s(self):
        x = np.linspace(1, 10, 50)
        ds = _make_2d(5.0 * x + 2.0, x, unit="second", title="time")
        ds.units = "volt"
        return ds, x

    # U0 — smoothing keeps source units
    def test_deriv0_keeps_source_units(self, ds_abs_cm1):
        ds, x = ds_abs_cm1
        r = scp.savgol(ds, size=7, order=3, deriv=0)
        assert r.units == ds.units

    # U1 — auto-detect physical path
    def test_deriv1_auto_absorbance_cm1(self, ds_abs_cm1):
        ds, x = ds_abs_cm1
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.units == ds.units / ds.coord(-1).units

    def test_deriv2_auto_absorbance_cm1(self, ds_abs_cm1):
        ds, x = ds_abs_cm1
        r = scp.savgol(ds, size=7, order=3, deriv=2)
        assert r.units == ds.units / ds.coord(-1).units ** 2

    def test_deriv1_auto_volt_second(self, ds_volt_s):
        ds, x = ds_volt_s
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.units == ds.units / ds.coord(-1).units

    def test_deriv2_auto_volt_second(self, ds_volt_s):
        ds, x = ds_volt_s
        r = scp.savgol(ds, size=7, order=3, deriv=2)
        assert r.units == ds.units / ds.coord(-1).units ** 2

    # U2 — explicit delta with coordinate unit
    def test_deriv1_explicit_volt_second(self, ds_volt_s):
        ds, x = ds_volt_s
        H = x[1] - x[0]
        r = scp.savgol(ds, size=7, order=3, deriv=1, delta=H)
        assert r.units == ds.units / ds.coord(-1).units

    def test_deriv2_explicit_volt_second(self, ds_volt_s):
        ds, x = ds_volt_s
        H = x[1] - x[0]
        r = scp.savgol(ds, size=7, order=3, deriv=2, delta=H)
        assert r.units == ds.units / ds.coord(-1).units ** 2

    # U3 — explicit delta, no coordinate unit
    def test_deriv1_explicit_no_coord_unit(self):
        x = np.linspace(1, 10, 50)
        ds = _make_2d(3.0 * x**2, x, unit=None, title="x")
        ds.units = "absorbance"
        H = x[1] - x[0]
        r = scp.savgol(ds, size=7, order=3, deriv=1, delta=H)
        assert r.units == ds.units

    # U4 — fallback (irregular coord) keeps source units
    def test_deriv1_fallback_keeps_source_units(self):
        x = np.sort(np.random.default_rng(42).uniform(1, 10, 50))
        ds = _make_2d(3.0 * x**2, x, unit="1/centimeter", title="wavenumber")
        ds.units = "absorbance"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.units == ds.units

    # U5 — source units=None
    def test_deriv1_source_none(self):
        x = np.linspace(1, 10, 50)
        ds = _make_2d(3.0 * x**2, x, unit="second", title="time")
        # No units set on source
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.units is None

    # U6 — source dimensionless
    def test_deriv1_source_dimensionless(self):
        x = np.linspace(1, 10, 50)
        ds = _make_2d(3.0 * x**2, x, unit="second", title="time")
        ds.units = "dimensionless"
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.units == ds.units / ds.coord(-1).units

    # U7 — coordinate dimensionless
    def test_deriv1_coord_dimensionless(self):
        x = np.linspace(1, 10, 50)
        ds = _make_2d(3.0 * x**2, x, unit="dimensionless", title="x")
        ds.units = "volt"
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.units == ds.units

    # U8 — ppm
    def test_deriv1_auto_ppm(self):
        x = np.linspace(1, 10, 50)
        ds = _make_2d(3.0 * x**2, x, unit="ppm", title="x")
        ds.units = "absorbance"
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        # ppm is dimensionless in Pint, but the symbolic representation
        # is preserved as absorbance / ppm = a.u.·ppm⁻¹
        assert r.units.dimensionality == ds.units.dimensionality
        assert str(r.units) == "a.u.⋅ppm⁻¹"

    # Conversion coherence: second ↔ millisecond
    def test_deriv1_second_millisecond_conversion(self):
        x_s = np.linspace(0.001, 0.010, 50)
        x_ms = x_s * 1000
        # Same physical function: y = 3 * t² (t in seconds)
        y_s = 3.0 * x_s**2
        y_ms = 3.0 * (x_ms / 1000.0) ** 2  # identical physical values

        ds_s = _make_2d(y_s, x_s, unit="second", title="time")
        ds_s.units = "volt"

        ds_ms = _make_2d(y_ms, x_ms, unit="millisecond", title="time")
        ds_ms.units = "volt"

        r_s = scp.savgol(ds_s, size=7, order=3, deriv=1)
        r_ms = scp.savgol(ds_ms, size=7, order=3, deriv=1)

        # Convert ms result to s units and compare
        r_ms_to_s = r_ms.to("V / s")
        np.testing.assert_allclose(
            r_s.data,
            r_ms_to_s.data,
            rtol=1e-10,
        )

    # Filter reuse with different unit contexts
    def test_filter_reuse_different_units(self):
        x = np.linspace(1, 10, 50)
        y = 3.0 * x**2

        ds1 = _make_2d(y, x, unit="second", title="time")
        ds1.units = "volt"

        ds2 = _make_2d(y, x, unit="1/centimeter", title="wavenumber")
        ds2.units = "absorbance"

        f = Filter(method="savgol", size=7, order=3, deriv=1)
        r1 = f.transform(ds1)
        r2 = f.transform(ds2)

        assert r1.units == ds1.units / ds1.coord(-1).units
        assert r2.units == ds2.units / ds2.coord(-1).units

    # API equivalence for unit propagation
    def test_api_equivalence_units(self, ds_volt_s):
        ds, x = ds_volt_s
        r_func = scp.savgol(ds, size=7, order=3, deriv=1)
        r_method = ds.savgol(size=7, order=3, deriv=1)
        r_alias = scp.savgol_filter(ds, size=7, order=3, deriv=1)
        r_transform = Filter(method="savgol", size=7, order=3, deriv=1).transform(ds)

        assert r_func.units == r_method.units == r_alias.units == r_transform.units
        assert r_func.units == ds.units / ds.coord(-1).units

    # Descending coordinate still propagates units correctly
    def test_deriv1_descending_units(self):
        x = np.linspace(10, 1, 50)
        y = 3.0 * x**2
        ds = _make_2d(y, x, unit="second", title="time")
        ds.units = "volt"
        r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.units == ds.units / ds.coord(-1).units

    # Non-mutation
    def test_source_units_not_mutated(self, ds_abs_cm1):
        ds, x = ds_abs_cm1
        original_units = ds.units
        scp.savgol(ds, size=7, order=3, deriv=1)
        assert ds.units == original_units

    def test_coord_units_not_mutated(self, ds_abs_cm1):
        ds, x = ds_abs_cm1
        original_coord_units = ds.coord(-1).units
        scp.savgol(ds, size=7, order=3, deriv=1)
        assert ds.coord(-1).units == original_coord_units

    # -------------------------------------------------------------------------
    # Critical paths: delta_source governs units, not coord.units alone
    # -------------------------------------------------------------------------

    def test_explicit_delta_irregular_coord_with_unit(self):
        """Explicit delta with irregular coord → physical units (U2)."""
        x = np.sort(np.random.default_rng(42).uniform(1, 10, 50))
        ds = _make_2d(3.0 * x**2, x, unit="1/centimeter", title="wavenumber")
        ds.units = "absorbance"
        H = x[1] - x[0]
        r = scp.savgol(ds, size=7, order=3, deriv=1, delta=H)
        # explicit delta → physical units even though coord is irregular
        assert r.units == ds.units / ds.coord(-1).units

    def test_explicit_delta_missing_coord(self):
        """Explicit delta with no coord → source units (U3)."""
        x = np.linspace(1, 10, 50)
        ds = NDDataset((3.0 * x**2).reshape(1, -1), units="volt")
        # No coordset at all
        H = x[1] - x[0]
        r = scp.savgol(ds, size=7, order=3, deriv=1, delta=H)
        assert r.units == ds.units

    def test_auto_fallback_missing_coord(self):
        """Auto-detect with missing coord → source units (U4)."""
        x = np.linspace(1, 10, 50)
        ds = NDDataset((3.0 * x**2).reshape(1, -1), units="volt")
        # No coordset at all
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.units == ds.units

    def test_auto_fallback_masked_coord(self):
        """Auto-detect with masked coord → source units (U4)."""
        x = np.linspace(1, 10, 50)
        ds = NDDataset((3.0 * x**2).reshape(1, -1), units="volt")
        c = Coord(x, title="time")
        c.units = "second"
        ds.set_coordset(x=c)
        # Patch _detect_uniform_spacing to simulate masked fallback,
        # then verify the full savgol path preserves source units.
        from unittest.mock import patch

        with patch.object(
            scp.processing.filter.filter,
            "_detect_uniform_spacing",
            return_value=(None, "coordinate contains masked values"),
        ), warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.units == ds.units
        assert any("Falling back" in str(warning.message) for warning in w)

    def test_auto_fallback_nan_coord(self):
        """Auto-detect with NaN in coord → source units (U4)."""
        x = np.linspace(1, 10, 50).copy()
        x[25] = np.nan
        ds = _make_2d(3.0 * x**2, x, unit="second", title="time")
        ds.units = "volt"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = scp.savgol(ds, size=7, order=3, deriv=1)
        assert r.units == ds.units

    # -------------------------------------------------------------------------
    # Architectural: no unit leakage across Filter reuse
    # -------------------------------------------------------------------------

    def test_filter_chained_physical_fallback_smooth(self):
        """
        Same Filter object: physical derivative → fallback → smoothing.
        Proves _output_units does not leak between calls.
        """
        x = np.linspace(1, 10, 50)
        y = 3.0 * x**2

        # 1. Physical derivative (auto-detect)
        ds_phys = _make_2d(y, x, unit="second", title="time")
        ds_phys.units = "volt"

        # 2. Fallback (no coord)
        ds_fallback = NDDataset(y.reshape(1, -1), units="volt")

        # 3. Smoothing
        ds_smooth = _make_2d(y, x, unit="second", title="time")
        ds_smooth.units = "volt"

        f = Filter(method="savgol", size=7, order=3, deriv=1)

        r1 = f.transform(ds_phys)
        assert r1.units == ds_phys.units / ds_phys.coord(-1).units

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r2 = f.transform(ds_fallback)
        assert r2.units == ds_fallback.units

        # Reuse the *same* Filter object for smoothing to prove no state leak
        f.deriv = 0
        r3 = f.transform(ds_smooth)
        assert r3.units == ds_smooth.units


def test_default_float32_derivative_calculates_in_double_precision():
    values = (np.arange(5) * 1e30).astype(np.float32)
    source = scp.NDDataset(
        values,
        dtype=np.float32,
        units="m",
        coordset=[scp.Coord(np.arange(5) * 1e-10, units="s")],
    )

    with np.errstate(over="raise"):
        result = scp.Filter(method="savgol", size=3, deriv=1, delta=1e-10)(source)

    assert result.dtype == np.float64
    assert result.shape == source.shape
    assert result.units == source.units / source.x.units
    np.testing.assert_array_equal(result.x.data, source.x.data)
    np.testing.assert_allclose(result.data, 1e40, rtol=1e-6)
    assert source.dtype == np.float32
    np.testing.assert_array_equal(source.data, values)
