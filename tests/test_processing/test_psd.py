# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Tests for PSD (Phase-Sensitive Detection) signal-processing transform."""

import numpy as np
import pytest
import traitlets as tr

import spectrochempy as scp
from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.processing.psd import PSD
from spectrochempy.processing.psd import PSDResult


# Fixtures
# --------------------------------------------------------------------------------------
@pytest.fixture
def raw_2d():
    """Create raw 2D data: (N_cycles * n_spectra_per_cycle, n_wavenumbers)."""
    n_cycles = 4
    n_spectra = 30
    n_wavenumbers = 100
    data = np.random.rand(n_cycles * n_spectra, n_wavenumbers)
    return NDDataset(data), n_cycles, n_spectra, n_wavenumbers


@pytest.fixture
def grouped_3d():
    """Create grouped 3D data: (N_cycles, n_spectra_per_cycle, n_wavenumbers)."""
    n_cycles = 4
    n_spectra = 30
    n_wavenumbers = 100
    data = np.random.rand(n_cycles, n_spectra, n_wavenumbers)
    ds = NDDataset(data)
    ds.set_coordset(
        z=Coord(np.arange(n_cycles), title="cycle"),
        y=Coord(np.linspace(0, 1, n_spectra), title="time", units="s"),
        x=Coord(np.arange(n_wavenumbers), title="wavenumber", units="cm^-1"),
    )
    return ds, n_cycles, n_spectra, n_wavenumbers


@pytest.fixture
def averaged_2d():
    """Create averaged 2D data: (n_spectra_per_cycle, n_wavenumbers)."""
    n_spectra = 30
    n_wavenumbers = 100
    data = np.random.rand(n_spectra, n_wavenumbers)
    return NDDataset(data), n_spectra, n_wavenumbers


# Tests
# --------------------------------------------------------------------------------------
class TestPSD:
    """Lean test suite for PSD signal-processing transform."""

    # --------------------------------------------------------------------------
    # Public API
    # --------------------------------------------------------------------------
    def test_psd_api(self):
        """Public API: import, result class, and __call__ delegation."""
        assert hasattr(scp, "PSD")
        from spectrochempy.processing.psd import PSD as _PSD

        assert scp.PSD is _PSD
        from spectrochempy.processing.psd import PSDResult as _PSDResult

        assert _PSDResult is PSDResult

        ds = NDDataset(np.random.rand(10, 20))
        psd = PSD()
        np.testing.assert_allclose(psd(ds).prs.data, psd.transform(ds).prs.data)

    # --------------------------------------------------------------------------
    # Input formats (parametrized)
    # --------------------------------------------------------------------------
    @pytest.mark.parametrize(
        "fixture_name",
        ["raw_2d", "grouped_3d", "averaged_2d"],
    )
    def test_psd_input_formats(self, fixture_name, request):
        """All three supported input formats produce correct output shapes."""
        fixture = request.getfixturevalue(fixture_name)
        if fixture_name == "raw_2d":
            ds, _, n_spectra, n_wavenumbers = fixture
            psd = PSD(n_spectra_per_cycle=n_spectra)
        elif fixture_name == "grouped_3d":
            ds, _, n_spectra, n_wavenumbers = fixture
            psd = PSD()
        else:  # averaged_2d
            ds, n_spectra, n_wavenumbers = fixture
            psd = PSD()

        result = psd.transform(ds)
        assert isinstance(result, PSDResult)
        assert result.prs.shape == (len(psd._get_phi()), n_wavenumbers)
        assert result.T is not None
        assert result.T.shape == (len(psd._get_phi()), n_spectra)

    # --------------------------------------------------------------------------
    # Invalid input
    # --------------------------------------------------------------------------
    def test_psd_invalid_input(self, raw_2d, averaged_2d):
        """Invalid dimensions and non-matching n_spectra_per_cycle raise."""
        psd = PSD()
        with pytest.raises(ValueError, match="1D input is not supported"):
            psd.transform(NDDataset(np.random.rand(100)))
        with pytest.raises(ValueError, match="4D input is not supported"):
            psd.transform(NDDataset(np.random.rand(2, 3, 4, 5)))

        ds_raw, _, n_spectra, _ = raw_2d
        psd = PSD(n_spectra_per_cycle=n_spectra + 1)
        with pytest.raises(ValueError, match="not divisible"):
            psd.transform(ds_raw)

        ds_ave, n_spectra_ave, _ = averaged_2d
        psd = PSD(n_spectra_per_cycle=n_spectra_ave + 1)
        with pytest.raises(ValueError, match="not divisible"):
            psd.transform(ds_ave)

    # --------------------------------------------------------------------------
    # Coordinate handling
    # --------------------------------------------------------------------------
    def test_psd_coordinate_preservation(self, grouped_3d, averaged_2d):
        """Time and spectral coordinates are preserved correctly."""
        ds, _, n_spectra, n_wavenumbers = grouped_3d
        psd = PSD()
        result = psd.transform(ds)
        np.testing.assert_allclose(result.T.coordset.x.data, ds.coordset.y.data)

        ds_ave, n_spectra_a, _ = averaged_2d
        result = psd.transform(ds_ave)
        assert result.T.shape[1] == n_spectra_a

        # Raw 2D with explicit time: averaged relative time matches cycle time
        n_cycles = 4
        n_spectra_r = 30
        n_wavenumbers_r = 100
        cycle_time = np.linspace(0.0, 2.9, n_spectra_r)
        full_time = np.concatenate([cycle_time + i * 3.0 for i in range(n_cycles)])
        data = np.random.rand(n_cycles * n_spectra_r, n_wavenumbers_r)
        ds_raw = NDDataset(data)
        ds_raw.set_coordset(
            y=Coord(full_time, title="time", units="s"),
            x=Coord(np.arange(n_wavenumbers_r), title="wavenumber", units="cm^-1"),
        )
        psd = PSD(n_spectra_per_cycle=n_spectra_r)
        result = psd.transform(ds_raw)
        np.testing.assert_allclose(result.T.coordset.x.data, cycle_time, rtol=1e-5)

        # Spectral coordinate preservation
        spectral_values = np.linspace(7000, 8200, n_wavenumbers)
        ds.set_coordset(
            z=ds.coordset.z,
            y=ds.coordset.y,
            x=Coord(spectral_values, title="wavenumber", units="cm^-1"),
        )
        result = psd.transform(ds)
        np.testing.assert_allclose(result.prs.coordset.x.data, spectral_values)
        np.testing.assert_allclose(result.in_phase.coordset.x.data, spectral_values)

    def test_psd_zero_period_time_coord_raises(self):
        """Constant time coordinate raises ValueError."""
        ds = NDDataset(np.random.rand(5, 10))
        ds.set_coordset(
            y=Coord(np.full(5, 3.0), title="time", units="s"),
            x=Coord(np.arange(10), title="wavenumber"),
        )
        with pytest.raises(ValueError, match="zero span"):
            PSD().transform(ds)

    def test_psd_nonzero_time_origin_agreement(self):
        """Matrix and integration agree when time origin is not zero."""
        n_spectra = 7
        time = np.linspace(5.0, 7.0, n_spectra)
        ds = NDDataset(np.random.rand(n_spectra, 20))
        ds.set_coordset(
            y=Coord(time, title="time", units="s"),
            x=Coord(np.arange(20), title="wavenumber"),
        )
        phi = np.arange(0.0, 360.0, 30.0)
        result_matrix = PSD(demodulation="matrix", phi=phi).transform(ds)
        result_int = PSD(demodulation="integration", phi=phi).transform(ds)
        np.testing.assert_allclose(
            result_matrix.prs.data,
            result_int.prs.data,
            atol=1e-12,
        )

    # --------------------------------------------------------------------------
    # Stateless semantics
    # --------------------------------------------------------------------------
    def test_psd_transform_stateless(self, grouped_3d, raw_2d):
        """Repeated transforms are independent and do not mutate prior results."""
        ds1, _, _, _ = grouped_3d
        ds2, _, _, _ = raw_2d

        psd = PSD()
        result1 = psd.transform(ds1)
        original_prs = result1.prs.data.copy()

        result2 = psd.transform(ds1)
        np.testing.assert_allclose(result1.prs.data, result2.prs.data)
        assert result1.prs is not result2.prs
        assert result1.in_phase is not result2.in_phase
        assert result1.T is not result2.T

        psd.transform(ds2)
        np.testing.assert_array_equal(result1.prs.data, original_prs)

    # --------------------------------------------------------------------------
    # Demodulation methods and T-matrix
    # --------------------------------------------------------------------------
    def test_psd_demodulation_methods(self, grouped_3d):
        """Both strategies return correct shapes; matrix has T, integration does not."""
        ds, _, n_spectra, n_wavenumbers = grouped_3d
        phi = np.arange(0.0, 360.0, 30.0)

        result_matrix = PSD(demodulation="matrix", phi=phi).transform(ds)
        assert result_matrix.prs.shape == (len(phi), n_wavenumbers)
        assert result_matrix.T is not None
        assert result_matrix.T.shape == (len(phi), n_spectra)
        assert "y" in result_matrix.T.dims

        result_int = PSD(demodulation="integration", phi=phi).transform(ds)
        assert result_int.prs.shape == (len(phi), n_wavenumbers)
        assert result_int.T is None

    # --------------------------------------------------------------------------
    # Simpson rule
    # --------------------------------------------------------------------------
    def test_psd_simpson_weights(self):
        """Simpson T-matrix coefficients match theoretical weights."""
        n_spectra = 5
        ds = NDDataset(np.random.rand(n_spectra, 10))
        psd = PSD(
            n_spectra_per_cycle=n_spectra,
            integration_rule="simpson",
            demodulation="matrix",
        )
        result = psd.transform(ds)
        T = result.T
        from scipy.integrate import simpson

        phi = psd._get_phi()
        t = np.arange(n_spectra + 1) / n_spectra
        basis = np.concatenate((np.eye(n_spectra), np.eye(n_spectra)[:1]), axis=0)
        expected = 2 * simpson(
            basis[None, :, :]
            * np.sin(2 * np.pi * t + np.radians(phi[:, None]))[:, :, None],
            x=t,
            axis=1,
        )
        np.testing.assert_allclose(T.data, expected, atol=1e-12)

    def test_psd_simpson_validation(self):
        """Simpson requires odd n >= 3."""
        for n in [4, 1]:
            ds = NDDataset(np.random.rand(n, 10))
            psd = PSD(
                n_spectra_per_cycle=n,
                integration_rule="simpson",
                demodulation="matrix",
            )
            with pytest.raises(ValueError, match="odd number of points"):
                psd.transform(ds)

    # --------------------------------------------------------------------------
    # Matrix / integration agreement (parametrized by rule)
    # --------------------------------------------------------------------------
    @pytest.mark.parametrize("rule", ["riemann", "trapezoid", "simpson"])
    def test_psd_matrix_integration_agreement(self, rule):
        """Matrix and integration agree for each integration rule."""
        if rule == "simpson":
            n_spectra = 5
            t = np.linspace(0, 1, n_spectra)
            data = np.tile(np.sin(2.0 * np.pi * t), (10, 1)).T
        else:
            n_spectra = 7
            data = np.random.rand(n_spectra, 20)

        ds = NDDataset(data)
        phi = (
            np.array([0.0, 90.0]) if rule == "simpson" else np.arange(0.0, 360.0, 30.0)
        )

        psd_matrix = PSD(
            n_spectra_per_cycle=n_spectra,
            demodulation="matrix",
            integration_rule=rule,
            phi=phi,
        )
        psd_int = PSD(
            n_spectra_per_cycle=n_spectra,
            demodulation="integration",
            integration_rule=rule,
            phi=phi,
        )

        np.testing.assert_allclose(
            psd_matrix.transform(ds).prs.data,
            psd_int.transform(ds).prs.data,
            atol=1e-12,
        )

    # --------------------------------------------------------------------------
    # Regression: non-uniform time coordinate (matrix = integration)
    # --------------------------------------------------------------------------
    @pytest.mark.parametrize("rule", ["trapezoid", "simpson"])
    def test_psd_nonuniform_time_agreement(self, rule):
        """
        Matrix and integration agree for NON-UNIFORM time coordinates.

        This is a regression test for the fix where the T-matrix
        construction previously assumed uniform weights, causing
        disagreement with explicit integration on non-uniform grids.
        """
        n_spectra = 5 if rule == "simpson" else 7
        n_wavenumbers = 10

        # Slightly jittered time grid (endpoints fixed at 0 and 1)
        rng = np.random.RandomState(42)
        t_base = np.linspace(0.0, 1.0, n_spectra)
        jitter = rng.uniform(-0.03, 0.03, n_spectra)
        jitter[0] = 0.0
        jitter[-1] = 0.0
        t_nonuniform = t_base + jitter

        data = np.sin(2.0 * np.pi * t_nonuniform)[:, np.newaxis] * np.ones(
            n_wavenumbers
        )
        ds = NDDataset(data)
        ds.set_coordset(
            y=Coord(t_nonuniform, title="time", units="s"),
            x=Coord(np.arange(n_wavenumbers), title="wavenumber"),
        )

        phi = np.array([0.0, 90.0])
        result_matrix = PSD(
            demodulation="matrix",
            integration_rule=rule,
            phi=phi,
        ).transform(ds)
        result_int = PSD(
            demodulation="integration",
            integration_rule=rule,
            phi=phi,
        ).transform(ds)

        np.testing.assert_allclose(
            result_matrix.prs.data,
            result_int.prs.data,
            atol=1e-12,
        )

    # --------------------------------------------------------------------------
    # Riemann exact sinusoid
    # --------------------------------------------------------------------------
    @pytest.mark.parametrize("n", [10, 20, 40])
    @pytest.mark.parametrize("harmonic", [1, 3])
    @pytest.mark.parametrize("rule", ["riemann", "trapezoid"])
    @pytest.mark.parametrize("method", ["matrix", "integration"])
    def test_psd_endpoint_exclusive_fft_reference(self, n, harmonic, rule, method):
        """Real sample times recover known amplitude/phase and match the DFT."""
        time = np.arange(n) * 0.125
        signal = 4 + 2 * np.sin(2 * np.pi * harmonic * np.arange(n) / n + np.pi / 6)
        ds = NDDataset(np.tile(signal[:, None], (1, 3)), units="absorbance")
        ds.set_coordset(
            y=Coord(time + 7, units="s"),
            x=Coord([1000, 1100, 1200], units="cm^-1"),
        )
        original = ds.copy()
        result = PSD(
            harmonic=harmonic, integration_rule=rule, demodulation=method
        ).transform(ds)
        reference = 2j * np.fft.rfft(signal)[harmonic] / n
        np.testing.assert_allclose(result.in_phase.data, reference.real, atol=1e-10)
        np.testing.assert_allclose(result.quadrature.data, reference.imag, atol=1e-10)
        np.testing.assert_allclose(result.amplitude.data, 2, atol=1e-10)
        np.testing.assert_allclose(result.phase_lag.data, 30, atol=1e-10)
        assert result.amplitude.units == ds.units
        assert result.amplitude.x == ds.x
        assert ds == original

    @pytest.mark.parametrize("method", ["matrix", "integration"])
    @pytest.mark.parametrize("rule", ["riemann", "trapezoid", "simpson"])
    @pytest.mark.parametrize(
        "time",
        [[0, 1, 1, 2, 3], [0, 2, 1, 3, 4], [4, 3, 2, 1, 0], [0, 1, np.nan, 3, 4]],
    )
    def test_psd_invalid_time_grid(self, method, rule, time):
        """All demodulation rules reject ambiguous acquisition times."""
        ds = NDDataset(np.ones((5, 3)))
        ds.set_coordset(y=Coord(time), x=Coord([1, 2, 3]))
        with pytest.raises(ValueError, match="finite|strictly increasing"):
            PSD(demodulation=method, integration_rule=rule).transform(ds)

    def test_psd_riemann_exact_on_sinusoid(self):
        """Riemann rule gives exact amplitude/phase for pure sinusoids."""
        n_spectra = 61
        t = np.arange(n_spectra) / n_spectra

        amplitude_true = 2.0
        phase_deg_true = 30.0
        phase_rad_true = np.radians(phase_deg_true)

        data = amplitude_true * np.sin(2.0 * np.pi * t + phase_rad_true)
        ds = NDDataset(data[:, np.newaxis])

        phi = np.arange(0.0, 360.0, 15.0)
        psd = PSD(demodulation="matrix", integration_rule="riemann", phi=phi)
        result = psd.transform(ds)

        np.testing.assert_allclose(result.amplitude.data[0], amplitude_true, atol=1e-10)
        np.testing.assert_allclose(result.phase_lag.data[0], phase_deg_true, atol=1e-10)

    # --------------------------------------------------------------------------
    # Output components and physical properties
    # --------------------------------------------------------------------------
    def test_psd_output_components(self, grouped_3d):
        """Output components exist, are finite, and DC offset does not affect results."""
        ds, _, _, _ = grouped_3d
        ds.history = "source history"
        source_history = ds.history_entries
        psd = PSD(demodulation="matrix", phi=np.arange(0.0, 360.0, 15.0))
        result = psd.transform(ds)

        assert ds.history_entries == source_history
        for dataset, expected_message in (
            (result.prs, "Computed PSD using matrix demodulation"),
            (result.in_phase, "Extracted PSD in-phase spectrum"),
            (result.quadrature, "Extracted PSD quadrature spectrum"),
            (result.amplitude, "Computed PSD amplitude"),
            (result.phase_lag, "Computed PSD phase lag in degrees"),
            (result.T, "Computed PSD demodulation coefficients"),
        ):
            assert dataset.history_entries[-1]["operation"] is None
            assert dataset.history_entries[-1]["message"] == expected_message
        assert result.in_phase is not None
        assert result.quadrature is not None
        assert result.amplitude is not None
        assert result.phase_lag is not None
        assert np.all(np.isfinite(result.phase_lag.data))

        # DC offset insensitivity
        n_spectra = 7
        t = np.linspace(0, 1, n_spectra)
        data_offset = np.tile(np.sin(2.0 * np.pi * t) + 10.0, (10, 1)).T
        data_clean = np.tile(np.sin(2.0 * np.pi * t), (10, 1)).T
        psd2 = PSD(n_spectra_per_cycle=n_spectra, demodulation="matrix")
        np.testing.assert_allclose(
            psd2.transform(NDDataset(data_offset)).prs.data,
            psd2.transform(NDDataset(data_clean)).prs.data,
            atol=1e-12,
        )

    # --------------------------------------------------------------------------
    # Phase units (parametrized)
    # --------------------------------------------------------------------------
    @pytest.mark.parametrize(
        "unit, lo, hi, expected_unit",
        [
            ("degrees", -180.0, 360.0, None),
            ("radians", -np.pi, 2.0 * np.pi, "radian"),
        ],
    )
    def test_psd_phase_units(self, grouped_3d, unit, lo, hi, expected_unit):
        """phase_unit produces values in expected range with correct units."""
        ds, _, _, _ = grouped_3d
        psd = PSD(
            demodulation="matrix",
            phi=np.arange(0.0, 360.0, 15.0),
            phase_unit=unit,
        )
        result = psd.transform(ds)
        assert np.all(result.phase_lag.data >= lo - 1e-6)
        assert np.all(result.phase_lag.data <= hi + 1e-6)
        if expected_unit is not None:
            assert result.phase_lag.units == expected_unit

    # --------------------------------------------------------------------------
    # Trait validation
    # --------------------------------------------------------------------------
    def test_psd_trait_validation(self):
        """Invalid trait values raise on construction or transform."""
        with pytest.raises(ValueError, match="harmonic must be positive"):
            PSD(harmonic=0)

        with pytest.raises(ValueError, match="n_spectra_per_cycle must be positive"):
            PSD(n_spectra_per_cycle=0)

        with pytest.raises(tr.TraitError):
            PSD(phase_unit="gradians")

        # phi must be 1D
        with pytest.raises(ValueError, match="phi must be 1-dimensional"):
            PSD(phi=[[0, 90]])
        with pytest.raises(ValueError, match="phi must be 1-dimensional"):
            PSD(phi=np.array([[0], [90]]))

        # Missing 0° or 90° in phi
        psd = PSD(phi=[10, 20])
        ds = NDDataset(np.random.rand(5, 10))
        with pytest.raises(ValueError, match="phi must contain 0"):
            psd.transform(ds)

        psd = PSD(phi=[0, 45])
        with pytest.raises(ValueError, match="phi must contain 90"):
            psd.transform(ds)

    # --------------------------------------------------------------------------
    # Phi default and instance isolation
    # --------------------------------------------------------------------------
    def test_psd_phi_handling(self, grouped_3d):
        """Default phi, custom phi, and instance isolation all work correctly."""
        ds, _, _, _ = grouped_3d
        expected_default = np.arange(0.0, 360.0, 15.0)

        # Default phi
        psd = PSD()
        np.testing.assert_allclose(psd._get_phi(), expected_default)
        np.testing.assert_allclose(psd.phi, expected_default)

        # Custom phi as list
        phi_list = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
        psd_list = PSD(phi=phi_list)
        result = psd_list.transform(ds)
        assert result.prs.shape[0] == len(phi_list)
        np.testing.assert_allclose(psd_list._get_phi(), phi_list)

        # Custom phi as numpy array
        phi_array = np.arange(0.0, 360.0, 45.0)
        psd_arr = PSD(phi=phi_array)
        result = psd_arr.transform(ds)
        assert result.prs.shape[0] == len(phi_array)
        np.testing.assert_allclose(psd_arr._get_phi(), phi_array)

        # Instance isolation
        psd1 = PSD(phi=[0.0, 90.0, 180.0, 270.0])
        psd2 = PSD()
        np.testing.assert_allclose(psd2._get_phi(), expected_default)
        psd1.phi = [0.0, 180.0]
        np.testing.assert_allclose(psd2._get_phi(), expected_default)

        # Default not shared between instances
        psd_a = PSD()
        psd_b = PSD()
        psd_a.phi = [0.0, 90.0]
        np.testing.assert_allclose(psd_b._get_phi(), expected_default)


def test_riemann_psd_matches_forward_fft_at_first_sample():
    n_times = 16
    harmonic = 2
    angle = 2 * np.pi * np.arange(n_times) / n_times
    phase = np.array([0.2, -0.7])
    signal = 3 + 2 * np.cos(harmonic * angle + phase[:, None])
    grouped = NDDataset(signal[:, :, None] * np.array([1.0, 2.0]))
    grouped.set_coordset(
        z=Coord([4, 5], title="cycle"),
        y=Coord(500 * np.arange(n_times), units="ms"),
        x=Coord([1630, 1650], units="cm^-1"),
    )

    fourier = grouped.rfft(dim="y", norm="forward")
    demodulated = PSD(harmonic=harmonic, integration_rule="riemann").transform(grouped)
    complex_psd = demodulated.quadrature.data - 1j * demodulated.in_phase.data
    np.testing.assert_allclose(
        complex_psd,
        2 * fourier.data[:, harmonic].mean(axis=0),
    )


# Phase origin: stimulus_delay and spectrum_time_reference
# --------------------------------------------------------------------------------------
def _sinusoid_from_switch(
    n=31,
    period=300.0,
    t_first=100.0,
    delay=4.0,
    phase=0.7,
    harmonic=1,
    n_cycles=1,
    time_units="s",
):
    """Sinusoid of the time since each switch; time coord marks acquisition starts."""
    dt = period / n
    t = t_first + np.arange(n_cycles * n) * dt
    tau = t - t_first + delay + dt / 2
    ds = NDDataset(np.sin(2 * np.pi * harmonic * tau / period + phase)[:, None])
    scale = {"s": 1.0, "min": 1 / 60}[time_units]
    ds.set_coordset(
        y=Coord(t * scale, title="time", units=time_units),
        x=Coord([0.0], title="channel"),
    )
    return ds


@pytest.mark.parametrize("method", ["matrix", "integration"])
@pytest.mark.parametrize("rule", ["riemann", "trapezoid", "simpson"])
@pytest.mark.parametrize(
    "delay", [4.0, scp.Quantity(4000.0, "ms")], ids=["float", "quantity"]
)
def test_psd_phase_origin_at_stimulus(method, rule, delay):
    ds = _sinusoid_from_switch()
    res = PSD(
        demodulation=method,
        integration_rule=rule,
        stimulus_delay=delay,
        spectrum_time_reference="start",
    ).transform(ds)
    atol = 1e-2 if rule == "simpson" else 1e-8
    assert np.allclose(res.amplitude.data, 1.0, atol=atol)
    assert np.allclose(res.phase_lag.data, np.degrees(0.7), atol=atol)


def test_psd_phase_origin_raw_cycles_and_minutes():
    # three concatenated cycles, absolute times in minutes, delay given in seconds
    ds = _sinusoid_from_switch(n_cycles=3, time_units="min")
    res = PSD(
        n_spectra_per_cycle=31,
        stimulus_delay=scp.Quantity(4.0, "s"),
        spectrum_time_reference="start",
    ).transform(ds)
    assert np.allclose(res.phase_lag.data, np.degrees(0.7))


def test_psd_phase_origin_grouped_3d():
    ds = _sinusoid_from_switch(n_cycles=3)
    grouped = NDDataset(ds.data.reshape(3, 31, 1))
    grouped.set_coordset(
        z=Coord(np.arange(3.0), title="cycle"),
        y=Coord(ds.y.data[:31], title="time", units="s"),
        x=Coord([0.0], title="channel"),
    )
    res = PSD(stimulus_delay=4.0, spectrum_time_reference="start").transform(grouped)
    assert np.allclose(res.phase_lag.data, np.degrees(0.7))


@pytest.mark.parametrize(
    ("demodulation", "rule"),
    [
        ("matrix", "riemann"),
        ("matrix", "trapezoid"),
        ("integration", "riemann"),
        ("integration", "trapezoid"),
    ],
)
def test_psd_phase_origin_without_time_coordinate(demodulation, rule):
    n = 31
    tau = np.arange(n) / n + 0.1  # first spectrum at 0.1 period after the switch
    X = NDDataset(np.sin(2 * np.pi * tau + 0.7)[:, None])
    for delay in (0.1, scp.Quantity(0.1, "")):
        res = PSD(
            stimulus_delay=delay, demodulation=demodulation, integration_rule=rule
        ).transform(X)
        assert np.allclose(res.phase_lag.data, np.degrees(0.7))


@pytest.mark.parametrize("harmonic", [1, 3])
def test_psd_phase_origin_rotation_only(harmonic):
    ds = _sinusoid_from_switch(harmonic=harmonic)
    ref = PSD(harmonic=harmonic).transform(ds)
    res = PSD(harmonic=harmonic, stimulus_delay=6.0).transform(ds)
    assert np.allclose(res.amplitude.data, ref.amplitude.data)
    expected = (ref.phase_lag.data - harmonic * 360 * 6.0 / 300.0) % 360
    assert np.allclose(res.phase_lag.data % 360, expected)


@pytest.mark.parametrize(
    ("reference", "sign"), [("start", 1), ("center", 0), ("end", -1)]
)
def test_psd_spectrum_time_reference_shift(reference, sign):
    ds = _sinusoid_from_switch()
    ref = PSD().transform(ds)
    res = PSD(spectrum_time_reference=reference).transform(ds)
    expected = (ref.phase_lag.data - sign * 360 * 0.5 / 31) % 360
    assert np.allclose(res.phase_lag.data % 360, expected)


def test_psd_stimulus_delay_validation(averaged_2d):
    X, _, _ = averaged_2d
    with pytest.raises(ValueError, match="no units"):
        PSD(stimulus_delay=scp.Quantity(1.0, "s")).transform(X)
    with pytest.raises(ValueError, match="dimensionless"):
        PSD(stimulus_delay=scp.Quantity(0.1, "")).transform(_sinusoid_from_switch())
    psd = PSD(stimulus_delay=np.int64(4))
    assert psd.stimulus_delay == 4.0
    assert isinstance(psd.stimulus_delay, float)
    with pytest.raises(ValueError, match="finite"):
        PSD(stimulus_delay=np.nan)
    with pytest.raises(ValueError, match="time"):
        PSD(stimulus_delay=scp.Quantity(1.0, "cm^-1"))
    psd = PSD()
    with pytest.raises(ValueError, match="scalar"):
        psd.stimulus_delay = scp.Quantity([1.0, 2.0], "s")
    with pytest.raises(ValueError, match="quantity"):
        PSD(stimulus_delay="abc")
    with pytest.raises(tr.TraitError):
        PSD(spectrum_time_reference="point")


def test_psd_stimulus_delay_from_quantity_string():
    psd = PSD()
    psd.stimulus_delay = "4000 ms"  # quantity given as a string
    assert psd.stimulus_delay.to("s").magnitude == pytest.approx(4.0)


def _relabel_time(ds, values, units):
    ds.set_coordset(
        y=Coord(values, title="time", units=units), x=Coord([0.0], title="channel")
    )
    return ds


def test_psd_phase_origin_dimensionless_time_coordinate():
    n = 31
    tau = np.arange(n) / n + 0.1  # first spectrum at 0.1 period after the switch
    X = NDDataset(np.sin(2 * np.pi * tau + 0.7)[:, None])
    X = _relabel_time(X, np.arange(n) / n, "dimensionless")
    for delay in (0.1, scp.Quantity(0.1, "")):
        res = PSD(stimulus_delay=delay).transform(X)
        assert np.allclose(res.phase_lag.data, np.degrees(0.7))


@pytest.mark.parametrize("units", [None, "dimensionless"])
def test_psd_phase_origin_unitless_coordinate_in_samples(units):
    n = 30
    tau = np.arange(n) / n + 0.1  # first spectrum at 0.1 period = 3 samples
    X = NDDataset(np.sin(2 * np.pi * tau + 0.7)[:, None])
    X = _relabel_time(X, np.arange(n, dtype=float), units)
    for delay in (3.0, scp.Quantity(3.0, "")):
        res = PSD(stimulus_delay=delay).transform(X)
        assert np.allclose(res.phase_lag.data, np.degrees(0.7))


def test_psd_phase_origin_percent_coordinate():
    n = 30
    tau = np.arange(n) / n + 0.1  # first spectrum at 0.1 period = 10 percent
    X = NDDataset(np.sin(2 * np.pi * tau + 0.7)[:, None])
    X = _relabel_time(X, 100.0 * np.arange(n) / n, "percent")
    for delay in (10.0, scp.Quantity(10.0, "percent"), scp.Quantity(0.1, "")):
        res = PSD(stimulus_delay=delay).transform(X)
        assert np.allclose(res.phase_lag.data, np.degrees(0.7))


def test_psd_phase_origin_rejects_non_time_coordinate():
    ds = _sinusoid_from_switch()
    ds = _relabel_time(ds, ds.y.data, "m")
    ref = PSD().transform(_sinusoid_from_switch())
    res = PSD().transform(ds)  # defaults keep the former behaviour
    assert np.allclose(res.phase_lag.data, ref.phase_lag.data)
    for kwargs in (
        {"stimulus_delay": 4.0},
        {"stimulus_delay": scp.Quantity(4.0, "s")},
        {"spectrum_time_reference": "start"},
    ):
        with pytest.raises(ValueError, match="time coordinate"):
            PSD(**kwargs).transform(ds)


def test_psd_stimulus_delay_rejects_complex():
    with pytest.raises(ValueError, match="real"):
        PSD(stimulus_delay=scp.Quantity(1 + 2j, "s"))
    with pytest.raises(tr.TraitError):
        PSD(stimulus_delay=1 + 2j)


def test_psd_stimulus_delay_wraps_over_periods():
    ds = _sinusoid_from_switch()
    ref = PSD(stimulus_delay=4.0).transform(ds)
    for delay in (304.0, -296.0):
        res = PSD(stimulus_delay=delay).transform(ds)
        # the coordinate is stored with rounded values: period known to ~1e-6
        assert np.allclose(
            res.phase_lag.data % 360, ref.phase_lag.data % 360, atol=1e-2
        )


@pytest.mark.parametrize("delay", [0j, np.complex128(0j)])
def test_psd_zero_complex_delay_is_rejected_at_construction_and_assignment(delay):
    with pytest.raises(tr.TraitError):
        PSD(stimulus_delay=delay)
    with pytest.raises(tr.TraitError):
        PSD().stimulus_delay = delay


@pytest.mark.parametrize("method", ["matrix", "integration"])
@pytest.mark.parametrize("explicit_time", [True, False])
def test_psd_large_integer_period_delay_preserves_demodulation(method, explicit_time):
    ds = _sinusoid_from_switch(n=32, period=1.0, t_first=0.0, delay=0.0)
    if not explicit_time:
        ds = NDDataset(_sinusoid_from_switch(n=7, period=1.0).data)
    options = {"demodulation": method, "integration_rule": "riemann"}
    expected = PSD(**options).transform(ds)
    for delay in (-1e16, 1e16):
        actual = PSD(stimulus_delay=delay, **options).transform(ds)
        np.testing.assert_allclose(actual.in_phase.data, expected.in_phase.data)
        np.testing.assert_allclose(actual.quadrature.data, expected.quadrature.data)


@pytest.mark.parametrize("method", ["matrix", "integration"])
@pytest.mark.parametrize(
    "shape,cycle", [((7, 2), None), ((14, 2), 7), ((2, 7, 2), None)]
)
def test_psd_spectral_axis_only_uses_implicit_time(method, shape, cycle):
    data = np.arange(np.prod(shape), dtype=float).reshape(shape)
    spectra = NDDataset(data)
    spectra.set_coordset(x=Coord([2115.0, 2070.0], units="cm^-1"))
    psd = PSD(demodulation=method, n_spectra_per_cycle=cycle, stimulus_delay=0.1)
    result = psd.transform(spectra)
    expected = psd.transform(data)
    np.testing.assert_allclose(result.prs.data, expected.prs.data)
    assert result.prs.x == spectra.x


@pytest.mark.parametrize("method", ["matrix", "integration"])
def test_psd_uses_referenced_time_coordinate(method):
    axis = Coord([0.0, 1.0, 3.0, 5.0], units="s")
    explicit = NDDataset(np.arange(16.0).reshape(4, 4))
    explicit.set_coordset(y=axis.copy(), x=axis.copy())
    shared = explicit.copy()
    shared.set_coordset(y="x", x=axis.copy())
    psd = PSD(demodulation=method, stimulus_delay="1 s")
    np.testing.assert_allclose(
        psd.transform(shared).prs.data, psd.transform(explicit).prs.data
    )
