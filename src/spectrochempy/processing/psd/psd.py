# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""
PSD (Phase-Sensitive Detection) signal-processing transform for spectroscopic data.

PSD is a deterministic signal-processing operator, conceptually analogous to
FFT or Hilbert transforms. It demodulates periodically modulated spectroscopic
data without learning any model parameters from data.
"""

import math
import numbers

import numpy as np
import traitlets as tr
from scipy.integrate import simpson

from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.core.units import Quantity
from spectrochempy.extern.traittypes import Array
from spectrochempy.utils.baseconfigurable import BaseConfigurable
from spectrochempy.utils.decorators import signature_has_configurable_traits

__all__ = ["PSD", "PSDResult"]
__configurables__ = ["PSD"]


# ======================================================================================
# PSDResult container
# ======================================================================================
class PSDResult:
    """
    Container for all outputs of a PSD transform.

    Attributes
    ----------
    prs : NDDataset
        Phase-resolved spectra with shape (n_phi, n_channels).

    in_phase : NDDataset
        In-phase component (phi=0°) with shape (n_channels,).

    quadrature : NDDataset
        Quadrature component (phi=90°) with shape (n_channels,).

    amplitude : NDDataset
        Amplitude = sqrt(in_phase² + quadrature²).

    phase_lag : NDDataset
        Phase = atan2(quadrature, in_phase).

    T : NDDataset or None
        Transform matrix T with shape (n_phi, n_spectra_per_cycle).
        None when ``demodulation="integration"``.
    """

    def __init__(self, prs, in_phase, quadrature, amplitude, phase_lag, T=None):
        self.prs = prs
        self.in_phase = in_phase
        self.quadrature = quadrature
        self.amplitude = amplitude
        self.phase_lag = phase_lag
        self.T = T

    def __repr__(self):
        return (
            f"PSDResult(prs={self.prs.shape}, "
            f"in_phase={self.in_phase.shape}, "
            f"quadrature={self.quadrature.shape}, "
            f"amplitude={self.amplitude.shape}, "
            f"phase={self.phase_lag.shape}, "
            f"T={'None' if self.T is None else self.T.shape})"
        )


# ======================================================================================
# class PSD
# ======================================================================================
@signature_has_configurable_traits
class PSD(BaseConfigurable):
    """
    PSD (Phase-Sensitive Detection) for demodulating spectroscopic data.

    PSD is a deterministic signal-processing transform, analogous to FFT or
    Hilbert transforms. It does **not** learn from data and stores no model
    state.

    Supports two demodulation strategies:

    1. Matrix transform demodulation: ``A_demodulated = T · A_averaged``
    2. Explicit integration demodulation:
       ``A_demodulated(φ, λ) = (2/period) ∫ A_averaged(t, λ) · sin(k·ω·τ + φ) dt``

    where τ is the time elapsed since the onset of the stimulation (see
    ``stimulus_delay`` and ``spectrum_time_reference``).

    Parameters
    ----------
    demodulation : {"matrix", "integration"}, default="matrix"
        Demodulation strategy. Matrix demodulation is the default because it is generally faster for trapezoid and
        Simpson rules, while producing results equivalent to explicit integration.
    n_spectra_per_cycle : int or None, default=None
        Number of spectra per cycle. If None, inferred from data shape.
    harmonic : int, default=1
        Demodulation harmonic index (k in sin(k*ω*τ + phi)).
    phi : array-like, default=np.arange(0.0, 360.0, 15.0)
        Phase angles for demodulation (in degrees).
    stimulus_delay : float, Quantity or str, default=0.0
        Time from the onset of the stimulation (e.g. the gas switch that starts
        the cycle) to the time of the first spectrum of the cycle, in the units
        of the time coordinate (a Quantity, or a string such as ``"4 s"``, is
        converted). Positive when the
        first spectrum is recorded after the switch. It sets the origin of the
        demodulation phase: ``phi`` and the returned phase lag are then counted
        from the stimulation and become independent of when acquisition
        started. Without a time coordinate, it is a fraction of the period.
        With a time coordinate without units (or dimensionless), it is a float
        or a dimensionless Quantity in the scale of that coordinate. A
        dimensionless Quantity is rejected when the time coordinate has time
        units. With other units, only the defaults are accepted (origin at the
        first spectrum). With the default 0, the origin is the first spectrum.
        Ignored for a single spectrum per cycle.
    spectrum_time_reference : {"start", "center", "end"}, default="center"
        Instant of the acquisition of each spectrum to which its time coordinate
        refers: start, middle or end of an acquisition window of one sampling
        interval ``dt``. The spectrum is assigned to the center of that window
        (shift of ``+dt/2``, ``0`` or ``-dt/2``). The default leaves the time
        coordinate unchanged.
    integration_rule : {"riemann", "trapezoid", "simpson"}, default="trapezoid"
        Integration rule for numerical integration weights.
        Samples describe one cycle without repeating its endpoint. The period is
        the sampled span plus the mean sampling interval (``n * dt`` on a
        regular grid). ``"riemann"``
        uses left-endpoint intervals; trapezoid and Simpson close the cycle
        with the first sample. Simpson requires an odd sample count >= 3.
    phase_unit : {"degrees", "radians"}, default="degrees"
        Unit for phase output.

    Notes
    -----
    - Requires phi to contain 0° and 90° for in_phase/quadrature extraction.
    - **Phase origin.** The demodulation uses
      ``τ_i = t_i - t_0 + stimulus_delay + δ(spectrum_time_reference)``,
      where ``t_0`` is the time of the first spectrum of the cycle and
      ``δ = +dt/2, 0, -dt/2`` for ``"start"``, ``"center"``, ``"end"``.
      ``dt = period / n`` is the mean sampling interval of the cycle, with
      ``period = (t_last - t_0)·n/(n - 1)`` (``n`` spectra per cycle), the
      same estimate as used for the integration weights. If the acquisition
      of a spectrum is shorter than ``dt`` (dead time between spectra), use
      ``"center"`` and include half the exposure time in ``stimulus_delay``.
      Shifting the origin by ``Δτ`` only rotates the result: amplitudes are
      unchanged and, for a positive ``Δτ``, every phase lag at harmonic k
      decreases by ``k·360·Δτ/period`` degrees (modulo 360). For example, a cycle whose first spectrum
      starts at the switch and whose time coordinate marks the start of each
      acquisition is placed at ``τ_0 = 0`` instead of ``dt/2`` with the
      defaults, a phase error of ``180·k/n`` degrees (6° for k = 1, n = 30).
    - All spectra of all cycles must be acquired at the same times relative to
      the onset of each stimulation; a delay that varies from cycle to cycle is
      not corrected and blurs the cycle average.
    - Averaging over the acquisition window also attenuates harmonic k by
      ``sin(π·k·dt/period) / (π·k·dt/period)``; this factor is not corrected.
    - Matrix demodulation is default and faster.
    - Integration demodulation uses explicit numerical integration with a configurable integration rule.
    - All rules use the actual time coordinate. Without one, samples are equally
      spaced at ``i/n``. The closing interval is estimated from the mean sample
      spacing; irregular sampling therefore requires this period assumption.
      A duplicated cycle endpoint must be removed before demodulation.
    - Riemann and trapezoid agree on regular grids and recover resolved
      sinusoidal harmonics exactly. Simpson is a quadrature approximation.
    - On regular grids, constant offsets (DC) cancel for resolved harmonics
      with Riemann and trapezoid. Simpson and irregular-grid quadrature can
      retain numerical integration error.

    **Math notation:**

    - T = transform matrix (shape: n_phi × n_spectra_per_cycle)
    - period = modulation period (from time coordinate)
    - ω = 2π / period  (angular frequency)
    - harmonic = k (demodulation harmonic index)

    **PSD equation (matrix method):**

        A_demodulated = T · A_averaged

    where A_averaged has shape (n_spectra_per_cycle, n_channels),
    averaged across all cycles.

    **PSD equation (integration method):**

        A_demodulated (φ, λ) = (2/period) ∫ A_averaged(t, λ) · sin(k·ω·t_rel + φ) dt

    where φ is the demodulation phase angle, λ is the channel,
    and t_rel is normalized relative time within one modulation period
    (t_rel = 0 at the first spectrum, t_rel = 1 one period later), shifted by
    ``(stimulus_delay + δ) / period``.

    Examples
    --------
    >>> import spectrochempy as scp
    >>> # Raw 2D input (120 spectra, 1000 channels)
    >>> X = scp.random(size=(120, 1000))
    >>> psd = scp.PSD(n_spectra_per_cycle=60, demodulation='matrix')
    >>> result = psd.transform(X)
    >>> result.in_phase
    >>> result.quadrature
    >>> result.amplitude
    >>> result.phase_lag

    Gas switch 4 s before the first spectrum of each cycle, time coordinate
    marking the start of each acquisition:

    >>> psd = scp.PSD(n_spectra_per_cycle=60, stimulus_delay=4.0,
    ...               spectrum_time_reference="start")
    """

    # ----------------------------------------------------------------------------------
    # Configuration parameters
    # ----------------------------------------------------------------------------------
    demodulation = tr.Enum(
        ["matrix", "integration"],
        default_value="matrix",
    ).tag(config=True)

    n_spectra_per_cycle = tr.Integer(
        allow_none=True,
        default_value=None,
        help="Number of spectra per cycle.",
    ).tag(config=True)

    harmonic = tr.Integer(
        default_value=1,
        help="Demodulation harmonic index.",
    ).tag(config=True)

    phi = tr.Union(
        (tr.List(), Array()),
        help="Phase angles for demodulation (in degrees).",
    ).tag(config=True)

    stimulus_delay = tr.Union(
        (tr.Float(), tr.Instance(numbers.Real), tr.Instance(Quantity), tr.Unicode()),
        default_value=0.0,
        help="Time from the stimulation onset to the first spectrum of the cycle.",
    ).tag(config=True)

    spectrum_time_reference = tr.Enum(
        ["start", "center", "end"],
        default_value="center",
        help="Instant of the acquisition window to which spectrum times refer.",
    ).tag(config=True)

    integration_rule = tr.Enum(
        ["riemann", "trapezoid", "simpson"],
        default_value="trapezoid",
    ).tag(config=True)

    phase_unit = tr.Enum(
        ["degrees", "radians"],
        default_value="degrees",
    ).tag(config=True)

    # ----------------------------------------------------------------------------------
    # Initialization
    # ----------------------------------------------------------------------------------
    def __init__(
        self,
        *,
        log_level=None,
        **kwargs,
    ):
        # Validate even values that compare equal to the numeric default (e.g. 0j).
        delay = kwargs.pop("stimulus_delay", tr.Undefined)
        super().__init__(log_level=log_level, **kwargs)
        if delay is not tr.Undefined:
            self.stimulus_delay = delay

    # ----------------------------------------------------------------------------------
    # Default trait values
    # ----------------------------------------------------------------------------------
    @tr.default("phi")
    def _default_phi(self):
        """Return a fresh array of default demodulation phase angles."""
        return np.arange(0.0, 360.0, 15.0)

    # ----------------------------------------------------------------------------------
    # Validation methods
    # ----------------------------------------------------------------------------------
    @tr.validate("harmonic")
    def _validate_harmonic(self, proposal):
        value = proposal.value
        if value <= 0:
            raise ValueError(f"harmonic must be positive. Got {value}.")
        return value

    @tr.validate("n_spectra_per_cycle")
    def _validate_n_spectra_per_cycle(self, proposal):
        value = proposal.value
        if value is not None and value <= 0:
            raise ValueError(f"n_spectra_per_cycle must be positive. Got {value}.")
        return value

    @tr.validate("stimulus_delay")
    def _validate_stimulus_delay(self, proposal):
        value = proposal.value
        if isinstance(value, str):  # e.g. "4 second"
            try:
                value = Quantity(value)
            except Exception as exc:
                raise ValueError(
                    f"stimulus_delay string must be a quantity. Got {value!r}."
                ) from exc
        if isinstance(value, Quantity):
            if np.ndim(value.magnitude) != 0:
                raise ValueError("stimulus_delay must be a scalar.")
            if np.iscomplexobj(value.magnitude):
                raise ValueError(f"stimulus_delay must be real. Got {value}.")
            if not (value.dimensionless or value.check("[time]")):
                raise ValueError(
                    f"stimulus_delay must be a time (or dimensionless). Got {value}."
                )
            magnitude = value.magnitude
        else:  # any real number, e.g. numpy.int64
            value = magnitude = float(value)
        if not np.isfinite(magnitude):
            raise ValueError(f"stimulus_delay must be finite. Got {value}.")
        return value

    @tr.validate("phi")
    def _validate_phi(self, proposal):
        value = proposal.value
        phi_array = np.asarray(value)
        if phi_array.ndim != 1:
            raise ValueError(
                f"phi must be 1-dimensional. Got {phi_array.ndim} dimensions."
            )
        return value

    # ----------------------------------------------------------------------------------
    # Helper methods
    # ----------------------------------------------------------------------------------
    def _get_phi(self):
        """Return phi values as a float numpy array."""
        return np.asarray(self.phi, dtype=float)

    # ----------------------------------------------------------------------------------
    # Private methods
    # ----------------------------------------------------------------------------------
    def _normalize_to_cycle_average(self, X):
        """
        Normalize input to the canonical 2D cycle-averaged modulation waveform.

        All supported input formats are reduced to a single cycle-averaged
        2D array ``A`` with shape ``(n_spectra_per_cycle, n_channels)``,
        which is the direct input to PSD demodulation.

        Input formats
        -------------
        - 3D grouped: ``(n_cycles, n_spectra_per_cycle, n_channels)``
        - 2D raw concatenated: ``(n_cycles * n_spectra_per_cycle, n_channels)``
          (requires ``n_spectra_per_cycle``)
        - 2D already averaged: ``(n_spectra_per_cycle, n_channels)``
          (when ``n_spectra_per_cycle`` is ``None``)

        Returns
        -------
        A : np.ndarray
            Cycle-averaged data with shape (n_spectra_per_cycle, n_channels).
        time_coord : Coord
            Time coordinate for the modulation axis.
        spectral_coord : Coord
            Spectral coordinate.
        n_spectra : int
            Number of spectra per cycle.
        n_channels : int
            Number of channels.
        """
        # Ensure X is NDDataset
        if not isinstance(X, NDDataset):
            X = NDDataset(X)

        ndim = X.ndim
        shape = X.shape
        n_spectra_per_cycle = self.n_spectra_per_cycle

        # Reject 1D and 4D+ input
        if ndim == 1:
            raise ValueError(
                f"1D input is not supported. Got shape {shape}. Use 2D or 3D input."
            )
        if ndim > 3:
            raise ValueError(
                f"{ndim}D input is not supported. Got shape {shape}. "
                "Use 2D or 3D input."
            )

        time_coord = None
        spectral_coord = None

        # Infer format from dimensionality and n_spectra_per_cycle
        if ndim == 3:
            # Grouped cycles: average over the cycle axis directly
            n_cycles, n_spectra, n_channels = shape
            A = np.mean(X.data, axis=0)

            if X.coordset is not None:
                dim_names = X.dims
                if len(dim_names) >= 3:
                    time_coord = X.coordset[dim_names[1]].copy()
                    spectral_coord = X.coordset[dim_names[2]].copy()

        elif ndim == 2:
            if n_spectra_per_cycle is None:
                # Already averaged / single cycle: return directly as 2D
                n_spectra, n_channels = shape
                A = X.data.copy()

                if X.coordset is not None:
                    dim_names = X.dims
                    if len(dim_names) >= 2:
                        time_coord = X.coordset[dim_names[0]].copy()
                        spectral_coord = X.coordset[dim_names[1]].copy()
            else:
                # Raw concatenated cycles: reshape, average, then flatten back
                if shape[0] % n_spectra_per_cycle != 0:
                    raise ValueError(
                        f"Input shape {shape} not divisible by n_spectra_per_cycle={n_spectra_per_cycle}. "
                        f"Expected first dimension to be N * {n_spectra_per_cycle}."
                    )
                n_cycles = shape[0] // n_spectra_per_cycle
                n_spectra = n_spectra_per_cycle
                n_channels = shape[1]
                data_3d = X.data.reshape(n_cycles, n_spectra_per_cycle, n_channels)
                A = np.mean(data_3d, axis=0)

                if X.coordset is not None:
                    dim_names = X.dims
                    if len(dim_names) >= 2:
                        # Raw concatenated: extract time coord from first dim
                        # and compute averaged relative time across cycles
                        full_time_coord = X.coordset[dim_names[0]]
                        full_time_data = np.asarray(full_time_coord.magnitude).reshape(
                            n_cycles, n_spectra_per_cycle
                        )
                        # Convert to relative time (subtract first time in each cycle)
                        times_rel = full_time_data - full_time_data[:, [0]]
                        # Average over cycles
                        ave_rel_times = np.mean(times_rel, axis=0)
                        # Create new time coordinate
                        time_coord = Coord(
                            ave_rel_times,
                            title=full_time_coord.title or "time",
                            units=full_time_coord.units,
                        )
                        spectral_coord = X.coordset[dim_names[1]].copy()

        # Create time coordinate if not available
        if time_coord is None:
            time_coord = Coord(
                np.arange(n_spectra) / n_spectra,
                title="time",
                units=None,
            )

        # Create spectral coordinate if not available
        if spectral_coord is None:
            spectral_coord = Coord(
                np.arange(n_channels),
                title="channel",
                units=None,
            )

        return A, time_coord, spectral_coord, n_spectra, n_channels

    def _cycle_grid(self, n, time_data):
        """Normalize endpoint-exclusive samples and append the cycle boundary."""
        time = np.asarray(time_data, dtype=float)
        if n == 1:
            return np.array([0.0, 1.0])
        steps = np.diff(time)
        if not np.all(np.isfinite(time)) or time.size != n:
            raise ValueError(
                "Time coordinate must contain one finite value per sample."
            )
        if not np.any(steps):
            raise ValueError(
                "Time coordinate has zero span (all values are identical)."
            )
        if np.any(steps <= 0):
            raise ValueError("Time coordinate must be strictly increasing.")
        period = (time[-1] - time[0]) * n / (n - 1)
        return np.append((time - time[0]) / period, 1.0)

    def _origin_shift(self, n, time_coord):
        """Return (stimulus_delay + δ) / period, the shift of the phase origin."""
        if n == 1:
            return 0.0
        time = np.asarray(time_coord.magnitude, dtype=float)
        period = (time[-1] - time[0]) * n / (n - 1)
        delay = self.stimulus_delay
        reference = self.spectrum_time_reference
        units = getattr(time_coord, "units", None)
        scale = "" if units is None else units  # unit of a dimensionless delay
        if units is not None and Quantity(1.0, units).dimensionless:
            units = None  # dimensionless coordinate (e.g. percent): no time units
        if units is not None and not Quantity(1.0, units).check("[time]"):
            if (isinstance(delay, Quantity) or delay != 0.0) or reference != "center":
                raise ValueError(
                    "stimulus_delay and spectrum_time_reference need a time "
                    f"coordinate; got units {units}."
                )
            return 0.0  # default: former behaviour, origin at the first spectrum
        if isinstance(delay, Quantity):
            if units is None:
                if not delay.dimensionless:
                    raise ValueError(
                        "stimulus_delay is a time Quantity but the time coordinate "
                        "has no units; give stimulus_delay as a float."
                    )
                delay = delay.to(scale).magnitude
            elif delay.dimensionless:
                raise ValueError(
                    "stimulus_delay is dimensionless but the time coordinate has "
                    f"units ({units}); give it as a time Quantity or a float in "
                    "these units."
                )
            else:
                delay = delay.to(units).magnitude
        delta = {"start": 0.5, "center": 0.0, "end": -0.5}[reference] / n
        return math.remainder(float(delay), period) / period + delta

    def _compute_T(self, n_spectra, time_coord):
        """Compute coefficients over a complete, periodically closed cycle."""
        n = n_spectra
        phi = self._get_phi()
        t = self._cycle_grid(n, time_coord.magnitude)
        h = np.diff(t)
        rule = self.integration_rule
        w = np.zeros(n + 1)
        if rule == "riemann":
            w[:-1] = h
        elif rule == "trapezoid":
            w[:-1] += h / 2
            w[1:] += h / 2
        else:
            if n < 3 or n % 2 == 0:
                raise ValueError(
                    f"Simpson's rule requires an odd number of points >= 3. Got n={n}. "
                    "Use an odd n_spectra_per_cycle >= 3 or choose a different integration rule."
                )
            for i in range(0, n - 2, 2):
                h0, h1 = h[i : i + 2]
                hsum = h0 + h1
                w[i] += hsum / 6 * (2 - h1 / h0)
                w[i + 1] += hsum**3 / (6 * h0 * h1)
                w[i + 2] += hsum / 6 * (2 - h0 / h1)
            h0, h1 = h[-2:]
            w[-1] += (2 * h1**2 + 3 * h0 * h1) / (6 * (h0 + h1))
            w[-2] += (h1**2 + 3 * h0 * h1) / (6 * h0)
            w[-3] -= h1**3 / (6 * h0 * (h0 + h1))
        w[0] += w[-1]
        shift = self._origin_shift(n, time_coord)
        angles = 2 * np.pi * self.harmonic * (t[:-1] + shift) + np.radians(phi[:, None])
        T = NDDataset(2 * w[:-1] * np.sin(angles), dims=["y", "x"])
        T.set_coordset(
            y=Coord(phi, title="demodulation phase angle", units="degrees"),
            x=time_coord.copy(),
        )
        T.title = "Demodulation coefficients"
        T.history = "Computed PSD demodulation coefficients"
        return T

    def _compute_psd_matrix(self, A, T_data):
        """
        Compute PSD using matrix method on cycle-averaged 2D data.

        Parameters
        ----------
        A : np.ndarray
            Cycle-averaged data with shape (n_spectra, n_channels).
        T_data : np.ndarray
            Transform matrix with shape (n_phi, n_spectra).

        Returns
        -------
        np.ndarray
            PSD result with shape (n_phi, n_channels).
        """
        # A shape: (n_spectra, n_channels)
        # T shape: (n_phi, n_spectra)
        # Result: (n_phi, n_channels)
        return np.dot(T_data, A)

    def _compute_psd_integration(self, A, n_spectra, time_coord):
        """Integrate the periodically closed waveform over one complete cycle."""
        t = self._cycle_grid(n_spectra, time_coord.magnitude)
        phi = np.radians(self._get_phi())
        shift = self._origin_shift(n_spectra, time_coord)
        angles = 2 * np.pi * self.harmonic * (t + shift) + phi[:, None]
        closed = np.concatenate((A, A[:1]), axis=0)
        integrand = closed[None, :, :] * np.sin(angles)[:, :, None]
        if self.integration_rule == "riemann":
            return 2 * np.sum(integrand[:, :-1] * np.diff(t)[None, :, None], axis=1)
        if self.integration_rule == "simpson":
            if n_spectra < 3 or n_spectra % 2 == 0:
                raise ValueError(
                    "Simpson's rule requires an odd number of points >= 3. "
                    f"Got n={n_spectra}."
                )
            return 2 * simpson(integrand, x=t, axis=1)
        return 2 * np.trapezoid(integrand, x=t, axis=1)

    def _extract_components(self, prs, phi):
        """
        Extract in_phase, quadrature, amplitude, and phase from prs.

        Parameters
        ----------
        prs : NDDataset
            Phase-resolved spectra with shape (n_phi, n_channels).
        phi : np.ndarray
            Phase angles.

        Returns
        -------
        tuple
            (in_phase, quadrature, amplitude, phase_lag) as NDDatasets.
        """
        # Find indices for 0° and 90° (with tolerance for floating point)
        idx_0 = np.where(np.isclose(phi, 0.0))[0]
        idx_90 = np.where(np.isclose(phi, 90.0))[0]

        if len(idx_0) == 0:
            raise ValueError(
                f"phi must contain 0° for in_phase extraction. phi values: {phi}"
            )
        if len(idx_90) == 0:
            raise ValueError(
                f"phi must contain 90° for quadrature extraction. phi values: {phi}"
            )

        idx_0 = idx_0[0]
        idx_90 = idx_90[0]

        # psd shape: (n_phi, n_channels)
        in_phase_data = prs.data[idx_0, :]
        quadrature_data = prs.data[idx_90, :]

        x_coord = prs.coordset["x"].copy()

        # Create NDDatasets
        in_phase = NDDataset(in_phase_data)
        in_phase.dims = ["x"]
        in_phase.set_coordset(x=x_coord)
        in_phase.units = prs.units
        in_phase.title = "In-phase spectrum (0°)"
        in_phase.history = "Extracted PSD in-phase spectrum"

        quadrature = NDDataset(quadrature_data)
        quadrature.dims = ["x"]
        quadrature.set_coordset(x=x_coord)
        quadrature.units = prs.units
        quadrature.title = "Quadrature spectrum (90°)"
        quadrature.history = "Extracted PSD quadrature spectrum"

        # Compute amplitude
        amplitude_data = np.sqrt(in_phase.data**2 + quadrature.data**2)
        amplitude = NDDataset(amplitude_data)
        amplitude.dims = in_phase.dims
        amplitude.set_coordset(**in_phase.coordset)
        amplitude.units = in_phase.units
        amplitude.title = "PSD Amplitude"
        amplitude.history = "Computed PSD amplitude"

        # Compute phase lag using np.arctan2
        phase_lag_data = np.arctan2(quadrature.data, in_phase.data)

        if self.phase_unit == "degrees":
            phase_lag_data = np.degrees(phase_lag_data)
            phase_lag_data = np.mod(phase_lag_data, 360.0)
            phase_lag_units = "degree"
        else:
            phase_lag_data = np.mod(phase_lag_data, 2.0 * np.pi)
            phase_lag_units = "radian"

        phase_lag = NDDataset(phase_lag_data)
        phase_lag.dims = in_phase.dims
        phase_lag.set_coordset(**in_phase.coordset)
        phase_lag.units = phase_lag_units
        phase_lag.title = "Phase lag"
        phase_lag.history = f"Computed PSD phase lag in {self.phase_unit}"

        return in_phase, quadrature, amplitude, phase_lag

    # ----------------------------------------------------------------------------------
    # Public methods
    # ----------------------------------------------------------------------------------
    def transform(self, X):
        """
        Apply the PSD transform to data X.

        All inputs are internally normalized into a single cycle-averaged
        2D modulation waveform ``A(t, ν)`` before demodulation.

        This is a pure computation that does not mutate internal state.
        Repeated calls are independent and thread-safe.

        Parameters
        ----------
        X : NDDataset or array-like
            Input data for PSD.

        Returns
        -------
        PSDResult
            Container with prs, in_phase, quadrature, amplitude, phase, and T.
        """
        # Normalize input to the canonical 2D cycle-averaged modulation waveform
        (
            A,
            time_coord,
            spectral_coord,
            n_spectra,
            n_channels,
        ) = self._normalize_to_cycle_average(X)

        # Compute PSD
        if self.demodulation == "matrix":
            T_matrix = self._compute_T(n_spectra, time_coord)
            T_data = T_matrix.data
            psd_data = self._compute_psd_matrix(A, T_data)
        else:
            T_matrix = None
            psd_data = self._compute_psd_integration(A, n_spectra, time_coord)

        # Create NDDataset for psd
        # Shape: (n_phi, n_channels)
        psd = NDDataset(psd_data, dims=["y", "x"])
        y_coord = Coord(
            self._get_phi(), title=r"demodulation phase angle", units="degrees"
        )
        if spectral_coord is not None:
            x_coord = spectral_coord.copy()
        else:
            x_coord = Coord(
                np.arange(n_channels),
                title="channel",
                units=None,
            )
        psd.set_coordset(y=y_coord, x=x_coord)

        psd.units = X.units if hasattr(X, "units") else None
        psd.title = X.title if hasattr(X, "title") else "data"
        psd.history = f"Computed PSD using {self.demodulation} demodulation"

        # Extract in_phase (phi=0°), quadrature (phi=90°), amplitude, phase lag
        in_phase, quadrature, amplitude, phase_lag = self._extract_components(
            psd, self._get_phi()
        )

        return PSDResult(
            prs=psd,
            in_phase=in_phase,
            quadrature=quadrature,
            amplitude=amplitude,
            phase_lag=phase_lag,
            T=T_matrix,
        )

    def __call__(self, X):
        """Shorthand for ``self.transform(X)``."""
        return self.transform(X)

    def inverse_transform(self, X_transform=None, **kwargs):
        """
        Inverse transform is not supported for PSD.

        Raises
        ------
        NotImplementedError
            Always raised as PRS is not invertible.
        """
        raise NotImplementedError(
            "PRS is not invertible. inverse_transform() is not supported."
        )
