"""Scoped comparisons of smoothing trials against an optional reference."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.core.units import Quantity
from spectrochempy.processing.filter.filter import Filter
from spectrochempy.utils._html import _table
from spectrochempy.utils._html import _text

__all__ = ["compare_smoothing", "SmoothingComparison"]

_LABELS = {
    "rmse": "RMSE versus reference",
    "baseline_rms": "Baseline residual RMS",
    "edge_rms": "Edge residual RMS",
    "position_error": "Max |Δposition|",
    "height_error": "Max |Δheight|",
    "fwhm_error": "Max |ΔFWHM|",
}
_NUMERIC_ERRORS = (FloatingPointError, OverflowError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class _SmoothingTrial:
    label: str
    spectrum: NDDataset | None
    parameters: dict
    metrics: dict
    reasons: dict

    def _row(self):
        missing = sum(value is None for value in self.metrics.values())
        return {
            "method": self.label,
            "parameters": deepcopy(self.parameters),
            "effective_parameters": deepcopy(
                self.spectrum.history_entries[-1]["parameters"]
            )
            if self.spectrum is not None and self.parameters
            else {},
            **deepcopy(self.metrics),
            "status": "unavailable"
            if missing == len(self.metrics)
            else "partial"
            if missing
            else "available",
            "reasons": deepcopy(self.reasons),
        }


class _SmoothingRow(dict):
    def _repr_html_(self):
        return _comparison_html([self])


def _display_rows(rows):
    metrics = [key for key in _LABELS if any(key in row for row in rows)]
    headers = ["Method", "Settings", *(_LABELS[key] for key in metrics)]
    show_reasons = any(row["reasons"] for row in rows)
    if show_reasons:
        headers.append("Unavailable metrics")
    values = []
    for row in rows:
        settings = ", ".join(
            f"{key}={_text(value)}"
            for key, value in row["effective_parameters"].items()
            if key not in ("dimension", "axis")
        )
        cells = [
            row["method"],
            settings
            or (
                "Unfiltered"
                if row["method"] == "Raw"
                else str(row["parameters"].get("method", "Unavailable"))
            ),
            *(
                f"{_text(row[key].magnitude)} {row[key].units:~P}"
                if hasattr(row.get(key), "magnitude")
                else _text(row.get(key))
                for key in metrics
            ),
        ]
        if show_reasons:
            cells.append(
                "; ".join(
                    f"{_LABELS.get(key, key)}: {value}"
                    for key, value in row["reasons"].items()
                )
            )
        values.append(cells)
    return headers, values


def _comparison_html(rows):
    headers, values = _display_rows(rows)
    return (
        '<div class="scp-output">'
        + _table("Smoothing comparison", headers, values)
        + "</div>"
    )


@dataclass(frozen=True)
class SmoothingComparison:
    """
    Ordered smoothing trials, exact metrics and native notebook display.

    ``trials`` retains every produced spectrum and its configuration. ``rows``
    and ``to_dict()`` return detached metric records. Selection retains trials
    without rerunning filters. Spectra and the optional reference are owned
    copies; displaying a comparison does not change them.
    """

    trials: tuple
    reference: NDDataset | None
    _history: tuple

    def __iter__(self):
        return iter(self.trials)

    def __len__(self):
        return len(self.trials)

    @property
    def rows(self):
        """Return detached dictionaries with individual notebook display."""
        return [_SmoothingRow(row) for row in self.to_dict()]

    @property
    def history_entries(self):
        """Return detached source, reference and comparison provenance."""
        return deepcopy(list(self._history))

    def to_dict(self):
        """Export settings, precise unit-bearing metrics and availability codes."""
        return [trial._row() for trial in self.trials]

    def select(self, label):
        """Select an exact method label without recomputing its trial."""
        selected = tuple(trial for trial in self.trials if trial.label == label)
        if not selected:
            raise KeyError(label)
        return type(self)(selected, self.reference, self._history)

    def _repr_html_(self):
        return _comparison_html(self.to_dict())

    def __repr__(self):
        headers, values = _display_rows(self.to_dict())
        return (
            "Smoothing comparison\n"
            + " | ".join(headers)
            + "\n"
            + "\n".join(" | ".join(_text(cell) for cell in row) for row in values)
        )


def _axis(dataset):
    if not isinstance(dataset, NDDataset) or dataset.ndim != 1:
        raise ValueError("Expected a real one-dimensional NDDataset")
    if np.iscomplexobj(dataset.data):
        raise ValueError("Expected a real spectrum")
    coord = dataset.coord(dataset.dims[0])
    if coord is None or coord.is_empty:
        raise ValueError("Expected physical coordinates for the comparison")
    if coord.is_masked:
        raise ValueError("Comparison coordinates must be unmasked")
    if np.iscomplexobj(coord._data):
        raise ValueError("Comparison coordinates must be real")
    axis = np.asarray(coord._data, dtype=float)
    if not np.isfinite(axis).all() or not (
        np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0)
    ):
        raise ValueError("Coordinates must be finite and strictly monotonic")
    return axis, coord.units


def _magnitude(value, unit):
    if hasattr(value, "units"):
        if unit is None:
            raise ValueError("Unit-bearing bounds require declared coordinate units")
        value = value.to(unit).magnitude
    if np.ndim(value) or isinstance(value, (bool, np.bool_)) or not np.isfinite(value):
        raise ValueError("Region bounds must be finite real scalars")
    return float(value)


def _regions(regions, axis, unit):
    if regions is None:
        return None
    selected = []
    for bounds in regions:
        if len(bounds) != 2:
            raise ValueError("Each region requires two physical bounds")
        lo, hi = sorted(_magnitude(value, unit) for value in bounds)
        if lo == hi or lo < axis.min() or hi > axis.max():
            raise ValueError(
                "Region bounds must be distinct and inside the coordinate range"
            )
        selected.append((axis >= lo) & (axis <= hi))
    if not selected:
        raise ValueError("Supply at least one region or None")
    return selected


def _rms(residual, selected):
    invalid = np.broadcast_to(np.asarray(residual.mask, dtype=bool), residual.shape)
    valid = selected & ~invalid
    if np.any(valid & ~np.isfinite(residual.data)):
        return None, "Non-finite jointly unmasked samples"
    if not valid.any():
        return None, "No finite jointly unmasked samples"
    sample = residual.copy()
    sample.mask = ~valid
    try:
        with np.errstate(over="raise", invalid="raise"):
            value = sample.rms()
    except _NUMERIC_ERRORS:
        return None, "Outside numeric range"
    magnitude = value.magnitude if hasattr(value, "magnitude") else value
    if not np.isfinite(magnitude):
        return None, "Outside numeric range"
    return Quantity(
        float(magnitude), residual.units
    ) if residual.units is not None else float(magnitude), None


def _peak(spectrum, selected):
    indices = np.flatnonzero(selected)
    if not indices.size:
        return None
    window = spectrum[int(indices[0]) : int(indices[-1]) + 1]
    valid = ~np.broadcast_to(np.asarray(window.mask, dtype=bool), window.shape)
    if np.any(valid & ~np.isfinite(window.data)):
        return None
    if not valid.any():
        return None
    index = int(np.argmax(np.where(valid, window.data, -np.inf)))
    return window.characterize_peaks_1d([index]).rows[0]


def compare_smoothing(
    spectrum,
    filters,
    *,
    reference=None,
    baseline_regions=None,
    edge_regions=None,
    peak_regions=None,
):
    """
    Compare explicitly configured smoothers on one physical 1D grid.

    Parameters
    ----------
    spectrum : NDDataset
        Real source spectrum, unchanged by the comparison.
    filters : mapping of str to Filter
        Unique method labels and existing filter configurations. ``Raw`` is
        reserved for the unfiltered control, included first. Derivatives and
        notch rejection are outside this smoothing comparison.
    reference : NDDataset, optional
        Known reference on exactly the same physical grid. Compatible signal
        and coordinate units are converted on copies, without resampling.
    baseline_regions, edge_regions, peak_regions : sequence of pairs, optional
        Explicit physical coordinate bounds. Baseline and edge metrics are RMS
        residuals over the union of their windows. Peak errors are maximum
        absolute position, sampled-height and apparent FWHM differences between
        window maxima, measured by ``characterize_peaks_1d``. A missing width
        in any window makes the aggregate width error unavailable.

    Returns
    -------
    SmoothingComparison
        All trial spectra, configurations and metric availability. No reference
        means no error metric, rather than a score inferred from the source.

    Notes
    -----
    RMSE uses finite jointly unmasked samples with equal sample weight, not a
    coordinate integral. Filter mask and boundary rules are unchanged. Invalid
    configuration or Filter validation errors propagate. Floating-point and
    linear-algebra failures retain an unavailable trial. No best trial, peak
    window, baseline correction or extra normalization is chosen automatically.
    """
    axis, unit = _axis(spectrum)
    if not isinstance(filters, Mapping) or not filters:
        raise ValueError(
            "filters must be a nonempty mapping of labels to Filter objects"
        )
    configurations = []
    for label, model in filters.items():
        if (
            not isinstance(label, str)
            or not label
            or label == "Raw"
            or not isinstance(model, Filter)
        ):
            raise ValueError(
                "Use nonempty labels other than Raw and existing Filter objects"
            )
        if model.deriv or model.method == "notch":
            raise ValueError(
                "Supply smoothing filters, not derivatives or notch rejection"
            )
        parameters = {
            key: deepcopy(getattr(model, key))
            for key in model.traits(config=True)
            if key != "log_level"
        }
        configurations.append((label, parameters))
    windows = {
        "baseline_rms": _regions(baseline_regions, axis, unit),
        "edge_rms": _regions(edge_regions, axis, unit),
        "peaks": _regions(peak_regions, axis, unit),
    }
    saved_reference = None
    if reference is not None:
        ref_axis, ref_unit = _axis(reference)
        if (unit is None) != (ref_unit is None):
            raise ValueError(
                "Reference and source coordinate units must both be declared or unknown"
            )
        if unit is not None:
            ref_axis = Quantity(ref_axis, ref_unit).to(unit).magnitude
        if not np.array_equal(ref_axis, axis):
            raise ValueError(
                "Reference coordinates must match the source without interpolation"
            )
        if (spectrum.units is None) != (reference.units is None):
            raise ValueError(
                "Reference and source signal units must both be declared or unknown"
            )
        saved_reference = reference.copy()
        if spectrum.units is not None:
            saved_reference = saved_reference.to(spectrum.units)
        saved_reference.dims = spectrum.dims
        saved_reference.set_coordset(
            **{spectrum.dims[0]: spectrum.coord(spectrum.dims[0]).copy()}
        )
    metrics = [
        "rmse",
        *(key for key in ("baseline_rms", "edge_rms") if windows[key] is not None),
    ]
    if windows["peaks"] is not None:
        metrics.extend(("position_error", "height_error", "fwhm_error"))
    trials = []
    for label, parameters in [("Raw", {}), *configurations]:
        values, reasons = dict.fromkeys(metrics), {}
        try:
            output = (
                spectrum.copy()
                if label == "Raw"
                else Filter(**parameters).transform(spectrum.copy())
            )
        except _NUMERIC_ERRORS as error:
            output = None
            reasons = dict.fromkeys(metrics, f"Numerical filtering failure: {error}")
        if output is not None and saved_reference is None:
            reasons = dict.fromkeys(metrics, "Reference not supplied")
        elif output is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                residual = output - saved_reference
            for key in metrics:
                if key not in ("rmse", "baseline_rms", "edge_rms"):
                    continue
                selected = (
                    np.ones(axis.size, dtype=bool)
                    if key == "rmse"
                    else np.logical_or.reduce(windows[key])
                )
                values[key], reason = _rms(residual, selected)
                if reason:
                    reasons[key] = reason
            if windows["peaks"] is not None:
                pairs = [
                    (_peak(output, window), _peak(saved_reference, window))
                    for window in windows["peaks"]
                ]
                for key, field in (
                    ("position_error", "position"),
                    ("height_error", "sample_height"),
                    ("fwhm_error", "fwhm"),
                ):
                    errors = []
                    for actual, expected in pairs:
                        if (
                            actual is None
                            or expected is None
                            or actual[field] is None
                            or expected[field] is None
                        ):
                            reasons[key] = (
                                "No measurable maximum"
                                if field != "fwhm"
                                else "Half-height width unavailable in at least one window"
                            )
                            break
                        try:
                            with np.errstate(over="raise", invalid="raise"):
                                error = abs(actual[field] - expected[field])
                            magnitude = (
                                error.magnitude
                                if hasattr(error, "magnitude")
                                else error
                            )
                            if not np.isfinite(magnitude):
                                raise FloatingPointError
                        except _NUMERIC_ERRORS:
                            reasons[
                                key
                            ] = "Outside numeric range in at least one window"
                            break
                        errors.append(error)
                    else:
                        values[key] = max(errors)
        trials.append(_SmoothingTrial(label, output, parameters, values, reasons))
    history = [{"source": "spectrum", "history": spectrum.history_entries}]
    if reference is not None:
        history.append({"source": "reference", "history": reference.history_entries})
    history.append(
        {
            "operation": "compare_smoothing",
            "parameters": {
                "filters": deepcopy(configurations),
                "baseline_regions": deepcopy(baseline_regions),
                "edge_regions": deepcopy(edge_regions),
                "peak_regions": deepcopy(peak_regions),
            },
            "metrics": "Equal-sample residual RMS; maximum absolute errors of window maxima; apparent sampled FWHM",
        }
    )
    return SmoothingComparison(tuple(trials), saved_reference, tuple(history))
