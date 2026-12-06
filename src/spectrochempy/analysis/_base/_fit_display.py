"""HTML presentation of existing Optimize result values; no fitting operations."""

from collections.abc import Mapping
from html import escape

import numpy as np

_REASONS = {
    "active_bounds": "At or near parameter bounds; the unconstrained local covariance is excluded.",
    "rank_deficient": "The retained Jacobian does not identify every free parameter independently.",
    "not_converged": "The solver did not report convergence.",
    "missing_jacobian": "No retained Jacobian is available for this uncertainty estimate.",
    "invalid_jacobian": "The retained Jacobian is incompatible with the required covariance calculation.",
    "insufficient_degrees_of_freedom": "No free parameters or insufficient residual degrees of freedom.",
    "no_free_parameters": "There are no independently fitted parameters.",
    "numeric_range": "The qualified numerical range does not support this uncertainty calculation.",
    "singular_transform": "The parameter-coordinate transformation is locally singular.",
    "profiled_amplitudes": "Amplitudes were projected; covariance is unavailable under this fitting contract.",
    "source_outside_bank": "The source covariance is outside the qualified linked-propagation bank.",
    "unsupported_relation": "Local uncertainty propagation is not qualified for this relation.",
    "nonregular_relation": "The relation is not regular for the qualified local uncertainty approximation.",
}


def _text(value):
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        if value != 0 and (abs(value) < 1e-4 or abs(value) >= 1e6):
            return np.format_float_scientific(
                value, precision=8, unique=False, trim="-"
            )
        return np.format_float_positional(
            value, precision=8, unique=False, fractional=False, trim="-"
        )
    if isinstance(value, np.ndarray):
        return np.array2string(value, precision=8, threshold=12, edgeitems=2)
    text = str(value)
    return text if len(text) <= 500 else text[:500] + "…"


def _unit_text(unit):
    return "not declared" if unit is None else format(unit, "~") or "dimensionless"


def _table(title, headers, rows):
    def cell(value, tag, role="col"):
        scope = f' scope="{role}"' if tag == "th" else ""
        return (
            f'<{tag}{scope} style="padding:0.25em 0.6em; text-align:left; '
            f'vertical-align:top">{escape(_text(value))}</{tag}>'
        )

    return (
        '<div style="overflow-x:auto"><table style="border-collapse:collapse">'
        f"<caption>{escape(title)}</caption><thead><tr>"
        + "".join(cell(h, "th") for h in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join(
                cell(v, "th" if i == 0 else "td", "row") for i, v in enumerate(row)
            )
            + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def _details(title, body):
    return f"<details><summary>{escape(title)}</summary>{body}</details>"


def _free_names(result):
    return tuple(
        result.__dict__.get(
            "_display_free_names", result.outputs.get("parameter_names", ())
        )
    )


def _error(result, indices):
    errors = result.stderr
    if errors is None or not indices:
        return None
    values = np.asarray(errors).reshape(-1)
    if max(indices) >= values.size:
        return None
    return values[indices[0]] if len(indices) == 1 else values[list(indices)]


def _parameter_rows(result):
    snapshot = result.__dict__.get("_parameter_snapshot")
    if snapshot is not None:
        return [
            (
                name,
                p.value,
                _unit_text(p.unit),
                p.kind,
                p.stderr,
                p.uncertainty_status,
                p.source_reason,
            )
            for name, p in snapshot.params.items()
        ]
    legacy = result.__dict__.get("_display_legacy_parameters")
    if legacy is not None:
        rows = []
        for name, value, kind, indices in legacy:
            error = _error(result, indices)
            status = (
                ("available" if error is not None else "unavailable")
                if kind == "free"
                else kind
            )
            reason = (
                result.diagnostics.get("covariance_reason", "not provided")
                if kind == "free" and error is None
                else "historical linked errors are not propagated"
                if kind == "linked"
                else None
            )
            rows.append((name, value, "not declared", kind, error, status, reason))
        return rows
    names = _free_names(result)
    units = dict(zip(names, result.outputs.get("parameter_units", ()), strict=False))
    values = result.outputs.get("fitted_parameters")
    if values is None:
        vector = result.__dict__.get("_parameter_values")
        values = {} if vector is None else dict(zip(names, vector, strict=False))
    rows = []
    for name, value in values.items():
        unit = units.get(name)
        if hasattr(value, "magnitude") and hasattr(value, "units"):
            unit, value = value.units, value.magnitude
        kind = "free" if name in names else "fixed"
        error = _error(result, (names.index(name),)) if kind == "free" else None
        status = (
            "available"
            if error is not None
            else "unavailable"
            if kind == "free"
            else "fixed"
        )
        reason = (
            result.diagnostics.get("covariance_reason", "not provided")
            if kind == "free" and error is None
            else None
        )
        rows.append((name, value, _unit_text(unit), kind, error, status, reason))
    return rows


class _FittedPeaks(list):
    """Resolved peak configuration with a notebook table and ordinary list behavior."""

    def __init__(self, peaks=(), *, intensity_unit=None, axis_units=None):
        super().__init__(peaks)
        self._intensity_unit = intensity_unit
        self._axis_units = dict(axis_units or {})

    def _repr_html_(self):
        from spectrochempy.analysis.curvefitting._profile_models import _BUILTINS
        from spectrochempy.core.units import ur

        rows = []

        def add(index, axis, model, name, value, unit=None):
            if hasattr(value, "magnitude") and hasattr(value, "units"):
                unit, value = value.units, value.magnitude
            rows.append((index, axis, model, name, value, _unit_text(unit)))

        for index, peak in enumerate(self):
            if not isinstance(peak, Mapping):
                add(index, None, None, None, peak)
                continue
            for key, value in peak.items():
                if key != "axes" or not isinstance(value, Mapping):
                    add(
                        index,
                        None,
                        None,
                        key,
                        value,
                        self._intensity_unit if key == "height" else None,
                    )
                    continue
                for dim, axis in value.items():
                    if not isinstance(axis, Mapping):
                        add(index, dim, None, None, axis)
                        continue
                    model = axis.get("model")
                    native = isinstance(model, str) and model in _BUILTINS
                    if callable(model):
                        model = getattr(model, "__name__", type(model).__name__)
                    parameters = axis.get("parameters", axis)
                    if not isinstance(parameters, Mapping):
                        add(index, dim, model, "parameters", parameters)
                        continue
                    for name, parameter in parameters.items():
                        if name != "model":
                            unit = (
                                (
                                    ur.dimensionless
                                    if name == "ratio"
                                    else self._axis_units.get(dim)
                                )
                                if native
                                else None
                            )
                            add(index, dim, model, name, parameter, unit)
        return (
            '<div class="scp-output"><details class="scp-fit-result" open>'
            "<summary>Fitted peaks</summary>"
            + _table(
                "Resolved peak values",
                ("Peak", "Axis", "Profile", "Parameter", "Value", "Unit"),
                rows,
            )
            + '<p class="scp-fit-note">Values follow the resolved peak configuration; '
            "native profiles use the fitted dataset and coordinate units. "
            "Uncertainty is available separately in the full fit result.</p>"
            + "</details></div>"
        )


def _fit_result_html(result):
    diagnostics = result.diagnostics
    summary = [
        ("Method", result.parameters.get("method", "not provided")),
        ("Solver success", diagnostics.get("success", "not provided")),
        (
            "Physical stationarity",
            diagnostics.get("physical_stationarity_status", "not provided"),
        ),
    ]
    for label, key in (
        ("Optimization performed", "optimization_performed"),
        ("Solver message", "message"),
        ("Stationarity reason", "physical_stationarity_reason"),
        ("Observations", "n_observations"),
        ("Free parameters", "n_varying_parameters"),
        ("Degrees of freedom", "degrees_of_freedom"),
        ("RSS", "rss"),
        ("RMSE", "rmse"),
        ("R²", "r_squared"),
    ):
        if key in diagnostics:
            summary.append((label, diagnostics[key]))
    summary.append(
        (
            "Covariance",
            "available"
            if result.covariance is not None
            else diagnostics.get("covariance_reason") or "not provided",
        )
    )
    body = _table("Fit summary", ("Quantity", "Value"), summary)
    rows = _parameter_rows(result)
    if rows:
        body += _table(
            "Fitted parameters",
            (
                "Parameter",
                "Value",
                "Unit",
                "Kind",
                "Standard error",
                "Uncertainty status",
                "Reason",
            ),
            rows,
        )
    else:
        body += "<p>No named fitted parameters are available in this result.</p>"
    reasons = dict.fromkeys(
        str(reason) for row in rows for reason in row[-2:] if reason is not None
    )
    reasons[str(diagnostics.get("covariance_reason"))] = None
    notes = [(reason, _REASONS[reason]) for reason in reasons if reason in _REASONS]
    limitations = (
        '<p class="scp-fit-note">— means unavailable or not applicable, never zero uncertainty. '
        "Solver success does not establish physical stationarity or identifiability. "
        "Linked errors, when qualified, are local first-order approximations; "
        "confidence intervals and joint matrices remain free-only.</p>"
    )
    if notes:
        limitations += _table("Uncertainty notes", ("Reason", "Explanation"), notes)
    body += _details("Interpretation and limitations", limitations)
    if "peaks" in result.outputs:
        body += '<p class="scp-fit-note">Resolved peak values: result.peaks.</p>'
    amplitudes = result.outputs.get("amplitudes")
    if amplitudes:
        body += _table(
            "Projected amplitudes",
            ("Component", "Value", "Unit", "Status"),
            [
                (
                    name,
                    value,
                    "dimensionless",
                    "projected; no independent standard error",
                )
                for name, value in amplitudes.items()
            ],
        )
    names = _free_names(result)
    uncertainty = _table(
        "Existing free-parameter uncertainty",
        ("Quantity", "Value"),
        [
            ("Parameter order", names or "not provided"),
            ("Covariance reason", diagnostics.get("covariance_reason")),
            ("Covariance", result.covariance),
            ("Standard errors", result.stderr),
            ("Configured confidence level", result.confidence_level),
            ("Confidence intervals (free only)", result.confidence_intervals),
        ],
    )
    uncertainty += '<p class="scp-fit-note">Array previews may be abbreviated; inspect the result properties for all entries. NaN marks undefined matrix entries. Covariance entries use products of the free-parameter magnitude units, where declared.</p>'
    correlation = result.correlation
    if correlation is not None:
        matrix = np.asarray(correlation)
        if (
            matrix.ndim == 2
            and matrix.shape == (len(names), len(names))
            and len(names) <= 12
        ):
            uncertainty += _table(
                "Free-parameter correlations",
                ("Parameter", *names),
                [(name, *row) for name, row in zip(names, matrix, strict=True)],
            )
        else:
            uncertainty += _table(
                "Free-parameter correlations",
                ("Quantity", "Value"),
                [("Correlation", matrix)],
            )
            uncertainty += '<p class="scp-fit-note">Large or unnamed matrices are abbreviated; inspect result.correlation for all entries.</p>'
    body += _details("Uncertainty and correlations", uncertainty)
    body += _details(
        "Diagnostics", _table("Fit diagnostics", ("Name", "Value"), diagnostics.items())
    )
    outputs = []
    for name, value in result.outputs.items():
        shape = getattr(value, "shape", None)
        description = (
            f"{type(value).__name__}, shape={shape}"
            if shape is not None
            else type(value).__name__
        )
        outputs.append((name, description))
    body += _details(
        "Outputs",
        _table("Available outputs", ("Name", "Description"), outputs)
        + '<p class="scp-fit-note">Datasets: result.fitted, result.components, result.residuals.</p>',
    )
    body += _details(
        "Initial configuration",
        _table(
            "Estimator configuration (not fitted estimates)",
            ("Name", "Value"),
            result.parameters.items(),
        )
        + '<p class="scp-fit-note">Complete configuration: result.parameters.</p>',
    )
    return (
        '<div class="scp-output"><details class="scp-fit-result" open><summary>FitResult — Optimize</summary>'
        + body
        + "</details></div>"
    )
