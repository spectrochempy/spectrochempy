"""HTML presentation of retained validation results without model operations."""

from collections.abc import Mapping
from html import escape

import numpy as np

from spectrochempy.analysis._base._fit_display import _details
from spectrochempy.analysis._base._fit_display import _table
from spectrochempy.analysis._base._fit_display import _text


def _unit(dataset, *, dimensionless=False):
    if dataset.units is None:
        return "dimensionless" if dimensionless else "not specified"
    return format(dataset.units, "~") or "dimensionless"


def _targets(counts):
    values = np.asarray(counts.data).reshape(-1)
    coordinate = (
        None
        if counts.ndim == 0 or counts.coordset is None
        else counts.coordset[counts.dims[0]]
    )
    targets = []
    for index in range(values.size):
        identity = str(index)
        if coordinate is not None:
            if coordinate.is_labeled:
                identity += " — " + _text(coordinate.labels[index])
            if coordinate.has_data:
                identity += (
                    " (" + _text(coordinate.data[index]) + " " + _unit(coordinate) + ")"
                )
        targets.append(identity)
    return targets, values


def _metric_table(metrics, counts, title):
    targets, valid = _targets(counts)
    rows = []
    for metric in metrics:
        values = np.asarray(metric.values.data).reshape(-1)
        for index, target in enumerate(targets):
            rows.append(
                (
                    target,
                    metric.name,
                    values[index] if metric.defined[index] else "undefined",
                    _unit(metric.values, dimensionless=metric.name == "r2"),
                    metric.defined[index],
                    metric.reasons[index],
                    valid[index],
                )
            )
    return _table(
        title,
        ("Target", "Metric", "Value", "Unit", "Defined", "Reason", "n_valid"),
        rows,
    )


def _preview(value, depth=0):
    if isinstance(value, np.ndarray):
        return f"array, shape={value.shape}, dtype={value.dtype}"
    if depth >= 3 and isinstance(value, (Mapping, tuple, list)):
        return f"{type(value).__name__} ({len(value)} entries)"
    if isinstance(value, Mapping):
        entries = [
            f"{_text(key)}: {_preview(item, depth + 1)}"
            for key, item in list(value.items())[:8]
        ]
        return "{" + ", ".join(entries) + (", …" if len(value) > 8 else "") + "}"
    if isinstance(value, (tuple, list)):
        return (
            "["
            + ", ".join(_preview(item, depth + 1) for item in value[:8])
            + (", …" if len(value) > 8 else "")
            + "]"
        )
    return _text(value)


def _configuration(configuration, title):
    body = _table(
        title,
        ("Name", "Value"),
        [
            ("Class", configuration.class_name),
            *[
                (name, _preview(value))
                for name, value in configuration.parameters.items()
            ],
        ],
    )
    for step in getattr(configuration, "steps", ()):
        body += _details(str(step.name), _configuration(step, "Step configuration"))
    return body


def _dataset_rows(result, prediction_name):
    return [
        (
            name,
            dataset.name,
            dataset.title,
            dataset.shape,
            tuple(dataset.dims),
            _unit(dataset),
        )
        for name in ("observed", prediction_name, "residuals")
        for dataset in (getattr(result, name),)
    ]


def _validation_result_html(result, *, cross_validation):
    prediction_name = "oof_predictions" if cross_validation else "predictions"
    metrics = result.global_metrics if cross_validation else result.metrics
    counts = result.n_valid
    summary = [
        ("Estimator", result.estimator.class_name),
        ("Observations", result.observed.shape[result.y_sample_axis]),
        ("Targets", counts.size),
        ("Sample dimension", result.sample_dim),
    ]
    if cross_validation:
        summary.extend(
            [
                ("Splitter", result.splitter.class_name),
                ("Folds", result.n_splits),
                ("Warnings", len(result.warnings)),
            ]
        )
    summary.append(("Undefined metric records", len(result.undefined_metrics)))
    body = _table(
        "Validation summary" if cross_validation else "Evaluation summary",
        ("Quantity", "Value"),
        summary,
    )
    body += _metric_table(
        metrics,
        counts,
        "Global OOF metrics" if cross_validation else "Evaluation metrics",
    )
    body += _details(
        "Datasets",
        _table(
            "Retained datasets",
            ("Role", "Name", "Title", "Shape", "Dimensions", "Unit"),
            _dataset_rows(result, prediction_name),
        ),
    )
    geometry = [
        ("X sample axis", result.x_sample_axis),
        ("y sample axis", result.y_sample_axis),
    ]
    if cross_validation:
        folds = ""
        for fold in result.folds:
            folds += _details(
                f"Fold {fold.fold_index} — train: {fold.train_positions.size}, validation: {fold.validation_positions.size}",
                _table(
                    "Observation positions (abbreviated)",
                    ("Subset", "Positions"),
                    [
                        ("Train", fold.train_positions),
                        ("Validation", fold.validation_positions),
                    ],
                )
                + _metric_table(fold.metrics, fold.n_valid, "Fold metrics"),
            )
        body += _details("Folds and positions", folds)
        geometry.append(
            (
                "Retained fold estimators",
                0 if result.fold_estimators is None else len(result.fold_estimators),
            )
        )
        if result.groups is not None:
            geometry.append(("Groups", result.groups.n_groups))
    body += _details(
        "Geometry and retained state",
        _table("Geometry", ("Quantity", "Value"), geometry),
    )
    if result.undefined_metrics:
        body += _details(
            "Undefined metrics",
            _table(
                "Undefined metric records",
                ("Scope", "Fold", "Target index", "Metric", "Reason"),
                [
                    (
                        record.scope,
                        record.fold_index,
                        record.target_index,
                        record.metric,
                        record.reason,
                    )
                    for record in result.undefined_metrics
                ],
            ),
        )
    if cross_validation and result.warnings:
        body += _details(
            "Warnings",
            _table(
                "Validation warnings",
                ("Message",),
                [(message,) for message in result.warnings],
            ),
        )
    configuration = _configuration(result.estimator, "Estimator configuration")
    if cross_validation:
        configuration += _configuration(result.splitter, "Splitter configuration")
    configuration += "<p>Non-executable configuration snapshot.</p>"
    body += _details("Configuration", configuration)
    interpretation = "<p>Metrics are per target; undefined values are not zero. Residuals are observed minus predicted; bias is predicted minus observed. Dataset and position previews may be abbreviated; inspect the result members for complete values.</p>"
    if cross_validation:
        interpretation += "<p>Global OOF metrics use all out-of-fold predictions, not an average of fold metrics.</p>"
        interpretation += _table(
            "Operation description",
            ("Name", "Value"),
            [
                ("Operation", result.operation.operation),
                ("Note", result.operation.note),
            ],
        )
    body += _details("Interpretation", interpretation)
    return (
        '<div class="scp-output"><details class="scp-validation-result" style="font-size:10pt" open><summary>'
        + escape(type(result).__name__)
        + "</summary>"
        + body
        + "</details></div>"
    )
