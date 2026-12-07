# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Structured evaluation of an already fitted predictive Pipeline."""

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import fields
from types import MappingProxyType

import numpy as np

from spectrochempy.analysis._cross_validation import _compute_regression_metrics
from spectrochempy.analysis._cross_validation import _coordinate_for_dimension
from spectrochempy.analysis._cross_validation import _EstimatorConfiguration
from spectrochempy.analysis._cross_validation import _ordered_values_equal
from spectrochempy.analysis._cross_validation import _orient_observations_as_rows
from spectrochempy.analysis._cross_validation import _PipelineStepConfiguration
from spectrochempy.analysis._cross_validation import _qualified_class_name
from spectrochempy.analysis._cross_validation import _resolve_sample_geometry
from spectrochempy.analysis._cross_validation import _restore_prediction_geometry
from spectrochempy.analysis._cross_validation import _snapshot_parameters
from spectrochempy.analysis._cross_validation import _TargetGeometry
from spectrochempy.analysis._cross_validation import _undefined_metric_records
from spectrochempy.analysis._cross_validation import _validate_coordinate_alignment
from spectrochempy.analysis._cross_validation import (
    _validate_cross_validation_input_values,
)
from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.utils.exceptions import SpectroChemPyError

__all__ = ["RegressionEvaluationResult"]


@dataclass(frozen=True)
class _EvaluationMetric:
    """One per-target evaluation metric with explicit validity information."""

    name: str
    values: NDDataset
    defined: tuple[bool, ...]
    reasons: tuple[str | None, ...]


@dataclass(frozen=True, init=False)
class RegressionEvaluationResult:
    """
    Isolated regression evaluation returned by :meth:`Pipeline.evaluate`.

    This frozen record groups one evaluation of an already fitted model. Its
    datasets remain mutable, but share no storage with inputs or model state.
    It contains no fitted estimator, folds, persistence or replay contract.
    Direct construction is unsupported; use a fitted Pipeline's ``evaluate``.

    Attributes
    ----------
    observed, predictions, residuals : NDDataset
        Target datasets in the supplied y geometry, coordinates and units.
        Residuals are observed minus predicted. Invalid predictions are retained.
    metrics : tuple
        Frozen metric records in caller order, exposing ``name``, ``values``,
        ``defined`` and ``reasons``. Prefer :meth:`metric` for lookup. Values
        are per target; no unnamed aggregate across targets is computed.
    n_valid : NDDataset
        Finite, unmasked observed/predicted pair counts per target. An invalid
        prediction makes the affected target's metrics undefined; these counts
        do not authorize silently excluding invalid observations from metrics.
    undefined_metrics : tuple
        Explicit records exposing ``scope``, ``metric``, ``target_index`` and
        ``reason`` when a requested metric is undefined.
    sample_dim : str
        Observation dimension name shared by X and y.
    x_sample_axis, y_sample_axis : int
        Original observation-axis positions in X and y.
    estimator : object
        Non-executable configuration snapshot of the fitted pipeline steps,
        exposing ``class_name``, ``parameters`` and ordered ``steps``. It
        describes the fitted configuration, even if caller-owned templates
        were edited after fitting. It is not a provenance or replay record.
    """

    observed: NDDataset
    predictions: NDDataset
    residuals: NDDataset
    metrics: tuple[_EvaluationMetric, ...]
    n_valid: NDDataset
    undefined_metrics: tuple
    sample_dim: str
    x_sample_axis: int
    y_sample_axis: int
    estimator: object

    def __init__(self):
        raise SpectroChemPyError(
            "RegressionEvaluationResult cannot be constructed directly; "
            "use Pipeline.evaluate()."
        )

    def _repr_html_(self):
        from spectrochempy.analysis._validation_display import _validation_result_html

        return _validation_result_html(self, cross_validation=False)

    def metric(self, name):
        """
        Return a requested metric by name.

        Parameters
        ----------
        name : {"rmsep", "r2", "bias", "mae"}
            Metric selected in the original evaluation call.

        Returns
        -------
        object
            Frozen record with ``name``, per-target ``values`` as NDDataset,
            boolean ``defined`` flags and matching ``reasons``. Error metrics
            carry observed-target units; R² is unitless. Bias is predicted
            minus observed.

        Raises
        ------
        KeyError
            If the name was not requested.
        """
        for metric in self.metrics:
            if metric.name == name:
                return metric
        raise KeyError(name)


def _resolve_evaluation_metrics(metrics):
    if metrics is None or isinstance(metrics, str | bytes | Mapping | set | frozenset):
        raise SpectroChemPyError(
            "metrics must be a non-empty ordered iterable of names."
        )
    try:
        names = tuple(metrics)
    except TypeError as exc:
        raise SpectroChemPyError(
            "metrics must be a non-empty ordered iterable of names."
        ) from exc
    if not names or not all(isinstance(name, str) for name in names):
        raise SpectroChemPyError(
            "Select at least one evaluation metric by string name."
        )
    if len(set(names)) != len(names):
        raise SpectroChemPyError("Evaluation metric names must not be repeated.")
    for name in names:
        if name not in ("rmsep", "r2", "bias", "mae"):
            raise SpectroChemPyError(
                f"Unsupported evaluation metric {name!r}; use 'rmsep', 'r2', "
                "'bias' or 'mae'."
            )
    return names


def _validate_evaluation_coordinates(left, right, *, context, allow_missing):
    """Supplement common alignment checks with full-precision identity checks."""
    _validate_coordinate_alignment(
        left, right, context=context, allow_missing=allow_missing
    )
    for coordinate in (left, right):
        if coordinate is not None and coordinate.is_masked:
            raise SpectroChemPyError(f"{context} coordinates must not be masked.")
    if left is None or right is None:
        return
    if not allow_missing and left.is_labeled != right.is_labeled:
        raise SpectroChemPyError(f"{context} coordinate labels must match.")
    if left.has_data and right.has_data:
        converted = left.units != right.units
        # Coord.data rounds for display. Identity must use stored precision.
        values = right.to(left.units, inplace=False)._data if converted else right._data
        if not _ordered_values_equal(left._data, values, converted=converted):
            raise SpectroChemPyError(
                f"{context} full-precision coordinate values or ordering do not match."
            )


def _fitted_configuration(pipeline):
    return _EstimatorConfiguration(
        class_name=_qualified_class_name(pipeline),
        parameters=MappingProxyType({}),
        steps=tuple(
            _PipelineStepConfiguration(
                name=name,
                class_name=_qualified_class_name(step),
                parameters=_snapshot_parameters(step),
            )
            for name, step in pipeline.fitted_steps_
        ),
    )


def _evaluation_predictors(X, y, geometry):
    row_X = _orient_observations_as_rows(X, geometry.x_sample_axis)
    sample_dim = geometry.sample_dim
    if _coordinate_for_dimension(row_X, sample_dim) is None:
        # Alignment is positional in this case. Give prediction's metadata
        # assembly the known target identity, or an explicitly empty coordinate.
        observed_coordinate = _coordinate_for_dimension(y, sample_dim)
        coordinates = {}
        for dim in row_X.dims:
            if dim == sample_dim:
                coordinate = observed_coordinate
            else:
                try:
                    coordinate = None if row_X.coordset is None else row_X.coordset[dim]
                except KeyError:
                    coordinate = None
            coordinates[dim] = Coord() if coordinate is None else coordinate.copy()
        row_X.set_coordset(**coordinates)
    return row_X


def _evaluation_prediction(pipeline, row_X):
    current = pipeline._transform_intermediates(row_X, operation="evaluate")
    if current.ndim != 2 or current.shape[0] != row_X.shape[0]:
        raise SpectroChemPyError("Preprocessing must preserve evaluation observations.")
    if current.dims[0] != row_X.dims[0]:
        raise SpectroChemPyError(
            "Preprocessing must preserve the observation dimension."
        )
    _validate_evaluation_coordinates(
        _coordinate_for_dimension(row_X, row_X.dims[0]),
        _coordinate_for_dimension(current, current.dims[0]),
        context="Preprocessed observation",
        allow_missing=False,
    )
    name, final = pipeline.fitted_steps_[-1]
    source = final._X_source_metadata
    if source is None:
        raise SpectroChemPyError(
            "Evaluation requires a PLS model fitted on NDDataset inputs."
        )
    if current.shape[1] != source.shape[1] or current.dims[1] != source.dims[1]:
        raise SpectroChemPyError(
            "Predictor feature layout must match the fitted PLS input."
        )
    if current.units != source.units:
        raise SpectroChemPyError(
            "Predictor signal units must match the fitted PLS input."
        )
    _validate_evaluation_coordinates(
        _coordinate_for_dimension(source, source.dims[1]),
        _coordinate_for_dimension(current, current.dims[1]),
        context="Predictor feature",
        allow_missing=False,
    )
    try:
        return final.predict(current)
    except Exception as exc:
        raise pipeline._step_error(
            "evaluate", name, len(pipeline.fitted_steps_) - 1, final, exc
        ) from exc


def _evaluate_pipeline(pipeline, X, y, *, sample_dim, metrics):
    names = _resolve_evaluation_metrics(metrics)
    if (
        _qualified_class_name(pipeline) != "spectrochempy.analysis.pipeline.Pipeline"
        or _qualified_class_name(pipeline.fitted_steps_[-1][1])
        != "spectrochempy.analysis.crossdecomposition.pls.PLSRegression"
    ):
        raise SpectroChemPyError(
            "Pipeline.evaluate supports only an exact Pipeline ending in PLSRegression."
        )
    geometry = _resolve_sample_geometry(X, y, sample_dim=sample_dim)
    if geometry.n_observations == 0:
        raise SpectroChemPyError("Evaluation requires at least one observation.")
    _validate_cross_validation_input_values(X, y, geometry)
    if np.iscomplexobj(X.masked_data) or np.iscomplexobj(y.masked_data):
        raise SpectroChemPyError(
            "Evaluation requires real predictor and target values."
        )
    _validate_evaluation_coordinates(
        _coordinate_for_dimension(X, sample_dim),
        _coordinate_for_dimension(y, sample_dim),
        context="Observation",
        allow_missing=True,
    )

    try:
        fitted_copy = copy.deepcopy(pipeline)
    except Exception as exc:
        raise SpectroChemPyError(
            "Cannot isolate fitted Pipeline for evaluation."
        ) from exc
    configuration = _fitted_configuration(fitted_copy)
    row_X = _evaluation_predictors(X, y, geometry)
    prediction = _evaluation_prediction(fitted_copy, row_X)
    if not isinstance(prediction, NDDataset):
        raise SpectroChemPyError("Evaluation predictions must be an NDDataset.")
    if np.iscomplexobj(prediction.masked_data):
        raise SpectroChemPyError("Evaluation predictions must be real.")
    row_y = _orient_observations_as_rows(y, geometry.y_sample_axis)
    if prediction.dims == row_y.dims and prediction.shape == row_y.shape:
        for dim in row_y.dims:
            _validate_evaluation_coordinates(
                _coordinate_for_dimension(row_y, dim),
                _coordinate_for_dimension(prediction, dim),
                context=f"Prediction {dim!r}",
                allow_missing=dim == sample_dim,
            )
    prediction = _restore_prediction_geometry(
        prediction,
        _TargetGeometry(
            template=y.copy(), sample_dim=sample_dim, sample_axis=geometry.y_sample_axis
        ),
    )
    observed = y.copy()
    computed = _compute_regression_metrics(
        observed,
        prediction,
        sample_dim=sample_dim,
        metrics=tuple("rmse" if name == "rmsep" else name for name in names),
    )
    metric_records = []
    for name, metric in zip(names, computed.metrics, strict=True):
        metric.values.title = name
        metric_records.append(
            _EvaluationMetric(name, metric.values, metric.defined, metric.reasons)
        )
    values = {
        "observed": observed,
        "predictions": prediction,
        "residuals": computed.residuals,
        "metrics": tuple(metric_records),
        "n_valid": computed.n_valid,
        "undefined_metrics": tuple(
            _undefined_metric_records(metric_records, scope="evaluation")
        ),
        "sample_dim": sample_dim,
        "x_sample_axis": geometry.x_sample_axis,
        "y_sample_axis": geometry.y_sample_axis,
        "estimator": configuration,
    }
    result = object.__new__(RegressionEvaluationResult)
    for field in fields(RegressionEvaluationResult):
        object.__setattr__(result, field.name, values[field.name])
    return result
