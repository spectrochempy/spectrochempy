"""Evaluation of fitted pipelines with preserved state and target identity."""

import copy
import pickle
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.utils.exceptions import NotFittedError
from spectrochempy.utils.exceptions import SpectroChemPyError


def _data(single=False):
    t = np.linspace(-2, 2, 14)
    values = np.column_stack(
        [t, t**2, np.sin(t), np.cos(t), t**3, np.sin(2 * t), np.cos(2 * t), t**4, t**5]
    )
    samples = scp.Coord(np.arange(100, 114), labels=[f"s{i}" for i in range(14)])
    X = scp.NDDataset(
        values,
        coordset=[samples, scp.Coord.linspace(1000, 1016, 9, units="nm")],
        units="absorbance",
        name="spectra",
    )
    target_values = np.column_stack(
        [2 + t + 0.2 * np.sin(t), 1 + t**2 - 0.3 * np.cos(t)]
    )
    y = scp.NDDataset(
        target_values,
        coordset=[samples.copy(), scp.Coord([10, 20], labels=["a", "b"])],
        units="mmol/L",
        name="observed",
        title="response",
    )
    y.meta.method = "synthetic"
    if single:
        y = y[:, 0].squeeze()
    return X, y


def _fitted(single=False, spectral=False):
    X, y = _data(single)
    steps = []
    if spectral:
        steps.extend(
            [
                ("region", scp.SpectralWindowTransformer(1002, 1014)),
                ("sg", scp.SavGolTransformer(size=5, order=2, deriv=1)),
            ]
        )
    steps.extend(
        [
            ("scale", scp.AutoscaleTransformer(dim="y")),
            ("pls", scp.PLSRegression(n_components=2, scale=False)),
        ]
    )
    pipeline = scp.Pipeline(steps).fit(X[:10], y[:10])
    return pipeline, X[10:], y[10:]


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("spectral", [False, True])
def test_evaluate_matches_manual_errors_preserves_geometry_and_state(single, spectral):
    pipeline, X, y = _fitted(single, spectral)
    expected = copy.deepcopy(pipeline).predict(X)
    before = pickle.dumps(pipeline)
    fitted_steps = pipeline.fitted_steps_
    result = pipeline.evaluate(X, y, metrics=("rmsep", "r2", "bias", "mae"))
    assert isinstance(result, scp.RegressionEvaluationResult)
    assert pickle.dumps(pipeline) == before
    assert pipeline.fitted_steps_ is fitted_steps
    np.testing.assert_allclose(result.predictions.data, expected.data)
    errors = expected.data - y.data
    assert result.observed.coordset == y.coordset
    assert result.predictions.coordset == y.coordset
    assert result.residuals.coordset == y.coordset
    assert result.observed.dims == result.predictions.dims == y.dims
    assert result.predictions.units == result.residuals.units == y.units
    np.testing.assert_allclose(result.residuals.data, -errors)
    np.testing.assert_allclose(
        result.metric("rmsep").values.data, np.sqrt(np.mean(errors**2, axis=0))
    )
    np.testing.assert_allclose(
        result.metric("bias").values.data, np.mean(errors, axis=0)
    )
    np.testing.assert_allclose(
        result.metric("mae").values.data, np.mean(np.abs(errors), axis=0)
    )
    expected_r2 = 1 - np.sum(errors**2, axis=0) / np.sum(
        (y.data - y.data.mean(axis=0)) ** 2, axis=0
    )
    np.testing.assert_allclose(result.metric("r2").values.data, expected_r2)
    assert result.metric("rmsep").values.units == y.units
    assert result.metric("r2").values.units is None
    assert result.n_valid.data.tolist() == (4 if single else [4, 4])
    assert result.undefined_metrics == ()
    if not single:
        assert result.metric("rmsep").values.x == y.x
    assert not hasattr(result, "folds")
    assert not hasattr(result, "oof_predictions")


def test_evaluate_never_fits_and_predicts_on_isolated_model(monkeypatch):
    pipeline, X, y = _fitted()
    original_predict = scp.PLSRegression._predict
    seen = []

    def forbidden(*args, **kwargs):
        raise AssertionError("Evaluation must not fit an estimator")

    def predict(self, *args, **kwargs):
        seen.append(self)
        return original_predict(self, *args, **kwargs)

    monkeypatch.setattr(scp.Pipeline, "fit", forbidden)
    monkeypatch.setattr(scp.PLSRegression, "fit", forbidden)
    monkeypatch.setattr(scp.AutoscaleTransformer, "fit", forbidden)
    monkeypatch.setattr(scp.PLSRegression, "_predict", predict)
    pipeline.evaluate(X, y)
    assert len(seen) == 1
    assert seen[0] is not pipeline.fitted_named_steps_["pls"]


def test_result_is_frozen_but_owns_independent_mutable_datasets():
    pipeline, X, y = _fitted()
    result = pipeline.evaluate(X, y)
    with pytest.raises(FrozenInstanceError):
        result.sample_dim = "x"
    with pytest.raises(FrozenInstanceError):
        result.metric("rmsep").name = "other"
    for member in (result.observed, result.predictions, result.residuals):
        assert not np.shares_memory(member._data, y._data)
        assert not np.shares_memory(member._data, X._data)
    before_y = y.copy()
    before_predicted = result.predictions.copy()
    result.observed.data[:] = -50
    result.observed.y = scp.Coord.arange(4)
    result.metric("rmsep").values.data[:] = -100
    np.testing.assert_array_equal(y.data, before_y.data)
    assert y.coordset == before_y.coordset
    np.testing.assert_array_equal(result.predictions.data, before_predicted.data)
    with pytest.raises(KeyError):
        result.metric("bias")
    with pytest.raises(SpectroChemPyError, match="cannot be constructed"):
        scp.RegressionEvaluationResult()


def test_configuration_describes_fitted_steps_instead_of_edited_templates():
    pipeline, X, y = _fitted()
    pipeline.named_steps["pls"].set_params(n_components=1)
    result = pipeline.evaluate(X, y)
    assert result.estimator.steps[-1].parameters["n_components"] == 2
    with pytest.raises(TypeError):
        result.estimator.steps[-1].parameters["n_components"] = 4


@pytest.mark.parametrize("x_transposed", [False, True])
@pytest.mark.parametrize("y_transposed", [False, True])
def test_transposed_inputs_are_restored_to_original_target_geometry(
    x_transposed, y_transposed
):
    pipeline, X, y = _fitted()
    expected = pipeline.evaluate(X, y)
    result = pipeline.evaluate(X.T if x_transposed else X, y.T if y_transposed else y)
    actual = result.predictions.T if y_transposed else result.predictions
    np.testing.assert_allclose(actual.data, expected.predictions.data)
    np.testing.assert_allclose(
        result.metric("rmsep").values.data, expected.metric("rmsep").values.data
    )
    assert result.x_sample_axis == int(x_transposed)
    assert result.y_sample_axis == int(y_transposed)
    assert result.predictions.dims == (y.T.dims if y_transposed else y.dims)


def test_compatible_observed_target_units_are_used_in_outputs():
    pipeline, X, y = _fitted()
    expected = pipeline.evaluate(X, y)
    converted = y.to("mol/L")
    result = pipeline.evaluate(X, converted)
    np.testing.assert_allclose(
        result.predictions.data, expected.predictions.to("mol/L").data
    )
    np.testing.assert_allclose(
        result.metric("rmsep").values.data, expected.metric("rmsep").values.data / 1000
    )
    assert result.metric("rmsep").values.units == converted.units
    assert result.predictions.units == converted.units


def test_rejects_misaligned_observations_and_targets_at_full_precision():
    pipeline, X, y = _fitted()
    # Fine spacing retains a small raw shift that the display rounding hides.
    samples = scp.Coord(1000 + np.arange(4) * 0.0001, labels=y.y.labels)
    X.y = samples.copy()
    y.y = samples.copy()
    for dim in ("y", "x"):
        changed = y.copy()
        coordinate = changed.coord(dim)
        setattr(
            changed, dim, scp.Coord(coordinate._data + 1e-6, labels=coordinate.labels)
        )
        with pytest.raises(SpectroChemPyError, match="coordinate"):
            pipeline.evaluate(X, changed)
    with pytest.raises(SpectroChemPyError, match="observations"):
        pipeline.evaluate(X, y[:3])
    changed = y[:, ::-1]
    with pytest.raises(SpectroChemPyError, match="coordinate"):
        pipeline.evaluate(X, changed)


@pytest.mark.parametrize(
    "invalid", ["target-mask", "target-nan", "X-nan", "varying-mask"]
)
def test_rejects_invalid_inputs_before_prediction(monkeypatch, invalid):
    pipeline, X, y = _fitted()
    if invalid == "target-mask":
        mask = np.zeros(y.shape, dtype=bool)
        mask[0, 0] = True
        y = scp.NDDataset(y.data, mask=mask, coordset=y.coordset, units=y.units)
    elif invalid == "target-nan":
        y.data[0, 0] = np.nan
    elif invalid == "X-nan":
        X.data[0, 0] = np.nan
    else:
        mask = np.zeros(X.shape, dtype=bool)
        mask[0, 0] = True
        X = scp.NDDataset(X.data, mask=mask, coordset=X.coordset, units=X.units)

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid inputs must fail before prediction")

    monkeypatch.setattr(scp.PLSRegression, "predict", forbidden)
    with pytest.raises(SpectroChemPyError):
        pipeline.evaluate(X, y)


@pytest.mark.parametrize("kind", ["nan", "inf", "mask"])
def test_invalid_prediction_is_retained_and_only_invalidates_its_target(
    monkeypatch, kind
):
    pipeline, X, y = _fitted()
    expected = y.copy()
    if kind == "mask":
        mask = np.zeros(y.shape, dtype=bool)
        mask[0, 0] = True
        expected = scp.NDDataset(y.data, mask=mask, coordset=y.coordset, units=y.units)
    else:
        expected.data[0, 0] = np.nan if kind == "nan" else np.inf
    monkeypatch.setattr(scp.PLSRegression, "predict", lambda *a, **k: expected.copy())
    result = pipeline.evaluate(X, y, metrics=("rmsep", "r2", "bias", "mae"))
    np.testing.assert_array_equal(result.n_valid.data, [3, 4])
    for metric in result.metrics:
        assert metric.defined == (False, True)
        assert metric.reasons == ("invalid_prediction", None)
        assert np.isnan(metric.values.data[0])
    assert result.predictions.shape == y.shape
    assert len(result.undefined_metrics) == 4
    assert all(record.target_index == 0 for record in result.undefined_metrics)
    if kind == "mask":
        assert result.predictions.mask[0, 0]
        assert result.residuals.mask[0, 0]
    else:
        assert not np.isfinite(result.predictions.data[0, 0])


@pytest.mark.parametrize("single", [False, True])
def test_r2_undefined_reasons_for_one_observation_and_constant_target(single):
    pipeline, X, y = _fitted(single)
    n_targets = 1 if single else 2
    one = pipeline.evaluate(X[:1], y[:1])
    assert one.metric("rmsep").defined == (True,) * n_targets
    assert one.metric("r2").reasons == ("insufficient_valid_pairs",) * n_targets
    if single:
        y.data[:] = 4
    else:
        y.data[:, 0] = 4
    result = pipeline.evaluate(X, y)
    expected = (
        ("zero_observed_variance",) if single else ("zero_observed_variance", None)
    )
    assert result.metric("r2").reasons == expected


@pytest.mark.parametrize(
    "names",
    [None, "rmsep", {"rmsep"}, {}, [], [1], ["rmsep", "rmsep"], ["rmse"], ["rmsecv"]],
)
def test_metric_selection_validation(names):
    pipeline, X, y = _fitted()
    with pytest.raises(SpectroChemPyError):
        pipeline.evaluate(X, y, metrics=names)


def test_ordered_metric_generator_and_existing_evaluate_step_name_remain_valid():
    X, y = _data()
    pipeline = scp.Pipeline(
        [
            ("evaluate", scp.CenterTransformer()),
            ("pls", scp.PLSRegression(n_components=2)),
        ]
    ).fit(X[:10], y[:10])
    result = pipeline.evaluate(
        X[10:], y[10:], metrics=(name for name in ("mae", "rmsep"))
    )
    assert [metric.name for metric in result.metrics] == ["mae", "rmsep"]


def test_not_fitted_and_unsupported_terminals_fail_explicitly():
    X, y = _data()
    pipeline = scp.Pipeline([("pls", scp.PLSRegression())])
    with pytest.raises(NotFittedError):
        pipeline.evaluate(X, y)
    pipeline = scp.Pipeline([("center", scp.CenterTransformer())]).fit(X)
    with pytest.raises(SpectroChemPyError, match="ending in PLSRegression"):
        pipeline.evaluate(X, y)


def test_prediction_failure_keeps_original_fitted_state(monkeypatch):
    pipeline, X, y = _fitted()
    before = pickle.dumps(pipeline)

    def fail(*args, **kwargs):
        raise RuntimeError("prediction failed")

    monkeypatch.setattr(scp.PLSRegression, "predict", fail)
    with pytest.raises(SpectroChemPyError, match="pls") as error:
        pipeline.evaluate(X, y)
    assert isinstance(error.value.__cause__, RuntimeError)
    assert pickle.dumps(pipeline) == before


@pytest.mark.parametrize(
    "missing_X, missing_y", [(True, False), (False, True), (True, True)]
)
def test_missing_observation_coordinate_allows_positional_alignment(
    missing_X, missing_y
):
    pipeline, X, y = _fitted()
    expected = pipeline.evaluate(X, y)
    if missing_X:
        X.set_coordset(x=X.x.copy())
    if missing_y:
        y.set_coordset(x=y.x.copy())
    result = pipeline.evaluate(X, y)
    np.testing.assert_allclose(result.predictions.data, expected.predictions.data)
    assert result.predictions.coordset == y.coordset


def test_observation_coordinate_units_can_be_physically_equivalent():
    pipeline, X, y = _fitted()
    X.y = scp.Coord(np.arange(4), units="s")
    y.y = scp.Coord(np.arange(4) * 1000, units="ms")
    result = pipeline.evaluate(X, y)
    assert result.predictions.y == y.y


def test_nondefault_sample_dimension():
    original_X, original_y = _data()
    X = scp.NDDataset(
        original_X.data,
        dims=["z", "x"],
        coordset=[original_X.y.copy(), original_X.x.copy()],
        units=original_X.units,
    )
    y = scp.NDDataset(
        original_y.data,
        dims=["z", "x"],
        coordset=[original_y.y.copy(), original_y.x.copy()],
        units=original_y.units,
    )
    pipeline = scp.Pipeline([("pls", scp.PLSRegression(n_components=2))])
    pipeline.fit(X[:10], y[:10])
    result = pipeline.evaluate(X[10:].T, y[10:], sample_dim="z")
    assert result.sample_dim == "z"
    assert result.x_sample_axis == 1
    assert result.y_sample_axis == 0
    assert result.predictions.z == y[10:].z


def test_shared_feature_mask_is_accepted():
    X, y = _data()
    mask = np.zeros(X.shape, dtype=bool)
    mask[:, 2] = True
    X = scp.NDDataset(X.data, mask=mask, coordset=X.coordset, units=X.units)
    pipeline = scp.Pipeline([("pls", scp.PLSRegression(n_components=2))])
    pipeline.fit(X[:10], y[:10])
    result = pipeline.evaluate(X[10:], y[10:])
    assert result.metric("rmsep").defined == (True, True)
    np.testing.assert_array_equal(result.n_valid.data, [4, 4])


def test_copy_failure_is_explicit_and_preserves_original():
    pipeline, X, y = _fitted()
    before = pickle.dumps(pipeline)

    class CannotCopy:
        def __deepcopy__(self, memo):
            raise RuntimeError("cannot copy fitted object")

    pipeline._uncopyable = CannotCopy()
    with pytest.raises(SpectroChemPyError, match="Cannot isolate") as error:
        pipeline.evaluate(X, y)
    assert isinstance(error.value.__cause__, RuntimeError)
    del pipeline._uncopyable
    assert pickle.dumps(pipeline) == before


def test_plain_pls_rejects_reordered_features_and_changed_signal_units():
    X, y = _data()
    pipeline = scp.Pipeline([("pls", scp.PLSRegression(n_components=2))])
    pipeline.fit(X[:10], y[:10])
    with pytest.raises(SpectroChemPyError, match="Predictor feature"):
        pipeline.evaluate(X[10:, ::-1], y[10:])
    changed = X[10:].copy()
    changed.units = None
    changed.units = "V"
    with pytest.raises(SpectroChemPyError, match="signal units"):
        pipeline.evaluate(changed, y[10:])
