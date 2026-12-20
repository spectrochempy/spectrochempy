# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

"""Tests for the coefficient and intercept outputs of LSTSQ and NNLS."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import Event

import numpy as np
import pytest
from numpy.testing import assert_allclose

import spectrochempy as scp

C_TRUE = np.array([[1.0, 0.5], [0.2, 0.8], [0.6, 0.6]])
OFFSETS = np.array([0.1, 0.2, 0.3])


@pytest.fixture()
def pure_and_mixtures():
    x = scp.Coord.linspace(1480.0, 1430.0, 101, title="wavenumbers", units="cm^-1")
    pure = [
        scp.gaussian(x, pos=p, width=8.0, normalized=False).data
        for p in (1452.0, 1458.0)
    ]
    S = scp.NDDataset(
        pure, coordset=[scp.Coord([0.0, 1.0], title="component"), x], title="S"
    )
    Y = scp.NDDataset(
        C_TRUE @ S.data,
        coordset=[scp.Coord([0.0, 1.0, 2.0], title="sample"), x],
        title="Y",
    )
    return S, Y


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
def test_coef_multi_target_with_coordinates(model, pure_and_mixtures):
    S, Y = pure_and_mixtures

    coef = model(fit_intercept=False).fit(S.T, Y.T).coef

    assert isinstance(coef, scp.NDDataset)
    assert coef.shape == (3, 2)
    assert list(coef.dims) == ["y", "x"]
    assert coef.coord("y").title == "sample"
    assert_allclose(coef.coord("y").data, [0.0, 1.0, 2.0])
    assert coef.coord("x").title == "component"
    assert_allclose(coef.coord("x").data, [0.0, 1.0])
    assert_allclose(coef.data, C_TRUE, atol=1e-10)


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
def test_coef_multi_target_without_coordinates(model, pure_and_mixtures):
    S, Y = pure_and_mixtures

    coef = model(fit_intercept=False).fit(scp.NDDataset(S.data.T), Y.data.T).coef

    assert isinstance(coef, scp.NDDataset)
    assert coef.shape == (3, 2)
    assert list(coef.dims) == ["y", "x"]
    assert coef.coordset is None
    assert_allclose(coef.data, C_TRUE, atol=1e-10)


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
def test_coef_and_intercept_multi_target_with_ndarray(model, pure_and_mixtures):
    S, Y = pure_and_mixtures

    estimator = model(fit_intercept=True).fit(S.data.T, Y.data.T + OFFSETS)

    assert isinstance(estimator.coef, np.ndarray)
    assert_allclose(estimator.coef, C_TRUE, atol=1e-8)
    assert isinstance(estimator.intercept, np.ndarray)
    assert_allclose(estimator.intercept, OFFSETS, atol=1e-8)


def test_coef_keeps_distinct_source_dimension_names(pure_and_mixtures):
    S, Y = pure_and_mixtures
    X = scp.NDDataset(
        S.data.T, dims=["x", "u"], coordset=[None, scp.Coord([0.0, 1.0], title="c")]
    )

    coef = scp.LSTSQ(fit_intercept=False).fit(X, Y.T).coef

    assert list(coef.dims) == ["y", "u"]
    assert coef.coord("y").title == "sample"
    assert coef.coord("u").title == "c"


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
def test_coef_single_target_multi_feature(model, pure_and_mixtures):
    S, Y = pure_and_mixtures

    coef = model(fit_intercept=False).fit(S.T, Y[0].squeeze()).coef

    assert coef.shape == (2,)
    assert coef.ndim == 1
    assert coef.coord(coef.dims[0]).title == "component"
    assert_allclose(coef.data, C_TRUE[0], atol=1e-10)


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
def test_intercept_multi_target_with_coordinates(model, pure_and_mixtures):
    S, Y = pure_and_mixtures

    intercept = model(fit_intercept=True).fit(S.T, (Y + OFFSETS[:, None]).T).intercept

    assert isinstance(intercept, scp.NDDataset)
    assert intercept.shape == (3,)
    assert intercept.coord(intercept.dims[0]).title == "sample"
    assert_allclose(intercept.data, OFFSETS, atol=1e-8)


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
def test_intercept_without_fit_intercept_is_zero(model, pure_and_mixtures):
    S, Y = pure_and_mixtures

    assert model(fit_intercept=False).fit(S.T, Y.T).intercept == 0.0


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
@pytest.mark.parametrize("y_has_observation_coord", [False, True])
def test_coef_and_intercept_with_observation_coordinates_only(
    model, y_has_observation_coord
):
    observations = scp.Coord([1.0, 2.0, 3.0], title="sample")
    X = scp.NDDataset([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    X.set_coordset(y=observations)
    Y = scp.NDDataset([[1.0, 2.0], [3.0, 4.0], [4.0, 6.0]])
    if y_has_observation_coord:
        Y.set_coordset(y=observations.copy())

    fitted = model(fit_intercept=False).fit(X, Y)
    coef = fitted.coef

    assert list(coef.dims) == ["y", "x"]
    assert_allclose(coef.data, [[1.0, 3.0], [2.0, 4.0]], atol=1e-10)
    names = coef.coordset.names if coef.coordset is not None else []
    for dim in ("y", "x"):
        assert dim not in names or coef.coordset[dim].data is None

    intercept = model(fit_intercept=True).fit(X, Y).intercept
    assert list(intercept.dims) == ["x"]
    assert intercept.shape == (2,)


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
@pytest.mark.parametrize("x_reference", [False, True])
@pytest.mark.parametrize("y_reference", [False, True])
def test_coef_and_intercept_resolve_last_axis_references(
    model, x_reference, y_reference
):
    X = scp.NDDataset(np.eye(3), units="V")
    Y = scp.NDDataset(2.0 * np.eye(3), units="A")
    for dataset, reference, title in (
        (X, x_reference, "features"),
        (Y, y_reference, "targets"),
    ):
        coordinate = scp.Coord([10.0, 20.0, 30.0], title=title, units="s")
        dataset.set_coordset(y=coordinate, x="y" if reference else coordinate.copy())

    fitted = model(fit_intercept=True).fit(X, Y)
    coef = fitted.coef
    intercept = fitted.intercept

    assert coef.shape == (3, 3)
    assert list(coef.dims) == ["y", "x"]
    assert coef.y == Y.x
    assert coef.x == X.x
    assert coef.units == Y.units / X.units
    assert intercept.shape == (3,)
    assert intercept.x == Y.x
    assert intercept.units == Y.units
    assert_allclose(X.data @ coef.data.T + intercept.data, Y.data, atol=1e-12)
    coef.x.title = "changed"
    intercept.x.title = "changed"
    assert X.x.title == "features"
    assert Y.x.title == "targets"


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
def test_single_target_coef_resolves_feature_coordinate_reference(model):
    X = scp.NDDataset(np.eye(3))
    X.set_coordset(y=scp.Coord([10.0, 20.0, 30.0]), x="y")
    Y = scp.NDDataset([1.0, 2.0, 3.0])

    fitted = model(fit_intercept=False).fit(X, Y)

    assert fitted.coef.shape == (3,)
    assert fitted.coef.x == X.x
    assert_allclose(fitted.coef.data, Y.data)


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
@pytest.mark.parametrize("output", ["coef", "intercept"])
def test_mutating_dataset_outputs_does_not_change_fitted_model(model, output):
    X = scp.NDDataset([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.5]])
    Y = scp.NDDataset(X.data @ np.array([[2.0, 3.0], [4.0, 1.0]]).T + [0.2, 0.4])
    fitted = model().fit(X, Y)
    coef = fitted.coef.data.copy()
    intercept = fitted.intercept.data.copy()
    prediction = fitted.predict().data.copy()
    score = fitted.score()

    getattr(fitted, output).data[:] = -99.0

    assert_allclose(fitted.coef.data, coef)
    assert_allclose(fitted.intercept.data, intercept)
    assert_allclose(fitted.predict().data, prediction)
    assert fitted.score() == pytest.approx(score)


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
def test_dataset_output_history_names_fitted_model(model, pure_and_mixtures):
    spectra, mixtures = pure_and_mixtures
    fitted = model(fit_intercept=True).fit(spectra.T, mixtures.T)

    for output in (fitted.coef, fitted.intercept, fitted.predict()):
        assert any(f"{model.__name__} model" in entry for entry in output.history)


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
def test_evaluation_preserves_training_data(model, pure_and_mixtures):
    spectra, mixtures = pure_and_mixtures
    x, y = spectra.T, mixtures.T
    fitted = model(fit_intercept=False).fit(x, y)
    training_prediction = fitted.predict()
    training_score = fitted.score()
    x_test, y_test = x[::2], y[::2]

    prediction = fitted.predict(x_test)
    assert_allclose(prediction.data, y_test.data, atol=1e-10)
    assert prediction.coord(0) == y_test.coord(0)
    assert prediction.coord(1) == y.coord(1)
    assert fitted.score(x_test, y_test) == pytest.approx(1.0)
    assert fitted.score(Y=y * 2) < training_score
    with pytest.raises(ValueError):
        fitted.score(x_test, y)

    assert_allclose(fitted.X.data, x.data)
    assert_allclose(fitted.Y.data, y.data)
    assert_allclose(fitted.predict().data, training_prediction.data)
    assert fitted.score() == pytest.approx(training_score)


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
def test_array_prediction_failure_preserves_fitted_inputs(model):
    x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.array([2.0, 3.0, 5.0])
    fitted = model(fit_intercept=False).fit(x, y)
    assert_allclose(fitted.predict([[2.0, 1.0]]), [7.0])
    assert fitted.score(x, y, sample_weight=[1.0, 2.0, 1.0]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        fitted.predict([[1.0, 2.0, 3.0]])
    assert_allclose(fitted.predict(), y)
    assert_allclose(fitted.X, x)


def test_evaluation_uses_fitted_model_preprocessing():
    from traitlets import observe

    class ScaledInputs(scp.LSTSQ):
        @observe("_X")
        def _preprocess_as_X_changed(self, change):
            self._X_preprocessed = 2 * change.new.data

        @observe("_Y")
        def _preprocess_as_Y_changed(self, change):
            self._Y_preprocessed = 3 * change.new.data

    x = np.arange(1.0, 5.0)[:, None]
    y = 3 * x[:, 0]
    fitted = ScaledInputs(fit_intercept=False).fit(x, y)
    assert_allclose(fitted.predict(), 3 * y)
    assert_allclose(fitted.predict(x[:2]), 3 * y[:2])
    assert fitted.score(x[:2], y[:2]) == pytest.approx(1.0)
    assert fitted.score() == pytest.approx(1.0)
    assert_allclose(fitted.X, x)


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
def test_evaluation_preserves_instance_preprocessing(model):
    class WithCallback(model):
        def scale_predictors(self, change):
            self._X_preprocessed = 2 * change.new.data

    fitted = WithCallback(fit_intercept=False)
    fitted.observe(fitted.scale_predictors, names="_X")
    fitted.observe(
        lambda change: setattr(change.owner, "_Y_preprocessed", 3 * change.new.data),
        names="_Y",
    )
    x = np.arange(1.0, 5.0)[:, None]
    y = 3 * x[:, 0]
    fitted.fit(x, y)
    assert_allclose(fitted.predict(x[:2]), 3 * y[:2])
    assert fitted.score(x[:2], y[:2]) == pytest.approx(1.0)
    assert_allclose(fitted.predict(), 3 * y)


def test_evaluation_callbacks_can_reference_the_fitted_instance():
    class WithCallback(scp.LSTSQ):
        def scale(self, change, *, factor):
            self._X_preprocessed = factor * change.new.data

    fitted = WithCallback(fit_intercept=False)
    fitted.observe(partial(fitted.scale, factor=2), names="_X")

    def scale_target(change):
        fitted._Y_preprocessed = 3 * change.new.data
        if change.new.shape == (1,):
            raise ValueError("unusable target")

    fitted.observe(scale_target, names="_Y")
    x = np.arange(1.0, 5.0)[:, None]
    y = 3 * x[:, 0]
    fitted.fit(x, y)

    assert_allclose(fitted.predict(x[:2]), 3 * y[:2])
    assert fitted.score(x[:2], y[:2]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="unusable target"):
        fitted.score(x[:1], y[:1])
    assert_allclose(fitted.predict(), 3 * y)
    assert fitted.score() == pytest.approx(1.0)


def test_concurrent_prediction_observes_training_inputs():
    x = np.arange(1.0, 5.0)[:, None]
    y = 3 * x[:, 0]
    fitted = scp.LSTSQ(fit_intercept=False).fit(x, y)
    started, resume = Event(), Event()

    def pause(change):
        started.set()
        assert resume.wait(timeout=10)

    fitted.observe(pause, names="_X")
    with ThreadPoolExecutor(max_workers=1) as pool:
        prediction = pool.submit(fitted.predict, x[:2])
        try:
            assert started.wait(timeout=10)
            assert_allclose(fitted.X, x)
            assert_allclose(fitted.predict(), y)
        finally:
            resume.set()
        assert_allclose(prediction.result(), y[:2])


def test_deferred_observer_reads_training_inputs_after_prediction():
    x = np.arange(1.0, 5.0)[:, None]
    y = 3 * x[:, 0]
    fitted = scp.LSTSQ(fit_intercept=False).fit(x, y)

    async def predict_and_read_back():
        loop = asyncio.get_running_loop()
        result = loop.create_future()

        def read_back():
            result.set_result(fitted.predict())

        fitted.observe(lambda change: loop.call_soon(read_back), names="_X")
        assert_allclose(fitted.predict(x[:2]), y[:2])
        return await result

    assert_allclose(asyncio.run(predict_and_read_back()), y)


def test_evaluation_isolates_reused_preprocessing_buffers():
    from traitlets import observe

    class BufferRegression(scp.LSTSQ):
        @observe("_X", "_Y")
        def _reuse_buffer(self, change):
            name = change.name + "_preprocessed"
            buffer = self._trait_values.get(name)
            if buffer is None or buffer.shape != change.new.shape:
                setattr(self, name, change.new.data.copy())
            else:
                np.copyto(buffer, change.new.data)

        _preprocess_as_X_changed = _preprocess_as_Y_changed = None  # noqa: N815

    x = np.arange(1.0, 5.0)[:, None]
    y = 3 * x[:, 0]
    fitted = BufferRegression(fit_intercept=False).fit(x, y)
    assert_allclose(fitted.predict(2 * x), 2 * y)
    assert fitted.score(2 * x, 2 * y) == pytest.approx(1.0)
    assert_allclose(fitted.predict(), y)
    assert_allclose(fitted.Y, y)
    assert fitted.score() == pytest.approx(1.0)


def test_evaluation_preserves_observer_side_effects():
    import traitlets as tr

    class CountingRegression(scp.LSTSQ):
        observations_seen = tr.Int()

        @tr.observe("_X")
        def count_observations(self, change):
            self.observations_seen += change.new.shape[0]

    x = np.arange(1.0, 5.0)[:, None]
    y = 3 * x[:, 0]
    fitted = CountingRegression().fit(x, y)
    fitted.predict(x[:1])
    fitted.score(x[:2], y[:2])
    assert fitted.observations_seen == 7


@pytest.mark.parametrize("model", [scp.NNLS, scp.LSTSQ])
def test_builtin_evaluation_does_not_copy_training_buffers(model):
    class TrainingBuffer(np.ndarray):
        def copy(self, *args, **kwargs):
            pytest.fail("evaluation copied a training buffer")

    x = np.arange(1.0, 5.0)[:, None]
    y = 3 * x[:, 0]
    fitted = model().fit(x, y)
    for name in ("_X_preprocessed", "_Y_preprocessed"):
        fitted._trait_values[name] = fitted._trait_values[name].view(TrainingBuffer)

    assert_allclose(fitted.predict(x[:1]), y[:1])
    assert fitted.score(x[:2], y[:2]) == pytest.approx(1.0)
