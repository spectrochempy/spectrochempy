"""Spectral preprocessing contracts and fold-local Pipeline integration."""

import numpy as np
import pytest
from sklearn.base import clone

import spectrochempy as scp
from spectrochempy.utils._estimator import clone_unfitted
from spectrochempy.utils._estimator import is_fitted
from spectrochempy.utils.exceptions import NotFittedError
from spectrochempy.utils.exceptions import SpectroChemPyError


def _spectra(descending=False):
    x = np.linspace(1000.0, 1100.0, 51)
    z = (x - 1050.0) / 50.0
    amplitudes = np.linspace(1.0, 2.0, 12)
    data = amplitudes[:, None] * (z**3 + 2 * z + 4)
    data += np.arange(12)[:, None] ** 2 * 0.0001 * z**2
    X = scp.NDDataset(
        data,
        coordset=[scp.Coord.arange(12), scp.Coord(x, units="nm")],
        units="absorbance",
        name="spectra",
        title="NIR signal",
    )
    X.meta.operator = "Alice"
    X.history = "input spectra"
    if descending:
        X = X[:, ::-1]
    y = scp.NDDataset(
        amplitudes[:, None],
        coordset=[X.y.copy(), scp.Coord([0], labels=["moisture"])],
        units="%",
    )
    return X, y


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
def test_window_uses_coordinate_bounds_and_preserves_input(descending, transpose):
    X, _ = _spectra(descending)
    expected = X[:, 1020.0:1080.0]
    before = X.copy()
    if transpose:
        X = X.T
        expected = expected.T
    result = scp.SpectralWindowTransformer(1020, 1080).fit_transform(X)
    np.testing.assert_array_equal(result.data, expected.data)
    assert result.dims == expected.dims
    assert result.x == expected.x
    assert result.y == expected.y
    assert result.units == X.units
    assert result.meta.operator == "Alice"
    assert result.history_entries[:-1] == X.history_entries
    assert result.history_entries[-1]["operation"] == "slice"
    np.testing.assert_array_equal(X.data, before.T.data if transpose else before.data)


@pytest.mark.parametrize("start, stop", [(None, None), (None, 1080), (1020, None)])
def test_open_window_bounds(start, stop):
    X, _ = _spectra()
    result = scp.SpectralWindowTransformer(start, stop).fit_transform(X)
    expected = X[
        :,
        slice(
            None if start is None else float(start),
            None if stop is None else float(stop),
        ),
    ]
    np.testing.assert_array_equal(result.data, expected.data)


@pytest.mark.parametrize("deriv", [0, 1, 2])
@pytest.mark.parametrize("descending", [False, True])
def test_savgol_matches_public_kernel_and_units(deriv, descending):
    X, _ = _spectra(descending)
    transformer = scp.SavGolTransformer(size=7, order=3, deriv=deriv)
    result = transformer.fit_transform(X)
    expected = scp.savgol(X, size=7, order=3, deriv=deriv, dim="x")
    np.testing.assert_allclose(result.data, expected.data, rtol=0, atol=0)
    assert result.units == expected.units
    assert result.name == X.name
    assert result.title == expected.title
    assert result.meta.operator == "Alice"
    assert result.history_entries[:-1] == X.history_entries
    assert result.history_entries[-1]["operation"] == "savgol"
    assert result.x == X.x
    assert result.y == X.y
    # A cubic's analytic derivative tests physical spacing and its sign.
    if deriv == 1:
        x = X.x.data
        z = (x - 1050.0) / 50.0
        np.testing.assert_allclose(result.data[0], (3 * z**2 + 2) / 50, atol=1e-13)
        assert result.units == X.units / X.x.units


def test_savgol_orders_survive_pipeline_clone_and_updates():
    X, _ = _spectra(descending=True)
    source = scp.SavGolTransformer(7, 2, 1, polynomial_order=3, derivative_order=2)
    sklearn_clone = clone(source)
    assert sklearn_clone.get_params() == source.get_params()
    pipeline = clone_unfitted(scp.Pipeline([("sg", source)]))
    params = pipeline.get_params()
    for name in ("order", "deriv", "polynomial_order", "derivative_order"):
        assert params[f"sg__{name}"] == source.get_params()[name]

    result = pipeline.fit_transform(X)
    expected = X.savgol(size=7, order=3, deriv=2)
    np.testing.assert_array_equal(result.data, expected.data)
    assert result.units == expected.units

    pipeline.set_params(sg__polynomial_order=None, sg__derivative_order=None)
    result = pipeline.fit_transform(X)
    expected = X.savgol(size=7, order=2, deriv=1)
    np.testing.assert_array_equal(result.data, expected.data)
    assert result.units == expected.units


@pytest.mark.parametrize("name", ["order", "deriv"])
@pytest.mark.parametrize(
    "value", [None, "bad", True, False, np.bool_(True), 2.0, np.float64(1.0), 1.5]
)
@pytest.mark.parametrize("with_aliases", [False, True])
def test_savgol_legacy_parameter_types(name, value, with_aliases):
    X, _ = _spectra()
    options = {"polynomial_order": 3, "derivative_order": 1} if with_aliases else {}
    options[name] = value
    with pytest.raises(ValueError, match=f"{name} must be an integer"):
        scp.SavGolTransformer(**options).fit(X)


def test_savgol_uses_effective_orders_for_range_validation():
    X, _ = _spectra()
    legacy = scp.SavGolTransformer(7, np.int64(3), np.int64(1)).fit_transform(X)
    result = scp.SavGolTransformer(
        7, np.int64(9), np.int64(-1), polynomial_order=3, derivative_order=1
    ).fit_transform(X)
    np.testing.assert_array_equal(result.data, legacy.data)
    assert result.units == legacy.units


def test_savgol_named_axis_survives_transposition():
    X, _ = _spectra()
    transformer = scp.SavGolTransformer(deriv=1).fit(X)
    result = transformer.transform(X.T)
    expected = transformer.transform(X).T
    np.testing.assert_allclose(result.data, expected.data, atol=0, rtol=0)
    assert result.dims == expected.dims


def test_strict_1d_and_explicit_savgol_edge_spacing_options():
    X, _ = _spectra(descending=True)
    spectrum = X[0].squeeze()
    options = {
        "size": 7,
        "order": 3,
        "deriv": 1,
        "delta": -2.0,
        "mode": "constant",
        "cval": 2.0,
    }
    result = scp.SavGolTransformer(**options).fit_transform(spectrum)
    expected = scp.savgol(spectrum, dim="x", **options)
    assert result.dims == ["x"]
    np.testing.assert_array_equal(result.data, expected.data)
    window = scp.SpectralWindowTransformer(1020, 1080)
    np.testing.assert_array_equal(
        window.fit_transform(spectrum).data, spectrum[1020.0:1080.0].data
    )
    with pytest.raises(NotImplementedError):
        window.inverse_transform(spectrum)


@pytest.mark.parametrize("mask_policy", ["default", "split"])
def test_mask_policy_preserves_masks_and_matches_kernel(mask_policy):
    X, _ = _spectra()
    X[:, 20:25] = scp.MASKED
    before = X.copy()
    result = scp.SavGolTransformer(
        size=5, deriv=1, mask_policy=mask_policy
    ).fit_transform(X)
    expected = scp.savgol(X, size=5, deriv=1, mask_policy=mask_policy, dim="x")
    np.testing.assert_array_equal(result.mask, X.mask)
    np.testing.assert_allclose(result.data[~result.mask], expected.data[~expected.mask])
    np.testing.assert_array_equal(X.data, before.data)
    np.testing.assert_array_equal(X.mask, before.mask)
    selected = scp.SpectralWindowTransformer(1020, 1080).fit_transform(X)
    np.testing.assert_array_equal(selected.mask, X[:, 1020.0:1080.0].mask)


def test_varying_masks_require_split_and_remain_sample_local():
    X, _ = _spectra()
    mask = np.zeros(X.shape, dtype=bool)
    mask[0, 20:25] = True
    mask[1, 30:35] = True
    X = scp.NDDataset(
        X.data, mask=mask, coordset=[X.y.copy(), X.x.copy()], units=X.units
    )
    with pytest.raises(ValueError, match="mask_policy='split'"):
        scp.SavGolTransformer().fit_transform(X)
    transformer = scp.SavGolTransformer(mask_policy="split").fit(X[:8])
    together = transformer.transform(X)
    for position in range(X.shape[0]):
        alone = transformer.transform(X[position : position + 1])
        actual = together[position : position + 1]
        np.testing.assert_array_equal(alone.mask, actual.mask)
        np.testing.assert_allclose(
            alone.data[~alone.mask], actual.data[~actual.mask], atol=0, rtol=0
        )


@pytest.mark.parametrize(
    "factory", [scp.SpectralWindowTransformer, scp.SavGolTransformer]
)
def test_lifecycle_and_grid_compatibility(factory):
    X, _ = _spectra()
    transformer = factory()
    with pytest.raises(NotFittedError):
        transformer.transform(X)
    transformer.fit(X[:8])
    assert transformer.transform(X[8:]).shape[0] == 4
    changed = X.copy()
    changed.x = scp.Coord(X.x.data + 0.1, units="nm")
    with pytest.raises(SpectroChemPyError, match="fitted grid"):
        transformer.transform(changed)
    changed.x = scp.Coord(X.x.data, units="cm^-1")
    with pytest.raises(SpectroChemPyError, match="fitted grid"):
        transformer.transform(changed)
    clone = clone_unfitted(transformer)
    assert not is_fitted(clone)
    assert clone.get_params() == transformer.get_params()
    transformer.fit(X)
    with pytest.raises(ValueError):
        transformer.fit(scp.NDDataset(np.ones((4, 51))))
    assert not is_fitted(transformer)
    assert not hasattr(transformer, "_spectral_grid_")


@pytest.mark.parametrize(
    "factory", [scp.SpectralWindowTransformer, scp.SavGolTransformer]
)
@pytest.mark.parametrize("dim", ["y", 0, "missing"])
def test_rejects_observation_or_missing_dimension(factory, dim):
    X, _ = _spectra()
    with pytest.raises(ValueError, match="dimension|dim"):
        factory(dim=dim).fit(X)


@pytest.mark.parametrize(
    "values", [np.ones(51), np.arange(51) % 4, np.full(51, np.nan)]
)
def test_rejects_invalid_spectral_coordinate(values):
    X, _ = _spectra()
    X.x = scp.Coord(values)
    with pytest.raises(ValueError, match="coordinate"):
        scp.SpectralWindowTransformer().fit(X)


@pytest.mark.parametrize(
    "bounds", [(2000, 2100), (0, 10), (np.nan, 1050), (True, 1050)]
)
def test_rejects_invalid_or_disjoint_windows(bounds):
    X, _ = _spectra()
    with pytest.raises(ValueError, match="window|bounds"):
        scp.SpectralWindowTransformer(*bounds).fit(X)


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("open_start", [False, True])
def test_rejects_disjoint_open_windows(descending, open_start):
    X, _ = _spectra(descending)
    if open_start:
        bounds = (None, 1200 if descending else 900)
    else:
        bounds = (900 if descending else 1200, None)
    with pytest.raises(ValueError, match="does not overlap"):
        scp.SpectralWindowTransformer(*bounds).fit(X)


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("open_start", [False, True])
def test_open_windows_can_extend_beyond_the_other_end(descending, open_start):
    X, _ = _spectra(descending)
    if open_start:
        bounds = (None, 900 if descending else 1200)
    else:
        bounds = (1200 if descending else 900, None)
    selected = scp.SpectralWindowTransformer(*bounds).fit_transform(X)
    np.testing.assert_array_equal(selected.data, X.data)


@pytest.mark.parametrize(
    "factory", [scp.SpectralWindowTransformer, scp.SavGolTransformer]
)
def test_grid_validation_uses_full_coordinate_precision(factory):
    X, _ = _spectra()
    X.x = scp.Coord(1000 + np.arange(51) * 0.0001, units="nm")
    transformer = factory().fit(X)
    result = transformer.transform(X)
    assert result.shape == X.shape
    changed = X.copy()
    changed.x = scp.Coord(X.x._data + 1e-6, units="nm")
    with pytest.raises(SpectroChemPyError, match="fitted grid"):
        transformer.transform(changed)
    # Fitted coordinate storage must not alias caller-owned coordinates.
    np.testing.assert_array_equal(transformer._spectral_grid_[0], X.x._data)
    assert not np.shares_memory(transformer._spectral_grid_[0], X.x._data)


@pytest.mark.parametrize(
    "params",
    [
        {"size": 0},
        {"size": 4},
        {"size": 53},
        {"size": True},
        {"order": -1},
        {"order": 5},
        {"deriv": -1},
        {"deriv": 3},
        {"deriv": 1.5},
        {"polynomial_order": 5},
        {"derivative_order": 3},
        {"derivative_order": 1.5},
        {"delta": 0},
        {"delta": np.inf},
        {"cval": np.nan},
        {"mode": "unknown"},
        {"mask_policy": "unknown"},
    ],
)
def test_rejects_invalid_savgol_configuration(params):
    X, _ = _spectra()
    with pytest.raises(ValueError):
        scp.SavGolTransformer(**params).fit(X)


def _pipeline():
    return scp.Pipeline(
        [
            ("region", scp.SpectralWindowTransformer(1010, 1090)),
            ("sg", scp.SavGolTransformer(size=7, order=3, deriv=1)),
            ("scale", scp.AutoscaleTransformer(dim="y")),
            ("pls", scp.PLSRegression(n_components=2, scale=False)),
        ]
    )


def test_pipeline_predictions_and_fold_local_preprocessing_match_manual_reference():
    X, y = _spectra()
    pipeline = _pipeline()
    pipeline.fit(X[:8], y[:8])
    before = pipeline.fitted_steps_
    prepared = scp.savgol(X[:, 1010.0:1090.0], size=7, order=3, deriv=1, dim="x")
    reference = scp.Pipeline(
        [
            ("scale", scp.AutoscaleTransformer(dim="y")),
            ("pls", scp.PLSRegression(n_components=2, scale=False)),
        ]
    )
    reference.fit(prepared[:8], y[:8])
    predicted = pipeline.predict(X[8:])
    np.testing.assert_allclose(
        predicted.data, reference.predict(prepared[8:]).data, atol=1e-12
    )
    assert predicted.units == y.units
    assert predicted.y == y[8:].y
    cv = scp.cross_validate(pipeline, X, y, cv=3, return_estimators=True)
    expected = scp.cross_validate(reference, prepared, y, cv=3)
    np.testing.assert_allclose(
        cv.oof_predictions.data, expected.oof_predictions.data, atol=1e-12
    )
    assert pipeline.fitted_steps_ is before
    assert len({id(f.fitted_named_steps_["sg"]) for f in cv.fold_estimators}) == 3
    for estimator, fold in zip(cv.fold_estimators, cv.folds, strict=True):
        scaler = scp.AutoscaleTransformer(dim="y").fit(
            prepared[list(fold.train_positions)]
        )
        fitted_scaler = estimator.fitted_named_steps_["scale"]
        np.testing.assert_allclose(
            fitted_scaler.transform(prepared).data,
            scaler.transform(prepared).data,
        )
    assert not is_fitted(pipeline.named_steps["region"])
    assert not is_fitted(pipeline.named_steps["sg"])
    pipeline.fit(X[:8], y[:8])
    assert pipeline.fitted_named_steps_["sg"] is not before[1][1]
    pipeline.set_params(sg__size=9)
    assert not pipeline._fitted
    with pytest.raises(NotFittedError):
        pipeline.predict(X)


def test_transformer_terminal_pipeline_and_step_failure_context():
    X, _ = _spectra()
    pipeline = scp.Pipeline([("sg", scp.SavGolTransformer())])
    np.testing.assert_allclose(pipeline.fit_transform(X).data, scp.savgol(X).data)
    pipeline.set_params(sg__size=53)
    with pytest.raises(SpectroChemPyError, match="sg") as error:
        pipeline.fit(X)
    assert error.value.__cause__ is not None
    assert not pipeline._fitted


def test_cross_validation_transposed_inputs_keep_named_spectral_axis():
    X, y = _spectra()
    result = scp.cross_validate(_pipeline(), X.T, y.T, cv=3, sample_dim="y")
    reference = scp.cross_validate(_pipeline(), X, y, cv=3)
    np.testing.assert_allclose(
        result.oof_predictions.T.data, reference.oof_predictions.data, atol=1e-12
    )
    assert result.oof_predictions.dims == y.T.dims
