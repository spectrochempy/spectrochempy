# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Equivalence of the cross-validation array path with the NDDataset path."""

import dataclasses
from collections.abc import Mapping

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import spectrochempy as scp
from spectrochempy.analysis import _cross_validation as cv_module
from spectrochempy.utils.exceptions import SpectroChemPyError


def _spectra(*, coordinates=True, transpose_X=False, n_targets=2, transpose_y=False):
    rng = np.random.default_rng(7)
    n_observations, n_features = 24, 40
    wavelengths = np.linspace(1100.0, 2500.0, n_features)
    concentrations = rng.uniform(0.5, 2.0, size=(n_observations, n_targets))
    bands = np.stack(
        [
            np.exp(-(((wavelengths - centre) / 120.0) ** 2))
            for centre in np.linspace(1300.0, 2300.0, n_targets)
        ]
    )
    scatter = rng.uniform(0.8, 1.2, size=(n_observations, 1))
    offset = rng.uniform(-0.05, 0.05, size=(n_observations, 1))
    X_values = scatter * (concentrations @ bands + 0.3) + offset
    X_values = X_values + rng.normal(scale=1e-3, size=X_values.shape)
    y_values = concentrations

    X = scp.NDDataset(X_values, dims=["y", "x"], title="absorbance")
    y = scp.NDDataset(y_values, dims=["y", "x"], title="concentration")
    if coordinates:
        samples = scp.Coord(
            np.arange(n_observations, dtype=float),
            labels=[f"s{index}" for index in range(n_observations)],
            title="sample",
        )
        X.set_coordset(
            y=samples,
            x=scp.Coord(wavelengths, units="nm", title="wavelength"),
        )
        X.units = "absorbance"
        y.set_coordset(
            y=samples.copy(),
            x=scp.Coord(np.arange(n_targets, dtype=float), title="target"),
        )
        y.units = "mmol/L"
    if n_targets == 1 and not transpose_y:
        y = y[:, 0].squeeze()
    if transpose_X:
        X = X.T
    if transpose_y:
        y = y.T
    return X, y


_ESTIMATORS = {
    "pls": lambda: scp.PLSRegression(n_components=3, scale=False),
    "pls-scaled": lambda: scp.PLSRegression(n_components=2),
    "pipeline-pls": lambda: scp.Pipeline(
        [("pls", scp.PLSRegression(n_components=3, scale=False))]
    ),
    "msc-pls": lambda: scp.Pipeline(
        [
            ("msc", scp.MSCTransformer()),
            ("pls", scp.PLSRegression(n_components=3, scale=False)),
        ]
    ),
    "snv-pls": lambda: scp.Pipeline(
        [
            ("snv", scp.SNVTransformer()),
            ("pls", scp.PLSRegression(n_components=3, scale=False)),
        ]
    ),
    "center-pls": lambda: scp.Pipeline(
        [
            ("center", scp.CenterTransformer()),
            ("pls", scp.PLSRegression(n_components=3, scale=False)),
        ]
    ),
    "snv-autoscale-pls": lambda: scp.Pipeline(
        [
            ("snv", scp.SNVTransformer()),
            ("scale", scp.AutoscaleTransformer(dim="y")),
            ("pls", scp.PLSRegression(n_components=3, scale=False)),
        ]
    ),
}

_SPLITTERS = {
    "kfold-shuffle": (
        lambda: scp.KFold(n_splits=5, shuffle=True, random_state=3),
        None,
    ),
    "group-kfold": (lambda: scp.GroupKFold(n_splits=4), np.repeat(np.arange(8), 3)),
    "leave-one-out": (lambda: scp.LeaveOneOut(), None),
}

_ALL_METRICS = ("rmsecv", "r2", "bias", "mae")


def _assert_same(left, right, path="result", skip=()):
    if isinstance(left, scp.NDDataset | scp.Coord):
        assert type(left) is type(right), path
        assert left.dims == right.dims, path
        assert left.shape == right.shape, path
        assert left.title == right.title, path
        assert str(left.units) == str(right.units), path
        assert left.dtype == right.dtype, path
        assert_array_equal(left.data, right.data, err_msg=path, strict=True)
        assert_array_equal(
            np.ma.getmaskarray(np.ma.asarray(left.masked_data)),
            np.ma.getmaskarray(np.ma.asarray(right.masked_data)),
            err_msg=path,
        )
        if isinstance(left, scp.Coord):
            assert_array_equal(left.labels, right.labels, err_msg=path)
            return
        for dim in left.dims:
            _assert_same(
                cv_module._coordinate_for_dimension(left, dim),
                cv_module._coordinate_for_dimension(right, dim),
                f"{path}.coord[{dim}]",
            )
        return
    if dataclasses.is_dataclass(left) and not isinstance(left, type):
        assert type(left) is type(right), path
        for field in dataclasses.fields(left):
            if field.name in ("operation", *skip):
                continue
            _assert_same(
                getattr(left, field.name),
                getattr(right, field.name),
                f"{path}.{field.name}",
            )
        return
    if isinstance(left, Mapping):
        assert left.keys() == right.keys(), path
        for key in left:
            _assert_same(left[key], right[key], f"{path}[{key!r}]")
        return
    if isinstance(left, tuple | list):
        assert type(left) is type(right) and len(left) == len(right), path
        for index, (old, new) in enumerate(zip(left, right, strict=True)):
            _assert_same(old, new, f"{path}[{index}]")
        return
    if isinstance(left, np.ndarray):
        assert_array_equal(left, right, err_msg=path, strict=True)
        assert left.flags.writeable == right.flags.writeable, path
        return
    if isinstance(left, float) and np.isnan(left):
        assert isinstance(right, float) and np.isnan(right), path
        return
    assert left == right, path


def _cross_validate(estimator, X, y, monkeypatch, *, force_dataset_path, **kwargs):
    with monkeypatch.context() as patch:
        if force_dataset_path:
            patch.setattr(cv_module, "_array_path_step_axes", lambda *a, **k: None)
        return scp.cross_validate(estimator, X, y, **kwargs)


def _selected_path(estimator, X, y, monkeypatch, **kwargs):
    calls = []
    original_array = cv_module._execute_array_folds
    original_dataset = cv_module._execute_dataset_folds

    def array_spy(*args, **kw):
        calls.append("array")
        return original_array(*args, **kw)

    def dataset_spy(*args, **kw):
        calls.append("dataset")
        return original_dataset(*args, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(cv_module, "_execute_array_folds", array_spy)
        patch.setattr(cv_module, "_execute_dataset_folds", dataset_spy)
        result = scp.cross_validate(estimator, X, y, **kwargs)
    return calls, result


@pytest.mark.parametrize("estimator_name", sorted(_ESTIMATORS))
@pytest.mark.parametrize("splitter_name", sorted(_SPLITTERS))
@pytest.mark.parametrize(
    "geometry",
    [
        {},
        {"coordinates": False},
        {"transpose_X": True},
        {"transpose_y": True},
        {"n_targets": 1},
        {"n_targets": 1, "transpose_X": True},
    ],
    ids=["coords", "no-coords", "transposed-X", "transposed-y", "1d-y", "1d-y-X.T"],
)
def test_array_path_reproduces_dataset_path_exactly(
    estimator_name, splitter_name, geometry, monkeypatch
):
    X, y = _spectra(**geometry)
    make_splitter, groups = _SPLITTERS[splitter_name]
    kwargs = {"groups": groups, "metrics": _ALL_METRICS}

    calls, fast = _selected_path(
        _ESTIMATORS[estimator_name](), X, y, monkeypatch, cv=make_splitter(), **kwargs
    )
    reference = _cross_validate(
        _ESTIMATORS[estimator_name](),
        X,
        y,
        monkeypatch,
        force_dataset_path=True,
        cv=make_splitter(),
        **kwargs,
    )

    assert calls == ["array"]
    _assert_same(reference, fast)


def _masked_features(X):
    X = X.copy()
    X[:, 3] = scp.MASKED
    return X


@pytest.mark.parametrize(
    ("case", "estimator", "transform", "kwargs"),
    [
        ("masked-X", _ESTIMATORS["msc-pls"], _masked_features, {}),
        (
            "return-estimators",
            _ESTIMATORS["snv-pls"],
            None,
            {"return_estimators": True},
        ),
        (
            "msc-reference",
            lambda: scp.Pipeline(
                [
                    ("msc", scp.MSCTransformer(reference=np.linspace(1.0, 2.0, 40))),
                    ("pls", scp.PLSRegression(n_components=2, scale=False)),
                ]
            ),
            None,
            {},
        ),
        (
            "kernel-less-step",
            lambda: scp.Pipeline(
                [
                    ("norm", scp.NormalizeTransformer(method="vector")),
                    ("pls", scp.PLSRegression(n_components=2, scale=False)),
                ]
            ),
            None,
            {},
        ),
        (
            "integer-dim",
            lambda: scp.Pipeline(
                [
                    ("center", scp.CenterTransformer(dim=0)),
                    ("pls", scp.PLSRegression(n_components=2, scale=False)),
                ]
            ),
            None,
            {},
        ),
    ],
)
def test_fallback_cases_use_the_dataset_path(
    case, estimator, transform, kwargs, monkeypatch
):
    X, y = _spectra()
    if transform is not None:
        X = transform(X)
    splitter = scp.KFold(n_splits=4, shuffle=True, random_state=1)

    calls, result = _selected_path(
        estimator(), X, y, monkeypatch, cv=splitter, **kwargs
    )
    reference = _cross_validate(
        estimator(), X, y, monkeypatch, force_dataset_path=True, cv=splitter, **kwargs
    )

    assert calls == ["dataset"]
    if kwargs.get("return_estimators"):
        assert len(result.fold_estimators) == 4
        assert all(estimator._fitted for estimator in result.fold_estimators)
        assert len(reference.fold_estimators) == 4
    _assert_same(reference, result, skip=("fold_estimators",))


def test_complex_inputs_are_not_selected_for_the_array_path():
    X, y = _spectra(coordinates=False)
    X = scp.NDDataset(X.data + 0.5j, dims=X.dims)
    geometry = cv_module._resolve_sample_geometry(X, y)
    assert (
        cv_module._array_path_step_axes(
            _ESTIMATORS["pls"](), X, y, geometry, return_estimators=False
        )
        is None
    )


def test_transformer_along_unsupported_axis_raises_the_dataset_path_error():
    X, y = _spectra()
    estimator = scp.Pipeline(
        [
            ("center", scp.CenterTransformer(dim="x")),
            ("pls", scp.PLSRegression(n_components=2, scale=False)),
        ]
    )
    with pytest.raises(SpectroChemPyError, match="fold 0 failed during predict"):
        scp.cross_validate(estimator, X, y, cv=scp.KFold(n_splits=4))


@pytest.mark.parametrize("force_dataset_path", [False, True])
@pytest.mark.parametrize("pipeline", [False, True])
def test_fold_errors_match_between_paths(pipeline, force_dataset_path, monkeypatch):
    X, y = _spectra()
    pls = scp.PLSRegression(n_components=30, scale=False)
    estimator = (
        scp.Pipeline([("msc", scp.MSCTransformer()), ("pls", pls)]) if pipeline else pls
    )

    with pytest.raises(SpectroChemPyError) as caught:
        _cross_validate(
            estimator,
            X,
            y,
            monkeypatch,
            force_dataset_path=force_dataset_path,
            cv=scp.KFold(n_splits=4),
        )

    assert str(caught.value) == "Cross-validation fold 0 failed during fit."
    cause = caught.value.__cause__
    if pipeline:
        assert isinstance(cause, SpectroChemPyError)
        assert str(cause).startswith(
            "Pipeline fit failed at step 'pls' (position 1, class PLSRegression)"
        )
        cause = cause.__cause__
    assert isinstance(cause, ValueError)
    assert "n_components" in str(cause)
    assert cause.__cause__ is not cause


@pytest.mark.parametrize("force_dataset_path", [False, True])
@pytest.mark.parametrize("pipeline", [False, True])
def test_fold_error_chain_keeps_the_original_cause(
    pipeline, force_dataset_path, monkeypatch
):
    from sklearn import cross_decomposition

    def fail(*_args, **_kwargs):
        raise RuntimeError("outer") from KeyError("inner")

    X, y = _spectra()
    pls = scp.PLSRegression(n_components=2, scale=False)
    estimator = (
        scp.Pipeline([("snv", scp.SNVTransformer()), ("pls", pls)]) if pipeline else pls
    )
    monkeypatch.setattr(cross_decomposition.PLSRegression, "fit", fail)
    with pytest.raises(SpectroChemPyError) as caught:
        _cross_validate(
            estimator,
            X,
            y,
            monkeypatch,
            force_dataset_path=force_dataset_path,
            cv=scp.KFold(n_splits=3),
        )

    chain = []
    error = caught.value
    while error is not None and len(chain) < 6:
        chain.append(type(error).__name__)
        error = error.__cause__
    expected = ["SpectroChemPyError", "RuntimeError", "KeyError"]
    if pipeline:
        expected.insert(1, "SpectroChemPyError")
    assert chain == expected


def test_fold_metrics_equal_metrics_of_the_sliced_fold():
    X, y = _spectra(transpose_y=True)
    result = scp.cross_validate(
        _ESTIMATORS["msc-pls"](),
        X,
        y,
        cv=scp.KFold(n_splits=4, shuffle=True, random_state=2),
        metrics=_ALL_METRICS,
    )
    axis = result.y_sample_axis
    for fold in result.folds:
        expected = cv_module._compute_regression_metrics(
            cv_module._slice_along_axis(
                result.observed, fold.validation_positions, axis
            ),
            cv_module._slice_along_axis(
                result.oof_predictions, fold.validation_positions, axis
            ),
            sample_dim=result.sample_dim,
            metrics=("rmse", "r2", "bias", "mae"),
        )
        _assert_same(expected.metrics, fold.metrics, f"fold{fold.fold_index}")
        _assert_same(expected.n_valid, fold.n_valid, f"fold{fold.fold_index}.n")


def test_msc_kernel_errors_keep_the_dataset_path_context(monkeypatch):
    X, y = _spectra()
    X = scp.NDDataset(np.ones(X.shape), dims=X.dims)
    y = scp.NDDataset(y.data, dims=y.dims)
    messages = []
    for force_dataset_path in (False, True):
        with pytest.raises(SpectroChemPyError) as caught:
            _cross_validate(
                scp.Pipeline(
                    [
                        ("msc", scp.MSCTransformer()),
                        ("pls", scp.PLSRegression(n_components=1, scale=False)),
                    ]
                ),
                X,
                y,
                monkeypatch,
                force_dataset_path=force_dataset_path,
                cv=scp.KFold(n_splits=3),
            )
        messages.append(
            (
                str(caught.value),
                str(caught.value.__cause__),
                type(caught.value.__cause__.__cause__),
                str(caught.value.__cause__.__cause__),
            )
        )
    assert messages[0] == messages[1]
    assert messages[0][0] == "Cross-validation fold 0 failed during fit."


def test_array_path_leaves_template_and_inputs_unchanged():
    X, y = _spectra()
    X_before, y_before = X.copy(), y.copy()
    template = _ESTIMATORS["msc-pls"]()
    backend = template.steps[-1][1]._plsregression
    scp.cross_validate(template, X, y, cv=scp.KFold(n_splits=4))

    assert template.steps[-1][1]._plsregression is backend
    assert not hasattr(backend, "coef_")
    assert not hasattr(template.steps[0][1], "reference_")
    assert not template._fitted
    assert not any(getattr(step, "_fitted", False) for _, step in template.steps)
    _assert_same(X_before, X)
    _assert_same(y_before, y)


def _one_dimensional_target_without_X_coordinates():
    X, y = _spectra(coordinates=False, n_targets=1)
    return X, y


def _offset_target_units():
    X, y = _spectra(n_targets=1, transpose_y=True)
    return X, scp.NDDataset(y.data, dims=y.dims, units="degC")


def _multiple_target_coordinates():
    X, y = _spectra()
    y.set_coordset(
        y=y.coord("y").copy(),
        x=scp.CoordSet(
            scp.Coord([1.0, 2.0], title="a"), scp.Coord([3.0, 4.0], title="b")
        ),
    )
    return X, y


@pytest.mark.parametrize(
    ("make_data", "raises"),
    [
        (_one_dimensional_target_without_X_coordinates, True),
        # Offset-unit predictions raise or not depending on the pint version.
        (_offset_target_units, None),
        (_multiple_target_coordinates, True),
    ],
    ids=["1d-y-no-X-coords", "offset-units", "multi-coordinate-target"],
)
@pytest.mark.parametrize("estimator_name", ["pls", "snv-pls"])
def test_rejected_prediction_geometries_use_the_dataset_path(
    make_data, raises, estimator_name, monkeypatch
):
    X, y = make_data()
    outcomes = []
    for force_dataset_path in (False, True):
        calls = []
        original = cv_module._execute_dataset_folds

        def dataset_spy(*args, _calls=calls, _original=original, **kw):
            _calls.append("dataset")
            return _original(*args, **kw)

        with monkeypatch.context() as patch:
            patch.setattr(cv_module, "_execute_dataset_folds", dataset_spy)
            if force_dataset_path:
                patch.setattr(cv_module, "_array_path_step_axes", lambda *a, **k: None)
            try:
                result = scp.cross_validate(
                    _ESTIMATORS[estimator_name](), X, y, cv=scp.KFold(n_splits=4)
                )
            except SpectroChemPyError as exc:
                outcomes.append(
                    ("error", str(exc), type(exc.__cause__), str(exc.__cause__))
                )
            else:
                outcomes.append(("result", result))
        assert calls == ["dataset"]
    assert outcomes[0][0] == outcomes[1][0]
    if raises is not None:
        assert (outcomes[0][0] == "error") is raises
    if outcomes[0][0] == "error":
        assert outcomes[0] == outcomes[1]
        assert (
            outcomes[0][1] == "Cross-validation fold 0 returned an invalid prediction."
        )
    else:
        _assert_same(outcomes[0][1], outcomes[1][1])


@pytest.mark.parametrize(
    "parameters",
    [
        {"n_components": 0},
        {"n_components": True},
        {"max_iter": -1},
        {"tol": -1.0},
    ],
    ids=["n_components", "n_components-bool", "max_iter", "tol"],
)
@pytest.mark.parametrize("pipeline", [False, True])
def test_invalid_backend_parameters_keep_the_dataset_path_error(
    parameters, pipeline, monkeypatch
):
    X, y = _spectra(coordinates=False)
    errors = []
    for force_dataset_path in (False, True):
        pls = scp.PLSRegression(**parameters)
        estimator = (
            scp.Pipeline([("center", scp.CenterTransformer()), ("pls", pls)])
            if pipeline
            else pls
        )
        with pytest.raises(SpectroChemPyError) as caught:
            _cross_validate(
                estimator,
                X,
                y,
                monkeypatch,
                force_dataset_path=force_dataset_path,
                cv=scp.KFold(n_splits=3),
            )
        chain = []
        error = caught.value
        while error is not None and len(chain) < 6:
            chain.append((type(error), str(error)))
            error = error.__cause__
        errors.append(chain)
    assert errors[0] == errors[1]


def test_two_dimensional_target_without_target_coordinate_uses_the_array_path(
    monkeypatch,
):
    X, y = _spectra()
    y.set_coordset(y=y.coord("y").copy(), x=None)
    estimator = _ESTIMATORS["snv-pls"]
    splitter = scp.KFold(n_splits=4, shuffle=True, random_state=0)

    calls, fast = _selected_path(estimator(), X, y, monkeypatch, cv=splitter)
    reference = _cross_validate(
        estimator(), X, y, monkeypatch, force_dataset_path=True, cv=splitter
    )

    assert calls == ["array"]
    _assert_same(reference, fast)


@pytest.mark.parametrize("partial", ["X", "y"])
@pytest.mark.parametrize("estimator_name", ["pls", "center-pls"])
def test_coordsets_without_an_entry_for_every_dimension_use_the_dataset_path(
    partial, estimator_name, monkeypatch
):
    X, y = _spectra()
    dataset = X if partial == "X" else y
    dataset.set_coordset({"y": dataset.coord("y").copy()})
    outcomes = []
    for force_dataset_path in (False, True):
        with pytest.raises(ValueError) as caught:
            _cross_validate(
                _ESTIMATORS[estimator_name](),
                X,
                y,
                monkeypatch,
                force_dataset_path=force_dataset_path,
                cv=scp.KFold(n_splits=3),
            )
        outcomes.append((type(caught.value), str(caught.value)))
    assert outcomes[0] == outcomes[1]


def _nan_target_coordinate():
    X, y = _spectra()
    y.set_coordset(y=y.coord("y").copy(), x=scp.Coord([np.nan, 1.0], title="target"))
    return X, y, _ESTIMATORS["pls"]


def _datetime_feature_coordinate():
    X, y = _spectra(coordinates=False)
    X.set_coordset(y=None, x=scp.Coord(np.arange(40).astype("datetime64[D]")))
    return X, y, _ESTIMATORS["center-pls"]


def _nan_feature_coordinate():
    X, y = _spectra(coordinates=False)
    X.set_coordset(y=None, x=scp.Coord(np.r_[np.nan, np.linspace(1100.0, 2500.0, 39)]))
    return X, y, _ESTIMATORS["msc-pls"]


@pytest.mark.parametrize(
    "make_case",
    [_nan_target_coordinate, _datetime_feature_coordinate, _nan_feature_coordinate],
    ids=["nan-target-coordinate", "datetime-feature", "nan-feature-msc"],
)
def test_coordinates_rejected_by_dataset_checks_use_the_dataset_path(
    make_case, monkeypatch
):
    X, y, estimator = make_case()
    errors = []
    for force_dataset_path in (False, True):
        with pytest.raises(SpectroChemPyError) as caught:
            _cross_validate(
                estimator(),
                X,
                y,
                monkeypatch,
                force_dataset_path=force_dataset_path,
                cv=scp.KFold(n_splits=3),
            )
        chain = []
        error = caught.value
        while error is not None and len(chain) < 6:
            chain.append((type(error), str(error)))
            error = error.__cause__
        errors.append(chain)
    assert errors[0] == errors[1]
    assert errors[0][0][1].startswith("Cross-validation fold 0")
