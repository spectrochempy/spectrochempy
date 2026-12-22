# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Equivalence of the cross-validation array path with the NDDataset path."""

import dataclasses
import warnings
from collections.abc import Mapping

import numpy as np
import pytest
import scipy.signal
from numpy.testing import assert_allclose
from numpy.testing import assert_array_equal

import spectrochempy as scp
from spectrochempy.analysis import _cross_validation as cv_module
from spectrochempy.utils.exceptions import SpectroChemPyError


def _spectra(
    *,
    coordinates=True,
    transpose_X=False,
    n_targets=2,
    transpose_y=False,
    fortran_X=False,
):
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

    if fortran_X:
        X_values = np.asfortranarray(X_values)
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


# Floating-point values may differ by rounding between the two paths on some
# platforms (BLAS and SIMD reduction order); structure, coordinates, masks,
# indices and labels must be identical.
_RTOL, _ATOL = 1e-10, 1e-12


def _assert_same_values(left, right, path):
    assert left.shape == right.shape and left.dtype == right.dtype, path
    if np.issubdtype(left.dtype, np.inexact):
        assert_array_equal(np.isnan(left), np.isnan(right), err_msg=path)
        assert_allclose(
            left, right, rtol=_RTOL, atol=_ATOL, equal_nan=True, err_msg=path
        )
    else:
        assert_array_equal(left, right, err_msg=path, strict=True)


def _assert_same(left, right, path="result", skip=()):
    if isinstance(left, scp.NDDataset | scp.Coord):
        assert type(left) is type(right), path
        assert left.dims == right.dims, path
        assert left.shape == right.shape, path
        assert left.title == right.title, path
        assert str(left.units) == str(right.units), path
        assert left.dtype == right.dtype, path
        if isinstance(left, scp.Coord):
            assert_array_equal(left.data, right.data, err_msg=path, strict=True)
        else:
            _assert_same_values(np.asarray(left.data), np.asarray(right.data), path)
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
        assert type(left) is type(right), path
        _assert_same_values(left, right, path)
        assert left.flags.writeable == right.flags.writeable, path
        return
    if isinstance(left, float):
        assert type(left) is type(right), path
        if np.isnan(left):
            assert np.isnan(right), path
        else:
            assert_allclose(left, right, rtol=_RTOL, atol=_ATOL, err_msg=path)
        return
    assert left == right, path


def _cross_validate(estimator, X, y, monkeypatch, *, force_dataset_path, **kwargs):
    with monkeypatch.context() as patch:
        if force_dataset_path:
            patch.setattr(cv_module, "_array_path_plan", lambda *a, **k: None)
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


def _irregular_feature_coordinate(X):
    X = X.copy()
    values = np.asarray(X.coord("x")._data)
    X.x = scp.Coord(
        values + np.linspace(0.0, 30.0, values.size) ** 2 / 30.0, units="nm"
    )
    return X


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
            "savgol-derivative-on-irregular-coordinate",
            lambda: scp.Pipeline(
                [
                    ("sg", scp.SavGolTransformer(size=7, order=2, deriv=1)),
                    ("pls", scp.PLSRegression(n_components=2, scale=False)),
                ]
            ),
            _irregular_feature_coordinate,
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
        cv_module._array_path_plan(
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


def _sample_coordinates_that_diverge_after_slicing():
    X, y = _spectra()
    X, y = X[:8], y[:8]
    samples = [0.0001234, 1000, 1005, 2000, 3005, 4000, 5005, 6000]
    X.y = scp.Coord(samples, rounding=False)
    y.y = scp.Coord(samples, rounding=True)
    np.testing.assert_array_equal(X.y.data, y.y.data)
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
        (_one_dimensional_target_without_X_coordinates, False),
        # Offset-unit predictions raise or not depending on the pint version.
        (_offset_target_units, None),
        (_multiple_target_coordinates, True),
        (_sample_coordinates_that_diverge_after_slicing, True),
    ],
    ids=[
        "1d-y-no-X-coords",
        "offset-units",
        "multi-coordinate-target",
        "fold-rounding",
    ],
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
                patch.setattr(cv_module, "_array_path_plan", lambda *a, **k: None)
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


# Block A: every allowlisted intermediate transformer
# ----------------------------------------------------


def _pls(n_components=3):
    return scp.PLSRegression(n_components=n_components, scale=False)


_OBSERVATION_LOCAL_STEPS = {
    "sg0": lambda: scp.SavGolTransformer(size=7, order=2),
    "sg1": lambda: scp.SavGolTransformer(size=7, order=2, deriv=1),
    "sg2": lambda: scp.SavGolTransformer(size=9, order=3, deriv=2),
    "sg1-delta": lambda: scp.SavGolTransformer(size=7, order=2, deriv=1, delta=-2.0),
    "sg1-mirror": lambda: scp.SavGolTransformer(
        size=7, order=2, deriv=1, mode="mirror"
    ),
    "sg1-mirror-split": lambda: scp.SavGolTransformer(
        size=7, order=2, deriv=1, mode="mirror", mask_policy="split"
    ),
    "sg-explicit": lambda: scp.SavGolTransformer(
        size=7, order=1, polynomial_order=3, derivative_order=2
    ),
    "sg-explicit-split": lambda: scp.SavGolTransformer(
        size=7,
        order=1,
        polynomial_order=3,
        derivative_order=2,
        mode="mirror",
        mask_policy="split",
    ),
    "window": lambda: scp.SpectralWindowTransformer(1400.0, 2200.0),
    "window-open": lambda: scp.SpectralWindowTransformer(None, 2000.0),
    "log1p": lambda: scp.LogTransformer(),
    "snv": lambda: scp.SNVTransformer(),
    "normalize-max": lambda: scp.NormalizeTransformer(method="max"),
    "normalize-sum": lambda: scp.NormalizeTransformer(method="sum"),
    "normalize-vector": lambda: scp.NormalizeTransformer(method="vector"),
    "normalize-minmax": lambda: scp.NormalizeTransformer(method="minmax"),
    "msc-reference": lambda: scp.MSCTransformer(
        reference=np.linspace(0.4, 1.6, 40) + np.sin(np.linspace(0.0, 6.0, 40))
    ),
}

_FOLD_LEARNING_STEPS = {
    "center": lambda: scp.CenterTransformer(),
    "autoscale": lambda: scp.AutoscaleTransformer(),
    "pareto": lambda: scp.ParetoScaleTransformer(),
    "range": lambda: scp.RangeScaleTransformer(),
    "robust": lambda: scp.RobustScaleTransformer(),
    "normalize-y": lambda: scp.NormalizeTransformer(method="vector", dim="y"),
    "normalize-y-minmax": lambda: scp.NormalizeTransformer(method="minmax", dim="y"),
    "msc": lambda: scp.MSCTransformer(),
    "log": lambda: scp.LogTransformer(method="log"),
}

_BLOCK_A_GEOMETRIES = [
    {},
    {"transpose_X": True},
    {"n_targets": 1},
]


def _error_chain(error):
    chain = []
    while error is not None:
        chain.append((type(error), str(error)))
        error = error.__cause__
    return chain


def _assert_same_outcome(estimator, X, y, monkeypatch, *, expected_path, **kwargs):
    try:
        calls, fast = _selected_path(estimator(), X, y, monkeypatch, **kwargs)
    except SpectroChemPyError as exc:
        fast_error = _error_chain(exc)
    else:
        fast_error = None
        assert calls == [expected_path]
    try:
        reference = _cross_validate(
            estimator(), X, y, monkeypatch, force_dataset_path=True, **kwargs
        )
    except SpectroChemPyError as exc:
        assert fast_error == _error_chain(exc)
        return "error"
    assert fast_error is None
    _assert_same(reference, fast)
    return "result"


@pytest.mark.parametrize("step_name", sorted(_OBSERVATION_LOCAL_STEPS))
@pytest.mark.parametrize(
    "geometry",
    [*_BLOCK_A_GEOMETRIES, {"fortran_X": True}, {"coordinates": False}],
    ids=["coords", "transposed-X", "1d-y", "fortran-X", "no-coords"],
)
def test_leading_observation_local_steps(step_name, geometry, monkeypatch):
    X, y = _spectra(**geometry)
    if geometry.get("fortran_X"):
        assert X.dims == ["y", "x"] and not X.data.flags.c_contiguous
    applied = []
    original = cv_module._apply_leading_steps

    def spy(steps, dataset):
        applied.append([name for name, _ in steps])
        return original(steps, dataset)

    monkeypatch.setattr(cv_module, "_apply_leading_steps", spy)

    def estimator():
        return scp.Pipeline(
            [
                ("first", _OBSERVATION_LOCAL_STEPS[step_name]()),
                ("center", scp.CenterTransformer()),
                ("pls", _pls()),
            ]
        )

    outcome = _assert_same_outcome(
        estimator,
        X,
        y,
        monkeypatch,
        expected_path="array",
        cv=scp.KFold(n_splits=4, shuffle=True, random_state=2),
        metrics=_ALL_METRICS,
    )
    if geometry.get("coordinates") is False and step_name.startswith(("sg", "window")):
        assert outcome == "error"
        return
    assert outcome == "result"
    interpolated_edges = step_name in ("sg0", "sg1", "sg1-delta", "sg2", "sg-explicit")
    hoisted = not interpolated_edges and not (
        geometry.get("transpose_X") or geometry.get("fortran_X")
    )
    assert applied == ([["first"]] if hoisted else [])


@pytest.mark.parametrize(
    "step_name", sorted({**_OBSERVATION_LOCAL_STEPS, **_FOLD_LEARNING_STEPS})
)
@pytest.mark.parametrize(
    "geometry",
    [*_BLOCK_A_GEOMETRIES, {"coordinates": False}],
    ids=["coords", "transposed-X", "1d-y", "no-coords"],
)
def test_array_kernels_after_a_fold_learning_step(step_name, geometry, monkeypatch):
    X, y = _spectra(**geometry)
    make_step = {**_OBSERVATION_LOCAL_STEPS, **_FOLD_LEARNING_STEPS}[step_name]
    first = scp.RangeScaleTransformer if step_name == "log" else scp.CenterTransformer

    def estimator():
        return scp.Pipeline(
            [("first", first()), ("second", make_step()), ("pls", _pls())]
        )

    outcome = _assert_same_outcome(
        estimator,
        X,
        y,
        monkeypatch,
        expected_path="array",
        cv=scp.KFold(n_splits=4, shuffle=True, random_state=2),
        metrics=_ALL_METRICS,
    )
    needs_coordinates = step_name.startswith(("sg", "window"))
    without_coordinates = geometry.get("coordinates") is False
    assert outcome == (
        "error" if needs_coordinates and without_coordinates else "result"
    )


@pytest.mark.parametrize("step_name", sorted(_FOLD_LEARNING_STEPS))
def test_fold_learning_steps_in_first_position_use_array_kernels(
    step_name, monkeypatch
):
    X, y = _spectra()
    applied = []
    monkeypatch.setattr(cv_module, "_apply_leading_steps", lambda *a: applied.append(a))

    def estimator():
        return scp.Pipeline(
            [("first", _FOLD_LEARNING_STEPS[step_name]()), ("pls", _pls())]
        )

    outcome = _assert_same_outcome(
        estimator,
        X,
        y,
        monkeypatch,
        expected_path="array",
        cv=scp.LeaveOneOut(),
        metrics=_ALL_METRICS,
    )
    assert outcome == "result"
    assert applied == []


@pytest.mark.parametrize(
    "steps",
    [
        lambda: [scp.LogTransformer(method="log")],
        lambda: [scp.RangeScaleTransformer(), scp.LogTransformer("log", eps=1e-3)],
    ],
    ids=["log", "range+log"],
)
def test_log_offset_depends_on_each_fold_subset(steps, monkeypatch):
    X, y = _spectra()
    X[5, 10] = 0.0

    def estimator():
        return scp.Pipeline(
            [(f"step{index}", step) for index, step in enumerate(steps())]
            + [("pls", _pls())]
        )

    outcome = _assert_same_outcome(
        estimator,
        X,
        y,
        monkeypatch,
        expected_path="array",
        cv=scp.KFold(n_splits=4),
        metrics=_ALL_METRICS,
    )
    assert outcome == "result"


@pytest.mark.parametrize(
    "steps",
    [
        ["sg1-mirror", "snv"],
        ["window", "sg1-mirror", "normalize-vector"],
        ["snv", "sg1-mirror-split", "msc-reference"],
    ],
    ids=lambda steps: "+".join(steps),
)
def test_several_leading_steps_are_applied_once(steps, monkeypatch):
    X, y = _spectra()
    applied = []
    original = cv_module._apply_leading_steps

    def spy(leading, dataset):
        applied.append([name for name, _ in leading])
        return original(leading, dataset)

    monkeypatch.setattr(cv_module, "_apply_leading_steps", spy)

    def estimator():
        return scp.Pipeline(
            [(name, _OBSERVATION_LOCAL_STEPS[name]()) for name in steps]
            + [("pls", _pls())]
        )

    outcome = _assert_same_outcome(
        estimator,
        X,
        y,
        monkeypatch,
        expected_path="array",
        cv=scp.KFold(n_splits=5, shuffle=True, random_state=4),
    )
    assert outcome == "result"
    assert applied == [steps]


def test_window_in_the_middle_changes_the_geometry_of_later_steps(monkeypatch):
    X, y = _spectra()

    def estimator():
        return scp.Pipeline(
            [
                ("center", scp.CenterTransformer()),
                ("window", scp.SpectralWindowTransformer(1300.0, 2300.0)),
                ("sg", scp.SavGolTransformer(size=5, order=2, deriv=1)),
                ("scale", scp.AutoscaleTransformer()),
                ("pls", _pls()),
            ]
        )

    outcome = _assert_same_outcome(
        estimator,
        X,
        y,
        monkeypatch,
        expected_path="array",
        cv=scp.KFold(n_splits=4, shuffle=True, random_state=5),
        metrics=_ALL_METRICS,
    )
    assert outcome == "result"


@pytest.mark.parametrize(
    ("case", "make_data", "steps"),
    [
        ("spectral-step-without-coordinates", {"coordinates": False}, ["sg1"]),
        ("window-without-coordinates", {"coordinates": False}, ["window"]),
        ("center-along-features", {}, ["center-x"]),
        ("autoscale-along-features", {}, ["autoscale-x"]),
        ("savgol-interp-split", {}, ["sg1-split"]),
        ("spectral-steps-on-transposed-X", {"transpose_X": True}, ["sg1", "snv"]),
    ],
)
def test_unsupported_configurations_keep_dataset_outcomes(
    case, make_data, steps, monkeypatch
):
    X, y = _spectra(**make_data)
    factories = {
        **_OBSERVATION_LOCAL_STEPS,
        "center-x": lambda: scp.CenterTransformer(dim="x"),
        "autoscale-x": lambda: scp.AutoscaleTransformer(dim="x"),
        "sg1-split": lambda: scp.SavGolTransformer(
            size=9, order=3, deriv=1, mask_policy="split"
        ),
    }

    def estimator():
        return scp.Pipeline(
            [(name, factories[name]()) for name in steps] + [("pls", _pls())]
        )

    expected = "array" if case == "spectral-steps-on-transposed-X" else "dataset"
    _assert_same_outcome(
        estimator,
        X,
        y,
        monkeypatch,
        expected_path=expected,
        cv=scp.KFold(n_splits=4),
    )


def test_dataset_path_step_is_reported(monkeypatch):
    X, y = _spectra()
    messages = []
    monkeypatch.setattr(cv_module, "info_", lambda message: messages.append(message))
    estimator = scp.Pipeline(
        [("center", scp.CenterTransformer(dim="x")), ("pls", _pls())]
    )
    with pytest.raises(SpectroChemPyError):
        scp.cross_validate(estimator, X, y, cv=scp.KFold(n_splits=4))
    assert len(messages) == 1
    assert "'center'" in messages[0] and "CenterTransformer" in messages[0]


@pytest.mark.parametrize(
    ("steps", "transform"),
    [
        (
            lambda: [
                scp.LogTransformer(method="log"),
                scp.SavGolTransformer(
                    size=7, order=2, mode="mirror", mask_policy="split"
                ),
            ],
            lambda X: X - 0.8,
        ),
        (
            lambda: [
                scp.CenterTransformer(),
                scp.LogTransformer(),
                scp.SavGolTransformer(
                    size=7, order=2, mode="nearest", mask_policy="split"
                ),
            ],
            lambda X: X * 5.0,
        ),
    ],
    ids=["log-then-split-savgol", "log1p-then-split-savgol"],
)
@pytest.mark.parametrize("geometry", ["rows", "transposed-X", "transposed-back"])
def test_split_savgol_on_non_finite_values_keeps_dataset_error(
    steps, transform, geometry, monkeypatch
):
    X, y = _spectra(transpose_X=geometry == "transposed-X")
    if geometry == "transposed-back":
        X = X.T.T.copy()
    X = transform(X)

    def estimator():
        return scp.Pipeline(
            [(f"s{index}", step) for index, step in enumerate(steps())]
            + [("pls", _pls())]
        )

    caught = []
    for force in (False, True):
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            with monkeypatch.context() as patch:
                if force:
                    patch.setattr(cv_module, "_array_path_plan", lambda *a, **k: None)
                with pytest.raises(SpectroChemPyError) as error:
                    scp.cross_validate(
                        estimator(),
                        X,
                        y,
                        cv=scp.KFold(n_splits=4, shuffle=True, random_state=0),
                    )
        caught.append(
            (
                _error_chain(error.value),
                [(w.category, str(w.message)) for w in records],
            )
        )
    assert caught[0] == caught[1]
    assert "savgol filter on dimension" in str(caught[0][0])


@pytest.mark.parametrize(
    ("step", "transform"),
    [
        (
            lambda: scp.SavGolTransformer(size=5, order=2, deriv=1, mode="mirror"),
            _irregular_feature_coordinate,
        ),
        (lambda: scp.LogTransformer(), lambda X: X - 2.0),
    ],
    ids=["savgol-irregular-coordinate", "log1p-below-minus-one"],
)
def test_warning_in_a_leading_step_keeps_dataset_warnings(step, transform, monkeypatch):
    X, y = _spectra()
    X = transform(X)
    messages = []
    monkeypatch.setattr(cv_module, "info_", lambda message: messages.append(message))

    def estimator():
        return scp.Pipeline(
            [("first", step()), ("center", scp.CenterTransformer()), ("pls", _pls())]
        )

    def run(**kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                scp.cross_validate(
                    estimator(), X, y, cv=scp.KFold(n_splits=4), **kwargs
                )
            except SpectroChemPyError as exc:
                outcome = str(exc)
            else:
                outcome = "result"
        return outcome, [(w.category, str(w.message)) for w in caught]

    calls = []
    original = cv_module._execute_dataset_folds

    def dataset_spy(*args, **kw):
        calls.append("dataset")
        return original(*args, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(cv_module, "_execute_dataset_folds", dataset_spy)
        fast = run()
    with monkeypatch.context() as patch:
        patch.setattr(cv_module, "_array_path_plan", lambda *args, **kw: None)
        reference = run()
    assert calls == ["dataset"]
    assert fast[1]
    assert fast == reference
    assert messages == []


@pytest.mark.parametrize(
    "parameters",
    [{"delta": np.float32(0.1), "deriv": 1}, {"cval": np.float32(1.0)}],
    ids=["float32-delta", "float32-cval"],
)
def test_savgol_parameters_rejected_by_the_filter_keep_dataset_error(
    parameters, monkeypatch
):
    X, y = _spectra()

    def estimator():
        return scp.Pipeline(
            [
                ("center", scp.CenterTransformer()),
                (
                    "sg",
                    scp.SavGolTransformer(
                        size=7, order=2, mode="constant", **parameters
                    ),
                ),
                ("pls", _pls()),
            ]
        )

    outcome = _assert_same_outcome(
        estimator,
        X,
        y,
        monkeypatch,
        expected_path="dataset",
        cv=scp.KFold(n_splits=4),
    )
    assert outcome == "error"


def test_split_savgol_keeps_the_spectrum_context_of_scipy_errors(monkeypatch):
    X, y = _spectra()
    savgol_filter = scipy.signal.savgol_filter
    calls = []

    def failing(data, *args, **kwargs):
        calls.append(np.shape(data))
        if len(calls) > 3:
            raise ValueError("simulated SciPy failure")
        return savgol_filter(data, *args, **kwargs)

    def estimator():
        return scp.Pipeline(
            [
                ("center", scp.CenterTransformer()),
                (
                    "sg",
                    scp.SavGolTransformer(
                        size=7, order=2, mode="mirror", mask_policy="split"
                    ),
                ),
                ("pls", _pls()),
            ]
        )

    chains = []
    for force in (False, True):
        calls.clear()
        with monkeypatch.context() as patch:
            patch.setattr(scipy.signal, "savgol_filter", failing)
            if force:
                patch.setattr(cv_module, "_array_path_plan", lambda *a, **k: None)
            with pytest.raises(SpectroChemPyError) as error:
                scp.cross_validate(estimator(), X, y, cv=scp.KFold(n_splits=4))
        chains.append(_error_chain(error.value))
    assert chains[0] == chains[1]
    assert "spectrum (3,), segment [0:40): simulated SciPy failure" in str(chains[0])
