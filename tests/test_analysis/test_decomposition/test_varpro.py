# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Public behavior of the variable-projection estimator."""

import os

import numpy as np
import pytest
from numpy.testing import assert_allclose

import spectrochempy as scp
from spectrochempy.analysis._base._analysisbase import NotFittedError
from spectrochempy.analysis._base._result import FitResult
from spectrochempy.utils import docutils as chd


def sequential(time, k1, k2):
    a = np.exp(-k1 * time)
    b = k1 / (k2 - k1) * (np.exp(-k1 * time) - np.exp(-k2 * time))
    return np.column_stack([a, b, 1 - a - b])


def profiles(t, k1, k2):
    return sequential(np.asarray(t.data, dtype=float), k1, k2)


def labeled_profiles(t, k1, k2):
    c = scp.NDDataset(profiles(t, k1, k2), dims=["y", "x"], units="mol/L")
    c.y = t
    c.x = scp.Coord(labels=["A", "B", "C"])
    return c


def declarations(k1=0.3, k2=0.05):
    return {
        "k1": {"value": k1, "bounds": (1e-4, 10.0)},
        "k2": {"value": k2, "bounds": (1e-4, 10.0)},
    }


@pytest.fixture
def X():
    rng = np.random.default_rng(3)
    time = scp.Coord.linspace(0.0, 30.0, 46, title="time", units="min")
    wavelength = scp.Coord.linspace(400.0, 500.0, 21, title="wavelength", units="nm")
    spectra = rng.normal(size=(3, 21))
    data = sequential(time.data, 0.4, 0.08) @ spectra
    data += 1e-3 * rng.normal(size=data.shape)
    return scp.NDDataset(data, coordset=[time, wavelength], units="absorbance")


def test_recovers_rates_and_keeps_coordinates(X):
    fit = scp.VarPro(profiles, declarations()).fit(X)
    rates = fit.fitted_parameters
    assert_allclose([rates["k1"], rates["k2"]], [0.4, 0.08], rtol=1e-3)
    assert fit.n_components == 3
    assert fit.C.shape == (46, 3) and fit.St.shape == (3, 21)
    assert_allclose(fit.C.y.data, X.y.data)
    assert fit.C.y.units == X.y.units
    assert_allclose(fit.St.x.data, X.x.data)
    reconstruction = fit.inverse_transform()
    assert_allclose(reconstruction.data, X.data, atol=5e-3)
    assert fit.result.diagnostics["lack_of_fit"] < 1e-2


def test_result_reports_outputs_and_no_covariance(X):
    fit = scp.VarPro(profiles, declarations()).fit(X)
    result = fit.result
    assert isinstance(result, FitResult)
    assert result.estimator == "VarPro"
    assert result.outputs["parameter_names"] == ("k1", "k2")
    assert set(result.outputs["fitted_parameters"]) == {"k1", "k2"}
    assert result.outputs["residuals"].shape == X.shape
    assert_allclose(
        result.outputs["residuals"].data,
        X.data - fit.inverse_transform().data,
        atol=1e-12,
    )
    diagnostics = result.diagnostics
    assert diagnostics["covariance_reason"] == "not_implemented"
    assert result.covariance is None
    assert diagnostics["n_linear_parameters"] == 3 * 21
    assert diagnostics["degrees_of_freedom"] == 46 * 21 - 2 - 3 * 21


def test_profile_units_and_labels_reach_the_outputs(X):
    fit = scp.VarPro(labeled_profiles, declarations()).fit(X)
    assert list(fit.C.coordset[fit.C.dims[1]].labels) == ["A", "B", "C"]
    assert fit.C.units == scp.ur("mol/L").units
    assert fit.St.units == (scp.ur("absorbance") / scp.ur("mol/L")).units
    assert fit.transform().units == fit.C.units
    estimator = scp.VarPro(labeled_profiles, declarations())
    assert estimator.fit_transform(X).units == fit.C.units


def test_array_input_uses_an_index_coordinate(X):
    seen = []

    def indexed(t, k1, k2):
        seen.append(t)
        return sequential(np.asarray(t.data) * 30.0 / 45.0, k1, k2)

    fit = scp.VarPro(indexed, declarations()).fit(np.asarray(X.data))
    assert_allclose(seen[0].data, np.arange(46.0))
    assert seen[0].units is None
    rates = fit.fitted_parameters
    assert_allclose([rates["k1"], rates["k2"]], [0.4, 0.08], rtol=1e-3)


def test_masks_are_left_out_and_restored(X):
    reference = scp.VarPro(profiles, declarations()).fit(X).fitted_parameters
    masked = X.copy()
    mask = np.zeros(X.shape, dtype=bool)
    mask[:, 4] = True
    mask[10] = True
    mask[20, 7] = True
    masked.mask = mask
    fit = scp.VarPro(profiles, declarations()).fit(masked)
    rates = fit.fitted_parameters
    assert_allclose(
        [rates["k1"], rates["k2"]], [reference["k1"], reference["k2"]], rtol=1e-3
    )
    assert fit.result.diagnostics["n_observations"] == 45 * 20 - 1
    assert fit.C.mask[10].all() and not fit.C.mask[11].any()
    assert fit.St.mask[:, 4].all() and not fit.St.mask[:, 7].any()
    assert np.isnan(fit.X.data[20, 7])


def test_masked_array_entries_are_left_out(X):
    mask = np.zeros(X.shape, dtype=bool)
    mask[3, 5] = True
    data = X.data.copy()
    data[3, 5] = 1e6
    reference = scp.VarPro(profiles, declarations()).fit(X.data).fitted_parameters
    fit = scp.VarPro(profiles, declarations()).fit(np.ma.array(data, mask=mask))
    rates = fit.fitted_parameters
    assert_allclose(
        [rates["k1"], rates["k2"]], [reference["k1"], reference["k2"]], rtol=1e-3
    )
    assert fit.result.diagnostics["n_observations"] == X.size - 1


def test_transform_keeps_masked_fit_usable(X):
    masked = X.copy()
    mask = np.zeros(X.shape, dtype=bool)
    mask[10] = True
    mask[3, 5] = True
    masked.mask = mask
    estimator = scp.VarPro(profiles, declarations())
    C = estimator.fit_transform(masked)
    assert C.shape == (46, 3) and C.mask[10].all()
    assert_allclose(estimator.transform(masked).data, C.data)
    assert np.isnan(estimator.X.data[3, 5])
    assert estimator.result.outputs["residuals"].shape == X.shape
    reconstruction = estimator.inverse_transform()
    assert reconstruction.shape == X.shape and reconstruction.mask[10].all()
    assert estimator.plot_merit() is not None


def test_masked_rows_keep_original_indices_without_coordinate(X):
    data = X.data.copy()
    dataset = scp.NDDataset(data)
    dataset[5] = scp.MASKED
    seen = []

    def indexed(t, k1, k2):
        seen.append(np.asarray(t.data))
        return sequential(np.asarray(t.data) * (30.0 / 45.0), k1, k2)

    fit = scp.VarPro(indexed, declarations()).fit(dataset)
    expected = np.delete(np.arange(46.0), 5)
    assert_allclose(seen[-1], expected)
    rates = fit.fitted_parameters
    assert_allclose([rates["k1"], rates["k2"]], [0.4, 0.08], rtol=1e-2)


def test_complex_and_non_2d_data_are_refused(X):
    estimator = scp.VarPro(profiles, declarations())
    with pytest.raises(TypeError, match="real-valued"):
        estimator.fit(X.data + 1j * X.data)
    with pytest.raises(TypeError, match="real-valued"):
        estimator.fit(scp.NDDataset(X.data + 1j * X.data))
    with pytest.raises(ValueError, match="2-D data"):
        estimator.fit(X[:, 0].squeeze())


def test_log_coordinates_and_solver_options_reach_the_solver(X):
    seen = []

    def recorded(t, k1, k2):
        seen.append(k1)
        return profiles(t, k1, k2)

    def smallest_step(values):
        values = np.asarray(values)
        steps = np.abs(values[:, None] - values[None, :]) / values[None, :]
        return steps[steps > 0].min()

    log = {
        "k1": {"coordinate_transform": "log", "log_reference": 1.0},
        "k2": {"coordinate_transform": "log", "log_reference": 1.0},
    }
    scp.VarPro(recorded, declarations()).fit(X)
    linear_step = smallest_step(seen)
    seen.clear()
    default = scp.VarPro(recorded, declarations(), parameter_coordinates=log).fit(X)
    assert smallest_step(seen) > 100 * linear_step
    fit = scp.VarPro(
        recorded,
        declarations(),
        parameter_coordinates=log,
        solver_options={"gtol": 1e-1},
    ).fit(X)
    assert fit.result.diagnostics["status"] == 1
    assert "gtol" in fit.result.diagnostics["message"]
    assert fit.result.diagnostics["n_calls"] < default.result.diagnostics["n_calls"]


def test_exhausted_budget_is_reported(X):
    diagnostics = scp.VarPro(profiles, declarations(), max_fun_calls=2).fit(X)
    diagnostics = diagnostics.result.diagnostics
    assert diagnostics["status"] == 0
    assert diagnostics["n_calls"] <= 3


def test_inverse_transform_uses_given_profiles(X):
    fit = scp.VarPro(profiles, declarations()).fit(X)
    C, St = fit.C.data, fit.St.data
    assert_allclose(fit.inverse_transform(n_components=2).data, C[:, :2] @ St[:2])
    assert_allclose(fit.inverse_transform(np.zeros((46, 3))).data, 0.0)
    assert_allclose(fit.inverse_transform(fit.transform()).data, C @ St)


def test_transform_does_not_replace_the_fitted_data(X):
    fit = scp.VarPro(profiles, declarations()).fit(X)
    rss = fit.result.diagnostics["rss"]
    assert_allclose(fit.transform(2 * X).data, fit.C.data)
    assert_allclose(fit.X.data, X.data)
    residuals = fit.result.outputs["residuals"].data
    assert_allclose(np.sum(residuals**2), rss, rtol=1e-8)
    with pytest.raises(ValueError, match="shape of the fitted data"):
        fit.transform(X[:20])


def test_lack_of_fit_and_unobserved_channel(X):
    fit = scp.VarPro(profiles, declarations()).fit(X)
    residuals = fit.result.outputs["residuals"].data
    assert_allclose(
        fit.result.diagnostics["lack_of_fit"],
        np.linalg.norm(residuals) / np.linalg.norm(X.data),
        rtol=1e-8,
    )
    data = X.data.copy()
    data[:, 6] = np.nan
    gapped = scp.VarPro(profiles, declarations()).fit(scp.NDDataset(data))
    assert np.isnan(gapped.St.data[:, 6]).all()
    assert np.isfinite(np.delete(gapped.St.data, 6, axis=1)).all()


def test_non_unique_spectra_are_flagged(X):
    masked = X.copy()
    mask = np.zeros(X.shape, dtype=bool)
    mask[2:, 3] = True
    masked.mask = mask
    fit = scp.VarPro(profiles, declarations()).fit(masked)
    assert fit.result.diagnostics["support_limited_channels"] == 1
    assert fit.result.diagnostics["linear_rank_deficient"] is False
    assert fit.St.data[2, 3] == 0.0

    def redundant(t, k1, k2):
        c = profiles(t, k1, k2)
        return np.column_stack([c, np.ones(len(c))])

    closed = scp.VarPro(redundant, declarations()).fit(X)
    diagnostics = closed.result.diagnostics
    assert diagnostics["linear_rank_deficient"] is True
    assert diagnostics["linear_rank"] == 3
    assert closed.n_components == 4
    assert np.sum(np.all(closed.St.data == 0.0, axis=1)) == 1
    residuals = closed.result.outputs["residuals"]
    assert residuals.title == "residuals"
    assert residuals.units == X.units


def test_fixed_parameters_and_warm_start(X):
    parameters = declarations()
    parameters["k2"] = {"value": 0.08, "fixed": True}
    estimator = scp.VarPro(profiles, parameters, max_fun_calls=2)
    first = estimator.fit(X).fitted_parameters
    assert first["k2"] == 0.08
    cold = scp.VarPro(profiles, parameters, max_fun_calls=2)
    cold_first = cold.fit(X).fitted_parameters["k1"]
    assert cold.fit(X).fitted_parameters["k1"] == cold_first
    warm = scp.VarPro(profiles, parameters, max_fun_calls=2, warm_start=True)
    once = warm.fit(X).fitted_parameters["k1"]
    assert once == cold_first
    again = warm.fit(X).fitted_parameters["k1"]
    assert abs(again - 0.4) < abs(once - 0.4)
    assert warm.result.parameters["warm_start"] is True


def test_warm_start_with_log_coordinates(X):
    coordinates = {"k1": {"coordinate_transform": "log", "log_reference": 1.0}}
    parameters = declarations()
    parameters["k2"] = {"value": 0.08, "fixed": True}
    warm = scp.VarPro(
        profiles,
        parameters,
        parameter_coordinates=coordinates,
        max_fun_calls=2,
        warm_start=True,
    )
    once = warm.fit(X).fitted_parameters["k1"]
    again = warm.fit(X).fitted_parameters["k1"]
    assert abs(again - 0.4) < abs(once - 0.4)


def test_invalid_configurations_are_refused():
    with pytest.raises(TypeError, match="callable"):
        scp.VarPro("model", declarations())
    with pytest.raises(ValueError, match="nonempty mapping"):
        scp.VarPro(profiles, {})
    with pytest.raises(ValueError, match="Unsupported VarPro solver options"):
        scp.VarPro(profiles, declarations(), solver_options={"loss": "soft_l1"})
    with pytest.raises(ValueError):
        scp.VarPro(
            profiles,
            declarations(),
            parameter_coordinates={"k1": {"coordinate_transform": "log"}},
        )
    with pytest.raises(ValueError, match="x_scale"):
        scp.VarPro(
            profiles,
            declarations(),
            parameter_coordinates={
                "k1": {"coordinate_transform": "log", "log_reference": 1.0}
            },
            solver_options={"x_scale": 2.0},
        )


def test_model_shape_is_checked(X):
    def wrong(t, k1, k2):
        return scp.NDDataset(np.ones((3, 3)))

    with pytest.raises(ValueError, match="one row per retained observation"):
        scp.VarPro(wrong, declarations()).fit(X)


def test_outputs_require_a_fit():
    estimator = scp.VarPro(profiles, declarations())
    with pytest.raises(NotFittedError):
        _ = estimator.fitted_parameters
    with pytest.raises(NotFittedError):
        _ = estimator.result


@pytest.mark.skipif(
    os.environ.get("PYDEVD_LOAD_VALUES_ASYNC", None),
    reason="debug mode cause error when checking docstrings",
)
def test_VarPro_docstrings():
    chd.PRIVATE_CLASSES = []
    chd.check_docstrings(
        "spectrochempy.analysis.decomposition.varpro",
        obj=scp.VarPro,
        exclude=["EX01", "SA01", "ES01", "PR01", "PR06"],
    )
