"""Tests for the public MCRALS convergence criteria."""

import inspect

import numpy as np
import pytest

from spectrochempy.analysis.decomposition.mcrals import MCRALS


def _exact_rank_one_problem():
    C = np.array([[1.0], [2.0], [3.0]])
    St = np.array([[2.0, 1.0, 4.0]])
    return C @ St, 1.1 * C


def test_convergence_tolerance_defaults_signature_and_docstring():
    mcr = MCRALS()
    signature = inspect.signature(MCRALS)

    assert mcr.tol_residual_change == 1.0e-3
    assert mcr.tol_reconstruction_error is None
    assert mcr.tol_profile_change is None
    assert signature.parameters["tol_residual_change"].default == 1.0e-3
    assert signature.parameters["tol_reconstruction_error"].default is None
    assert signature.parameters["tol_profile_change"].default is None
    assert "tol" not in signature.parameters
    for name in (
        "tol_residual_change",
        "tol_reconstruction_error",
        "tol_profile_change",
    ):
        assert name in MCRALS.__doc__


def test_legacy_tol_is_converted_from_percent():
    with pytest.warns(FutureWarning, match="tol_residual_change"):
        mcr = MCRALS(tol=0.25)

    assert mcr.tol == 0.25
    assert mcr.tol_residual_change == 2.5e-3

    with pytest.warns(FutureWarning, match="tol_residual_change"):
        mcr.tol = 2.0
    assert mcr.tol_residual_change == 2.0e-2


def test_legacy_and_modern_residual_tolerances_are_mutually_exclusive():
    with pytest.raises(ValueError, match="Cannot specify both"):
        MCRALS(tol=0.1, tol_residual_change=1.0e-3)


def test_profile_change_ignores_reciprocal_scale_and_sign():
    C = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0]])
    St = np.array([[2.0, 1.0], [4.0, 3.0]])
    scales = np.array([-2.0, 5.0])

    changed_C = C * scales
    changed_St = St / scales[:, None]

    assert MCRALS._relative_profile_change(C, St, changed_C, changed_St) < 1.0e-14


def test_reconstruction_error_can_stop_fit_and_is_reported():
    X, C0 = _exact_rank_one_problem()
    mcr = MCRALS(
        constraints=[],
        tol_residual_change=None,
        tol_reconstruction_error=1.0e-12,
        max_iter=5,
    )

    mcr.fit(X, C0)
    diagnostics = mcr.result.diagnostics

    assert diagnostics["converged"]
    assert diagnostics["convergence_reason"] == "reconstruction_error"
    assert diagnostics["reconstruction_error"] < 1.0e-12
    assert np.isfinite(diagnostics["residual_change"])
    assert "profile_change" in diagnostics


def test_info_log_uses_relative_stopping_diagnostics():
    X, C0 = _exact_rank_one_problem()
    mcr = MCRALS(
        constraints=[],
        tol_residual_change=None,
        tol_reconstruction_error=1.0e-12,
        max_iter=5,
        log_level="INFO",
    )

    mcr.fit(X, C0)

    assert "reconstruction_error" in mcr.log
    assert "residual_change" in mcr.log
    assert "profile_change" in mcr.log
    assert "trend" in mcr.log
    assert "RSE / PCA" not in mcr.log
    assert "%change" not in mcr.log
    assert "Converged on reconstruction_error:" in mcr.log
    assert "tol_reconstruction_error=1.000000e-12" in mcr.log


def test_profile_change_can_stop_fit():
    X, C0 = _exact_rank_one_problem()
    mcr = MCRALS(
        constraints=[],
        tol_residual_change=None,
        tol_profile_change=1.0e-12,
        max_iter=5,
    )

    mcr.fit(X, C0)

    assert mcr.result.diagnostics["converged"]
    assert mcr.result.diagnostics["convergence_reason"] == "profile_change"


def test_all_convergence_criteria_cannot_be_disabled():
    X, C0 = _exact_rank_one_problem()
    mcr = MCRALS(
        constraints=[],
        tol_residual_change=None,
        tol_reconstruction_error=None,
        tol_profile_change=None,
    )

    with pytest.raises(ValueError, match="At least one"):
        mcr.fit(X, C0)


def test_info_log_summarizes_active_constraints_at_fit_start():
    X, C0 = _exact_rank_one_problem()
    mcr = MCRALS(max_iter=2, log_level="INFO")

    start = len(mcr.log)
    mcr.fit(X, C0)

    log = mcr.log[start:]
    assert "Active constraints:" in log
    assert "NonNegative(profile='C'" in log
    assert "Unimodal(profile='C'" in log
    assert "NonNegative(profile='St'" in log
    assert log.index("Active constraints:") < log.index("ALS optimisation log")


def test_info_log_reports_no_active_constraints():
    X, C0 = _exact_rank_one_problem()
    mcr = MCRALS(constraints=[], max_iter=2, log_level="INFO")

    start = len(mcr.log)
    mcr.fit(X, C0)

    assert "Active constraints: none" in mcr.log[start:]


def test_info_log_does_not_list_unsupported_constraints():
    from spectrochempy.analysis.decomposition.mcrals_constraints import Monotonic

    X, C0 = _exact_rank_one_problem()
    mcr = MCRALS(
        constraints=[Monotonic(profile="St", direction="increasing")],
        max_iter=2,
        log_level="INFO",
    )

    start = len(mcr.log)
    with pytest.raises(NotImplementedError, match="Monotonic"):
        mcr.fit(X, C0)

    assert "Active constraints" not in mcr.log[start:]


def _three_component_problem(seed=0, noise=0.01):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 10.0, 60)
    a = np.exp(-0.5 * t)
    b = 0.5 * t * np.exp(-0.5 * t)
    C = np.c_[a, b, 1.0 - a - b]
    x = np.linspace(0.0, 1.0, 80)
    St = np.vstack([np.exp(-(((x - c) / 0.1) ** 2)) for c in (0.3, 0.5, 0.7)])
    X = C @ St + noise * rng.standard_normal((60, 80))
    return X, C, St


def _svd_reference(X, k):
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    X_k = (U[:, :k] * s[:k]) @ Vt[:k]
    return X_k, np.linalg.norm(X - X_k) / np.linalg.norm(X)


def test_svd_reconstruction_diagnostics_are_reported():
    from spectrochempy.analysis import constraints as mc

    X, _, St = _three_component_problem()
    mcr = MCRALS(
        constraints=[mc.NonNegative("C"), mc.NonNegative("St")],
        solver_C="nnls",
        solver_St="nnls",
    )
    mcr.fit(X, St + 0.05)
    diagnostics = mcr.result.diagnostics

    X_k, bound = _svd_reference(X, 3)
    assert diagnostics["svd_reconstruction_error"] == pytest.approx(bound, rel=1e-10)
    assert (
        diagnostics["svd_reconstruction_error"] <= diagnostics["reconstruction_error"]
    )

    Xhat = mcr.inverse_transform().data
    assert diagnostics["reconstruction_error"] == pytest.approx(
        np.linalg.norm(X - Xhat) / np.linalg.norm(X), rel=1e-10
    )
    assert diagnostics["svd_distance"] == pytest.approx(
        np.linalg.norm(Xhat - X_k) / np.linalg.norm(X_k), rel=1e-10
    )


def test_unconstrained_fit_reaches_the_svd_bound():
    X, C, _ = _three_component_problem()
    mcr = MCRALS(
        constraints=[],
        tol_residual_change=None,
        tol_reconstruction_error=None,
        tol_profile_change=1.0e-10,
        max_iter=500,
    )
    mcr.fit(X, C + 0.05)
    diagnostics = mcr.result.diagnostics

    assert diagnostics["converged"]
    assert diagnostics["reconstruction_error"] == pytest.approx(
        diagnostics["svd_reconstruction_error"], rel=1e-6
    )
    assert diagnostics["svd_distance"] < 1e-6


def test_svd_bound_reveals_unsuited_default_constraints():
    # Independent samples resolved with the default constraints, which
    # include the unimodality of every concentration profile.
    rng = np.random.default_rng(1)
    _, _, St = _three_component_problem()
    X = rng.random((40, 3)) @ St + 0.005 * rng.standard_normal((40, 80))
    mcr = MCRALS()
    mcr.fit(X, St + 0.05)
    diagnostics = mcr.result.diagnostics

    assert diagnostics["svd_reconstruction_error"] < 0.05
    assert (
        diagnostics["reconstruction_error"]
        > 10 * diagnostics["svd_reconstruction_error"]
    )
    assert diagnostics["svd_distance"] > 0.1


def test_svd_bound_uses_the_augmented_matrix():
    from spectrochempy import NDDataset
    from spectrochempy.analysis import constraints as mc

    X, _, St = _three_component_problem()
    mcr = MCRALS(
        constraints=[mc.NonNegative("C"), mc.NonNegative("St")],
        solver_C="nnls",
        solver_St="nnls",
    )
    mcr.fit([NDDataset(X[:30]), NDDataset(X[30:])], St + 0.05, augmentation="vertical")

    _, bound = _svd_reference(X, 3)
    assert mcr.result.diagnostics["svd_reconstruction_error"] == pytest.approx(
        bound, rel=1e-10
    )


def test_info_log_reports_svd_bound_and_svd_distance():
    from spectrochempy.analysis import constraints as mc

    X, _, St = _three_component_problem()
    mcr = MCRALS(
        constraints=[mc.NonNegative("C"), mc.NonNegative("St")],
        solver_C="nnls",
        solver_St="nnls",
        max_iter=3,
        log_level="INFO",
    )

    start = len(mcr.log)
    mcr.fit(X, St + 0.05)
    log = mcr.log[start:]

    _, bound = _svd_reference(X, 3)
    assert "Truncated SVD reconstruction error with 3 components" in log
    assert f"{bound:.6e}" in log
    assert log.index("SVD reconstruction error") < log.index("ALS optimisation log")
    assert "svd_distance" in log

    # the svd_distance column of the last iteration is the final diagnostic
    rows = [line.split() for line in log.splitlines()]
    rows = [r for r in rows if len(r) == 6 and r[0].isdigit()]
    assert int(rows[-1][0]) == mcr.result.diagnostics["n_iter"]
    assert mcr.result.diagnostics["svd_distance"] > 1e-3
    assert float(rows[-1][2]) == pytest.approx(
        mcr.result.diagnostics["svd_distance"], rel=1e-6, abs=0
    )


def test_svd_bound_horizontal_augmentation_and_masked_rows():
    from spectrochempy import MASKED
    from spectrochempy import NDDataset
    from spectrochempy.analysis import constraints as mc

    X, C, St = _three_component_problem()
    constraints = [mc.NonNegative("C"), mc.NonNegative("St")]

    mcr = MCRALS(constraints=constraints, solver_C="nnls", solver_St="nnls")
    mcr.fit(
        [NDDataset(X[:, :40]), NDDataset(X[:, 40:])],
        C + 0.05,
        augmentation="horizontal",
    )
    assert mcr.result.diagnostics["svd_reconstruction_error"] == pytest.approx(
        _svd_reference(X, 3)[1], rel=1e-10
    )

    masked = NDDataset(X)
    masked[5] = MASKED
    mcr = MCRALS(constraints=constraints, solver_C="nnls", solver_St="nnls")
    mcr.fit(masked, St + 0.05)
    assert mcr.result.diagnostics["svd_reconstruction_error"] == pytest.approx(
        _svd_reference(np.delete(X, 5, axis=0), 3)[1], rel=1e-10
    )


def test_svd_bound_is_zero_with_as_many_components_as_variables():
    from spectrochempy.analysis import constraints as mc

    # Data with negative values: the non-negative factors cannot reproduce
    # them, so the reconstruction error stays large while X_svd = X.
    rng = np.random.default_rng(2)
    X = rng.random((20, 3)) - 0.5
    mcr = MCRALS(
        constraints=[mc.NonNegative("C"), mc.NonNegative("St")],
        solver_C="nnls",
        solver_St="nnls",
        max_iter=5,
    )
    mcr.fit(X, rng.random((20, 3)))
    diagnostics = mcr.result.diagnostics

    assert diagnostics["svd_reconstruction_error"] < 1e-12
    assert diagnostics["reconstruction_error"] > 0.1
    assert diagnostics["svd_distance"] == pytest.approx(
        diagnostics["reconstruction_error"], rel=1e-10, abs=0
    )


def test_truncated_svd_paths(monkeypatch):
    import scipy.sparse.linalg

    calls = []
    svds = scipy.sparse.linalg.svds

    def spy(*args, **kwargs):
        calls.append(args[0].shape)
        return svds(*args, **kwargs)

    monkeypatch.setattr(scipy.sparse.linalg, "svds", spy)
    rng = np.random.default_rng(3)

    # large matrix, few components: ARPACK, deterministic
    X = rng.random((1000, 3)) @ rng.random((3, 1000)) + 0.01 * rng.random((1000, 1000))
    scores, loadings = MCRALS._truncated_svd(X, 3)
    assert calls == [(1000, 1000)]
    X_k, bound = _svd_reference(X, 3)
    np.testing.assert_allclose(scores @ loadings, X_k, rtol=0, atol=1e-10)
    assert MCRALS._relative_error(X, scores @ loadings) == pytest.approx(
        bound, rel=1e-10, abs=0
    )
    again = MCRALS._truncated_svd(X, 3)
    np.testing.assert_allclose(again[0], scores, rtol=0, atol=1e-12)
    np.testing.assert_allclose(again[1], loadings, rtol=0, atol=1e-12)

    # large matrix, many components: LAPACK
    scores, loadings = MCRALS._truncated_svd(rng.random((1000, 1000)), 150)
    assert len(calls) == 2
    assert loadings.shape == (150, 1000)

    # small matrix: LAPACK; the kept loadings do not hold the full Vt
    scores, loadings = MCRALS._truncated_svd(rng.random((200, 3000)), 3)
    assert len(calls) == 2
    assert loadings.flags["OWNDATA"]
    assert loadings.shape == (3, 3000)

    # zero data
    scores, loadings = MCRALS._truncated_svd(np.zeros((10, 5)), 2)
    assert not scores.any()
    assert not loadings.any()
    assert (
        MCRALS._distance_to_svd(np.zeros((10, 2)), np.zeros((2, 5)), scores, loadings)
        == 0.0
    )


def test_svd_errors_give_nan_diagnostics(monkeypatch):
    import scipy.sparse.linalg

    def lapack_failure(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    def arpack_failure(*args, **kwargs):
        raise scipy.sparse.linalg.ArpackNoConvergence("no convergence", None, None)

    rng = np.random.default_rng(4)
    monkeypatch.setattr(scipy.sparse.linalg, "svds", arpack_failure)
    assert MCRALS._truncated_svd(rng.random((1000, 1000)), 3) == (None, None)

    X, _, St = _three_component_problem()
    monkeypatch.setattr(np.linalg, "svd", lapack_failure)
    assert MCRALS._truncated_svd(X, 3) == (None, None)
    mcr = MCRALS(constraints=[], max_iter=3)
    mcr.fit(X, St + 0.05)
    assert np.isnan(mcr.result.diagnostics["svd_reconstruction_error"])
    assert np.isnan(mcr.result.diagnostics["svd_distance"])


def test_svd_failure_gives_nan_diagnostics_and_does_not_change_the_fit(monkeypatch):
    from spectrochempy.analysis import constraints as mc

    X, _, St = _three_component_problem()

    def fit():
        mcr = MCRALS(
            constraints=[mc.NonNegative("C"), mc.NonNegative("St")],
            solver_C="nnls",
            solver_St="nnls",
            log_level="INFO",
        )
        start = len(mcr.log)
        mcr.fit(X, St + 0.05)
        return mcr, mcr.log[start:]

    reference, _ = fit()
    monkeypatch.setattr(
        MCRALS, "_truncated_svd", staticmethod(lambda X, k: (None, None))
    )
    failed, log = fit()

    assert np.isnan(failed.result.diagnostics["svd_reconstruction_error"])
    assert np.isnan(failed.result.diagnostics["svd_distance"])
    assert "nan" in log
    np.testing.assert_array_equal(failed.C.data, reference.C.data)
    np.testing.assert_array_equal(failed.St.data, reference.St.data)
    assert failed.result.diagnostics["n_iter"] == reference.result.diagnostics["n_iter"]
