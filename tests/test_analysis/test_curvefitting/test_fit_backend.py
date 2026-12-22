"""Numerical clients of the private backend without spectral model definitions."""

import numpy as np
import pytest

from spectrochempy.analysis.curvefitting._fit_backend import _least_squares
from spectrochempy.analysis.curvefitting._fit_backend import _run_optimizer


@pytest.fixture(autouse=True)
def preserve_numpy_random_state():
    """Keep stochastic backend tests from changing other tests' random streams."""
    state = np.random.get_state()
    yield
    np.random.set_state(state)


@pytest.mark.parametrize("method", ["lm", "trf", "simplex", "basinhopping"])
def test_numeric_objective_and_method_specific_callbacks(method):
    target = np.array([1.7, -0.3])
    evaluations = []
    callbacks = []

    def objective(vector, target):
        evaluations.append(vector.copy())
        residual = vector - target
        return residual if method in ("lm", "trf") else float(residual @ residual)

    def callback(*values):
        callbacks.append(values)

    result = _run_optimizer(
        objective,
        [0.0, 0.0],
        method=method,
        args=(target,),
        maxfun=2000,
        maxiter=1000,
        callback=callback,
    )
    if method == "simplex":
        vector, cost, _, _, status = result
        assert status == 0
        assert cost < 1e-12
    else:
        vector = result.x
        assert result.success
    np.testing.assert_allclose(vector, target, atol=1e-6)
    assert evaluations
    if method in ("simplex", "basinhopping"):
        assert callbacks


def test_bounded_kinetic_residual_retains_native_solver_artifacts():
    time = np.linspace(0, 5, 21)
    observed = np.exp(-0.7 * time)

    def residual(vector, time, observed):
        return (np.exp(-vector[0] * time) - observed) / 0.02

    result = _least_squares(
        residual,
        [0.2],
        args=(time, observed),
        method="trf",
        bounds=(0.01, 2.0),
        jac="3-point",
        max_nfev=200,
    )
    assert result.success
    assert result.x[0] == pytest.approx(0.7)
    assert result.cost < 1e-12
    assert result.jac.shape == (time.size, 1)
    assert result.active_mask[0] == 0


def test_unknown_method_is_rejected():
    with pytest.raises(NotImplementedError, match="method: unsupported"):
        _run_optimizer(lambda vector: vector, [0.0], method="unsupported")


@pytest.mark.parametrize(
    "target, initial", [(0.0, [0.0, 1.0]), (1.0, [1.0, 1.0]), (4.0, [2.0, 2.0])]
)
def test_native_exact_rank_deficient_residual_keeps_budget_status(target, initial):
    import warnings

    from spectrochempy.analysis.curvefitting._fit_backend import _native_least_squares

    x = np.linspace(0, 1, 21)
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        result = _native_least_squares(
            lambda p: (p[0] * p[1] - target) * x,
            initial,
            (-np.inf, np.inf),
            max_nfev=100,
        )
    assert not emitted
    assert np.all(result.fun == 0)
    assert result.success
    assert result.termination_policy == "exact_initial_residual"
    assert result.nfev == 1
    assert np.linalg.matrix_rank(result.jac) == 1


def test_native_does_not_hide_user_model_warnings():
    import warnings

    from spectrochempy.analysis.curvefitting._fit_backend import _native_least_squares

    def residual(p):
        warnings.warn("model warning", RuntimeWarning, stacklevel=1)
        return p - 1

    with pytest.warns(RuntimeWarning, match="model warning"):
        _native_least_squares(residual, [0.0], (-np.inf, np.inf), max_nfev=2)


def test_native_rejects_nonfinite_initial_residual_with_zero_jacobian():
    from spectrochempy.analysis.curvefitting._fit_backend import _native_least_squares

    def residual(p):
        return np.full_like(p, np.inf) if p[0] == 0 else p**2

    with pytest.raises(ValueError, match="Residuals are not finite"):
        _native_least_squares(residual, [0.0], (-5.0, 5.0), max_nfev=2)


@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize("lower", [-5.0, 1.0])
def test_native_jacobian_accepts_residual_views_and_lists(as_list, lower):
    from spectrochempy.analysis.curvefitting._fit_backend import _native_least_squares

    def residual(p):
        return p.tolist() if as_list else p[:]

    result = _native_least_squares(residual, [1.0], (lower, 5.0), max_nfev=1)

    np.testing.assert_allclose(result.jac, [[1.0]])
    assert result.nfev == 1


@pytest.mark.parametrize("center", [0.0, 1e8])
@pytest.mark.parametrize("final_residual", [0.0, 1.0])
def test_native_zero_jacobian_after_step_counts_rejected_trial(
    monkeypatch, center, final_residual
):
    from scipy.optimize import OptimizeResult

    from spectrochempy.analysis.curvefitting import _fit_backend

    def residual(p):
        return (p - center) ** 2 + final_residual

    def solve(fun, x0, *, jac, args, max_nfev, **_):
        fun(x0, *args)
        assert jac(x0, *args)[0, 0] > 0
        fun(x0 + 1, *args)  # Rejected trial consumes one solver evaluation.
        accepted = x0 - 2
        vector = fun(accepted, *args)
        assert max_nfev == 3
        matrix = jac(accepted, *args)
        return OptimizeResult(
            x=accepted,
            fun=vector,
            jac=matrix,
            nfev=3,
            cost=0.0,
            status=0,
            success=False,
        )

    monkeypatch.setattr(_fit_backend, "_least_squares", solve)
    result = _fit_backend._native_least_squares(
        residual, [center + 2], (center - 5, center + 5), max_nfev=3
    )

    assert not result.success
    if final_residual:
        assert result.termination_policy == "zero_jacobian"
        assert result.status == -2
    else:
        assert "termination_policy" not in result
        assert result.status == 0
    assert result.nfev == 3
    assert result.cost == 0.5 * final_residual**2
    np.testing.assert_array_equal(result.x, [center])
    np.testing.assert_array_equal(result.fun, [final_residual])
    np.testing.assert_array_equal(result.jac, [[0.0]])


def test_native_restart_does_not_retry_a_constant_residual():
    from spectrochempy.analysis.curvefitting import _fit_backend

    result = _fit_backend._native_least_squares_with_restart(
        lambda p: np.full_like(p, 3.0), [0.0], (-5.0, 5.0), max_nfev=50
    )

    assert result.termination_policy == "zero_initial_jacobian"
    assert result.restart_status == "no_candidate"
    assert result.restart_nfev == 0
    assert result.restart_probe_evaluations == 6
    assert result.nfev == 1
    assert not result.success


def test_native_restart_does_not_underflow_tolerance_in_strict_numpy_mode():
    from spectrochempy.analysis.curvefitting import _fit_backend

    with np.errstate(under="raise"):
        result = _fit_backend._native_least_squares_with_restart(
            lambda p: np.full_like(p, 1e-150), [0.0], (-5.0, 5.0), max_nfev=50
        )

    assert result.restart_status == "no_candidate"
    assert result.termination_policy == "zero_initial_jacobian"


def test_native_restart_discards_unrepresentable_bound_distances():
    from spectrochempy.analysis.curvefitting import _fit_backend

    def residual(p):
        x = p[0] / 1e308
        return np.array([1.0 + x if x > 0.01 else 2.0])

    result = _fit_backend._native_least_squares_with_restart(
        residual, [0.0], (-1.7e308, 1.7e308), max_nfev=50
    )

    assert result.restart_status == "discarded"
    assert result.termination_policy == "zero_initial_jacobian"
    np.testing.assert_array_equal(result.x, [0.0])
    np.testing.assert_array_equal(result.fun, [2.0])


@pytest.mark.parametrize("budget", [1, 3])
def test_native_restart_preserves_first_result_without_rss_improvement(
    monkeypatch, budget
):
    from scipy.optimize import OptimizeResult

    from spectrochempy.analysis.curvefitting import _fit_backend

    budgets = []

    def solve(objective, initial, bounds, *, args, max_nfev, discard_nonfinite=False):
        budgets.append(max_nfev)
        if len(budgets) == 1:
            assert not discard_nonfinite
            return OptimizeResult(
                x=np.array([0.0]),
                fun=np.array([3.0]),
                cost=4.5,
                success=False,
                nfev=1,
                termination_policy="zero_jacobian",
            )
        assert discard_nonfinite
        return OptimizeResult(x=initial, cost=4.5, success=True, nfev=1)

    monkeypatch.setattr(_fit_backend, "_native_least_squares", solve)
    result = _fit_backend._native_least_squares_with_restart(
        lambda p: 3 - p**2, [0.0], (-5.0, 5.0), max_nfev=budget
    )

    assert result.termination_policy == "zero_jacobian"
    assert not result.success
    assert result.cost == 4.5
    np.testing.assert_array_equal(result.x, [0.0])
    if budget == 1:
        assert budgets == [1]
        assert result.restart_status == "insufficient_budget"
        assert result.restart_nfev == result.restart_probe_evaluations == 0
    else:
        assert budgets == [3, 1]
        assert result.restart_status == "discarded"
        assert result.restart_nfev == result.restart_probe_evaluations == 1
    assert result.nfev + result.restart_probe_evaluations == budget
