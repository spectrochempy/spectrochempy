"""Qualify the private separable least-squares backend against independent fits."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import least_squares

from spectrochempy.analysis.curvefitting._optimize_model import _parameter_layout
from spectrochempy.analysis.curvefitting._parameter_coordinates import (
    _ParameterCoordinates,
)
from spectrochempy.analysis.curvefitting._prepared_parameter import _ParameterLayout
from spectrochempy.analysis.curvefitting._variable_projection import _fit_separable
from spectrochempy.analysis.curvefitting._variable_projection import _kaufman_jacobian
from spectrochempy.analysis.curvefitting._variable_projection import _project_signed

TIME = np.linspace(0.0, 30.0, 45)


def sequential(k1, k2, time=TIME):
    """Concentrations of A -> B -> C with unit initial A."""
    a = np.exp(-k1 * time)
    b = k1 / (k2 - k1) * (np.exp(-k1 * time) - np.exp(-k2 * time))
    return np.column_stack([a, b, 1 - a - b])


def sequential_derivatives(k1, k2, time=TIME):
    """Analytic derivatives of the A -> B -> C concentrations in k1 and k2."""
    e1, e2, gap = np.exp(-k1 * time), np.exp(-k2 * time), k2 - k1
    da1, da2 = -time * e1, np.zeros_like(time)
    db1 = (e1 - e2) * k2 / gap**2 - k1 * time * e1 / gap
    db2 = -(e1 - e2) * k1 / gap**2 + k1 * time * e2 / gap
    return [
        np.column_stack([da1, db1, -da1 - db1]),
        np.column_stack([da2, db2, -da2 - db2]),
    ]


def model(k1, k2):
    return sequential(k1, k2)


def closed(k1, k2):
    c = sequential(k1, k2)
    return np.column_stack([c, np.ones(len(c))])


def closed_derivatives(k1, k2):
    return [
        np.column_stack([d, np.zeros(len(TIME))])
        for d in sequential_derivatives(k1, k2)
    ]


def declarations(k1=0.3, k2=0.05):
    return {
        "k1": {"value": k1, "bounds": (1e-4, 10.0)},
        "k2": {"value": k2, "bounds": (1e-4, 10.0)},
    }


@pytest.fixture
def spectra():
    rng = np.random.default_rng(2026)
    return rng.normal(size=(3, 25))


def noisy(spectra, noise, seed=7, k=(0.4, 0.08)):
    rng = np.random.default_rng(seed)
    clean = sequential(*k) @ spectra
    return clean + noise * rng.normal(size=clean.shape)


def reversible(k1, k_1, k2, time=TIME):
    """Concentrations of A <=> B -> C with unit initial A."""
    rates = np.array([[-k1, k_1, 0.0], [k1, -k_1 - k2, 0.0], [0.0, k2, 0.0]])
    eigenvalues, vectors = np.linalg.eig(rates)
    eigenvalues, vectors = eigenvalues.real, vectors.real
    weights = np.linalg.solve(vectors, [1.0, 0.0, 0.0])
    return (np.exp(np.outer(time, eigenvalues)) * weights) @ vectors.T


def joint_fit(data, valid, start, spectra_start):
    """Fit rates and spectra together, as an independent oracle."""
    n_k = len(start)

    def residual(vector):
        st = vector[n_k:].reshape(spectra_start.shape)
        return (data - sequential(*vector[:n_k]) @ st)[valid]

    vector = np.concatenate([start, spectra_start.ravel()])
    return least_squares(residual, vector, xtol=1e-15, ftol=1e-15, gtol=1e-15)


def joint_theta_block(rates, st, valid):
    """Rate block of the inverse joint Gauss-Newton normal matrix."""
    c = sequential(*rates)
    rows, cols = np.nonzero(valid)
    columns = [-(d @ st)[valid] for d in sequential_derivatives(*rates)]
    k, n_channels = st.shape
    for comp in range(k):
        for channel in range(n_channels):
            column = np.zeros(valid.shape)
            column[:, channel] = -c[:, comp]
            columns.append(column[rows, cols])
    jacobian = np.column_stack(columns)
    return np.linalg.inv(jacobian.T @ jacobian)[:2, :2]


def assert_matches_analytic_kaufman(fit, derivatives, tolerance=1e-5):
    rates = (fit.parameters["k1"], fit.parameters["k2"])
    analytic = _kaufman_jacobian(fit.concentrations, derivatives(*rates), fit.spectra)
    error = np.abs(fit.kaufman_jacobian - analytic).max(axis=0)
    assert np.all(error < tolerance * np.abs(analytic).max(axis=0))


def test_projection_matches_least_squares_per_channel():
    rng = np.random.default_rng(1)
    c, x = rng.random((20, 3)), rng.random((20, 6))
    full = _project_signed(c, x)
    reference = np.linalg.lstsq(c, x, rcond=None)[0]
    assert_allclose(full.spectra, reference, atol=1e-12)
    assert_allclose(full.residual, x - c @ reference, atol=1e-12)
    assert (full.rank, full.n_linear) == (3, 18)

    valid = np.ones(x.shape, dtype=bool)
    valid[[2, 5, 9], 1] = False
    valid[[2, 5, 9], 4] = False
    valid[[0, 1], 3] = False
    valid[:, 5] = False
    masked = _project_signed(c, x, valid)
    for channel in range(5):
        rows = valid[:, channel]
        solution = np.linalg.lstsq(c[rows], x[rows, channel], rcond=None)[0]
        assert_allclose(masked.spectra[:, channel], solution, atol=1e-12)
        assert_allclose(
            masked.residual[rows, channel], x[rows, channel] - c[rows] @ solution
        )
    assert np.isnan(masked.spectra[:, 5]).all()
    assert not masked.residual[~valid].any()
    assert masked.n_linear == 15


def test_rank_deficient_profiles_keep_a_defined_residual():
    rng = np.random.default_rng(2)
    base = rng.random((15, 2))
    c = np.column_stack([base, base.sum(axis=1)])
    x = rng.random((15, 4))
    projection = _project_signed(c, x)
    reference = np.linalg.lstsq(c, x, rcond=None)[0]
    assert projection.rank == 2
    assert_allclose(projection.residual, x - c @ reference, atol=1e-12)
    assert_allclose(projection.residual, x - c @ projection.spectra, atol=1e-12)
    assert np.count_nonzero(np.abs(projection.spectra).sum(axis=1)) == 2


@pytest.mark.parametrize("masked", [False, True])
def test_kaufman_jacobian_is_the_schur_complement_of_the_joint_problem(spectra, masked):
    data = noisy(spectra, 0.05)
    valid = np.ones(data.shape, dtype=bool)
    if masked:
        valid[3:9, 2] = valid[10:12, 7] = valid[:5, 11] = False
    rates = (0.33, 0.061)
    c = sequential(*rates)
    st = _project_signed(c, data, valid).spectra
    kaufman = _kaufman_jacobian(c, sequential_derivatives(*rates), st, valid)
    assert_allclose(
        np.linalg.inv(kaufman.T @ kaufman),
        joint_theta_block(rates, st, valid),
        rtol=1e-8,
    )


@pytest.mark.parametrize("masked", [False, True])
def test_fit_matches_the_joint_least_squares_oracle(spectra, masked):
    data = noisy(spectra, 0.02)
    valid = np.ones(data.shape, dtype=bool)
    if masked:
        valid[4:10, 3] = valid[20:22, 8] = valid[:6, 15] = False
        data[~valid] = np.nan
    fit = _fit_separable(
        model,
        data,
        declarations(),
        options={"xtol": 1e-14, "ftol": 1e-14, "gtol": 1e-14},
    )
    rates = np.array([fit.parameters["k1"], fit.parameters["k2"]])
    start = np.array([0.6, 0.03])
    spectra_start = np.linalg.lstsq(
        sequential(*start), np.nan_to_num(data), rcond=None
    )[0]
    oracle = joint_fit(np.nan_to_num(data), valid, start, spectra_start)
    assert_allclose(rates, oracle.x[:2], rtol=1e-6)
    assert_allclose(fit.diagnostics["rss"], 2 * oracle.cost, rtol=1e-9)
    assert_allclose(sorted(rates), [0.08, 0.4], rtol=0.02)
    n = int(valid.sum())
    assert fit.diagnostics["n_observations"] == n
    assert fit.diagnostics["degrees_of_freedom"] == n - 2 - 3 * data.shape[1]
    assert fit.diagnostics["linear_rank"] == 3
    assert not fit.diagnostics["linear_rank_deficient"]
    assert fit.diagnostics["jacobian_condition"] < 1e3
    assert_allclose(
        fit.residual[valid], (data - fit.concentrations @ fit.spectra)[valid]
    )
    assert not fit.residual[~valid].any()

    analytic = _kaufman_jacobian(
        fit.concentrations,
        sequential_derivatives(*rates),
        fit.spectra,
        valid,
    )
    assert_allclose(
        fit.kaufman_jacobian, analytic, rtol=1e-5, atol=1e-6 * np.abs(analytic).max()
    )
    assert_allclose(
        np.linalg.inv(fit.kaufman_jacobian.T @ fit.kaufman_jacobian),
        joint_theta_block(rates, fit.spectra, valid),
        rtol=1e-5,
    )


def test_finite_difference_profiled_jacobian_is_not_the_kaufman_jacobian(spectra):
    data = noisy(spectra, 0.2, seed=11)
    fit = _fit_separable(model, data, declarations())
    kaufman = np.linalg.inv(fit.kaufman_jacobian.T @ fit.kaufman_jacobian)
    profiled = np.linalg.inv(fit.profiled_jacobian.T @ fit.profiled_jacobian)
    rates = (fit.parameters["k1"], fit.parameters["k2"])
    joint = joint_theta_block(rates, fit.spectra, np.ones(data.shape, dtype=bool))
    assert_allclose(kaufman, joint, rtol=1e-5)
    assert np.max(np.abs(profiled - joint) / np.abs(joint)) > 1e-3


def test_exchanged_rates_reach_the_same_residual(spectra):
    data = sequential(0.4, 0.08) @ spectra
    direct = _fit_separable(model, data, declarations(0.3, 0.05))
    exchanged = _fit_separable(model, data, declarations(0.05, 0.3))
    pairs = [
        sorted((fit.parameters["k1"], fit.parameters["k2"]))
        for fit in (direct, exchanged)
    ]
    assert_allclose(pairs, [[0.08, 0.4], [0.08, 0.4]], rtol=1e-6)
    assert direct.diagnostics["lack_of_fit"] < 1e-8
    assert exchanged.diagnostics["lack_of_fit"] < 1e-8


def test_log_coordinates_reach_the_linear_optimum(spectra):
    data = noisy(spectra, 0.02)
    parameters = declarations()
    linear = _fit_separable(
        model, data, parameters, options={"xtol": 1e-14, "ftol": 1e-14}
    )
    physical = _parameter_layout(parameters)
    space = _ParameterCoordinates(
        _ParameterLayout(physical.parameters, (1.0, 1.0)),
        ("log", "log"),
        (0.3, 0.05),
    )
    logarithmic = _fit_separable(
        model,
        data,
        parameters,
        parameter_coordinates=space,
        options={"xtol": 1e-14, "ftol": 1e-14},
    )
    for name in ("k1", "k2"):
        assert_allclose(
            logarithmic.parameters[name], linear.parameters[name], rtol=1e-6
        )
    columns = np.abs(linear.kaufman_jacobian).max(axis=0)
    assert np.all(
        np.abs(logarithmic.kaufman_jacobian - linear.kaufman_jacobian) <= 1e-6 * columns
    )
    scale = np.abs(linear.profiled_jacobian).max()
    assert_allclose(
        logarithmic.profiled_jacobian, linear.profiled_jacobian, atol=1e-5 * scale
    )


def test_fixed_parameters_project_without_solver(spectra):
    data = noisy(spectra, 0.01)
    parameters = {
        "k1": {"value": 0.4, "fixed": True},
        "k2": {"value": 0.08, "fixed": True},
    }
    fit = _fit_separable(model, data, parameters)
    projection = _project_signed(sequential(0.4, 0.08), data)
    assert fit.solution is None
    assert fit.kaufman_jacobian is None and fit.profiled_jacobian is None
    assert fit.free_names == ()
    assert_allclose(fit.spectra, projection.spectra)
    assert fit.diagnostics["n_calls"] == 0
    assert fit.diagnostics["degrees_of_freedom"] == data.size - 3 * data.shape[1]


def test_one_free_parameter_keeps_the_other_fixed(spectra):
    data = noisy(spectra, 0.01)
    parameters = declarations()
    parameters["k2"] = {"value": 0.08, "fixed": True}
    fit = _fit_separable(model, data, parameters)
    assert fit.free_names == ("k1",)
    assert fit.parameters["k2"] == 0.08
    assert fit.kaufman_jacobian.shape == (data.size, 1)
    assert_allclose(fit.parameters["k1"], 0.4, rtol=0.02)


def test_redundant_constant_column_is_reported(spectra):
    data = noisy(spectra, 0.01)
    fit = _fit_separable(closed, data, declarations())
    assert fit.diagnostics["linear_rank"] == 3
    assert fit.diagnostics["linear_rank_deficient"]
    assert fit.diagnostics["n_linear_parameters"] == 3 * data.shape[1]
    assert_allclose(fit.residual, data - fit.concentrations @ fit.spectra, atol=1e-10)
    rates = (fit.parameters["k1"], fit.parameters["k2"])
    analytic = _kaufman_jacobian(
        fit.concentrations, closed_derivatives(*rates), fit.spectra
    )
    error = np.abs(fit.kaufman_jacobian - analytic).max(axis=0)
    assert np.all(error < 1e-5 * np.abs(analytic).max(axis=0))


def test_rejected_inputs(spectra):
    data = noisy(spectra, 0.01)
    with pytest.raises(ValueError, match="Unsupported separable solver options"):
        _fit_separable(model, data, declarations(), options={"loss": "soft_l1"})
    with pytest.raises(ValueError, match="two-dimensional"):
        _fit_separable(model, data[0], declarations())
    with pytest.raises(ValueError, match="retained observations"):
        _fit_separable(model, np.full(data.shape, np.nan), declarations())
    with pytest.raises(ValueError, match="one row per observation"):
        _fit_separable(lambda k1, k2: model(k1, k2)[:-1], data, declarations())

    calls = []

    def growing(k1, k2):
        calls.append(1)
        c = model(k1, k2)
        return c if len(calls) == 1 else np.column_stack([c, c[:, :1]])

    with pytest.raises(ValueError, match="number of components"):
        _fit_separable(growing, data, declarations())

    def infinite(k1, k2):
        c = model(k1, k2)
        c[0, 0] = np.inf
        return c

    with pytest.raises(ValueError, match="finite on the retained rows"):
        _fit_separable(infinite, data, declarations())


def test_explicit_support_ignores_values_outside_it(spectra):
    data = noisy(spectra, 0.01)
    valid = np.ones(data.shape, dtype=bool)
    valid[4:10, 3] = valid[20:22, 8] = False
    masked = data.copy()
    masked[~valid] = np.nan
    garbage = data.copy()
    garbage[~valid] = 1e300
    reference = _fit_separable(model, masked, declarations())
    fit = _fit_separable(model, garbage, declarations(), valid=valid)
    assert fit.parameters == pytest.approx(reference.parameters, rel=1e-10)
    assert fit.diagnostics["rss"] == pytest.approx(
        reference.diagnostics["rss"], rel=1e-10
    )


def test_unretained_rows_may_hold_nonfinite_profiles(spectra):
    data = noisy(spectra, 0.01)
    data[0] = np.nan

    def partial(k1, k2):
        c = model(k1, k2)
        c[0] = np.nan
        return c

    fit = _fit_separable(partial, data, declarations())
    assert_allclose(sorted(fit.parameters.values()), [0.08, 0.4], rtol=0.02)
    assert fit.diagnostics["n_observations"] == data.size - data.shape[1]


def projected_profiled_jacobian(fit, valid):
    """Project the solver Jacobian off the fitted profiles, channel by channel."""
    projected = []
    for column in fit.profiled_jacobian.T:
        full = np.zeros(valid.shape)
        full[valid] = column
        for channel in range(valid.shape[1]):
            rows = valid[:, channel]
            u, singular, _ = np.linalg.svd(
                fit.concentrations[rows], full_matrices=False
            )
            q = u[:, singular > singular[0] * 1e-10]
            full[rows, channel] -= q @ (q.T @ full[rows, channel])
        projected.append(full[valid])
    return np.column_stack(projected)


@pytest.mark.parametrize("masked", [False, True])
def test_kaufman_jacobian_projects_the_solver_jacobian_per_channel(spectra, masked):
    data = noisy(spectra, 0.05)
    if masked:
        data[4:10, 3] = data[20:22, 8] = data[:6, 15] = np.nan
    valid = np.isfinite(data)
    fit = _fit_separable(model, data, declarations())
    projected = projected_profiled_jacobian(fit, valid)
    scale = np.abs(fit.kaufman_jacobian).max()
    assert_allclose(projected, fit.kaufman_jacobian, atol=1e-6 * scale)


def test_small_rate_constants_keep_an_accurate_kaufman_jacobian():
    time = np.linspace(0.0, 3e5, 40)
    rng = np.random.default_rng(5)
    st = rng.normal(size=(3, 12))
    data = sequential(4e-5, 8e-6, time) @ st + 1e-3 * rng.normal(size=(40, 12))
    parameters = {
        "k1": {"value": 3e-5, "bounds": (1e-9, 1e-2)},
        "k2": {"value": 1e-5, "bounds": (1e-9, 1e-2)},
    }
    fit = _fit_separable(
        lambda k1, k2: sequential(k1, k2, time),
        data,
        parameters,
        options={"diff_step": 1e-8},
    )
    rates = (fit.parameters["k1"], fit.parameters["k2"])
    analytic = _kaufman_jacobian(
        fit.concentrations,
        sequential_derivatives(*rates, time),
        fit.spectra,
    )
    error = np.abs(fit.kaufman_jacobian - analytic).max(axis=0)
    assert np.all(error < 2e-6 * np.abs(analytic).max(axis=0))


def test_derivative_probes_stay_inside_narrow_bounds(spectra):
    data = noisy(spectra, 0.01)
    lower, upper = 0.4 - 2e-6, 0.4 + 2e-6
    seen = []

    def recorded(k1, k2):
        seen.append(k1)
        return model(k1, k2)

    parameters = declarations(k1=0.4, k2=0.08)
    parameters["k1"]["bounds"] = (lower, upper)
    _fit_separable(recorded, data, parameters)
    assert lower <= min(seen) and max(seen) <= upper


def test_more_parameters_than_observations_are_refused(spectra):
    data = noisy(spectra, 0.01)[:3]
    short = TIME[:3]
    with pytest.raises(ValueError, match="as many retained observations"):
        _fit_separable(lambda k1, k2: sequential(k1, k2, short), data, declarations())


def test_exhausted_budget_is_reported(spectra):
    data = noisy(spectra, 0.01)
    fit = _fit_separable(model, data, declarations(), max_calls=2)
    assert fit.diagnostics["status"] == 0
    assert fit.diagnostics["active_parameter_bounds"] == ()
    assert fit.diagnostics["n_calls"] <= 3
    assert_matches_analytic_kaufman(fit, sequential_derivatives)


def test_active_bounds_are_reported(spectra):
    parameters = declarations()
    parameters["k2"]["bounds"] = (1e-4, 0.05)
    fit = _fit_separable(model, noisy(spectra, 0.01), parameters)
    assert fit.diagnostics["active_parameter_bounds"] == ("k2",)
    assert fit.parameters["k2"] == pytest.approx(0.05)
    assert_matches_analytic_kaufman(fit, sequential_derivatives)


def test_closure_depending_on_a_parameter_keeps_the_kaufman_jacobian(spectra):
    def dependent(k1, k2):
        c = sequential(k1, k2)
        return np.column_stack([c[:, :2], c[:, 0] + 3 * k2 * c[:, 1]])

    def dependent_derivatives(k1, k2):
        c = sequential(k1, k2)
        d1, d2 = sequential_derivatives(k1, k2)
        return [
            np.column_stack([d1[:, :2], d1[:, 0] + 3 * k2 * d1[:, 1]]),
            np.column_stack([d2[:, :2], d2[:, 0] + 3 * c[:, 1] + 3 * k2 * d2[:, 1]]),
        ]

    rng = np.random.default_rng(4)
    data = sequential(0.4, 0.08)[:, :2] @ spectra[:2]
    data += 0.01 * rng.normal(size=data.shape)
    fit = _fit_separable(dependent, data, declarations())
    assert fit.diagnostics["linear_rank_deficient"]
    assert_matches_analytic_kaufman(fit, dependent_derivatives)


def test_coordinates_are_checked_without_free_parameters(spectra):
    data = noisy(spectra, 0.01)
    parameters = {
        "k1": {"value": 0.4, "fixed": True},
        "k2": {"value": 0.08, "fixed": True},
    }
    with pytest.raises(TypeError, match="prepared coordinate space"):
        _fit_separable(model, data, parameters, parameter_coordinates="log")


def test_rates_near_a_zero_bound_keep_an_accurate_kaufman_jacobian(spectra):
    # A rate driven to its zero bound: the probes stay inside the bound. The
    # Kaufman Jacobian is not checked there, because the vanishing third
    # profile makes the spectra, and so the Jacobian, ill-determined.
    data = noisy(spectra, 0.01, k=(0.4, 1e-9))
    parameters = declarations(0.3, 0.05)
    parameters["k2"]["bounds"] = (0.0, 10.0)
    seen = []

    def recorded(k1, k2):
        seen.append(k2)
        return model(k1, k2)

    fit = _fit_separable(recorded, data, parameters)
    assert fit.parameters["k2"] < 1e-6
    assert min(seen) >= 0.0

    # A small rate that the data still resolve, with the same zero bound.
    data = noisy(spectra, 0.01, k=(0.4, 0.01))
    fit = _fit_separable(model, data, parameters)
    assert_allclose(fit.parameters["k2"], 0.01, rtol=0.2)
    assert_matches_analytic_kaufman(fit, sequential_derivatives)


@pytest.mark.parametrize(
    ("positions", "starts", "width", "span", "options", "tolerance"),
    [
        ((1e-10, 2.0), (0.0, 1.8), 0.8, (-5.0, 5.0), {}, 1e-6),
        ((1e-10, 2.0), (1e-12, 1.8), 0.8, (-5.0, 5.0), {}, 1e-6),
        (
            (3999.0, 3999.3),
            (3998.98, 3999.32),
            0.05,
            (3998.5, 3999.8),
            {"diff_step": 1e-10},
            1e-5,
        ),
    ],
)
def test_peak_positions_keep_an_accurate_kaufman_jacobian(
    positions, starts, width, span, options, tolerance
):
    time = np.linspace(*span, 201)
    rng = np.random.default_rng(11)
    st = rng.normal(size=(2, 20))

    def peaks(mu1, mu2):
        return np.column_stack(
            [np.exp(-0.5 * ((time - mu) / width) ** 2) for mu in (mu1, mu2)]
        )

    def peak_derivatives(mu1, mu2):
        columns = []
        for index, mu in enumerate((mu1, mu2)):
            derivative = np.zeros((time.size, 2))
            gauss = np.exp(-0.5 * ((time - mu) / width) ** 2)
            derivative[:, index] = gauss * (time - mu) / width**2
            columns.append(derivative)
        return columns

    data = peaks(*positions) @ st
    parameters = {"mu1": {"value": starts[0]}, "mu2": {"value": starts[1]}}
    fit = _fit_separable(peaks, data, parameters, options=options)
    assert_allclose(
        [fit.parameters["mu1"], fit.parameters["mu2"]], positions, atol=1e-6
    )
    analytic = _kaufman_jacobian(
        fit.concentrations,
        peak_derivatives(fit.parameters["mu1"], fit.parameters["mu2"]),
        fit.spectra,
    )
    error = np.abs(fit.kaufman_jacobian - analytic).max(axis=0)
    assert np.all(error < tolerance * np.abs(analytic).max(axis=0))


@pytest.mark.parametrize(
    ("profiles", "derivatives", "deficient"),
    [(model, sequential_derivatives, False), (closed, closed_derivatives, True)],
)
def test_sparse_channels_count_only_determined_coefficients(
    spectra, profiles, derivatives, deficient
):
    data = noisy(spectra, 0.01)
    data[2:, 0] = np.nan
    data[3:, 1] = np.nan
    valid = np.isfinite(data)
    fit = _fit_separable(profiles, data, declarations())
    rates = (fit.parameters["k1"], fit.parameters["k2"])
    st = np.nan_to_num(fit.spectra)
    columns = [-(d @ st)[valid] for d in derivatives(*rates)]
    for comp in range(fit.concentrations.shape[1]):
        for channel in range(data.shape[1]):
            column = np.zeros(data.shape)
            column[:, channel] = -fit.concentrations[:, comp]
            columns.append(column[valid])
    joint = np.column_stack(columns)
    joint_rank = np.linalg.matrix_rank(joint)
    theta_block = np.linalg.pinv(joint.T @ joint)[:2, :2]
    kaufman = fit.kaufman_jacobian
    assert_allclose(np.linalg.inv(kaufman.T @ kaufman), theta_block, rtol=1e-5)
    diagnostics = fit.diagnostics
    assert diagnostics["degrees_of_freedom"] == valid.sum() - joint_rank
    assert diagnostics["n_linear_parameters"] == 3 * (data.shape[1] - 2) + 2 + 3
    assert diagnostics["linear_rank"] == 3
    assert diagnostics["linear_rank_deficient"] == deficient
    assert diagnostics["support_limited_channels"] == 1 + deficient


@pytest.mark.parametrize(
    ("factor", "rss_status", "outside"),
    [
        (1e152, "available", ()),
        (1e160, "numeric_range", ()),
        (1e-161, "numeric_range", ()),
        (1e-300, "numeric_range", ()),
        (
            1e-306,
            "numeric_range",
            ("profiled_jacobian", "kaufman_jacobian", "spectra", "residual"),
        ),
    ],
)
def test_extreme_intensities_report_the_rss_range(spectra, factor, rss_status, outside):
    data = noisy(spectra, 0.01) * factor
    fit = _fit_separable(model, data, declarations())
    diagnostics = fit.diagnostics
    assert np.isfinite(diagnostics["lack_of_fit"])
    assert 0 < diagnostics["lack_of_fit"] < 0.05
    assert diagnostics["rss_status"] == rss_status
    assert diagnostics["outputs_outside_range"] == outside
    if rss_status == "available":
        reference = _fit_separable(model, data / factor, declarations())
        assert diagnostics["rss"] / factor**2 == pytest.approx(
            reference.diagnostics["rss"], rel=1e-6
        )
    assert_allclose(sorted(fit.parameters.values()), [0.08, 0.4], rtol=0.02)


def test_jacobians_outside_float64_range_are_reported():
    time = np.linspace(0.0, 30.0, 400)
    rng = np.random.default_rng(3)
    data = sequential(0.4, 0.08, time) @ rng.normal(size=(3, 6)) * 1e307
    data /= np.abs(data).max() / 1.5e308
    fit = _fit_separable(lambda k1, k2: sequential(k1, k2, time), data, declarations())
    assert "kaufman_jacobian" in fit.diagnostics["outputs_outside_range"]
    assert fit.kaufman_jacobian is None
    assert fit.diagnostics["jacobian_condition"] < 1e3
    assert_allclose(sorted(fit.parameters.values()), [0.08, 0.4], rtol=1e-6)


def test_jacobian_condition_flags_non_identifiable_rates(spectra):
    # One experiment from pure A with free spectra cannot separate the three
    # rates of A <=> B -> C; the two rates of A -> B -> C are well determined.
    rng = np.random.default_rng(0)
    data = reversible(0.4, 0.1, 0.08) @ spectra
    data += 0.001 * rng.normal(size=data.shape)
    rates = {
        name: {"value": value, "bounds": (1e-4, 10.0)}
        for name, value in (("k1", 0.3), ("k_1", 0.05), ("k2", 0.05))
    }
    fit = _fit_separable(reversible, data, rates)
    assert fit.diagnostics["jacobian_condition"] > 1e6
    well_determined = _fit_separable(model, noisy(spectra, 0.001), declarations())
    assert well_determined.diagnostics["jacobian_condition"] < 1e3


def test_distinct_reversible_rates_reach_the_same_residual(spectra):
    # From pure A, the profiles of A <=> B -> C span exp(l1 t), exp(l2 t) and 1,
    # where l1 and l2 depend only on k1 + k_1 + k2 and k1 * k2. Any rate triplet
    # with the same sum and product fits the data equally well.
    rng = np.random.default_rng(0)
    data = reversible(0.4, 0.1, 0.08) @ spectra
    data += 0.001 * rng.normal(size=data.shape)
    triplets = [(0.4, 0.1, 0.08), (0.2, 0.22, 0.16), (0.32, 0.16, 0.1)]
    rss = []
    for triplet in triplets:
        assert sum(triplet) == pytest.approx(0.58)
        assert triplet[0] * triplet[2] == pytest.approx(0.032)
        fixed = {
            name: {"value": value, "fixed": True}
            for name, value in zip(("k1", "k_1", "k2"), triplet, strict=True)
        }
        rss.append(_fit_separable(reversible, data, fixed).diagnostics["rss"])
    assert_allclose(rss, rss[0], rtol=1e-9)
    different = {
        name: {"value": value, "fixed": True}
        for name, value in zip(("k1", "k_1", "k2"), (0.4, 0.1, 0.1), strict=True)
    }
    assert _fit_separable(reversible, data, different).diagnostics["rss"] > 10 * rss[0]
    rates = {
        name: {"value": value, "bounds": (1e-4, 10.0)}
        for name, value in (("k1", 0.3), ("k_1", 0.05), ("k2", 0.05))
    }
    fit = _fit_separable(reversible, data, rates)
    assert fit.diagnostics["rss"] <= rss[0] * (1 + 1e-9)
    k1, k_1, k2 = (fit.parameters[name] for name in ("k1", "k_1", "k2"))
    other_k1 = 0.8 * k1
    other_k2 = k1 * k2 / other_k1
    other = {
        "k1": {"value": other_k1, "fixed": True},
        "k_1": {"value": k1 + k_1 + k2 - other_k1 - other_k2, "fixed": True},
        "k2": {"value": other_k2, "fixed": True},
    }
    assert other["k_1"]["value"] > 0
    refit = _fit_separable(reversible, data, other)
    assert refit.diagnostics["rss"] == pytest.approx(fit.diagnostics["rss"], rel=1e-9)


def test_jacobian_condition_is_infinite_for_a_parameter_without_effect(spectra):
    data = noisy(spectra, 0.001)
    rates = declarations()
    rates["k3"] = {"value": 1.0, "bounds": (0.1, 10.0)}
    fit = _fit_separable(lambda k1, k2, k3: sequential(k1, k2), data, rates)
    assert fit.diagnostics["jacobian_condition"] == np.inf


def test_models_without_components_are_refused(spectra):
    data = noisy(spectra, 0.01)
    with pytest.raises(ValueError, match="at least one component"):
        _fit_separable(lambda k1, k2: np.zeros((len(TIME), 0)), data, declarations())


def constant_profiles(profiles):
    return lambda t: np.array(profiles, dtype=float)


FIXED = {"t": {"value": 0.0, "fixed": True}}


def growing_second_profile(t):
    return np.array([[1.0, 0.0], [0.0, t]])


def test_complex_observations_are_refused():
    with pytest.raises(ValueError, match="real observations"):
        _fit_separable(constant_profiles([[1.0]]), np.array([[1 + 2j]]), FIXED)


def test_profile_rank_does_not_depend_on_component_units():
    data = np.array([[0.0], [1.0]])
    for scale in (1.0, 1e16):
        fit = _fit_separable(constant_profiles([[scale, 0.0], [0.0, 1.0]]), data, FIXED)
        assert fit.diagnostics["linear_rank"] == 2
        assert fit.diagnostics["rss"] == 0
        assert_allclose(fit.spectra.ravel(), [0.0, 1.0])


def test_coefficients_outside_float64_range_are_reported():
    for profile, observation in ((1e-300, 1e300), (1e300, 1e-300)):
        fit = _fit_separable(
            constant_profiles([[profile]]), np.array([[observation]]), FIXED
        )
        assert fit.diagnostics["linear_rank"] == 1
        assert "spectra" in fit.diagnostics["outputs_outside_range"]


def test_coefficients_inside_float64_range_are_restored():
    fit = _fit_separable(
        constant_profiles([[1e300], [0.0]]), np.array([[1e300, 1.0], [0.0, 0.0]]), FIXED
    )
    assert_allclose(fit.spectra.ravel(), [1.0, 1e-300])
    assert fit.diagnostics["rss"] == 0
    assert fit.diagnostics["outputs_outside_range"] == ()
    fit = _fit_separable(constant_profiles([[1e-310]]), np.array([[1e-310]]), FIXED)
    assert_allclose(fit.spectra.ravel(), [1.0])
    assert fit.diagnostics["outputs_outside_range"] == ()


def test_profile_rank_survives_an_overflowing_column_norm():
    fit = _fit_separable(
        constant_profiles([[1.6e308], [1.6e308]]), np.array([[1e308], [1e308]]), FIXED
    )
    assert fit.diagnostics["linear_rank"] == 1
    assert_allclose(fit.spectra.ravel(), [0.625])
    assert fit.diagnostics["lack_of_fit"] < 1e-12


def test_jacobian_condition_survives_an_overflowing_column_norm():
    fit = _fit_separable(
        lambda t: np.array([[1.0], [1e200 * t], [0.0]]),
        np.array([[1.0], [0.0], [1.0]]),
        {"t": {"value": 1e-200}},
        max_calls=1,
        options={"diff_step": 1e-5},
    )
    assert_allclose(fit.kaufman_jacobian.ravel(), [2.5e199, -2.5e199, 0.0], rtol=1e-4)
    assert fit.diagnostics["jacobian_condition"] == pytest.approx(1.0)


def test_an_observation_fitted_for_every_parameter_does_not_stop_the_solver():
    # The first observation sets the intensity scale but no parameter moves it.
    fit = _fit_separable(
        lambda t: np.array([[1.0, 0.0], [0.0, 1.0], [0.0, t]]),
        np.array([[1e6], [1.0], [1.0]]),
        {"t": {"value": 0.0, "bounds": (-2.0, 2.0)}},
    )
    assert fit.parameters["t"] == pytest.approx(1.0, abs=1e-6)
    assert fit.diagnostics["rss"] < 1e-10


def test_residual_norm_survives_a_large_intensity_spread():
    profiles = constant_profiles([[1.0], [0.0]])
    fit = _fit_separable(profiles, np.array([[1e200], [1.0]]), FIXED)
    assert_allclose(fit.residual.ravel(), [0.0, 1.0])
    assert fit.diagnostics["rss"] == pytest.approx(1.0)
    assert fit.diagnostics["rss_status"] == "available"
    assert fit.diagnostics["lack_of_fit"] == pytest.approx(1e-200)


def test_observations_lost_to_the_normalisation_are_refused():
    with pytest.raises(ValueError, match="range that float64 cannot hold"):
        _fit_separable(
            constant_profiles([[1.0], [0.0]]), np.array([[1e308], [1e-100]]), FIXED
        )


def test_observations_already_subnormal_are_kept():
    fit = _fit_separable(
        constant_profiles([[1.0], [1.0]]), np.array([[1.0], [1e-310]]), FIXED
    )
    assert_allclose(fit.spectra.ravel(), [0.5])
    assert fit.diagnostics["rss"] == pytest.approx(0.5)


def test_jacobian_is_withheld_when_a_probe_changes_the_profile_rank():
    # At t = 0 the profiles have rank 1; the probe at t = h has rank 2.
    fit = _fit_separable(
        growing_second_profile,
        np.array([[0.0], [1.0]]),
        {"t": {"value": 0.0}},
        max_calls=1,
    )
    assert fit.diagnostics["linear_rank"] == 1
    assert fit.diagnostics["jacobian_status"] == "rank_change"
    assert fit.kaufman_jacobian is None and fit.profiled_jacobian is None
    assert fit.diagnostics["jacobian_condition"] is None


def test_regular_fit_reports_an_available_jacobian(spectra):
    fit = _fit_separable(model, noisy(spectra, 0.01), declarations())
    assert fit.diagnostics["jacobian_status"] == "available"
    assert fit.diagnostics["underdetermined"] is False


def test_rank_gained_during_the_fit_is_reported_as_underdetermined():
    # Rank 1 at the start leaves one degree of freedom; the solver moves to
    # t > 0, where rank 2 leaves none for the free parameter.
    fit = _fit_separable(
        growing_second_profile,
        np.array([[0.0], [1.0]]),
        {"t": {"value": 0.0, "bounds": (0.0, 1.0)}},
    )
    assert fit.parameters["t"] > 0
    assert fit.diagnostics["linear_rank"] == 2
    assert fit.diagnostics["degrees_of_freedom"] == -1
    assert fit.diagnostics["underdetermined"] is True


@pytest.mark.parametrize("intensity", [1.0, 1e7, 1e14, 1e100])
def test_channels_fitted_exactly_do_not_move_the_optimum(intensity):
    # The first channel has two retained rows and two components: every t
    # fits it exactly, so only the second channel, optimal at t = 0.5,
    # informs t, whatever the intensity of the first.
    fit = _fit_separable(
        lambda t: [[1.0, t], [t, 1.0], [1.0, 1.0]],
        [[intensity, 1.0], [0.3 * intensity, 0.5], [np.nan, 1.0]],
        {"t": {"value": 0.2, "bounds": (0.0, 0.9)}},
    )
    assert fit.parameters["t"] == pytest.approx(0.5, abs=1e-8)
    assert np.all(fit.residual[:2, 0] == 0)


def test_a_start_on_a_bound_keeps_the_solver_residual_finite():
    # TRF moves the start t = 0 into the interior, where the residual is far
    # larger than the 1e-200 constant residual at the requested start.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fit = _fit_separable(
            lambda t: [[1.0], [t], [0.0]],
            [[1.0], [0.0], [1e-200]],
            {"t": {"value": 0.0, "bounds": (0.0, 1.0)}},
            max_calls=20,
        )
    assert fit.parameters["t"] == pytest.approx(0.0, abs=1e-8)
    assert np.all(np.isfinite(fit.solution.fun))


def test_each_channel_keeps_its_scale_in_the_linear_solve():
    fit = _fit_separable(
        lambda: [[1e200], [1e-100], [1e-300]],
        [[1e300, np.nan], [np.nan, 0.0], [np.nan, 1e100]],
        {},
    )
    assert_allclose(fit.spectra, [[1e100, 1.0]], rtol=1e-15)
    alone = _fit_separable(lambda: [[1e-100], [1e-300]], [[0.0], [1e100]], {})
    assert fit.spectra[0, 1] == alone.spectra[0, 0]
    assert fit.diagnostics["outputs_outside_range"] == ()


def test_subnormal_jacobian_entries_are_outside_the_range():
    fit = _fit_separable(
        lambda t: [[1.0], [1e-10 * t]],
        [[1e-300], [0.0]],
        {"t": 0.0},
    )
    assert fit.profiled_jacobian is None
    assert fit.kaufman_jacobian is None
    assert fit.diagnostics["outputs_outside_range"] == (
        "profiled_jacobian",
        "kaufman_jacobian",
    )


def test_spectral_projection_underflow_is_refused_before_restoration():
    with pytest.raises(ValueError, match="Spectral projection exceeds"):
        _fit_separable(
            constant_profiles([[1e-100], [1e-300], [0.0]]),
            [[0.0], [1.0], [1e200]],
            FIXED,
        )


def test_nonzero_profile_entries_lost_by_scaling_are_refused():
    with pytest.raises(ValueError, match="Profile scaling lost"):
        _fit_separable(
            constant_profiles([[1e100], [1e-300]]),
            [[0.0], [1e300]],
            FIXED,
        )


def test_residual_underflow_is_refused_in_solver_objective():
    with pytest.raises(ValueError, match="Common residual weighting lost"):
        _fit_separable(
            lambda t: [[1.0], [1e-100 * t]],
            [[1e300, 1.0], [np.nan, 0.0]],
            {"t": 1.0},
            max_calls=1,
        )


def test_fixed_fit_rss_uses_physical_residuals():
    fit = _fit_separable(
        constant_profiles([[1.0], [1e-100]]),
        [[1e300, 1.0], [np.nan, 0.0]],
        FIXED,
    )
    assert fit.residual[1, 1] == pytest.approx(-1e-100, abs=0)
    assert fit.diagnostics["rss"] == pytest.approx(1e-200, abs=0)
    assert fit.diagnostics["rss_status"] == "available"


def test_trial_residual_outside_the_starting_solver_scale_is_refused():
    with pytest.raises(ValueError, match="Trial residual exceeds"):
        _fit_separable(
            lambda t: [[1.0], [t], [0.0]],
            [[1.0], [0.0], [1e-200]],
            {"t": 0.0},
        )
