# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""
Private separable least-squares backend for hard models with free spectra.

The data are modelled as ``X ≈ C(θ) @ St``. For a given ``θ``, the spectra
``St`` are eliminated by linear least squares (variable projection), so the
solver only adjusts ``θ``. The spectra are signed: no constraint applies to
them.

This module is a NumPy kernel. Callers bind coordinates, units and masks
before calling it, and rebuild datasets from its arrays. It exposes no public
API and computes no covariance: the Kaufman Jacobian it returns is meant for a
later inference step. The finite-difference Jacobian of the profiled residual
drives the solver, but it must not be used for covariance as it stands: it
also holds the part of the change that the spectra can absorb, which the
Kaufman Jacobian removes.
"""

from dataclasses import dataclass
from dataclasses import field

import numpy as np
from scipy import linalg

from spectrochempy.analysis.curvefitting._fit_backend import _least_squares
from spectrochempy.analysis.curvefitting._optimize_model import _bind_coordinates
from spectrochempy.analysis.curvefitting._optimize_model import _parameter_layout
from spectrochempy.analysis.curvefitting._optimize_model import _PhysicalRangeError
from spectrochempy.analysis.curvefitting._optimize_model import _rescale_jacobian

_SOLVER_OPTIONS = frozenset({"ftol", "xtol", "gtol", "diff_step", "x_scale"})


@dataclass(frozen=True)
class _Projection:
    """
    Signed least-squares spectra for fixed concentration profiles.

    ``spectra`` has one row per component and one column per channel; a
    channel without retained observation has NaN spectra. ``residual`` is
    zero outside the retained support. ``rank`` is the smallest column rank
    of the profiles over the supports that hold at least as many rows as
    components (over all supports when none does). ``rank_deficient`` is true
    when a support gives a rank below its own limit, the smaller of its row
    count and the component count. ``support_limited`` counts the channels
    with fewer retained rows than components. ``n_linear`` counts the
    spectral coefficients that the data determine: the rank of each support
    times its channel count. ``bases`` holds the orthonormal basis of the
    retained profiles for each support group.
    """

    spectra: np.ndarray
    residual: np.ndarray
    rank: int
    n_linear: int
    rank_deficient: bool = False
    support_limited: int = 0
    bases: tuple = ()


@dataclass(frozen=True)
class _SeparableFit:
    """Arrays and diagnostics of a separable least-squares fit."""

    parameters: dict
    free_names: tuple
    concentrations: np.ndarray
    spectra: np.ndarray
    residual: np.ndarray
    kaufman_jacobian: np.ndarray | None
    profiled_jacobian: np.ndarray | None
    diagnostics: dict = field(default_factory=dict)
    solution: object = None


def _support_groups(valid):
    """Group channels that share the same retained rows."""
    patterns, inverse = np.unique(valid.T, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).reshape(-1)
    return [
        (pattern, np.flatnonzero(inverse == index))
        for index, pattern in enumerate(patterns)
        if pattern.any()
    ]


def _pivoted_qr(matrix, rtol=None):
    """Return the pivoted QR factors of a block and its numerical rank."""
    q, r, pivots = linalg.qr(matrix, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    if diagonal.size == 0 or diagonal[0] == 0:
        return q, r, pivots, 0
    if rtol is None:
        rtol = max(matrix.shape) * np.finfo(float).eps
    rank = int(np.count_nonzero(diagonal > rtol * diagonal[0]))
    return q, r, pivots, rank


def _orthonormal_range(matrix, rtol=None):
    """Return an orthonormal basis of the column space and its numerical rank."""
    q, _, _, rank = _pivoted_qr(matrix, rtol)
    return q[:, :rank], rank


def _project_signed(concentrations, data, valid=None, rtol=None, groups=None):
    """
    Eliminate the spectra by signed linear least squares.

    Without masked observations, one pivoted QR factorisation of the profiles
    solves all channels at once. With element-wise masks, channels that share
    the same retained rows share one factorisation. A rank-deficient block
    gets the basic solution of its truncated pivoted QR factorisation, so the
    residual stays defined and uses the same rank as the Kaufman Jacobian.
    ``groups`` can pass the result of ``_support_groups(valid)`` computed once.
    """
    concentrations = np.asarray(concentrations, dtype=float)
    data = np.asarray(data, dtype=float)
    n_rows, n_channels = data.shape
    k = concentrations.shape[1]
    if valid is None:
        valid = np.ones(data.shape, dtype=bool)
    spectra = np.full((k, n_channels), np.nan)
    residual = np.zeros(data.shape)
    n_linear, support_limited, rank_deficient = 0, 0, False
    full_ranks, limited_ranks, bases = [], [], []
    if groups is None:
        groups = _support_groups(valid)
    for rows, channels in groups:
        block = concentrations[rows]
        target = data[np.ix_(rows, channels)]
        q, r, pivots, block_rank = _pivoted_qr(block, rtol)
        basis = q[:, :block_rank]
        projected = basis.T @ target
        solution = np.zeros((k, channels.size))
        solution[pivots[:block_rank]] = linalg.solve_triangular(
            r[:block_rank, :block_rank], projected
        )
        fitted = basis @ projected
        spectra[:, channels] = solution
        residual[np.ix_(rows, channels)] = target - fitted
        n_rows_retained = int(np.count_nonzero(rows))
        if n_rows_retained >= k:
            full_ranks.append(block_rank)
        else:
            limited_ranks.append(block_rank)
            support_limited += channels.size
        rank_deficient |= block_rank < min(k, n_rows_retained)
        n_linear += block_rank * channels.size
        bases.append(basis)
    rank = min(full_ranks or limited_ranks or [0])
    return _Projection(
        spectra,
        residual,
        rank,
        n_linear,
        rank_deficient,
        support_limited,
        tuple(bases),
    )


def _column_condition(jacobian):
    """Condition number of a Jacobian with columns scaled to unit norm."""
    norms = np.linalg.norm(jacobian, axis=0)
    if not np.all(np.isfinite(jacobian)) or not np.all(norms > 0):
        return float("inf")
    singular = np.linalg.svd(jacobian / norms, compute_uv=False)
    return float(singular[0] / singular[-1]) if singular[-1] > 0 else float("inf")


def _kaufman_jacobian(
    concentrations,
    derivatives,
    spectra,
    valid=None,
    rtol=None,
    groups=None,
    bases=None,
):
    """
    Kaufman Jacobian of the profiled residual ``X - C(θ) @ St(θ)``.

    ``derivatives`` holds one array ``∂C/∂θ_i`` per free parameter. Column i
    is ``-P⊥ (∂C/∂θ_i) @ St`` on the retained support, in the row-major order
    of ``X[valid]``, where ``P⊥`` projects onto the orthogonal complement of
    the profiles retained for each channel. ``bases`` can pass the bases that
    ``_project_signed`` computed for the same ``groups``. With rank-deficient
    profiles, the result is the derivative of the profiled residual when the
    rank of the profiles is locally constant. ``_fit_separable`` does not use
    this function: it projects the solver Jacobian instead. It serves as an
    analytic reference and for estimators that supply the derivatives.
    """
    concentrations = np.asarray(concentrations, dtype=float)
    spectra = np.asarray(spectra, dtype=float)
    n_rows, n_channels = concentrations.shape[0], spectra.shape[1]
    if valid is None:
        valid = np.ones((n_rows, n_channels), dtype=bool)
    if groups is None:
        groups = _support_groups(valid)
    if bases is None:
        bases = [
            _orthonormal_range(concentrations[rows], rtol)[0] for rows, _ in groups
        ]
    groups = [
        (rows, channels, basis)
        for (rows, channels), basis in zip(groups, bases, strict=True)
    ]
    columns = []
    for derivative in derivatives:
        derivative = np.asarray(derivative, dtype=float)
        full = np.zeros((n_rows, n_channels))
        for rows, channels, basis in groups:
            block = derivative[rows] @ spectra[:, channels]
            full[np.ix_(rows, channels)] = -(block - basis @ (basis.T @ block))
        columns.append(full[valid])
    if not columns:
        return np.zeros((int(valid.sum()), 0))
    return np.column_stack(columns)


def _project_columns(columns, valid, groups, bases):
    """
    Remove from each column the part fitted by the retained profiles.

    ``columns`` has one row per retained observation, in the row-major order
    of ``X[valid]``. Each channel is projected onto the orthogonal complement
    of the basis of its support group.
    """
    columns = np.asarray(columns, dtype=float)
    projected = np.empty_like(columns)
    full = np.zeros(valid.shape)
    for index in range(columns.shape[1]):
        full[valid] = columns[:, index]
        for (rows, channels), basis in zip(groups, bases, strict=True):
            block = full[np.ix_(rows, channels)]
            full[np.ix_(rows, channels)] = block - basis @ (basis.T @ block)
        projected[:, index] = full[valid]
    return projected


def _fit_separable(
    model,
    data,
    parameters,
    *,
    valid=None,
    parameter_coordinates=None,
    max_calls=None,
    options=None,
):
    """
    Fit ``X ≈ C(θ) @ St`` by variable projection with signed spectra.

    Parameters
    ----------
    model : callable
        ``model(**values) -> C``, where ``values`` maps every declared
        parameter name to a float and ``C`` is a real array with one row per
        observation and one column per component. The number of components
        must not change during the fit.
    data : array-like
        Two-dimensional observations, one row per observation.
    parameters : mapping
        Parameter declarations, as for ``Optimize(model=callable)``.
    valid : array-like of bool, optional
        Retained observations. Defaults to the finite entries of ``data``.
    parameter_coordinates : _ParameterCoordinates, optional
        Solver coordinates matching the declarations, as in ``Optimize``.
    max_calls : int, optional
        Budget of residual evaluations, counted as SciPy's ``nfev``: the
        evaluations behind a finite-difference Jacobian are not included.
    options : mapping, optional
        ``ftol``, ``xtol``, ``gtol``, ``diff_step`` or ``x_scale``. Other
        options, such as a robust loss, would change the objective of the
        outer step without changing the inner projection, and are refused.

    Returns
    -------
    _SeparableFit
        The fitted physical parameters, profiles, signed spectra, residual,
        the Kaufman Jacobian and the solver's finite-difference Jacobian (both
        in physical units, on the retained support), and diagnostics.

        The Kaufman Jacobian is the solver's Jacobian at the solution with the
        part that the spectra can absorb removed, channel by channel; what
        remains is ``-P⊥ (∂C/∂θ) @ St``. It therefore has the accuracy of the
        solver's finite differences, the same Jacobian that ``Optimize`` uses
        for its covariance. Log coordinates give relative steps to parameters
        that span orders of magnitude, and ``diff_step`` sets relative steps
        for parameters far from zero, such as narrow band positions.

        The projection and both Jacobians are computed on the observations
        divided by their largest magnitude. ``outputs_outside_range`` names
        the outputs that cannot be restored to physical units within the
        normal float64 range. Such a Jacobian is returned as None; spectra and
        residual are returned as computed, with infinite or subnormal
        entries. Unlike the ``Optimize`` diagnostics, ``rss_status`` also
        reports a subnormal rss as ``"numeric_range"``.

        ``jacobian_condition`` is the condition number of the Kaufman
        Jacobian after each column is scaled to unit norm. For a
        well-determined parameter set it does not depend on parameter or
        intensity units. A large value means that a combination of
        parameters is poorly determined by the data. No rank decision is made
        here: the finite differences limit the accuracy of the Jacobian, so a
        non-identifiable set still gives a finite value. That value depends
        on the step, the scheme and the parameter units, and can range from
        below 1e3 to above 1e9; compare it only between fits with the same
        settings. It is infinite when a column is zero.
    """
    layout = _parameter_layout(parameters)
    free = layout.free_parameters
    options = dict(options or {})
    if options.keys() - _SOLVER_OPTIONS:
        raise ValueError(
            f"Unsupported separable solver options: {options.keys() - _SOLVER_OPTIONS}"
        )
    data = np.array(data, dtype=float)
    if data.ndim != 2:
        raise ValueError("Separable fitting requires two-dimensional observations")
    valid = (
        np.isfinite(data) if valid is None else np.array(valid, dtype=bool, copy=True)
    )
    if valid.shape != data.shape:
        raise ValueError("The retained support must match the observations")
    if not np.isfinite(data[valid]).all():
        raise ValueError("Retained observations must be finite")
    if not valid.any():
        raise ValueError("Separable fitting requires retained observations")
    data = np.where(valid, data, 0.0)
    rows_used = valid.any(axis=1)
    intensity_scale = float(np.max(np.abs(data[valid]))) or 1.0
    scaled_data = data / intensity_scale
    scales = np.asarray(layout.free_scales, dtype=float)
    values = {record.name: float(record.value) for record in layout.parameters}
    n_components = None

    def evaluate(vector):
        nonlocal n_components
        values.update(zip(layout.free_names, (float(v) for v in vector), strict=True))
        result = np.asarray(model(**values))
        if result.ndim != 2 or result.shape[0] != data.shape[0]:
            raise ValueError(
                "The model must return one row per observation and one column "
                "per component"
            )
        if result.dtype.kind not in "iuf":
            raise ValueError("The model must return real profiles")
        if result.shape[1] == 0:
            raise ValueError("The model must return at least one component")
        if n_components is not None and result.shape[1] != n_components:
            raise ValueError("The number of components must not change during fitting")
        n_components = result.shape[1]
        result = np.array(result, dtype=float)
        if not np.isfinite(result[rows_used]).all():
            raise ValueError("Model profiles must be finite on the retained rows")
        return result

    def residuals(vector):
        projection = _project_signed(
            evaluate(vector), scaled_data, valid, groups=groups
        )
        return projection.residual[valid]

    initial = np.asarray(layout.free_values, dtype=float)
    limits = np.asarray(layout.free_bounds, dtype=float).reshape(-1, 2)
    groups = _support_groups(valid)
    concentrations = evaluate(initial)
    n_linear = _project_signed(
        concentrations, scaled_data, valid, groups=groups
    ).n_linear
    if valid.sum() < len(free) + n_linear:
        raise ValueError(
            "Separable fitting requires at least as many retained observations "
            "as estimated parameters"
        )

    solution, profiled_jacobian, derivative_scales = None, None, None
    physical = initial
    if parameter_coordinates is not None:
        parameter_coordinates = _bind_coordinates(
            layout, parameter_coordinates, options
        )
    if free:
        if parameter_coordinates is not None:
            options["x_scale"] = 1.0
            solver_initial = np.asarray(parameter_coordinates.initial)
            solver_limits = np.asarray(parameter_coordinates.bounds, dtype=float)

            def objective(vector):
                return residuals(parameter_coordinates.to_physical(vector))

            options["jac"] = "3-point"
        else:
            options.setdefault("x_scale", scales)
            solver_initial, solver_limits, objective = initial, limits, residuals
        solution = _least_squares(
            objective,
            solver_initial,
            bounds=(solver_limits[:, 0], solver_limits[:, 1]),
            method="trf",
            max_nfev=max_calls,
            **options,
        )
        if parameter_coordinates is not None:
            physical = parameter_coordinates.to_physical(solution.x)
            derivative_scales = parameter_coordinates.derivatives(solution.x)
        else:
            physical = np.asarray(solution.x, dtype=float)
            derivative_scales = np.ones(len(free))
        concentrations = evaluate(physical)

    projection = _project_signed(concentrations, scaled_data, valid, groups=groups)
    kaufman, solver_kaufman, jacobian_condition = None, None, None
    outside_range = []
    if solution is not None:
        solver_kaufman = _project_columns(solution.jac, valid, groups, projection.bases)
        jacobian_condition = _column_condition(solver_kaufman)
        for name, matrix in (
            ("profiled_jacobian", solution.jac),
            ("kaufman_jacobian", solver_kaufman),
        ):
            try:
                restored = _rescale_jacobian(matrix, intensity_scale, derivative_scales)
            except _PhysicalRangeError:
                outside_range.append(name)
                restored = None
            if name == "profiled_jacobian":
                profiled_jacobian = restored
            else:
                kaufman = restored

    n_observations = int(valid.sum())
    scaled_rss = float(np.sum(projection.residual[valid] ** 2))
    scaled_total = float(np.sum(scaled_data[valid] ** 2))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        rss = float((np.sqrt(scaled_rss) * intensity_scale) ** 2)
        residual = projection.residual * intensity_scale
        fitted_spectra = projection.spectra * intensity_scale
    for name, scaled, restored in (
        ("spectra", projection.spectra, fitted_spectra),
        ("residual", projection.residual, residual),
    ):
        lost = (scaled != 0) & (
            (np.abs(restored) < np.finfo(float).tiny) | ~np.isfinite(restored)
        )
        if np.any(lost & np.isfinite(scaled)):
            outside_range.append(name)
    rss_status = (
        "numeric_range"
        if scaled_rss and (rss < np.finfo(float).tiny or not np.isfinite(rss))
        else "available"
    )
    lack_of_fit = float(np.sqrt(scaled_rss / scaled_total)) if scaled_total else 0.0
    diagnostics = {
        "n_observations": n_observations,
        "n_nonlinear_parameters": len(free),
        "n_linear_parameters": projection.n_linear,
        "degrees_of_freedom": n_observations - len(free) - projection.n_linear,
        "rss": rss,
        "rss_status": rss_status,
        "lack_of_fit": lack_of_fit,
        "linear_rank": projection.rank,
        "linear_rank_deficient": projection.rank_deficient,
        "support_limited_channels": projection.support_limited,
        "jacobian_condition": jacobian_condition,
        "outputs_outside_range": tuple(outside_range),
        "active_parameter_bounds": ()
        if solution is None
        else tuple(
            record.name
            for record, active in zip(free, solution.active_mask, strict=True)
            if active
        ),
        "status": None if solution is None else int(solution.status),
        "message": None if solution is None else str(solution.message),
        "n_calls": 0 if solution is None else int(solution.nfev),
    }
    return _SeparableFit(
        parameters=dict(values),
        free_names=layout.free_names,
        concentrations=concentrations,
        spectra=fitted_spectra,
        residual=residual,
        kaufman_jacobian=kaufman,
        profiled_jacobian=profiled_jacobian,
        diagnostics=diagnostics,
        solution=solution,
    )
