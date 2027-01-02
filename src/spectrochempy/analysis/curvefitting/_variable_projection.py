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
    components (over all supports when none does). Ranks are decided on the
    profiles scaled to unit column norm, so they do not depend on the units
    of each component. ``rank_deficient`` is true
    when a support gives a rank below its own limit, the smaller of its row
    count and the component count. ``support_limited`` counts the channels
    with fewer retained rows than components. ``n_linear`` counts the
    spectral coefficients that the data determine: the rank of each support
    times its channel count. ``bases`` holds the orthonormal basis of the
    retained profiles for each support group. ``channel_residual`` is the
    residual of each channel in the units of that channel's input column,
    before the common weighting applied to ``residual``.
    """

    spectra: np.ndarray
    residual: np.ndarray
    rank: int
    n_linear: int
    rank_deficient: bool = False
    support_limited: int = 0
    bases: tuple = ()
    spectra_outside_range: bool = False
    channel_residual: np.ndarray | None = None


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


def _stable_norms(matrix, axis=None):
    """Euclidean norms that neither overflow nor underflow in the squares."""
    matrix = np.asarray(matrix, dtype=float)
    largest = np.max(np.abs(matrix), axis=axis, keepdims=True, initial=0.0)
    safe = np.where(largest > 0, largest, 1.0)
    norms = largest * np.sqrt(np.sum((matrix / safe) ** 2, axis=axis, keepdims=True))
    return norms.reshape(()) if axis is None else np.squeeze(norms, axis=axis)


def _unit_columns(matrix):
    """
    Scale each column to unit norm without forming its norm in float64.

    Each column is first multiplied by the power of two that brings its
    largest magnitude into ``[0.5, 1)``, an exact operation, and only then
    divided by its norm. The scale of column j is ``norms[j] *
    2**exponents[j]``, kept as two factors because the product can lie
    outside the float64 range when the columns themselves do not. A zero
    column keeps a unit scale.
    """
    matrix = np.asarray(matrix, dtype=float)
    largest = np.max(np.abs(matrix), axis=0, initial=0.0)
    exponents = np.where(largest > 0, np.frexp(largest)[1], 0)
    with np.errstate(under="ignore"):
        reduced = np.ldexp(matrix, -exponents)
        norms = np.sqrt(np.sum(reduced**2, axis=0))
    norms = np.where(norms > 0, norms, 1.0)
    return reduced / norms, norms, exponents


def _restore_coefficients(coefficients, numerator, norms, exponents, columns=0):
    """
    Return ``coefficients * numerator * 2**columns / (norms * 2**exponents)``.

    ``norms`` and ``exponents`` apply row by row, ``columns`` column by
    column. Mantissas and exponents are combined separately, so no
    intermediate product leaves the float64 range: an entry becomes infinite
    or loses precision only when its final value lies outside that range.
    """
    values, powers = np.frexp(coefficients)
    factor, factor_power = np.frexp(numerator)
    with np.errstate(over="ignore", under="ignore"):
        return np.ldexp(
            values * factor / norms[:, None],
            powers + factor_power - exponents[:, None] + np.asarray(columns),
        )


def _complement(block, basis):
    """
    Remove from ``block`` the part in the span of ``basis``.

    A basis with as many columns as rows spans the whole space: the result is
    then exactly zero, instead of the round-off of ``block - basis @ basis.T
    @ block``, which would vary with the parameters and scale with the data.
    """
    if basis.shape[1] == basis.shape[0]:
        return np.zeros_like(block)
    return block - basis @ (basis.T @ block)


def _pivoted_qr(matrix, rtol=None):
    """
    Return the pivoted QR factors of a block, its numerical rank and scales.

    The columns are scaled to unit norm by ``_unit_columns`` before the
    factorisation, so the rank does not depend on the units of each column.
    ``r`` factors the scaled block, and ``scales`` holds the ``(norms,
    exponents)`` of that scaling: ``_restore_coefficients`` turns a solution
    of the scaled problem into a solution of the original one.
    """
    unit, norms, exponents = _unit_columns(matrix)
    if np.any((matrix != 0) & (unit == 0)):
        raise ValueError("Profile scaling lost nonzero entries in float64")
    q, r, pivots = linalg.qr(unit, mode="economic", pivoting=True)
    scales = (norms, exponents)
    diagonal = np.abs(np.diag(r))
    if diagonal.size == 0 or diagonal[0] == 0:
        return q, r, pivots, 0, scales
    if rtol is None:
        rtol = max(matrix.shape) * np.finfo(float).eps
    rank = int(np.count_nonzero(diagonal > rtol * diagonal[0]))
    return q, r, pivots, rank, scales


def _orthonormal_range(matrix, rtol=None):
    """Return an orthonormal basis of the column space and its numerical rank."""
    q, _, _, rank, _ = _pivoted_qr(matrix, rtol)
    return q[:, :rank], rank


def _projected_target(basis, target):
    """Reject underflow in dot products whose small result may be affected."""
    projected = basis.T @ target
    tiny = np.finfo(float).tiny
    basis_abs = np.abs(basis)
    target_abs = np.abs(target)
    basis_min = np.min(basis_abs, where=basis_abs != 0, initial=np.inf)
    target_min = np.min(target_abs, where=target_abs != 0, initial=np.inf)
    with np.errstate(under="ignore"):
        if basis_min * target_min < tiny:
            for component, channel in np.argwhere(np.abs(projected) < tiny):
                left = basis_abs[:, component]
                right = target_abs[:, channel]
                if np.any((left != 0) & (right != 0) & (left * right < tiny)):
                    raise ValueError("Spectral projection exceeds the float64 range")
    return projected


def _project_signed(
    concentrations, data, valid=None, rtol=None, groups=None, channel_exponents=None
):
    """
    Eliminate the spectra by signed linear least squares.

    Without masked observations, one pivoted QR factorisation of the profiles
    solves all channels at once. With element-wise masks, channels that share
    the same retained rows share one factorisation. A rank-deficient block
    gets the basic solution of its truncated pivoted QR factorisation, so the
    residual stays defined and uses the same rank as the Kaufman Jacobian.
    ``groups`` can pass the result of ``_support_groups(valid)`` computed once.
    Column j of ``data`` holds the observations of channel j divided by
    ``2**channel_exponents[j]`` (zero by default), so each channel is solved
    at its own scale. The spectra are returned in physical units: the column
    scaling and this factor are applied together. A range loss that can
    affect the projected target is refused. ``spectra_outside_range`` flags
    coefficients restored outside the normal range. ``residual`` keeps the common
    weighting of the observations divided by ``2**max(channel_exponents)``;
    ``channel_residual`` keeps each channel at its own scale. The residual of
    a block whose retained profiles have full row rank is exactly zero.
    """
    concentrations = np.asarray(concentrations, dtype=float)
    data = np.asarray(data, dtype=float)
    n_rows, n_channels = data.shape
    k = concentrations.shape[1]
    if valid is None:
        valid = np.ones(data.shape, dtype=bool)
    if channel_exponents is None:
        channel_exponents = np.zeros(n_channels, dtype=int)
    channel_exponents = np.asarray(channel_exponents, dtype=int)
    common_exponent = int(channel_exponents.max()) if n_channels else 0
    spectra = np.full((k, n_channels), np.nan)
    channel_residual = np.zeros(data.shape)
    n_linear, support_limited, rank_deficient = 0, 0, False
    spectra_outside_range = False
    full_ranks, limited_ranks, bases = [], [], []
    if groups is None:
        groups = _support_groups(valid)
    for rows, channels in groups:
        block = concentrations[rows]
        target = data[np.ix_(rows, channels)]
        q, r, pivots, block_rank, (norms, exponents) = _pivoted_qr(block, rtol)
        basis = q[:, :block_rank]
        projected = _projected_target(basis, target)
        solution = np.zeros((k, channels.size))
        kept = pivots[:block_rank]
        scaled = linalg.solve_triangular(r[:block_rank, :block_rank], projected)
        restored = _restore_coefficients(
            scaled, 1.0, norms[kept], exponents[kept], channel_exponents[channels]
        )
        lost = (scaled != 0) & (
            (np.abs(restored) < np.finfo(float).tiny) | ~np.isfinite(restored)
        )
        spectra_outside_range |= bool(np.any(lost))
        solution[kept] = restored
        spectra[:, channels] = solution
        channel_residual[np.ix_(rows, channels)] = _complement(target, basis)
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
    with np.errstate(under="ignore"):
        weight_exponents = channel_exponents - common_exponent
        residual = np.ldexp(channel_residual, weight_exponents)
    return _Projection(
        spectra,
        residual,
        rank,
        n_linear,
        rank_deficient,
        support_limited,
        tuple(bases),
        spectra_outside_range,
        channel_residual,
    )


def _rank_signature(projection):
    """Rank of the retained profiles for each support group."""
    return tuple(basis.shape[1] for basis in projection.bases)


def _probes_change_rank(trace, point, signature, points_per_parameter):
    """
    Tell whether a finite-difference probe of the final Jacobian changes rank.

    ``trace`` holds ``(vector, signature)`` for each solver evaluation, in
    order. SciPy evaluates the Jacobian probes right after the evaluation at
    the point where the Jacobian is taken, each moving one coordinate; the
    probes are the records that follow the last evaluation at ``point``.
    """
    point = np.asarray(point, dtype=float)
    last = None
    for index, (vector, _) in enumerate(trace):
        if np.array_equal(vector, point):
            last = index
    if last is None:
        return False
    probes = trace[last + 1 : last + 1 + points_per_parameter * point.size]
    return any(
        recorded != signature
        for vector, recorded in probes
        if np.count_nonzero(vector != point) == 1
    )


def _column_condition(jacobian):
    """Condition number of a Jacobian with columns scaled to unit norm."""
    jacobian = np.asarray(jacobian, dtype=float)
    if not np.all(np.isfinite(jacobian)) or not np.all(np.any(jacobian, axis=0)):
        return float("inf")
    singular = np.linalg.svd(_unit_columns(jacobian)[0], compute_uv=False)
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
            full[np.ix_(rows, channels)] = -_complement(block, basis)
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
            full[np.ix_(rows, channels)] = _complement(block, basis)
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
        Two-dimensional real observations, one row per observation.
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

        Each channel is divided by the power of two that brings its largest
        retained magnitude into ``[1, 2)`` for the linear solve, so a spectral
        coefficient can be restored using the channel scale. The residual
        and both Jacobians keep a common weighting: every
        channel is divided by the power of two of the largest observation.
        Observations in the normal float64 range that this common division
        would bring below it are refused, as are range losses in the profile
        scaling, spectral projection or common residual weighting for the
        solver. The RSS uses residuals restored at each channel's scale. A
        block whose retained profiles have full row rank has an exactly zero
        residual. Ranks are decided on profiles scaled to unit column norm.
        The solver sees the
        residual divided by a power of two close to its norm at the point
        where the solver starts, which TRF moves off a bound, so ``gtol``
        applies to a gradient relative to the squared starting norm, and
        ``ftol`` and ``xtol`` stay relative: an observation that every
        parameter value fits exactly cannot make the gradient look small. The
        starting scale is kept throughout. If a later evaluation exceeds the
        range reserved for solver products, fitting raises ValueError.
        ``solution`` is SciPy's result for this normalised residual.
        ``outputs_outside_range`` names
        the outputs that cannot be restored to physical units within the
        normal float64 range. Such a Jacobian is returned as None; spectra and
        residual are returned as computed, with infinite or subnormal
        entries. Unlike the ``Optimize`` diagnostics, ``rss_status`` also
        reports a subnormal rss as ``"numeric_range"``.

        ``jacobian_status`` is ``"rank_change"`` when a finite-difference
        probe of the final Jacobian sees another rank of the profiles than
        the returned point: both Jacobians are then returned as None, since
        the profiled residual is not differentiable there. It is
        ``"available"`` otherwise, and None without free parameters.
        ``underdetermined`` is true when ``degrees_of_freedom``, counted at
        the rank of the returned profiles, is negative: the solver can reach
        a point where the profiles have a higher rank than at the start.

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
    data = np.asarray(data)
    if np.iscomplexobj(data):
        raise ValueError("Separable fitting requires real observations")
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
    largest = np.max(np.abs(data), axis=0)
    channel_exponents = np.frexp(largest)[1] - 1
    nonzero = largest > 0
    common_exponent = int(channel_exponents[nonzero].max()) if nonzero.any() else 0
    channel_exponents = np.where(nonzero, channel_exponents, common_exponent)
    intensity_scale = float(np.ldexp(1.0, common_exponent))
    tiny = np.finfo(float).tiny
    with np.errstate(under="ignore"):
        scaled_data = np.ldexp(data, -channel_exponents)
        weighted_data = np.ldexp(data, -common_exponent)
    if np.any(valid & (np.abs(data) >= tiny) & (np.abs(weighted_data) < tiny)):
        raise ValueError(
            "Retained observations span a range that float64 cannot hold once "
            "divided by their largest magnitude"
        )
    if np.any((data != 0) & (scaled_data == 0)):
        raise ValueError("Channel scaling lost nonzero observations in float64")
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

    trace = []
    data_norm = _stable_norms(weighted_data[valid])
    residual_floor = int(np.frexp(data_norm)[1]) - 256 if data_norm else 0
    residual_exponent = None

    def residuals(vector):
        nonlocal residual_exponent
        projection = _project_signed(
            evaluate(vector),
            scaled_data,
            valid,
            groups=groups,
            channel_exponents=channel_exponents,
        )
        trace.append(_rank_signature(projection))
        residual = projection.residual[valid]
        if np.any((projection.channel_residual[valid] != 0) & (residual == 0)):
            raise ValueError(
                "Common residual weighting lost nonzero entries in float64"
            )
        if residual_exponent is None:
            # The first evaluation is at the solver's actual start.
            norm = _stable_norms(residual)
            residual_exponent = int(np.frexp(norm)[1]) if norm else 0
        if residual_exponent < residual_floor:
            norm = _stable_norms(residual)
            if norm and int(np.frexp(norm)[1]) - residual_exponent > 256:
                raise ValueError("Trial residual exceeds the solver's float64 range")
        with np.errstate(under="ignore"):
            normalized = np.ldexp(residual, -residual_exponent)
        if np.any((residual != 0) & (normalized == 0)):
            raise ValueError("Solver residual scaling lost nonzero entries in float64")
        return normalized

    initial = np.asarray(layout.free_values, dtype=float)
    limits = np.asarray(layout.free_bounds, dtype=float).reshape(-1, 2)
    groups = _support_groups(valid)
    concentrations = evaluate(initial)
    start = _project_signed(
        concentrations,
        scaled_data,
        valid,
        groups=groups,
        channel_exponents=channel_exponents,
    )
    n_linear = start.n_linear
    if valid.sum() < len(free) + n_linear:
        raise ValueError(
            "Separable fitting requires at least as many retained observations "
            "as estimated parameters"
        )

    solution, profiled_jacobian, derivative_scales = None, None, None
    if parameter_coordinates is not None:
        parameter_coordinates = _bind_coordinates(
            layout, parameter_coordinates, options
        )
    if free:
        if parameter_coordinates is not None:
            options["x_scale"] = 1.0
            solver_initial = np.asarray(parameter_coordinates.initial)
            solver_limits = np.asarray(parameter_coordinates.bounds, dtype=float)

            def solver_residuals(vector):
                return residuals(parameter_coordinates.to_physical(vector))

            options["jac"] = "3-point"
        else:
            options.setdefault("x_scale", scales)
            solver_initial, solver_limits = initial, limits
            solver_residuals = residuals

        def objective(vector):
            result = solver_residuals(vector)
            trace[-1] = (np.array(vector, dtype=float), trace[-1])
            return result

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

    projection = _project_signed(
        concentrations,
        scaled_data,
        valid,
        groups=groups,
        channel_exponents=channel_exponents,
    )
    kaufman, solver_kaufman, jacobian_condition = None, None, None
    outside_range = []
    jacobian_status = None
    if solution is not None:
        jacobian_status = (
            "rank_change"
            if _probes_change_rank(
                trace,
                solution.x,
                _rank_signature(projection),
                2 if options.get("jac") == "3-point" else 1,
            )
            else "available"
        )
    if jacobian_status == "available":
        solver_kaufman = _project_columns(solution.jac, valid, groups, projection.bases)
        jacobian_condition = _column_condition(solver_kaufman)
        for name, matrix in (
            ("profiled_jacobian", solution.jac),
            ("kaufman_jacobian", solver_kaufman),
        ):
            try:
                restored = _rescale_jacobian(
                    matrix, intensity_scale, derivative_scales, residual_exponent
                )
            except _PhysicalRangeError:
                restored = None
            if restored is not None and np.any(
                (restored != 0) & (np.abs(restored) < np.finfo(float).tiny)
            ):
                restored = None
            if restored is None:
                outside_range.append(name)
            if name == "profiled_jacobian":
                profiled_jacobian = restored
            else:
                kaufman = restored

    n_observations = int(valid.sum())
    residual_norm = _stable_norms(projection.residual[valid])
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        residual = np.ldexp(projection.channel_residual, channel_exponents)
        physical_norm = (
            _stable_norms(residual[valid]) if np.isfinite(residual).all() else np.inf
        )
        rss = float(np.square(physical_norm))
    if projection.spectra_outside_range:
        outside_range.append("spectra")
    lost = (projection.channel_residual != 0) & (
        (np.abs(residual) < np.finfo(float).tiny) | ~np.isfinite(residual)
    )
    if np.any(lost):
        outside_range.append("residual")
    rss_status = (
        "numeric_range"
        if np.any(projection.channel_residual)
        and (rss < np.finfo(float).tiny or not np.isfinite(rss))
        else "available"
    )
    lack_of_fit = float(residual_norm / data_norm) if data_norm else 0.0
    degrees_of_freedom = n_observations - len(free) - projection.n_linear
    diagnostics = {
        "n_observations": n_observations,
        "n_nonlinear_parameters": len(free),
        "n_linear_parameters": projection.n_linear,
        "degrees_of_freedom": degrees_of_freedom,
        "underdetermined": degrees_of_freedom < 0,
        "rss": rss,
        "rss_status": rss_status,
        "lack_of_fit": lack_of_fit,
        "linear_rank": projection.rank,
        "linear_rank_deficient": projection.rank_deficient,
        "support_limited_channels": projection.support_limited,
        "jacobian_condition": jacobian_condition,
        "jacobian_status": jacobian_status,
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
        spectra=projection.spectra,
        residual=residual,
        kaufman_jacobian=kaufman,
        profiled_jacobian=profiled_jacobian,
        diagnostics=diagnostics,
        solution=solution,
    )
