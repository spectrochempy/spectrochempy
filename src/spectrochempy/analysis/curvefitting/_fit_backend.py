# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""
Numerical fitting backends independent of model definitions and spectral data.

Clients prepare numeric objectives, parameter vectors and solver coordinates.
Raw solver results and backend metadata are returned without interpreting
physical covariance or residual statistics.
"""

import warnings
from itertools import islice

import numpy as np
from scipy import optimize

from spectrochempy.analysis.curvefitting._model_evaluation import _call_model_function
from spectrochempy.analysis.curvefitting._model_evaluation import (
    _preserve_model_numpy_errors,
)
from spectrochempy.analysis.curvefitting._model_evaluation import (
    _UnrepresentableTrialError,
)


def _least_squares(objective, initial, **options):
    """Run a numeric least-squares problem with the caller's solver options."""
    return optimize.least_squares(objective, initial, **options)


def _nonnegative_least_squares(matrix, target):
    """Project linear coefficients onto the nonnegative least-squares solution."""
    return optimize.nnls(matrix, target)[0]


def _native_physical_column(evaluate, current, value, step, lower, upper, limit_sign):
    """Use the displacements represented on the physical parameter grid."""
    left, right = value - lower, upper - value
    nearest = min(left, right)
    one_sided = step > nearest
    if one_sided:
        step = min(step, max(left, right) / 2)
        if not limit_sign and step <= nearest:
            # Match SciPy's shortened central stencil on unchanged columns.
            step = nearest
            one_sided = False
    if one_sided:
        offset = step if right >= left else -step
        first, second = value + offset, value + 2 * offset
    else:
        first, second = value - step, value + step

    first = np.clip(first, lower, upper)
    second = np.clip(second, lower, upper)
    if second == value:
        direction = upper if right >= left else lower
        second = np.nextafter(value, direction)

    second_delta = second - value
    if not limit_sign and first not in (value, second):
        first_probe, second_probe = evaluate(first), evaluate(second)
        if one_sided:
            # The weighted sum can leave roundoff even for identical samples.
            if np.array_equal(first_probe, current) and np.array_equal(
                second_probe, current
            ):
                return np.zeros_like(current)
            return (-3.0 * current + 4 * first_probe - second_probe) / second_delta
        return (second_probe - first_probe) / (second - first)

    second_slope = (evaluate(second) - current) / second_delta
    if first in (value, second):
        return second_slope
    first_delta = first - value
    first_slope = (evaluate(first) - current) / first_delta
    separation = second_delta - first_delta
    derivative = (second_delta / separation) * first_slope - (
        first_delta / separation
    ) * second_slope
    if limit_sign and np.signbit(first_delta) == np.signbit(second_delta):
        # Curvature can reverse an extrapolated slope even when both
        # one-sided secants agree in sign. Prefer the nearer secant then.
        consistent_sign = np.signbit(first_slope) == np.signbit(second_slope)
        reversed_sign = np.signbit(derivative) != np.signbit(first_slope)
        derivative = np.where(consistent_sign & reversed_sign, first_slope, derivative)
    return derivative


def _native_resolved_column(estimate, step, max_step):
    """Enlarge a local stencil when rounded outputs obscure its derivative."""
    column = fallback = estimate(step)
    previous = None
    best = None
    best_error = np.inf
    while step < max_step:
        # Non-integer ratios and three distinct scales avoid accepting
        # agreement caused by the output rounding to the same staircase.
        larger = min(3.7 * step, max_step)
        candidate = estimate(larger)
        scale = np.max(np.abs(candidate))
        if scale > 0:
            # Beyond a locally consistent window, a material change in
            # derivative is evidence of curvature, not increased resolution.
            if best_error < 0.05 and np.max(np.abs(candidate - best)) > (
                4 * best_error * np.max(np.abs(best))
            ):
                break
            fallback = candidate
            # A zero column is not evidence that an adjacent informative
            # estimate is stable. Rank only windows with three signals.
            if previous is not None and np.any(previous) and np.any(column):
                error = (
                    max(
                        np.max(np.abs(candidate - column)),
                        np.max(np.abs(candidate - previous)),
                    )
                    / scale
                )
                if error < best_error:
                    best, best_error = candidate, error
                if error <= 1e-5:
                    break
        previous, column, step = column, candidate, larger
    return fallback if best is None else best


def _native_column(
    objective,
    current,
    values,
    index,
    step,
    bounds,
    max_step,
    args,
    limit_sign,
    *,
    flat_descent=None,
    bound_descent=None,
    inward=0,
):
    value = values[index]
    lower, upper = bounds
    trial = values.copy()
    stencil_probes = []
    local_probes = ()
    collect_probes = False
    inward_probes = []
    collect_inward = False

    def evaluate(probe):
        trial[index] = probe
        # A residual can be a view of the trial array reused by the next probe.
        residual = np.array(objective(trial, *args), ndmin=1)
        if collect_probes:
            stencil_probes.append(residual)
        if collect_inward and inward * (probe - value) > 0:
            inward_probes.append(residual)
        return residual

    def estimate(probe_step):
        nonlocal collect_probes, collect_inward, local_probes
        collect_inward = inward != 0 and probe_step == step
        collect_probes = (
            flat_descent is not None and not local_probes and probe_step <= 64 * step
        )
        column = _native_physical_column(
            evaluate, current, value, probe_step, lower, upper, limit_sign
        )
        if stencil_probes:
            if any(not np.array_equal(probe, current) for probe in stencil_probes):
                local_probes = tuple(stencil_probes)
            stencil_probes.clear()
        return column

    column = _native_resolved_column(estimate, step, max_step)
    if (
        local_probes
        and not np.any(column)
        and _native_probe_lowers_cost(current, local_probes)
    ):
        flat_descent.append(index)
    if inward_probes and _native_probe_lowers_cost(current, inward_probes):
        bound_descent.append(index)
    return column


def _native_probe_lowers_cost(current, probes):
    precision = np.finfo(float).eps
    if np.issubdtype(current.dtype, np.inexact):
        precision = max(precision, np.finfo(current.dtype).eps)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        residual = current.astype(float, copy=False)
        rss = np.dot(residual, residual)
        if not np.isfinite(rss) or rss <= 0:
            return False
        threshold = rss - (16 * precision) * rss
        for probe in probes:
            residual = probe.astype(float, copy=False)
            if np.dot(residual, residual) < threshold:
                return True
        return False


def _native_physical_jacobian(
    objective,
    values,
    steps,
    lower,
    upper,
    recenter,
    probe_step,
    args,
    *,
    current=None,
    flat_descent=None,
    bound_descent=None,
    inward=None,
):
    """Differentiate the residual without losing changes to physical rounding."""
    if current is None:
        current = np.atleast_1d(objective(values, *args))
    jacobian = np.empty(
        (current.size, values.size), order="C" if np.any(recenter) else "F"
    )
    for index, value in enumerate(values):
        step = steps[index]
        max_step = step
        if recenter[index]:
            left, right = value - lower[index], upper[index] - value
            last_stencil = max(min(left, right), max(left, right) / 2)
            max_step = min(probe_step * max(1.0, abs(value)), last_stencil)
            if min(left, right) < step:
                # One-sided differences can hide a small slope near a curved
                # bound. Try finer representable probes before widening.
                spacing = abs(value - np.nextafter(value, 0.0))
                step = min(step, max(step / 16, 4 * spacing))
        jacobian[:, index] = _native_column(
            objective,
            current,
            values,
            index,
            step,
            (lower[index], upper[index]),
            max_step,
            args,
            recenter[index],
            flat_descent=flat_descent,
            bound_descent=bound_descent,
            inward=0 if inward is None else inward[index],
        )
    return jacobian


class _NativeStopError(Exception):
    """Return a diagnosed result from a native solver iterate."""


def _native_least_squares(
    objective, initial, bounds, *, args=(), max_nfev=None, discard_nonfinite=False
):
    """Run opt-in bounded TRF with explicit diagnostics at degenerate iterates."""
    initial = np.asarray(initial, dtype=float)
    lower, upper, _ = np.broadcast_arrays(*bounds, initial)
    probe_step = np.cbrt(np.finfo(initial.dtype).eps)
    magnitude = np.abs(initial)
    # Translate intervals near their starting value. Both bounds stay within
    # a factor of two of the start, so subtracting the origin is exact.
    with np.errstate(over="ignore", invalid="ignore"):
        spacing = np.abs(initial - np.nextafter(initial, 0.0))
        local_bounds = (np.abs(lower - initial) <= magnitude / 2) & (
            np.abs(upper - initial) <= magnitude / 2
        )
    large_local = local_bounds & (magnitude * probe_step > 1.0)
    recenter = large_local & (8 * spacing <= probe_step)
    # Seed the trust region on the scale of the interval. A unit start can
    # leave every trial below the model's resolution inside a wide interval.
    with np.errstate(over="ignore", invalid="ignore"):
        interval = np.minimum(upper - lower, magnitude / 4)
    displacement = np.copysign(np.maximum(1.0, interval), initial)
    # SciPy's inward move in solver coordinates may round back to the
    # physical endpoint. Start at the nearest representable interior value.
    interior = np.where(initial == lower, np.nextafter(lower, upper), initial)
    interior = np.where(initial == upper, np.nextafter(upper, lower), interior)
    recenter &= (lower < interior) & (interior < upper)
    origin = np.where(recenter, initial - displacement, 0.0)
    solver_initial = np.where(recenter, interior, initial) - origin
    solver_lower, solver_upper = lower - origin, upper - origin
    shifted = np.any(recenter)
    xtol = 1e-12
    unshifted_local = large_local & ~recenter
    if np.any(unshifted_local):
        scale = np.max(np.abs(solver_initial))
        local_scale = max(1.0, np.min(interval[unshifted_local]))
        if np.isfinite(scale) and scale > local_scale:
            with np.errstate(under="ignore"):
                xtol = max(2 * np.finfo(float).eps, xtol * (local_scale / scale))

    def physical_values(values):
        return np.clip(values + origin, lower, upper) if shifted else values

    evaluated_at = None
    evaluated_residual = None
    solver_evaluations = 0
    retry_scale = None
    flat_descent = []
    bound_descent = []
    inward = (initial == lower).astype(int) - (initial == upper)
    first_jacobian_at = None

    def residual(values, *args):
        nonlocal evaluated_at, evaluated_residual, solver_evaluations
        solver_evaluations += 1
        result = objective(physical_values(values), *args)
        evaluated_at = values.copy()
        evaluated_residual = np.atleast_1d(result).copy()
        if discard_nonfinite and not np.isfinite(
            np.dot(evaluated_residual, evaluated_residual)
        ):
            raise _UnrepresentableTrialError("The restart produced a nonfinite cost.")
        return result

    def jacobian(values, *args):
        nonlocal retry_scale, first_jacobian_at
        at_start = solver_evaluations == 1
        if at_start:
            first_jacobian_at = values.copy()
        physical = physical_values(values)
        current = evaluated_residual
        if not np.array_equal(evaluated_at, values):
            current = np.atleast_1d(objective(physical, *args))
        local = values - np.where(recenter, solver_initial, 0.0)
        step_factor = probe_step
        if not shifted:
            # Match SciPy's three-point step, including the residual precision.
            epsilon = np.finfo(values.dtype).eps
            if np.issubdtype(current.dtype, np.inexact):
                epsilon = max(epsilon, np.finfo(current.dtype).eps)
            step_factor = epsilon ** (1 / 3)
        steps = step_factor * np.maximum(1.0, np.abs(local))
        flat_descent.clear()
        matrix = _native_physical_jacobian(
            objective,
            physical,
            steps,
            lower,
            upper,
            recenter,
            probe_step,
            args,
            current=current,
            flat_descent=flat_descent,
            bound_descent=bound_descent,
            inward=inward if at_start else None,
        )
        if discard_nonfinite:
            norms = np.linalg.norm(matrix, axis=0)
            retry_scale = (
                np.where(norms > 0, norms, 1.0)
                if retry_scale is None
                else np.maximum(retry_scale, norms)
            )
            gradient = matrix.T @ current
            # TRF weights its Jacobian by distances to bounds in descent directions.
            distances = np.select(
                [
                    (gradient > 0) & np.isfinite(solver_lower),
                    (gradient < 0) & np.isfinite(solver_upper),
                ],
                [values - solver_lower, solver_upper - values],
            )
            if (
                not np.all(np.isfinite(norms))
                or not np.all(np.isfinite(gradient))
                or not np.all(np.isfinite(distances * retry_scale))
            ):
                raise _UnrepresentableTrialError(
                    "The restart produced nonfinite Jacobian scaling."
                )
        # TRF requests a Jacobian at the initial point and after accepting a step.
        exact_start = at_start and current.size > 0 and np.all(current == 0)
        flat = (
            matrix.size > 0
            and np.all(matrix == 0)
            and np.all(np.isfinite(current))
            and np.any(current != 0)
        )
        if current.ndim == 1 and (exact_start or flat):
            if exact_start:
                policy = "exact_initial_residual"
                message = "Initial residual is exactly zero."
            elif at_start:
                policy = "zero_initial_jacobian"
                message = "Initial Jacobian is zero with a nonzero residual."
            else:
                policy = "zero_jacobian"
                message = (
                    "Jacobian is zero at the accepted point with a nonzero residual."
                )
            raise _NativeStopError(
                optimize.OptimizeResult(
                    x=physical,
                    fun=current,
                    cost=0.5 * float(np.dot(current, current)),
                    jac=matrix,
                    optimality=0.0,
                    nfev=solver_evaluations,
                    solver_xtol=xtol,
                    status=1 if exact_start else -2,
                    success=bool(exact_start),
                    message=message,
                    termination_policy=policy,
                )
            )
        return matrix

    result = None
    emitted = []
    try:
        with warnings.catch_warnings(record=True) as emitted:
            result = _least_squares(
                residual,
                solver_initial,
                bounds=(solver_lower, solver_upper),
                args=args,
                method="trf",
                jac=jacobian,
                x_scale="jac",
                ftol=None,
                xtol=xtol,
                gtol=None,
                max_nfev=max_nfev,
            )
    except _NativeStopError as stop:
        return stop.args[0]
    except _UnrepresentableTrialError:
        if not discard_nonfinite:
            raise
        return optimize.OptimizeResult(cost=np.inf, nfev=solver_evaluations)
    finally:
        # TRF can divide 0 by 0 in its trust-region algebra after an exact fit.
        # Keep the solver's budget/status honest and suppress only those numerical
        # warnings when the final residual really is identically zero. In particular,
        # warnings from user models and nonzero-residual failures remain visible.
        exact = result is not None and np.all(np.asarray(result.fun) == 0)
        for warning in emitted:
            algebra_warning = (
                warning.category is RuntimeWarning
                and warning.filename.replace("\\", "/").endswith(
                    "/scipy/optimize/_lsq/common.py"
                )
                and str(warning.message)
                in {
                    "invalid value encountered in divide",
                    "divide by zero encountered in divide",
                    "divide by zero encountered in scalar divide",
                }
            )
            if not (exact and algebra_warning):
                warnings.warn_explicit(
                    warning.message, warning.category, warning.filename, warning.lineno
                )
    # SciPy moves an endpoint inward before building its trust region. A
    # step-size stop at that untouched iterate can miss descent already
    # visible in the initial stencil.
    stalled_at_bound_start = (
        result.status == 3
        and bound_descent
        and np.array_equal(result.x, first_jacobian_at)
    )
    if shifted:
        result.x = physical_values(result.x)
    result.solver_xtol = xtol
    if result.success and flat_descent:
        result.update(
            status=-2,
            success=False,
            message="A local probe reduced the cost along a zero Jacobian column.",
            termination_policy="partial_jacobian_descent",
            flat_descent_columns=tuple(flat_descent),
        )
    elif stalled_at_bound_start:
        result.update(
            status=-2,
            success=False,
            message="A local inward probe reduced the cost after a step-size stop.",
            termination_policy="initial_bound_descent",
            bound_descent_columns=tuple(bound_descent),
        )
    return result


def _native_restart_candidates(values, lower, upper, indices=None):
    """Displace one bounded coordinate at a time, keeping two local scales."""
    for index, (value, low, high) in enumerate(zip(values, lower, upper, strict=True)):
        if indices is not None and index not in indices:
            continue
        if not (np.isfinite(low) and np.isfinite(high)):
            continue
        value, low, high = map(float, (value, low, high))
        width = high - low
        seen = {value}
        for fraction in (0.05, 0.5):
            step = (
                fraction * width
                if np.isfinite(width)
                else fraction * high - fraction * low
            )
            for direction in (1, -1):
                moved = value + direction * step
                if low < moved < high and moved not in seen:
                    seen.add(moved)
                    candidate = values.copy()
                    candidate[index] = moved
                    yield candidate


def _native_restart_candidate(objective, first, bounds, args, available, tolerance):
    """Choose one candidate, charging selection probes to the shared budget."""
    lower, upper, _ = np.broadcast_arrays(*bounds, first.x)
    probes = 0

    def evaluate(values, *args):
        nonlocal probes
        probes += 1
        try:
            return np.array(objective(values, *args), ndmin=1)
        except _UnrepresentableTrialError:
            return np.full(first.fun.shape, np.nan)

    def informative(candidate, residual):
        epsilon = np.finfo(candidate.dtype).eps
        if np.issubdtype(residual.dtype, np.inexact):
            epsilon = max(epsilon, np.finfo(residual.dtype).eps)
        factor = epsilon ** (1 / 3)
        for index, value in enumerate(candidate):
            # A column takes at most two probes. Reserve one solver evaluation.
            if available - probes < 3:
                break
            low, high = map(float, (lower[index], upper[index]))
            scale = min(max(1.0, abs(float(value))), high - low)
            step = factor * scale
            column = _native_column(
                evaluate,
                residual,
                candidate,
                index,
                step,
                (low, high),
                step,
                args,
                False,
            )
            if np.all(np.isfinite(column)) and np.any(column != 0):
                return True
        return False

    best = None
    best_cost = first.cost
    indices = first.get("flat_descent_columns", first.get("bound_descent_columns"))
    candidates = _native_restart_candidates(first.x, lower, upper, indices)
    for candidate in islice(candidates, 8):
        if available - probes < 2:
            break
        residual = evaluate(candidate, *args)
        if not np.all(np.isfinite(residual)):
            continue
        cost = 0.5 * float(np.dot(residual, residual))
        if cost < best_cost - tolerance:
            best, best_cost = candidate, cost
        elif (
            indices is None
            and best is None
            and abs(cost - first.cost) <= tolerance
            and informative(candidate, residual)
        ):
            best = candidate
    return best, probes


def _native_least_squares_with_restart(
    objective, initial, bounds, *, args=(), max_nfev, model_callbacks=False
):
    """Try one bounded restart after a diagnosed solver stall."""
    first = _native_least_squares(
        objective, initial, bounds, args=args, max_nfev=max_nfev
    )
    first.update(
        restart_status="not_needed", restart_probe_evaluations=0, restart_nfev=0
    )
    if first.get("termination_policy") not in (
        "zero_initial_jacobian",
        "zero_jacobian",
        "partial_jacobian_descent",
        "initial_bound_descent",
    ) or not np.isfinite(first.cost):
        return first

    available = max_nfev - first.nfev
    if available < 2:
        first.restart_status = "insufficient_budget"
        return first

    def trial_objective(values, *args):
        if not np.all(np.isfinite(values)):
            raise _UnrepresentableTrialError(
                "The restart proposed nonfinite parameters."
            )
        if model_callbacks:
            return objective(values, *args)
        return _call_model_function(objective, values, *args)

    def retry_objective(values, *args):
        residual = trial_objective(values, *args)
        if not np.all(np.isfinite(residual)):
            raise _UnrepresentableTrialError(
                "The restart produced nonfinite residuals."
            )
        return residual

    with (
        _preserve_model_numpy_errors(),
        np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"),
    ):
        tolerance = 16 * np.finfo(float).eps * first.cost
        candidate, probes = _native_restart_candidate(
            trial_objective, first, bounds, args, available, tolerance
        )
        if candidate is None:
            first.update(
                restart_status="no_candidate", restart_probe_evaluations=probes
            )
            return first
        retry = _native_least_squares(
            retry_objective,
            candidate,
            bounds,
            args=args,
            max_nfev=available - probes,
            discard_nonfinite=True,
        )
        accepted = (
            np.isfinite(retry.cost)
            and retry.cost < first.cost - tolerance
            and np.isfinite(retry.optimality)
        )
    result = retry if accepted else first
    result.update(
        restart_status="accepted" if accepted else "discarded",
        restart_probe_evaluations=probes,
        restart_nfev=retry.nfev,
        nfev=first.nfev + retry.nfev,
    )
    return result


def _run_optimizer(
    objective,
    initial,
    *,
    method,
    args=(),
    maxfun=None,
    maxiter=1000,
    ftol=1e-8,
    xtol=1e-8,
    callback=None,
):
    """Run the historical solver configurations against a numeric objective."""
    method_lower = method.lower()
    if method_lower in ["lm", "trf"]:
        return _least_squares(objective, initial, args=args, method=method_lower)
    if method_lower == "simplex":
        return optimize.fmin(
            objective,
            initial,
            args=args,
            maxfun=maxfun,
            maxiter=maxiter,
            ftol=ftol,
            xtol=xtol,
            full_output=True,
            disp=False,
            callback=callback,
        )
    if method_lower == "basinhopping":
        return optimize.basinhopping(
            objective,
            initial,
            niter=100,
            T=1.0,
            stepsize=0.5,
            minimizer_kwargs={"args": args},
            take_step=None,
            accept_test=None,
            callback=callback,
            interval=50,
            disp=False,
            niter_success=None,
        )
    raise NotImplementedError(f"method: {method}")


def _freeze_jacobian_artifact(jacobian):
    """Return an immutable ndarray snapshot of a solver-provided Jacobian."""
    if jacobian is None:
        return None
    array = np.array(jacobian, copy=True)
    array.flags.writeable = False
    return array


def _normalize_solver_meta(method, result, warnmess=None):
    """Normalize backend-specific solver information into stable diagnostics."""
    message = getattr(result, "message", warnmess)
    if isinstance(message, (list, tuple)):
        message = " ".join(str(item) for item in message)
    elif message is None:
        message = ""
    else:
        message = str(message)

    method_lower = method.lower()
    if method_lower in ["lm", "trf"]:
        return {
            "success": bool(getattr(result, "success", False)),
            "status": getattr(result, "status", None),
            "message": message,
        }

    if method_lower == "simplex":
        status = int(warnmess) if warnmess is not None else None
        if status == 0:
            success = True
            message = message or "Optimization terminated successfully."
        elif status == 1:
            success = False
            message = message or "Maximum number of function evaluations made."
        elif status == 2:
            success = False
            message = message or "Maximum number of iterations reached."
        else:
            success = False
            message = message or "Simplex optimization ended with an unknown status."
        return {
            "success": success,
            "status": status,
            "message": message,
        }

    if method_lower == "basinhopping":
        lowest = getattr(result, "lowest_optimization_result", None)
        success = getattr(result, "success", None)
        status = getattr(result, "status", None)
        if lowest is not None:
            if success is None:
                success = getattr(lowest, "success", None)
            if status is None:
                status = getattr(lowest, "status", None)
            if not message:
                lowest_message = getattr(lowest, "message", "")
                if isinstance(lowest_message, (list, tuple)):
                    lowest_message = " ".join(str(item) for item in lowest_message)
                message = str(lowest_message)
        if success is None:
            success = bool(status in (0, 1, True)) if status is not None else False
        return {
            "success": bool(success),
            "status": status,
            "message": message,
        }

    return {
        "success": False,
        "status": None,
        "message": message,
    }


def _extract_solver_artifacts(method, result):
    """Retain backend artifacts needed for future uncertainty features."""
    method_lower = method.lower()

    if method_lower in ["lm", "trf"]:
        return {
            "jacobian": _freeze_jacobian_artifact(getattr(result, "jac", None)),
            "jacobian_backend": method_lower,
        }

    return {
        "jacobian": None,
        "jacobian_backend": method_lower,
    }
