"""Conservative local sensitivity checks for native fit covariance."""

import numpy as np


def _native_covariance_sensitivity(
    residual, values, bounds, current, jacobian, derivatives
):
    """Return the sensitivity qualification and its model evaluation count."""
    evaluations = 0

    def evaluate(trial):
        nonlocal evaluations
        evaluations += 1
        return residual(trial)

    resolved = _native_covariance_resolved(
        evaluate, values, bounds, current, jacobian, derivatives
    )
    return resolved, evaluations


def _native_covariance_resolved(
    residual, values, bounds, current, jacobian, derivatives
):
    """
    Compare sampled derivatives in each resolved joint parameter direction.

    A discrepancy of at least half the finer response makes the approximation
    unavailable. Agreement at sampled scales does not prove identifiability.
    """
    try:
        values = np.asarray(values, dtype=float)
        bounds = np.asarray(bounds, dtype=float)
        current = np.asarray(current, dtype=float).reshape(-1)
        jacobian = np.asarray(jacobian, dtype=float)
        derivatives = np.asarray(derivatives, dtype=float)
        if (
            values.ndim != 1
            or bounds.shape != (values.size, 2)
            or jacobian.shape != (current.size, values.size)
            or derivatives.shape != values.shape
            or not np.isfinite(values).all()
            or not np.isfinite(current).all()
            or not np.isfinite(jacobian).all()
            or not np.isfinite(derivatives).all()
            or np.any(derivatives == 0)
        ):
            return False
        retained_scale = np.max(np.abs(jacobian), axis=0)
        if np.any(retained_scale == 0):
            return True
        retained_singular = np.linalg.svd(jacobian / retained_scale, compute_uv=False)
        if retained_singular.size < values.size or retained_singular[-1] <= (
            retained_singular[0] * np.sqrt(np.finfo(float).eps)
        ):
            return True
        coarse = np.empty_like(jacobian)
        fine = np.empty_like(jacobian)
        epsilon = np.finfo(float).eps
        for index, value in enumerate(values):
            value = float(value)
            lower, upper = map(float, bounds[index])
            if not lower < value < upper:
                return False
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                spacing = float(abs(np.spacing(value)))
            reference = max(1.0, abs(value))
            if np.isfinite(lower) and np.isfinite(upper):
                scale = min(upper - lower, reference)
            elif np.isfinite(lower):
                scale = min(value - lower, reference)
            elif np.isfinite(upper):
                scale = min(upper - value, reference)
            else:
                scale = 1.0
            step = max(epsilon ** (1 / 3) * scale, 8 * spacing)
            left_space, right_space = value - lower, upper - value
            limit = max(min(left_space, right_space), max(left_space, right_space) / 2)
            max_step = min(max(step, epsilon ** (1 / 3) * reference), limit)
            step = min(step, limit)
            if not np.isfinite(step) or step <= 0:
                return False
            attempts = 0
            while True:
                attempts += 1
                estimates = []
                radii = []
                visible = True
                for factor in (1.0, 0.5):
                    radius = factor * step
                    if radius <= min(left_space, right_space):
                        points = (
                            max(lower, value - radius),
                            min(upper, value + radius),
                        )
                    elif right_space >= left_space:
                        radius = min(radius, right_space / 2)
                        points = (
                            min(upper, value + radius),
                            min(upper, value + 2 * radius),
                        )
                    else:
                        radius = min(radius, left_space / 2)
                        points = (
                            max(lower, value - radius),
                            max(lower, value - 2 * radius),
                        )
                    first, second = (point - value for point in points)
                    if first == 0 or second == 0 or first == second:
                        return False
                    radii.append(max(abs(first), abs(second)))
                    trials = []
                    for point in points:
                        trial = values.copy()
                        trial[index] = point
                        observed = np.asarray(residual(trial), dtype=float).reshape(-1)
                        if (
                            observed.shape != current.shape
                            or not np.isfinite(observed).all()
                        ):
                            return False
                        trials.append(observed)
                    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                        if first == -second:
                            estimate = (trials[1] - trials[0]) / (second - first)
                        else:
                            first_slope = (trials[0] - current) / first
                            second_slope = (trials[1] - current) / second
                            estimate = (second * first_slope - first * second_slope) / (
                                second - first
                            )
                        estimates.append(estimate)
                        peak = np.maximum(np.abs(trials[0]), np.abs(trials[1]))
                        normalized = np.divide(
                            trials[1] - trials[0],
                            peak,
                            out=np.zeros_like(peak),
                            where=peak != 0,
                        )
                    visible &= bool(np.any(np.abs(normalized) > 32 * epsilon))
                if not 0 < radii[1] < radii[0]:
                    return False
                if visible:
                    break
                if step >= max_step or attempts == 12:
                    return False
                step = max_step if attempts == 11 else min(8.0 * step, max_step)
            coarse[:, index], fine[:, index] = estimates
        if not np.isfinite(coarse).all() or not np.isfinite(fine).all():
            return False
        scale = np.max(np.abs(fine), axis=0)
        if np.any(scale == 0):
            return False
        normalized = fine / scale
        _, singular, right = np.linalg.svd(normalized, full_matrices=False)
        if singular.size < values.size or singular[-1] <= singular[0] * np.sqrt(
            epsilon
        ):
            return False
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            physical_jacobian = jacobian / derivatives
            for candidate in (coarse, physical_jacobian):
                error = ((candidate - fine) / scale) @ right.T / singular
                if not np.isfinite(error).all() or np.linalg.norm(error, ord=2) >= 0.5:
                    return False
        return True
    except Exception:
        return False
