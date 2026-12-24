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
                scale = min(1.0, abs(value)) if value else 1.0
            step = max(epsilon ** (1 / 3) * scale, 8 * spacing)
            limit = min(value - lower, upper - value)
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
                    left = max(lower, value - factor * step)
                    right = min(upper, value + factor * step)
                    if not lower <= left < value < right <= upper:
                        return False
                    radii.append(max(value - left, right - value))
                    trials = []
                    for point in (left, right):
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
                        estimates.append((trials[1] - trials[0]) / (right - left))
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
                step = min(3.7 * step, max_step)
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
