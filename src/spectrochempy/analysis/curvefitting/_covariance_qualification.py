"""Conservative local sensitivity checks for native fit covariance."""

import numpy as np


def _native_covariance_sensitivity(
    residual,
    values,
    bounds,
    current,
    jacobian,
    derivatives,
    reference_scales=None,
    *,
    data_reference=None,
):
    """Return the sensitivity qualification and its model evaluation count."""
    evaluations = 0

    def evaluate(trial):
        nonlocal evaluations
        evaluations += 1
        return residual(trial)

    resolved = _native_covariance_resolved(
        evaluate,
        values,
        bounds,
        current,
        jacobian,
        derivatives,
        reference_scales,
        data_reference,
    )
    return resolved, evaluations


def _native_covariance_resolved(
    residual,
    values,
    bounds,
    current,
    jacobian,
    derivatives,
    reference_scales,
    data_reference,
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
        if reference_scales is None:
            reference_scales = np.ones_like(values)
        reference_scales = np.asarray(reference_scales, dtype=float)
        if (
            values.ndim != 1
            or bounds.shape != (values.size, 2)
            or jacobian.shape != (current.size, values.size)
            or derivatives.shape != values.shape
            or reference_scales.shape != values.shape
            or not np.isfinite(reference_scales).all()
            or np.any(reference_scales <= 0)
            or not np.isfinite(values).all()
            or not np.isfinite(current).all()
            or not np.isfinite(jacobian).all()
            or not np.isfinite(derivatives).all()
            or np.any(derivatives == 0)
        ):
            return False
        reference_magnitude = np.zeros_like(current)
        if data_reference is not None:
            reference = np.ma.masked_invalid(
                np.ma.asarray(data_reference, dtype=float)
            ).reshape(-1)
            if reference.size == current.size:
                reference_magnitude = np.abs(reference.filled(0.0))
            else:
                reference_magnitude = np.abs(reference.compressed())
                if reference_magnitude.shape != current.shape:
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
        accepted_steps = np.zeros(values.size)
        attempts = np.zeros(values.size, dtype=int)

        def probe_column(index, *, widen=False):
            value = float(values[index])
            lower, upper = map(float, bounds[index])
            if not lower < value < upper:
                return False
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                spacing = float(abs(np.spacing(value)))
            reference = max(reference_scales[index], abs(value))
            if np.isfinite(lower) and np.isfinite(upper):
                scale = min(upper - lower, reference)
            elif np.isfinite(lower):
                scale = min(value - lower, reference)
            elif np.isfinite(upper):
                scale = min(upper - value, reference)
            else:
                scale = reference
            if value != 0 and not lower < 0 < upper:
                scale = min(scale, abs(value))
            step = max(epsilon ** (1 / 3) * scale, 8 * spacing)
            left_space, right_space = value - lower, upper - value
            limit = max(min(left_space, right_space), max(left_space, right_space) / 2)
            max_step = min(max(step, epsilon ** (1 / 3) * reference), limit)
            step = min(step, limit)
            if not np.isfinite(step) or step <= 0:
                return False
            if widen:
                wider_step = min(max(max_step, 8.0 * accepted_steps[index]), limit)
                if (
                    not np.isfinite(wider_step)
                    or wider_step <= accepted_steps[index]
                    or attempts[index] >= 12
                ):
                    return True
                step = max_step = wider_step
            while True:
                attempts[index] += 1
                estimates = []
                stencils = []
                signal = np.inf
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
                    if factor == 0.5 and (
                        first == 0
                        or second == 0
                        or first == second
                        or frozenset(points) == stencils[0]
                    ):
                        with np.errstate(
                            over="ignore", invalid="ignore", under="ignore"
                        ):
                            left = float(np.nextafter(value, lower))
                            right = float(np.nextafter(value, upper))
                            left2 = float(np.nextafter(left, lower))
                            right2 = float(np.nextafter(right, upper))
                        candidates = (
                            (left, right),
                            (right, right2),
                            (left, left2),
                        )
                        for candidate in candidates:
                            if (
                                all(np.isfinite(point) for point in candidate)
                                and all(lower <= point <= upper for point in candidate)
                                and value not in candidate
                                and candidate[0] != candidate[1]
                                and frozenset(candidate) != stencils[0]
                            ):
                                points = candidate
                                first, second = (point - value for point in points)
                                break
                    if first == 0 or second == 0 or first == second:
                        return False
                    stencils.append(frozenset(points))
                    trials = []
                    for point in points:
                        trial = values.copy()
                        trial[index] = point
                        try:
                            observed = np.asarray(residual(trial), dtype=float).reshape(
                                -1
                            )
                        except Exception:
                            if widen:
                                return False
                            raise
                        if (
                            observed.shape != current.shape
                            or not np.isfinite(observed).all()
                        ):
                            return False
                        trials.append(observed)
                    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                        coordinate_derivative = derivatives[index]
                        scaled_first = first / coordinate_derivative
                        scaled_second = second / coordinate_derivative
                        if first == -second:
                            estimate = (trials[1] - trials[0]) / (
                                scaled_second - scaled_first
                            )
                        else:
                            first_slope = (trials[0] - current) / scaled_first
                            second_slope = (trials[1] - current) / scaled_second
                            span = second - first
                            estimate = (second / span) * first_slope - (
                                first / span
                            ) * second_slope
                        estimates.append(estimate)
                        peak = np.maximum.reduce(
                            (
                                np.abs(trials[0]),
                                np.abs(trials[1]),
                                np.abs(current),
                                reference_magnitude,
                            )
                        )
                        normalized = np.divide(
                            np.maximum.reduce(
                                (
                                    np.abs(trials[1] - trials[0]),
                                    np.abs(trials[0] - current),
                                    np.abs(trials[1] - current),
                                )
                            ),
                            peak,
                            out=np.zeros_like(peak),
                            where=peak != 0,
                        )
                    # Rows with negligible derivative must not make a noisy
                    # dominant sensitivity appear well resolved.
                    magnitude = np.abs(estimate)
                    informative = magnitude >= 0.02 * np.max(magnitude)
                    signal = min(signal, float(np.max(normalized[informative])))
                if stencils[0] == stencils[1]:
                    return False
                visible = signal >= 3.5 * epsilon
                near_roundoff = signal < 32 * epsilon
                if visible:
                    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                        peak = np.max(np.abs(estimates[1]))
                        retained = jacobian[:, index]
                        disagreement = max(
                            np.max(np.abs(estimates[0] - estimates[1])),
                            np.max(np.abs(retained - estimates[1])),
                        )
                    tolerance = 0.02 if near_roundoff else 0.5
                    visible = bool(peak > 0 and disagreement < tolerance * peak)
                if visible:
                    break
                if step >= max_step or attempts[index] == 12:
                    return False
                step = max_step if attempts[index] == 11 else min(8.0 * step, max_step)
            accepted_steps[index] = step
            coarse[:, index], fine[:, index] = estimates
            return True

        if not all(probe_column(index) for index in range(values.size)):
            return False
        if _joint_covariance_resolved(coarse, fine, jacobian, epsilon):
            return True
        previous_steps = accepted_steps.copy()
        for index in range(values.size):
            probe_column(index, widen=True)
        return bool(
            np.any(accepted_steps != previous_steps)
            and _joint_covariance_resolved(coarse, fine, jacobian, epsilon)
        )
    except Exception:
        return False


def _joint_covariance_resolved(coarse, fine, jacobian, epsilon):
    if not np.isfinite(coarse).all() or not np.isfinite(fine).all():
        return False
    scale = np.max(np.abs(fine), axis=0)
    if np.any(scale == 0):
        return False
    _, singular, right = np.linalg.svd(fine / scale, full_matrices=False)
    if singular.size < fine.shape[1] or singular[-1] <= singular[0] * np.sqrt(epsilon):
        return False
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        for candidate in (coarse, jacobian):
            error = ((candidate - fine) / scale) @ right.T / singular
            if not np.isfinite(error).all() or np.linalg.norm(error, ord=2) >= 0.5:
                return False
    return True
