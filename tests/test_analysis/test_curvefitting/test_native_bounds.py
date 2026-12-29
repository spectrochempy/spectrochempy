"""Qualify opt-in native 1D bounds against physical reference problems."""

from copy import deepcopy

import numpy as np
import pytest
from numpy.testing import assert_allclose

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._parameter_space import _physical_vector


def line(x, slope=1.0, intercept=0.0):
    return slope * x + intercept


@pytest.mark.parametrize("offset", [0.0, 1e12])
@pytest.mark.parametrize("cubic", [False, True])
@pytest.mark.parametrize("noise", [0.0, 1e-8])
@pytest.mark.parametrize("bounded", [False, True])
def test_native_covariance_requires_resolved_local_sensitivity(
    offset, cubic, noise, bounded
):
    def curve(x, p=offset):
        delta = p - offset
        return (delta**3 if cubic else 1e-8 * delta) * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    y = noise * np.array([1.0, -1.0, -1.0, 1.0])
    data = scp.NDDataset(y, coordset=[scp.Coord(x, rounding=False)])
    model = scp.Model(curve)
    parameter = (
        scp.Parameter(offset, min=offset - 0.01, max=offset + 0.01)
        if bounded
        else scp.Parameter(offset)
    )
    params = model.make_params(p=parameter)
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.fitted_parameters["p"] == offset
    if cubic:
        for name in (
            "covariance",
            "variance",
            "stderr",
            "correlation",
            "confidence_intervals",
        ):
            assert getattr(result, name) is None
        assert (
            result.diagnostics["covariance_reason"]
            == "unresolved_parameter_sensitivity"
        )
    else:
        assert result.diagnostics["covariance_reason"] is None
        assert_allclose(result.covariance, [[result.rss / (3 * 1e-16 * (x @ x))]])
    probes = result.diagnostics["covariance_probe_evaluations"]
    assert 4 <= probes <= 48
    assert probes % 4 == 0


@pytest.mark.parametrize("cubic", [False, True])
def test_native_covariance_checks_joint_weak_sensitivity(cubic):
    def curve(x, p=0.0, q=0.0):
        effect = 1e5 * q**3 if cubic else 5e-6 * q
        return (p + q) * x + effect * x**2

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    y = np.array([1.0, -4.0, -4.0, 1.0])
    data = scp.NDDataset(y, coordset=[scp.Coord(x, rounding=False)])
    model = scp.Model(curve)
    params = model.make_params(
        p=scp.Parameter(0.0, min=-2, max=2),
        q=scp.Parameter(0.0, min=-2, max=2),
    )
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    if cubic:
        assert result.covariance is None
        assert (
            result.diagnostics["covariance_reason"]
            == "unresolved_parameter_sensitivity"
        )
    else:
        design = np.column_stack((x, x + 5e-6 * x**2))
        expected = result.rss / 2 * np.linalg.pinv(design) @ np.linalg.pinv(design).T
        assert result.diagnostics["covariance_reason"] is None
        assert_allclose(result.covariance, expected, rtol=2e-5)


@pytest.mark.parametrize("cubic", [False, True])
def test_common_native_covariance_qualifies_local_sensitivity(cubic):
    def curve(x, p=0.0):
        return (p**3 if cubic else 1e-8 * p) * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    y = 1e-8 * np.array([1.0, -1.0, -1.0, 1.0])
    data = scp.NDDataset(y, coordset=[scp.Coord(x, rounding=False)])
    fit = scp.Optimize(
        usermodels={"curve": curve}, bounds_mode="native", amplitude_mode="area"
    )
    fit.script = """COMMON:
$ p: 0, -0.01, 0.01
MODEL: peak
shape: curve
> p: p
"""
    result = fit.fit(data).result

    if cubic:
        assert result.covariance is None
        assert (
            result.diagnostics["covariance_reason"]
            == "unresolved_parameter_sensitivity"
        )
    else:
        assert result.diagnostics["covariance_reason"] is None
        assert_allclose(result.covariance, [[result.rss / (3 * 1e-16 * (x @ x))]])


def test_native_covariance_preserves_tiny_slope_on_large_residual():
    def curve(x, p=1e6):
        return 1e-12 * (p - 1e6) * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    data = scp.NDDataset([1.0, -1.0, -1.0, 1.0], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(1e6))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] is None
    assert_allclose(
        result.covariance, [[result.rss / (3 * 1e-24 * (x @ x))]], rtol=1e-5
    )


def test_native_covariance_resolves_small_slope_in_narrow_bounds():
    def curve(x, p=0.0):
        return 1e-8 * p * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    data = scp.NDDataset([1.0, -1.0, -1.0, 1.0], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(0.0, min=-1e-4, max=1e-4))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] is None
    assert_allclose(
        result.covariance, [[result.rss / (3 * 1e-16 * (x @ x))]], rtol=1e-3
    )


def test_native_covariance_resolves_weak_slope_with_zero_residual_rows():
    def curve(x, p=0.0):
        return 1e-8 * p * x

    x = np.array([-2.0, -1.0, 1.0, 2.0, -1e-6, 1e-6])
    data = scp.NDDataset(
        [1.0, -1.0, -1.0, 1.0, 0.0, 0.0], coordset=[scp.Coord(x, rounding=False)]
    )
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(0.0, min=-1e-6, max=1e-6))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] is None
    assert_allclose(
        result.covariance, [[result.rss / (5 * 1e-16 * (x @ x))]], rtol=2e-3
    )


@pytest.mark.parametrize(
    ("initial", "slope", "lower", "upper"),
    [
        (1e-10, 1e-8, None, None),
        (2e-8, 5e-8, 0.0, None),
        (-2e-8, 5e-8, None, 0.0),
        (0.0, 2**-50 / (np.finfo(float).eps ** (1 / 3)), None, None),
        (2e-8, 2**-50 / (np.finfo(float).eps ** (1 / 3)), 0.0, None),
        (1e6, 2**-50 / (1e6 * np.finfo(float).eps ** (1 / 3)), None, None),
    ],
)
def test_native_covariance_resolves_small_slope_near_zero(initial, slope, lower, upper):
    def curve(x, p=initial):
        return slope * (p - initial) * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    data = scp.NDDataset([1.0, -1.0, -1.0, 1.0], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(initial, min=lower, max=upper))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] is None
    assert_allclose(
        result.covariance, [[result.rss / (3 * slope**2 * (x @ x))]], rtol=1e-3
    )


def test_native_covariance_withholds_slope_below_residual_resolution():
    def curve(x, p=1e6):
        return 1e-16 * (p - 1e6) * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    data = scp.NDDataset([1.0, -1.0, -1.0, 1.0], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(1e6))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.covariance is None
    assert result.diagnostics["covariance_reason"] == "unresolved_parameter_sensitivity"
    assert result.diagnostics["covariance_probe_evaluations"] <= 48


@pytest.mark.parametrize("power", [1, 3])
def test_native_covariance_requires_distinct_scales_on_narrow_float_grid(power):
    offset = 1e12
    spacing = np.spacing(offset)

    def curve(x, p=offset):
        return ((p - offset) / spacing) ** power * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    data = scp.NDDataset([1.0, -1.0, -1.0, 1.0], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    params = model.make_params(
        p=scp.Parameter(offset, min=offset - spacing, max=offset + spacing)
    )
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    result = fit.result

    assert result.diagnostics["success"]
    assert result.fitted_parameters["p"] == offset
    assert_allclose(fit.jacobian.ravel(), -x / spacing, rtol=1e-12)
    assert result.covariance is None
    assert result.diagnostics["covariance_reason"] == "unresolved_parameter_sensitivity"


@pytest.mark.parametrize("power", [1, 3])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("offset", [1e12, np.nextafter(1e12, np.inf)])
def test_native_covariance_uses_asymmetric_float_grid(power, side, offset):
    spacing = np.spacing(offset)

    def curve(x, p=offset):
        return ((p - offset) / spacing) ** power * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    data = scp.NDDataset([1.0, -1.0, -1.0, 1.0], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    lower, upper = sorted((offset - side * spacing, offset + side * 2 * spacing))
    if power == 3 and offset != 1e12:
        from spectrochempy.analysis.curvefitting._covariance_qualification import (
            _native_covariance_sensitivity,
        )

        resolved, _ = _native_covariance_sensitivity(
            lambda values: -curve(x, values[0]),
            [offset],
            [(lower, upper)],
            np.zeros_like(x),
            (-x / spacing)[:, None],
            [1.0],
        )
        assert not resolved
        return
    params = model.make_params(p=scp.Parameter(offset, min=lower, max=upper))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.fitted_parameters["p"] == offset
    if power == 1:
        assert result.diagnostics["covariance_reason"] is None
        assert_allclose(result.covariance, [[result.rss * spacing**2 / (3 * (x @ x))]])
    else:
        assert result.covariance is None
        assert (
            result.diagnostics["covariance_reason"]
            == "unresolved_parameter_sensitivity"
        )


def test_native_covariance_one_sided_stencil_sees_current_residual():
    h = np.finfo(float).eps ** (1 / 3)

    def curve(x, p=0.0):
        return p * (1 - p / (3 * h)) * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    data = scp.NDDataset([1.0, -1.0, -1.0, 1.0], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(0.0, min=-1e-7, max=1 - 1e-7))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.fitted_parameters["p"] == pytest.approx(0.0, abs=1e-12)
    assert result.diagnostics["covariance_reason"] is None
    assert_allclose(result.covariance, [[result.rss / (3 * (x @ x))]])


def test_native_covariance_ignores_negligible_rows_when_qualifying_signal():
    offset = 1e12
    spacing = np.spacing(offset)
    amplitude = 0.063 * np.finfo(float).eps

    def curve(x, p=offset):
        weight = np.where(np.abs(x) > 1e-5, np.sign(x), x)
        return amplitude * ((p - offset) / spacing) ** 3 * weight

    x = np.array([-2.0, -1.0, 1.0, 2.0, -1e-6, 1e-6])
    data = scp.NDDataset([1.5, -1.5, -1.5, 1.5, 0.0, 0.0], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    params = model.make_params(
        p=scp.Parameter(offset, min=offset - 3 * spacing, max=offset + 3 * spacing)
    )
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.fitted_parameters["p"] == offset
    assert result.covariance is None
    assert result.diagnostics["covariance_reason"] == "unresolved_parameter_sensitivity"


def test_native_covariance_uses_separate_resolution_for_independent_columns():
    h = np.finfo(float).eps ** (1 / 3)
    slope = 2**-50 / h
    p_direction = np.array([1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    q_direction = np.roll(p_direction, 4)

    def curve(x, p=0.0, q=0.0):
        effect = q + 0.2 * q**3 / h**2 * (1 - (q / h) ** 2)
        return slope * p * p_direction + effect * q_direction

    data = scp.NDDataset(np.ones(8), coordset=[scp.Coord(np.arange(8.0))])
    model = scp.Model(curve)
    params = model.make_params(p=0.0, q=0.0)
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] is None
    assert result.covariance is not None


def test_native_covariance_resolves_correlated_linear_columns():
    x = np.array([-2.0, -1.0, 1.0, 2.0])
    column = x + 5e-6 * x**2

    def curve(x, p=0.0, q=0.0):
        return p * x + q * column

    data = scp.NDDataset([1.0, -4.0, -4.0, 1.0], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    fit = scp.Optimize(model=model, params=model.make_params(), bounds_mode="native")
    result = fit.fit(data).result

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] is None
    design = np.column_stack((x, column))
    expected = result.rss / 2 * np.linalg.inv(design.T @ design)
    np.testing.assert_allclose(result.covariance, expected, rtol=2e-4)
    contrast = np.ones(2)
    assert contrast @ result.covariance @ contrast == pytest.approx(
        result.rss / (2 * (x @ x)), rel=2e-4
    )


@pytest.mark.parametrize(
    ("cubic", "separation"),
    [(1e6, 5e-6), (0.1 / np.finfo(float).eps ** (2 / 3), 1e-4)],
)
def test_native_covariance_checks_gain_in_weak_joint_direction(cubic, separation):
    x = np.array([-2.0, -1.0, 1.0, 2.0])

    def curve(x, p=0.0, q=0.0):
        return (p + q + cubic * q**3) * x + separation * q * x**2

    data = scp.NDDataset([1.0, -4.0, -4.0, 1.0], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    fit = scp.Optimize(model=model, params=model.make_params(), bounds_mode="native")
    result = fit.fit(data).result

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] == "unresolved_parameter_sensitivity"
    assert result.covariance is None


def test_native_covariance_directions_are_stable_after_roundoff_near_zero():
    from spectrochempy.analysis.curvefitting._covariance_qualification import (
        _native_covariance_sensitivity,
    )

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    y = np.array([1.0, -4.0, -4.0, 1.0])
    column = x + 5e-6 * x**2

    def residual(parameters):
        p, q = parameters
        return p * x + q * column - y

    values = np.array([1e-14, -1e-14])
    jacobian = np.column_stack((x, column))
    resolved, evaluations = _native_covariance_sensitivity(
        residual,
        values,
        np.array([[-np.inf, np.inf]] * 2),
        residual(values),
        jacobian,
        np.ones(2),
    )

    assert resolved
    assert 0 < evaluations <= 48 * values.size


def test_native_covariance_widens_probes_for_bounded_weak_joint_direction():
    x = np.arange(4.0)
    dominant = np.array([1.0, -1.0, 1.0, -1.0])
    independent = np.array([1.0, -1.0, -1.0, 1.0])
    separation = 5e-6
    q0 = 2e-8

    def curve(x, p=0.0, q=q0):
        return (p + q - q0) * dominant + separation * (q - q0) * independent

    data = scp.NDDataset(np.full(4, 1.5), coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    params = model.make_params(q=scp.Parameter(q0, min=0.0))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] is None
    assert 8 < result.diagnostics["covariance_probe_evaluations"] <= 2 * 48
    expected_q_variance = result.rss / (2 * separation**2 * (independent @ independent))
    assert result.covariance[1, 1] == pytest.approx(expected_q_variance, rel=2e-4)


@pytest.mark.parametrize("wider_probe", ["curvature", "invalid_domain", "overflow"])
def test_native_covariance_keeps_local_column_when_wider_probe_fails(wider_probe):
    x = np.arange(4.0)
    dominant = np.array([1.0, -1.0, 1.0, -1.0])
    independent = np.array([1.0, -1.0, -1.0, 1.0])
    third = np.array([1.0, 1.0, -1.0, -1.0])
    separation = 5e-6
    q0 = 2e-8
    h = np.finfo(float).eps ** (1 / 3)

    def curve(x, p=0.0, q=q0, r=0.0):
        if wider_probe == "invalid_domain" and abs(r) > 2 * h:
            raise ValueError("outside the local model domain")
        if wider_probe == "overflow":
            local = r
            if abs(r) > 2 * h:
                return np.full_like(x, 1e307)
        else:
            local = r + 0.001 * r**3 / h**2 * (1 - (r / h) ** 2)
        return (
            (p + q - q0) * dominant
            + separation * (q - q0) * independent
            + local * third
        )

    data = scp.NDDataset(np.full(4, 1.5), coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    r = scp.Parameter(0.0, min=-2 * h, max=1.0) if wider_probe == "overflow" else 0.0
    params = model.make_params(q=scp.Parameter(q0, min=0.0), r=r)
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] is None
    assert 12 < result.diagnostics["covariance_probe_evaluations"] <= 3 * 48
    expected_q_variance = result.rss / (separation**2 * (independent @ independent))
    assert result.covariance[1, 1] == pytest.approx(expected_q_variance, rel=2e-4)


@pytest.mark.parametrize("fine_rank_deficient", [False, True])
@pytest.mark.parametrize("constant_observation", [1.5, 1e12])
def test_native_covariance_retry_cannot_override_resolved_scale_disagreement(
    fine_rank_deficient, constant_observation
):
    x = np.arange(5.0)
    dominant = np.array([1.0, -1.0, 1.0, -1.0, 0.0])
    independent = np.array([1.0, -1.0, -1.0, 1.0, 0.0])
    h = np.finfo(float).eps ** (1 / 3)

    def curve(x, p=0.0, q=0.0):
        if fine_rank_deficient:
            transition = np.clip(2 * abs(q) / h - 1, 0, 1)
            weak = q * transition**2 * (3 - 2 * transition)
        else:
            weak = q * (-np.expm1(-((1.7 * q / h) ** 2)))
        return (
            (p + q) * dominant
            + 5e-6 * weak * independent
            + np.where(x == 4, constant_observation, 0.0)
        )

    data = scp.NDDataset([1.5] * 4 + [constant_observation], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    result = scp.Optimize(model=model, bounds_mode="native").fit(data).result

    assert result.diagnostics["success"]
    assert result.covariance is None
    assert result.diagnostics["covariance_reason"] == "unresolved_parameter_sensitivity"


def test_native_covariance_keeps_jointly_consistent_mix_of_probe_scales():
    x = np.arange(4.0)
    dominant = np.array([1.0, -1.0, 1.0, -1.0])
    independent = np.array([1.0, -1.0, -1.0, 1.0])
    third = np.array([1.0, 1.0, -1.0, -1.0])
    separation = 5e-6
    q0 = 2e-8
    h = np.finfo(float).eps ** (1 / 3)

    def curve(x, p=0.0, q=q0, r=0.0):
        return (
            (p + q - q0 + r + 1e-6 * r**3 / h**2) * dominant
            + separation * (q - q0) * independent
            + separation * r * third
        )

    data = scp.NDDataset(np.full(4, 1.5), coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    params = model.make_params(q=scp.Parameter(q0, min=0.0))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] is None
    assert 12 < result.diagnostics["covariance_probe_evaluations"] <= 3 * 48
    expected_variance = result.rss / (separation**2 * (independent @ independent))
    assert result.covariance[1, 1] == pytest.approx(expected_variance, rel=2e-4)


def test_native_covariance_retries_unbounded_weak_joint_direction():
    from spectrochempy.analysis.curvefitting._covariance_qualification import (
        _native_covariance_sensitivity,
    )

    dominant = 1e-5 * np.array([1.0, -1.0, 1.0, -1.0])
    independent = 1.83e-11 * np.array([1.0, -1.0, -1.0, 1.0])
    design = np.column_stack((dominant, dominant + independent))

    def residual(parameters):
        return 2.0 - (1.0 + design @ parameters)

    values = np.zeros(2)
    resolved, evaluations = _native_covariance_sensitivity(
        residual,
        values,
        np.array([[-np.inf, np.inf]] * 2),
        residual(values),
        -design,
        np.ones(2),
        data_reference=np.full(4, 2.0),
    )

    assert resolved
    assert 8 < evaluations <= 2 * 48


def test_native_covariance_does_not_treat_zero_residual_roundoff_as_signal():
    epsilon = np.finfo(float).eps
    slope = epsilon / epsilon ** (1 / 3)

    def curve(x, p=0.0, q=0.0):
        weights = np.select([x == 0, x == 1], [1.75, 4.35])
        return 1.5 + (p + 1.4 * q) * slope * weights

    data = scp.NDDataset([1.5, 1.5, 0.5, 2.5], coordset=[scp.Coord(np.arange(4.0))])
    model = scp.Model(curve)
    fit = scp.Optimize(model=model, params=model.make_params(), bounds_mode="native")
    result = fit.fit(data).result

    assert result.diagnostics["success"]
    assert result.covariance is None
    assert result.diagnostics["covariance_reason"] == "unresolved_parameter_sensitivity"


def test_native_log_covariance_uses_representable_scaled_derivatives():
    p0 = 1e-300

    def curve(x, p=p0):
        return 1e9 * (p / p0 - 1) * np.sign(x) * (np.abs(x) == 1)

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    data = scp.NDDataset([3e153, 0.0, 0.0, 3e153], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    params = model.make_params(
        p=scp.Parameter(p0, min=1e-303, max=1e-298, scale="log", log_reference=p0)
    )
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] is None
    np.testing.assert_allclose(result.covariance, [[3e-312]], rtol=2e-4, atol=0)


@pytest.mark.parametrize("power", [1, 3])
def test_native_covariance_uses_mixed_stencil_at_float_binade_boundary(power):
    spacing = np.spacing(1.0)

    def curve(x, p=1.0):
        return ((p - 1.0) / spacing) ** power * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    lower, upper = 1.0 - spacing / 2, 1.0 + 2 * spacing
    if power == 3:
        from spectrochempy.analysis.curvefitting._covariance_qualification import (
            _native_covariance_sensitivity,
        )

        resolved, _ = _native_covariance_sensitivity(
            lambda values: -curve(x, values[0]),
            [1.0],
            [(lower, upper)],
            np.zeros_like(x),
            (2 * x / spacing)[:, None],
            [1.0],
        )
        assert not resolved
        return

    data = scp.NDDataset([1.0, -1.0, -1.0, 1.0], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(1.0, min=lower, max=upper))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.fitted_parameters["p"] == 1.0
    assert result.diagnostics["covariance_reason"] is None
    assert_allclose(result.covariance, [[result.rss * spacing**2 / (3 * (x @ x))]])


def test_native_covariance_skips_probes_at_active_bound():
    x = np.arange(4.0)
    data = scp.NDDataset(-x, coordset=[scp.Coord(x, rounding=False)])
    model = scp.Model(lambda x, p=2.0: p * x)
    params = model.make_params(p=scp.Parameter(2.0, min=0.0, max=4.0))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] == "active_bounds"
    assert result.diagnostics.get("covariance_probe_evaluations", 0) == 0


def test_native_covariance_preserves_numeric_range_diagnostic():
    offset = 1e150

    def curve(x, p=offset):
        return 1e-10 * (p - offset) * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    data = scp.NDDataset(
        1e150 * np.array([1.0, -1.0, -1.0, 1.0]), coordset=[scp.Coord(x)]
    )
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(offset))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.covariance is None
    assert result.diagnostics["covariance_reason"] == "numeric_range"
    assert result.diagnostics["covariance_probe_evaluations"] <= 48


def test_native_covariance_keeps_local_derivative_with_wide_bounds():
    def curve(x, p=0.0):
        return (p + p**3) * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    data = scp.NDDataset([1.0, -1.0, -1.0, 1.0], coordset=[scp.Coord(x)])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(0.0, min=-1e6, max=1e6))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] is None
    assert_allclose(result.covariance, [[result.rss / (3 * (x @ x))]], rtol=1e-8)


def test_native_covariance_probes_are_counted_separately_from_solver_budget():
    def curve(x, p=0.0):
        return p**3 * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    data = scp.NDDataset(np.zeros_like(x), coordset=[scp.Coord(x, rounding=False)])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(0.0, min=-0.01, max=0.01))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native", max_fun_calls=1)
        .fit(data)
        .result
    )

    assert result.diagnostics["success"]
    assert result.diagnostics["solver_nfev"] == 1
    probes = result.diagnostics["covariance_probe_evaluations"]
    assert 4 <= probes <= 48
    assert probes % 4 == 0
    assert result.diagnostics["covariance_reason"] == "unresolved_parameter_sensitivity"


def test_native_covariance_unavailable_when_optional_probe_fails():
    def curve(x, p=0.0):
        if 4e-8 < abs(p) < 8e-8:
            raise RuntimeError("outside the model's evaluation domain")
        return p * x

    x = np.array([-2.0, -1.0, 1.0, 2.0])
    data = scp.NDDataset(np.zeros_like(x), coordset=[scp.Coord(x, rounding=False)])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(0.0, min=-0.01, max=0.01))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.fitted_parameters["p"] == 0.0
    assert result.covariance is None
    assert result.diagnostics["covariance_reason"] == "unresolved_parameter_sensitivity"
    assert result.diagnostics["covariance_probe_evaluations"] == 3


def fit_line(x, y, initial, bounds, frontend, **options):
    source = scp.NDDataset(y, coordset=[scp.Coord(x, rounding=False)])
    if frontend == "python":
        model = scp.LinearModel()
        params = model.make_params(
            slope=scp.Parameter(initial, min=bounds[0], max=bounds[1]),
            intercept=scp.Parameter(0, vary=False),
        )
        fit = scp.Optimize(model=model, params=params, **options)
    else:
        lo, hi = ("none" if b is None else b for b in bounds)
        script = f"""COMMON:
$ slope: {initial}, {lo}, {hi}
* intercept: 0
MODEL: peak
shape: customline
> slope: slope
> intercept: intercept
"""
        fit = scp.Optimize(
            script="",
            usermodels={"customline": line},
            amplitude_mode="area",
            **options,
        )
        fit.script = script
    return fit.fit(source)


@pytest.mark.parametrize("dry", [False, True])
def test_native_rejects_invalid_common_start_before_model_evaluation(dry):
    calls = []

    def bounded_line(x, slope=1.0):
        calls.append(slope)
        if not 0 <= slope <= 4:
            raise ValueError(f"Model slope outside domain: {slope}")
        return slope * x

    data = scp.NDDataset([0.0, 2.0, 4.0], coordset=[scp.Coord([0.0, 1.0, 2.0])])
    fit = scp.Optimize(
        script="""COMMON:
$ slope: -1, 0, 4
MODEL: line
shape: boundedline
> slope: slope
""",
        usermodels={"boundedline": bounded_line},
        dry=dry,
        bounds_mode="native",
    )

    with pytest.raises(ValueError, match="finite initial values inside ordered bounds"):
        fit.fit(data)
    assert not calls


@pytest.mark.parametrize("frontend", ["python", "common"])
@pytest.mark.parametrize(
    "initial,bounds", [(0, (0, None)), (4, (None, 4)), (0, (0, 4)), (4, (0, 4))]
)
def test_endpoint_start_recovers_interior_optimum(frontend, initial, bounds):
    x = np.linspace(0, 1, 31)
    noise = 0.01 * np.sin(np.arange(x.size))
    noise -= x * (x @ noise) / (x @ x)
    fit = fit_line(x, 2 * x + noise, initial, bounds, frontend, bounds_mode="native")
    result = fit.result
    assert_allclose(result.fitted.data.squeeze(), 2 * x, atol=1e-8)
    assert result.diagnostics["success"]
    assert result.diagnostics["physical_stationarity_status"] == "satisfied"
    assert result.diagnostics["termination_policy"] == "step"
    assert result.parameters["bounds_mode"] == "native"
    assert result.diagnostics["jacobian_coordinates"] == "physical"
    assert_allclose(fit.jacobian[:, 0], -x, atol=1e-9)
    if frontend == "python":
        assert fit.initial_params["slope"].value == initial


@pytest.mark.parametrize("frontend", ["python", "common"])
@pytest.mark.parametrize(
    "bounds,initial,target,expected",
    [
        ((0, None), 0, -1, 0),
        ((None, 4), 4, 5, 4),
        ((0, 4), 2, -1, 0),
        ((0, 4), 2, 5, 4),
    ],
)
def test_true_bound_optimum_excludes_unconstrained_covariance(
    frontend, bounds, initial, target, expected
):
    x = np.linspace(0, 1, 31)
    result = fit_line(
        x, target * x, initial, bounds, frontend, bounds_mode="native"
    ).result
    assert_allclose(result.fitted.data.squeeze(), expected * x, atol=2e-9)
    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] == "active_bounds"
    assert result.covariance is None
    assert result.stderr is None


@pytest.mark.parametrize("scale", [1e-4, 1, 1e4])
def test_correlated_covariance_links_masks_and_configuration_ownership(scale):
    x = np.linspace(0.1, 1.0, 41)[::-1]
    y = 2 * x + 0.3 + 0.01 * np.sin(np.arange(x.size))
    source = scp.NDDataset(y, coordset=[scp.Coord(x, rounding=False)])
    source[[2, 8, 15]] = scp.MASKED
    model = scp.Model(lambda x, a=0.0, b=0.0, c=0.0: scale * a * x + b + c)
    params = model.make_params(
        a=scp.Parameter(0, min=0), b=0.0, c=scp.Parameter(expr="b")
    )
    initial = deepcopy(params)
    first = scp.Optimize(model=model, params=params, bounds_mode="native")
    second = scp.Optimize(model=model, params=params, bounds_mode="native")
    first.fit(source)
    result = first.result
    valid = ~source.mask
    design = np.column_stack((scale * x[valid], np.full(valid.sum(), 2.0)))
    expected = np.linalg.lstsq(design, y[valid], rcond=None)[0]
    assert_allclose(
        [result.fitted_parameters[k] for k in ("a", "b")], expected, rtol=1e-6
    )
    assert result.fitted_parameters["c"] == result.fitted_parameters["b"]
    covariance = result.rss / (valid.sum() - 2) * np.linalg.inv(design.T @ design)
    assert_allclose(result.covariance, covariance, rtol=1e-5, atol=1e-14)
    assert result.parameter_names == ("a", "b")
    assert params["a"].value == initial["a"].value == 0
    assert second.initial_params["a"].value == 0
    assert_allclose(second.fit(source).result.fitted.data, first.result.fitted.data)


def test_legacy_false_stop_is_preserved_by_default_and_native_budget_is_honest():
    x = np.linspace(0, 1, 31)
    old = fit_line(x, 2 * x, 0, (0, None), "common")
    assert old.result.diagnostics["success"]
    assert old.result.diagnostics["physical_stationarity_status"] == "not_satisfied"
    limited = fit_line(
        x, 2 * x, 0, (0, None), "common", bounds_mode="native", max_fun_calls=1
    )
    assert not limited.result.diagnostics["success"]
    assert limited.result.diagnostics["solver_nfev"] == 1
    assert limited.result.covariance is None


@pytest.mark.parametrize("method", ["simplex", "basinhopping"])
def test_native_mode_rejects_unqualified_methods(method):
    with pytest.raises(ValueError, match="least_squares"):
        scp.Optimize(model=scp.LinearModel(), bounds_mode="native", method=method)


@pytest.mark.parametrize(
    "options",
    [
        {"peaks": []},
        {"model": lambda template, a: template.data, "parameters": {"a": 1}},
        {"model": "exponential_decay", "parameters": {"amplitude": 1, "tau": 1}},
    ],
)
def test_native_mode_does_not_change_nd_or_named_curve_routes(options):
    with pytest.raises(ValueError, match="only.*1D"):
        scp.Optimize(bounds_mode="native", **options)


def test_policy_is_revalidated_after_estimator_mutation():
    fit = scp.Optimize(model=scp.LinearModel(), bounds_mode="native")
    fit.method = "simplex"
    with pytest.raises(ValueError, match="least_squares"):
        fit.fit(scp.NDDataset(np.arange(5.0), coordset=[scp.Coord(np.arange(5.0))]))


@pytest.mark.parametrize(
    "value,bounds", [(2, (3, 4)), (2, (0, 1)), (0, (0, 0)), (np.nan, (0, 1))]
)
def test_physical_preparation_rejects_infeasible_or_degenerate_bounds(value, bounds):
    spec = _FitModelSpec(common_params={"a": _ParamSpec("a", value, bounds=bounds)})
    with pytest.raises(ValueError, match="Native bounds"):
        _physical_vector(spec)


def test_all_fixed_and_dry_preserve_initial_configuration():
    x = np.linspace(0, 1, 21)
    source = scp.NDDataset(2 * x, coordset=[scp.Coord(x, rounding=False)])
    model = scp.LinearModel()
    params = model.make_params(
        slope=scp.Parameter(0, min=0), intercept=scp.Parameter(0, vary=False)
    )
    dry = scp.Optimize(model=model, params=params, bounds_mode="native", dry=True).fit(
        source
    )
    assert dry.result.diagnostics["physical_stationarity_status"] == "not_checked"
    assert_allclose(dry.result.fitted.data, 0)
    params["slope"].set(value=2, vary=False)
    fixed = scp.Optimize(model=model, params=params, bounds_mode="native").fit(source)
    assert not fixed.result.diagnostics["optimization_performed"]
    assert fixed.result.covariance is None


def test_two_linked_gaussian_peaks_and_background_from_zero_amplitudes():
    x = np.linspace(-4, 4, 129)
    source = scp.NDDataset(
        scp.gaussian(x, ampl=30, pos=-1, width=0.6)
        + scp.gaussian(x, ampl=20, pos=1.2, width=0.6)
        + 0.03
        + 0.002 * x
        + 0.001 * np.sin(np.arange(x.size)),
        coordset=[scp.Coord(x, rounding=False)],
    )
    model = (
        scp.GaussianModel(area=1, fwhm=0.7, prefix="p1_")
        + scp.GaussianModel(area=0.5, fwhm=0.7, prefix="p2_")
        + scp.LinearModel(prefix="bg_")
    )
    params = model.make_params(p1_center=-1, p2_center=1.2, p1_fwhm=0.7)
    params["p1_fwhm"].set(min=0.1)
    params["p1_area"].set(value=0, min=0)
    params["p2_area"].set(value=0, min=0)
    params["p1_center"].set(vary=False)
    params["p2_center"].set(vary=False)
    params["p2_fwhm"].set(expr="p1_fwhm")
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(source)
    result = fit.result
    assert result.diagnostics["success"]
    assert result.fitted_parameters["p1_fwhm"] == pytest.approx(0.6, abs=1e-4)
    assert result.fitted_parameters["p2_fwhm"] == result.fitted_parameters["p1_fwhm"]
    assert result.rss < 1e-4
    assert params["p1_area"].value == 0
    assert result.diagnostics["derived_uncertainty_status"] == "available"


def test_native_rank_deficiency_does_not_invent_uncertainty():
    x = np.linspace(0, 1, 31)
    ds = scp.NDDataset(
        2 * x + 0.01 * np.sin(np.arange(x.size)),
        coordset=[scp.Coord(x, rounding=False)],
    )
    model = scp.Model(lambda x, a=0.0, b=0.0: (a + b) * x)
    params = model.make_params(a=scp.Parameter(0, min=0), b=scp.Parameter(0, min=0))
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds).result
    )
    assert result.covariance is None
    assert result.diagnostics["covariance_reason"] == "rank_deficient"


def test_gaussian_domain_stays_strictly_positive_and_constraints_are_rejected():
    model = scp.GaussianModel(area=1, center=0, fwhm=1)
    params = model.make_params(fwhm=scp.Parameter(0, min=0))
    with pytest.raises(ValueError, match="strictly positive"):
        scp.Optimize(model=model, params=params, bounds_mode="native")
    with pytest.raises(ValueError, match="legacy constraints"):
        scp.Optimize(bounds_mode="native", constraints={"max_connections": 1})


@pytest.mark.parametrize("scale", [1e-10, 1e-6, 1e-4, 1, 1e4])
@pytest.mark.parametrize("frontend", ["python", "common"])
def test_small_signal_and_bound_interval_do_not_terminate_on_absolute_gradient(
    scale, frontend
):
    x = np.linspace(0, 1, 31)
    result = fit_line(
        x, 2 * scale * x, 0, (0, 4 * scale), frontend, bounds_mode="native"
    ).result
    assert result.diagnostics["success"]
    assert result.diagnostics["solver_nfev"] > 1
    assert result.diagnostics["solver_gtol"] is None
    assert_allclose(result.fitted.data.squeeze() / scale, 2 * x, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("experiments", [1, 2])
def test_native_legacy_sentinels_and_experiment_layout(experiments):
    from spectrochempy.analysis.curvefitting._parameter_space import _restore_native

    spec = _FitModelSpec(
        common_params={"a": _ParamSpec("a", [1.0] * experiments)},
        expvars=["a"],
        expnumber=experiments,
    )
    legacy = spec.to_fitparameters()
    values, keys, bounds = _physical_vector(legacy)
    assert np.isneginf(bounds[:, 0]).all()
    assert np.isposinf(bounds[:, 1]).all()
    restored = _restore_native(legacy, values + 1, keys)
    assert_allclose(restored.data["a"], [2.0] * experiments)
    assert np.isscalar(restored.data["a"]) == (experiments == 1)


@pytest.mark.parametrize(
    ("bounds", "start"),
    [((0.0, 1.0), 0.43), ((-100.0, 100.0), 0.43), ((0.0, 1.0), 0.0), ((0.0, 1.0), 1.0)],
)
def test_native_probes_resolve_a_shifted_gaussian(bounds, start):
    offset = 1e8
    target = offset + 0.57

    def gaussian(x, center=offset + 0.43):
        assert offset + bounds[0] <= center <= offset + bounds[1]
        return np.exp(-0.5 * ((x - center) / 0.18) ** 2)

    # Keep both starting profiles fully on the grid in the endpoint cases.
    # Otherwise truncation can make an endpoint a local minimum.
    grid = (-1, 2) if start in bounds else (0, 1)
    coord = scp.Coord.linspace(offset + grid[0], offset + grid[1], 81, rounding=False)
    data = scp.NDDataset(gaussian(coord.data, target), coordset=[coord])
    model = scp.Model(gaussian)
    params = model.make_params(
        center=scp.Parameter(
            offset + start, min=offset + bounds[0], max=offset + bounds[1]
        )
    )
    assert scp.Optimize().bounds_mode == "transform"

    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    assert abs(result.fitted_parameters["center"] - target) <= 2 * np.spacing(target)
    assert result.rss < 1e-12


def test_native_shifted_probes_preserve_physical_covariance():
    offset = 3e9
    target = offset + 0.57

    def line(x, center=offset + 0.43):
        return (center - offset) * (x - offset)

    coord = scp.Coord.linspace(offset, offset + 1, 81, rounding=False)
    basis = coord.data - offset
    noise = 0.01 * np.sin(np.arange(coord.size))
    norm = np.dot(basis, basis)
    noise -= (np.dot(noise, basis) / norm) * basis
    data = scp.NDDataset(line(coord.data, target) + noise, coordset=[coord])
    model = scp.Model(line)
    params = model.make_params(
        center=scp.Parameter(offset + 0.43, min=offset, max=offset + 1)
    )
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)

    np.testing.assert_allclose(fit.jacobian[:, 0], -basis, atol=1e-10, rtol=1e-10)
    expected_covariance = np.dot(noise, noise) / (coord.size - 1) / norm
    np.testing.assert_allclose(
        fit.result.covariance, [[expected_covariance]], rtol=1e-8
    )


@pytest.mark.parametrize("q_lower", [None, 1e12 - 1], ids=["free", "semibounded"])
def test_native_large_offset_mixed_fit_does_not_stop_early(q_lower):
    offset = 1e12

    def line(x, p=offset + 1, q=offset):
        return (p - offset) * x + (q - offset)

    coord = scp.Coord.linspace(0, 3, 4, rounding=False)
    data = scp.NDDataset(3.5 * coord.data + 2, coordset=[coord])
    model = scp.Model(line)
    params = model.make_params(
        p=scp.Parameter(offset + 1, min=offset, max=offset + 4),
        q=scp.Parameter(offset, min=q_lower),
    )
    fit = scp.Optimize(
        model=model, params=params, bounds_mode="native", max_fun_calls=100
    ).fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    assert np.finfo(float).eps < result.diagnostics["solver_xtol"] < 1e-12
    assert result.diagnostics["physical_stationarity_status"] == "satisfied"
    assert result.fitted_parameters["p"] == offset + 3.5
    assert result.fitted_parameters["q"] == offset + 2
    assert result.rss == 0


def test_native_large_offset_fit_reaches_active_bound():
    offset = 1e12

    def line(x, p=offset + 1):
        return (p - offset) * x

    coord = scp.Coord.linspace(0, 3, 4, rounding=False)
    data = scp.NDDataset(5 * coord.data, coordset=[coord])
    model = scp.Model(line)
    upper = offset + 4
    params = model.make_params(p=scp.Parameter(offset + 1, min=offset, max=upper))
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    assert np.nextafter(upper, offset) <= result.fitted_parameters["p"] <= upper
    assert 14 <= result.rss <= 14 * (1 + np.spacing(upper)) ** 2


@pytest.mark.parametrize("start_ulps", [0, 1, 4])
def test_native_large_offset_four_ulp_covariance(start_ulps):
    offset = 1e12
    ulp = np.spacing(offset)

    def line(x, p=offset + ulp):
        return (p - offset) * x

    coord = scp.Coord.linspace(0, 3, 4, rounding=False)
    x = coord.data
    noise = ulp / 8 * np.array([1.0, -2.0, 1.0, 0.0])
    data = scp.NDDataset(2 * ulp * x + noise, coordset=[coord])
    model = scp.Model(line)
    params = model.make_params(
        p=scp.Parameter(offset + start_ulps * ulp, min=offset, max=offset + 4 * ulp)
    )
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    assert result.fitted_parameters["p"] == offset + 2 * ulp
    assert result.rss == np.dot(noise, noise)
    np.testing.assert_array_equal(fit.jacobian[:, 0], -x)
    expected_covariance = np.dot(noise, noise) / (coord.size - 1) / np.dot(x, x)
    np.testing.assert_allclose(
        result.covariance, [[expected_covariance]], rtol=1e-12, atol=0
    )


@pytest.mark.parametrize(("level", "noisy"), [(2e10, True), (1e12, False)])
def test_native_probes_resolve_changes_in_large_model_values(level, noisy):
    offset = 1e8
    target = offset + 0.57

    def line(x, center=offset + 0.43):
        return (center + level) * x

    coord = scp.Coord.linspace(0.1, 1, 81, rounding=False)
    x = coord.data
    values = line(x, target)
    if noisy:
        values += 0.01 * np.sin(np.arange(coord.size))
    data = scp.NDDataset(values, coordset=[coord])
    model = scp.Model(line)
    params = model.make_params(
        center=scp.Parameter(offset + 0.43, min=offset - 100, max=offset + 100)
    )
    fit = scp.Optimize(
        model=model, params=params, bounds_mode="native", max_fun_calls=50
    ).fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    assert abs(result.fitted_parameters["center"] - target) < 0.004
    np.testing.assert_allclose(fit.jacobian[:, 0], -x, atol=1e-4, rtol=1e-4)
    if noisy:
        expected_covariance = result.rss / (coord.size - 1) / np.dot(x, x)
        np.testing.assert_allclose(
            result.covariance, [[expected_covariance]], rtol=2e-4
        )
    else:
        assert result.rss == 0


@pytest.mark.parametrize(
    ("width", "shift", "slope"),
    [(100, 60, 1e-5), (10_000, 1_000, 1e-5), (1, 0.57, 0.001)],
)
def test_native_probes_reach_the_admissible_scale_for_weak_signals(width, shift, slope):
    offset = 1e8
    level = 1e12
    target = offset + shift

    def line(x, center=offset + 0.43):
        return level + slope * (center - offset) * x

    coord = scp.Coord.linspace(0.1, 1, 81, rounding=False)
    data = scp.NDDataset(line(coord.data, target), coordset=[coord])
    model = scp.Model(line)
    params = model.make_params(
        center=scp.Parameter(offset + 0.43, min=offset - width, max=offset + width)
    )
    fit = scp.Optimize(
        model=model, params=params, bounds_mode="native", max_fun_calls=50
    ).fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    assert abs(result.fitted_parameters["center"] - target) < np.spacing(level) / slope
    assert result.rss == 0


def test_native_probes_disambiguate_repeated_quantized_slopes():
    offset = 1e8
    target = offset + 0.57

    def constant(x, center=target):
        return (1e12 + 2 * (center - offset)) * np.ones_like(x)

    coord = scp.Coord.linspace(0.1, 1, 81, rounding=False)
    signal = constant(coord.data) + 0.01 * np.sin(np.arange(coord.size))
    data = scp.NDDataset(signal, coordset=[coord])
    model = scp.Model(constant)
    params = model.make_params(
        center=scp.Parameter(target, min=offset - 100, max=offset + 100)
    )
    fit = scp.Optimize(
        model=model, params=params, bounds_mode="native", max_fun_calls=50
    ).fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    np.testing.assert_allclose(fit.jacobian[:, 0], -2.0, rtol=2e-5)
    np.testing.assert_allclose(
        result.covariance,
        [[result.rss / (coord.size - 1) / (coord.size * 4)]],
        rtol=4e-5,
    )


@pytest.mark.parametrize(
    ("level", "sigma", "grid", "target_shift"),
    [(1e9, 0.18, (0.0, 1.0), 0.57), (0.0, 0.01, (0.4, 0.46), 0.4375)],
)
def test_native_probes_keep_local_derivatives_for_shifted_peaks(
    level, sigma, grid, target_shift
):
    offset = 1e8
    target = offset + target_shift

    def gaussian(x, center=offset + 0.43):
        return level + np.exp(-0.5 * ((x - center) / sigma) ** 2)

    coord = scp.Coord.linspace(offset + grid[0], offset + grid[1], 81, rounding=False)
    data = scp.NDDataset(gaussian(coord.data, target), coordset=[coord])
    model = scp.Model(gaussian)
    params = model.make_params(
        center=scp.Parameter(offset + 0.43, min=offset - 1, max=offset + 1)
    )
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    assert abs(result.fitted_parameters["center"] - target) <= 2 * np.spacing(target)
    assert result.rss < 1e-12


@pytest.mark.parametrize("baseline_slope", [0.0, 0.01])
def test_native_local_derivative_preserves_covariance_on_a_large_baseline(
    baseline_slope,
):
    offset = 1e8
    sigma = 0.18
    target = offset + 0.57

    def gaussian(x, center=offset + 0.43):
        return (
            1e9
            + baseline_slope * (x - center)
            + np.exp(-0.5 * ((x - center) / sigma) ** 2)
        )

    coord = scp.Coord.linspace(offset, offset + 1, 81, rounding=False)
    x = coord.data
    signal = gaussian(x, target) + 0.001 * np.sin(np.arange(coord.size))
    data = scp.NDDataset(signal, coordset=[coord])
    model = scp.Model(gaussian)
    params = model.make_params(
        center=scp.Parameter(offset + 0.43, min=offset - 100, max=offset + 100)
    )
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    center = result.fitted_parameters["center"]
    d = (x - center) / sigma
    expected = baseline_slope - np.exp(-0.5 * d**2) * d / sigma
    np.testing.assert_allclose(fit.jacobian[:, 0], expected, atol=2e-4, rtol=2e-4)
    expected_covariance = result.rss / (coord.size - 1) / np.dot(expected, expected)
    np.testing.assert_allclose(result.covariance, [[expected_covariance]], rtol=5e-4)


@pytest.mark.parametrize("endpoint", [0.0, 1.0])
def test_native_probes_start_inside_the_physical_grid_at_a_flat_bound(endpoint):
    offset = 1e8
    initial = offset + endpoint
    target = offset + 0.5

    def quadratic(x, center=initial):
        return (center - initial) ** 2 * x

    coord = scp.Coord.linspace(1, 81, 81, rounding=False)
    data = scp.NDDataset(quadratic(coord.data, target), coordset=[coord])
    model = scp.Model(quadratic)
    params = model.make_params(
        center=scp.Parameter(initial, min=offset, max=offset + 1)
    )
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    assert result.fitted_parameters["center"] == target
    assert result.rss == 0


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("frontend", ["python", "common"])
@pytest.mark.parametrize(("restart", "budget"), [(False, 100), (True, 100), (True, 1)])
def test_native_step_stop_at_quadratic_bound(side, frontend, restart, budget):
    lower, upper = sorted((0, side * 5))

    def quadratic(x, p=0.0):
        assert lower <= p <= upper
        return p**2 * x

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(4 * coord.data, coordset=[coord])
    options = {
        "bounds_mode": "native",
        "native_restart": restart,
        "max_fun_calls": budget,
    }
    if frontend == "python":
        model = scp.Model(quadratic)
        params = model.make_params(p=scp.Parameter(0.0, min=lower, max=upper))
        fit = scp.Optimize(model=model, params=params, **options)
    else:
        fit = scp.Optimize(
            usermodels={"quadratic": quadratic}, amplitude_mode="area", **options
        )
        fit.script = f"""COMMON:
$ p: 0, {lower}, {upper}
MODEL: peak
shape: quadratic
> p: p
"""
    result = fit.fit(data).result
    diagnostics = result.diagnostics
    used = diagnostics["solver_nfev"] + diagnostics.get("restart_probe_evaluations", 0)
    assert used <= budget
    if budget == 1:
        assert used == budget
        assert not diagnostics["success"]
        assert diagnostics["status"] == 0
        assert diagnostics["restart_status"] == "not_needed"
    elif restart:
        assert diagnostics["success"]
        assert diagnostics["restart_status"] == "accepted"
        if frontend == "python":
            assert result.fitted_parameters["p"] == pytest.approx(side * 2)
        assert result.rss < 1e-20
    else:
        assert not diagnostics["success"]
        assert diagnostics["termination_policy"] == "initial_bound_descent"
        assert result.rss == pytest.approx(123.2)


@pytest.mark.parametrize("side", [1, -1])
def test_native_preserves_gaussian_local_minimum_at_bound(side):
    offset = 1e8
    lower, upper = sorted((offset, offset + side))

    def gaussian(x, center=offset):
        return np.exp(-0.5 * ((x - side * (center - offset)) / 0.18) ** 2)

    coord = scp.Coord.linspace(0, 1, 81, rounding=False)
    data = scp.NDDataset(gaussian(coord.data, offset + side * 0.57), coordset=[coord])
    model = scp.Model(gaussian)
    params = model.make_params(center=scp.Parameter(offset, min=lower, max=upper))
    fit = scp.Optimize(
        model=model, params=params, bounds_mode="native", native_restart=True
    ).fit(data)
    result = fit.result

    assert result.diagnostics["success"]
    assert result.diagnostics["restart_status"] == "not_needed"
    assert abs(result.fitted_parameters["center"] - offset) <= np.spacing(offset)


@pytest.mark.parametrize(("shift", "linear"), [(0.01, 1e-5), (0.015, 1e-8)])
def test_native_probes_keep_the_local_slope_near_a_curved_bound(shift, linear):
    offset = 1e8
    width = 0.025
    target = offset + shift

    def signal(x, center=offset):
        z = (center - offset) / width
        return (z**3 + linear * z) * x

    coord = scp.Coord.linspace(0.1, 1, 81, rounding=False)
    data = scp.NDDataset(signal(coord.data, target), coordset=[coord])
    model = scp.Model(signal)
    params = model.make_params(
        center=scp.Parameter(offset, min=offset, max=offset + width)
    )
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    assert result.fitted_parameters["center"] == target
    assert result.rss == 0


def test_native_recentered_model_preserves_other_one_sided_derivatives():
    offset = 1e8

    def curve(x, center=offset + 0.43, b=0.0):
        return (center - offset) * x + ((b - 2e-6) / 1e-6) ** 2

    coord = scp.Coord.linspace(-1, 1, 81, rounding=False)
    data = scp.NDDataset(curve(coord.data, offset + 0.57, 1e-6), coordset=[coord])
    model = scp.Model(curve)
    params = model.make_params(
        center=scp.Parameter(offset + 0.43, min=offset, max=offset + 1),
        b=scp.Parameter(0.0, min=0, max=1),
    )
    fit = scp.Optimize(
        model=model, params=params, bounds_mode="native", max_fun_calls=100
    ).fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    assert abs(result.fitted_parameters["b"] - 1e-6) < 1e-12
    assert result.rss < 1e-10


def test_native_mixed_fit_preserves_reduced_central_probes():
    offset = 1e8
    target = 2.5e-6

    def curve(x, center=offset + 0.43, b=0.0):
        z = b / 5e-6
        return (center - offset) * x + (
            z**3 + 3.7 * z**2 + 0.1 * z + 0.1 * z * (x**2 - 82 / 240)
        )

    coord = scp.Coord.linspace(-1, 1, 81, rounding=False)
    data = scp.NDDataset(curve(coord.data, offset + 0.43, target), coordset=[coord])
    model = scp.Model(curve)
    params = model.make_params(
        center=scp.Parameter(offset + 0.43, min=offset, max=offset + 1),
        b=scp.Parameter(0.0, min=-5e-6, max=5e-6),
    )
    fit = scp.Optimize(
        model=model, params=params, bounds_mode="native", max_fun_calls=100
    ).fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    assert abs(result.fitted_parameters["b"] - target) < 1e-9
    assert result.rss < 2e-5


@pytest.mark.parametrize("degree", [2, 4])
@pytest.mark.parametrize("target", [0.0, 2.0])
def test_native_exact_initial_fit_at_flat_interior_point(degree, target):
    def curve(x, p=0.0):
        return p**degree * x

    coord = scp.Coord.linspace(0.1, 1, 21, rounding=False)
    data = scp.NDDataset(curve(coord.data, target), coordset=[coord])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(0.0, min=-5, max=5))
    fit = scp.Optimize(
        model=model, params=params, bounds_mode="native", max_fun_calls=1
    ).fit(data)
    result = fit.result

    exact = target == 0
    assert result.diagnostics["success"] == exact
    assert result.diagnostics["solver_nfev"] == 1
    assert result.diagnostics["termination_policy"] == (
        "exact_initial_residual" if exact else "zero_initial_jacobian"
    )
    assert result.fitted_parameters["p"] == 0
    assert (result.rss == 0) == exact
    assert result.covariance is None


@pytest.mark.parametrize("degree", [0, 2, 4])
@pytest.mark.parametrize("budget", [1, 50])
@pytest.mark.parametrize("offset", [0.0, 1e8])
def test_native_reports_zero_initial_jacobian_with_nonzero_residual(
    degree, budget, offset
):
    def curve(x, p=offset):
        assert np.isfinite(p)
        return (p - offset) ** degree * x

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(curve(coord.data, offset + 2.0) + 1.0, coordset=[coord])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(offset, min=offset - 5, max=offset + 5))
    fit = scp.Optimize(
        model=model, params=params, bounds_mode="native", max_fun_calls=budget
    ).fit(data)

    result = fit.result
    assert not result.diagnostics["success"]
    assert result.diagnostics["termination_policy"] == "zero_initial_jacobian"
    assert result.diagnostics["physical_stationarity_status"] == "unavailable"
    assert result.diagnostics["physical_stationarity_reason"] == "zero_initial_jacobian"
    assert result.diagnostics["solver_nfev"] == 1
    assert result.fitted_parameters["p"] == offset
    assert result.rss > 0
    assert result.covariance is None
    np.testing.assert_array_equal(fit.jacobian, 0)


@pytest.mark.parametrize("mixed", [False, True])
def test_native_zero_initial_gradient_with_informative_jacobian(mixed):
    def linear(x, p=0.0):
        return p * x

    def partially_flat(x, p=0.0, q=0.0):
        return p**2 + q * x

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    model = scp.Model(partially_flat if mixed else linear)
    initial = scp.Parameter(0.0, min=-5, max=5)
    params = model.make_params(p=initial, **({"q": initial} if mixed else {}))
    signal = 2 * coord.data if mixed else np.ones(coord.size)
    data = scp.NDDataset(signal, coordset=[coord])
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)

    assert fit.result.diagnostics["termination_policy"] == "step"
    if mixed:
        assert fit.result.fitted_parameters["q"] == pytest.approx(2.0)
    else:
        assert fit.result.diagnostics["success"]
        assert fit.result.rss == coord.size


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("intercept", [-4.0, 4.0])
@pytest.mark.parametrize("offset", [0.0, 1e8])
def test_native_partial_jacobian_checks_descent_in_flat_column(
    restart, intercept, offset
):
    def curve(x, p=offset, q=0.0):
        return offset + (p - offset) ** 2 + q * x

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(offset + intercept + 2 * coord.data, coordset=[coord])
    model = scp.Model(curve)
    fit = scp.Optimize(
        model=model,
        params=model.make_params(
            p=scp.Parameter(offset, min=offset - 5, max=offset + 5),
            q=scp.Parameter(0.0, min=-5, max=5),
        ),
        bounds_mode="native",
        native_restart=restart,
        max_fun_calls=100,
    ).fit(data)

    result = fit.result
    diagnostics = result.diagnostics
    assert result.fitted_parameters["q"] == pytest.approx(2, abs=1e-6)
    if intercept < 0:
        assert diagnostics["success"]
        assert result.fitted_parameters["p"] == offset
        assert result.rss == pytest.approx(336)
        if restart:
            assert diagnostics["restart_status"] == "not_needed"
    elif restart:
        assert diagnostics["success"]
        assert diagnostics["restart_status"] == "accepted"
        used = diagnostics["solver_nfev"] + diagnostics["restart_probe_evaluations"]
        assert used <= 100
        assert abs(result.fitted_parameters["p"] - offset) == pytest.approx(2)
        assert result.rss < 1e-18
    else:
        assert not diagnostics["success"]
        assert diagnostics["termination_policy"] == "partial_jacobian_descent"
        assert diagnostics["physical_stationarity_status"] == "unavailable"
        assert result.covariance is None
        assert result.rss == pytest.approx(336)


@pytest.mark.parametrize("restart", [False, True])
def test_native_partial_jacobian_ignores_descent_beyond_the_local_stencil(restart):
    offset = 1e8

    def curve(x, p=offset, q=0.0):
        return offset + max(0, abs(p - offset) - 3) ** 2 + q * x

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(offset + 4 + 2 * coord.data, coordset=[coord])
    model = scp.Model(curve)
    fit = scp.Optimize(
        model=model,
        params=model.make_params(
            p=scp.Parameter(offset, min=offset - 5, max=offset + 5),
            q=scp.Parameter(0.0, min=-5, max=5),
        ),
        bounds_mode="native",
        native_restart=restart,
        max_fun_calls=100,
    ).fit(data)

    result = fit.result
    assert result.diagnostics["success"]
    assert result.diagnostics["termination_policy"] == "step"
    assert result.fitted_parameters["p"] == offset
    assert result.fitted_parameters["q"] == pytest.approx(2, abs=1e-6)
    assert result.rss == pytest.approx(336)
    if restart:
        assert result.diagnostics["restart_status"] == "not_needed"


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_native_reports_flat_initial_jacobian_at_a_bound(side):
    lower, upper = sorted((0.0, side * 5.0))

    def curve(x, p=0.0):
        assert lower <= p <= upper
        return max(side * p - 0.1, 0.0) ** 2 * x

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(curve(coord.data, side * 2.0) + 1.0, coordset=[coord])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(0.0, min=lower, max=upper))
    fit = scp.Optimize(
        model=model, params=params, bounds_mode="native", max_fun_calls=50
    ).fit(data)

    assert not fit.result.diagnostics["success"]
    assert fit.result.diagnostics["termination_policy"] == "zero_initial_jacobian"
    assert fit.result.diagnostics["solver_nfev"] == 1
    assert 0 < side * fit.result.fitted_parameters["p"] < 0.1
    assert fit.result.covariance is None
    np.testing.assert_array_equal(fit.jacobian, 0)


def test_native_stops_when_accepted_step_loses_all_jacobian_sensitivity():
    def curve(x, p=0.0, q=0.0):
        assert np.isfinite(p) and np.isfinite(q)
        return p * q * x

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(curve(coord.data, 2.0, 2.0) + 1.0, coordset=[coord])
    model = scp.Model(curve)
    params = model.make_params(
        p=scp.Parameter(0.5, min=-5, max=5),
        q=scp.Parameter(-0.5, min=-5, max=5),
    )
    fit = scp.Optimize(
        model=model, params=params, bounds_mode="native", max_fun_calls=50
    ).fit(data)

    result = fit.result
    assert not result.diagnostics["success"]
    assert result.diagnostics["termination_policy"] == "zero_jacobian"
    assert result.diagnostics["physical_stationarity_status"] == "unavailable"
    assert result.diagnostics["physical_stationarity_reason"] == "zero_jacobian"
    assert 1 < result.diagnostics["solver_nfev"] < 50
    assert result.fitted_parameters["p"] == pytest.approx(0.0, abs=1e-14)
    assert result.fitted_parameters["q"] == pytest.approx(0.0, abs=1e-14)
    assert result.rss == pytest.approx(144.2)
    assert result.covariance is None
    np.testing.assert_array_equal(fit.jacobian, 0)


@pytest.mark.parametrize("restart,budget", [(False, 50), (True, 50), (True, 4)])
def test_native_restart_is_opt_in_and_can_cross_a_wide_plateau(restart, budget):
    def curve(x, p=0.0):
        assert 0.0 <= p <= 5.0
        return max(p - 2.0, 0.0) ** 2 * x

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(curve(coord.data, 4.0) + 1.0, coordset=[coord])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(0.0, min=0.0, max=5.0))
    result = (
        scp.Optimize(
            model=model,
            params=params,
            bounds_mode="native",
            native_restart=restart,
            max_fun_calls=budget,
        )
        .fit(data)
        .result
    )

    if restart:
        diagnostics = result.diagnostics
        assert diagnostics["restart_status"] == "accepted"
        assert result.parameters["native_restart"] is True
        used = diagnostics["solver_nfev"] + diagnostics["restart_probe_evaluations"]
        assert used <= budget
        if budget == 4:
            assert used == budget
            assert not diagnostics["success"]
            assert 21.0 < result.rss < 144.2
        else:
            assert diagnostics["success"]
            assert result.fitted_parameters["p"] == pytest.approx(4.0)
            assert result.rss == pytest.approx(21.0)
    else:
        assert "restart_status" not in result.diagnostics
        assert not result.diagnostics["success"]
        assert result.rss == pytest.approx(144.2)
    assert not scp.Optimize().native_restart


@pytest.mark.parametrize("start", [(0.0, 0.0), (0.5, -0.5)])
def test_native_restart_can_use_equal_rss_with_an_informative_jacobian(start):
    def curve(x, p=0.0, q=0.0):
        assert np.isfinite(p) and np.isfinite(q)
        return p * q * x

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(curve(coord.data, 2.0, 2.0) + 1.0, coordset=[coord])
    model = scp.Model(curve)
    params = model.make_params(
        p=scp.Parameter(start[0], min=-5, max=5),
        q=scp.Parameter(start[1], min=-5, max=5),
    )
    budget = 60
    result = (
        scp.Optimize(
            model=model,
            params=params,
            bounds_mode="native",
            native_restart=True,
            max_fun_calls=budget,
        )
        .fit(data)
        .result
    )

    diagnostics = result.diagnostics
    assert diagnostics["restart_status"] == "accepted"
    assert diagnostics["success"]
    assert result.rss == pytest.approx(21.0)
    assert result.covariance is None
    assert diagnostics["covariance_reason"] == "rank_deficient"
    assert diagnostics["restart_probe_evaluations"] > 0
    assert (
        diagnostics["solver_nfev"] + diagnostics["restart_probe_evaluations"] <= budget
    )


def test_native_restart_requires_native_bounds():
    with pytest.raises(ValueError, match="native_restart requires"):
        scp.Optimize(native_restart=True, bounds_mode="transform")


def test_native_restart_is_an_estimator_option_and_reset_restores_the_default():
    fit = scp.Optimize(bounds_mode="native", native_restart=True)
    assert fit.get_params()["native_restart"] is True
    assert not scp.Optimize(warm_start=True).native_restart

    fit.reset()

    assert not fit.native_restart
    assert fit.bounds_mode == "transform"


@pytest.mark.parametrize(
    "kind",
    [
        "plain",
        "typed",
        "typed_overflow",
        "typed_underflow",
        "typed_sequence",
        "bad_shape",
    ],
)
def test_native_restart_skips_a_nonfinite_candidate(kind):
    observation_scale, observation_unit = {
        "typed_overflow": (1000.0, "mV"),
        "typed_underflow": (0.001, "kV"),
    }.get(kind, (1.0, "V"))

    def curve(x, p=0.0):
        if p > 0.1:
            if kind == "typed_sequence":
                return [np.longdouble(np.nan)] * x.size
            if kind == "bad_shape":
                return np.array([np.nan])
            trial = {"typed_overflow": 1e307, "typed_underflow": 1e-322}
            return np.full_like(x, trial.get(kind, np.nan))
        return p**2 * x

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    model_options = {}
    parameter_options = {}
    dataset_options = {}
    if kind != "plain":
        coord.units = "s"
        model_options = {
            "input_units": {"x": "s", "p": "dimensionless"},
            "output_unit": "V",
        }
        parameter_options = {
            "unit": "dimensionless",
            "backend_unit": "dimensionless",
            "diagnostic_reference": 1.0 * scp.ur.dimensionless,
        }
        dataset_options = {"units": observation_unit}
    data = scp.NDDataset(
        observation_scale * (curve(coord.data, -2.0) + 1.0),
        coordset=[coord],
        **dataset_options,
    )
    model = scp.Model(curve, **model_options)
    params = model.make_params(p=scp.Parameter(0.0, min=-5, max=5, **parameter_options))
    fit = scp.Optimize(
        model=model, params=params, bounds_mode="native", native_restart=True
    )
    if kind == "bad_shape":
        with pytest.raises(ValueError, match="coordinate grid shape"):
            fit.fit(data)
        return
    result = fit.fit(data).result

    assert result.diagnostics["restart_status"] == "accepted"
    assert result.diagnostics["success"]
    assert result.fitted_parameters["p"] == pytest.approx(-2.0)
    assert result.rss == pytest.approx(21.0 * observation_scale**2)


@pytest.mark.parametrize(
    "frontend,trial_output,budget",
    [
        ("python", None, 4),
        ("common", None, 50),
        ("python", 1e305, 4),
        ("python", 1e305, 50),
        ("python", 1e151, 50),
    ],
)
@pytest.mark.parametrize("overflow", ["warn", "raise"])
def test_native_restart_keeps_the_first_fit_after_nonfinite_calculations(
    frontend, trial_output, budget, overflow
):
    def curve(x, p=0.0):
        if p == 0.5:
            return x
        if trial_output is not None:
            return np.full_like(x, trial_output if p > 0.5 else 0.0)
        if abs(p) < 0.1:
            return np.zeros_like(x)
        return np.full_like(x, np.nan)

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(2 * coord.data + 1.0, coordset=[coord])
    if frontend == "python":
        model = scp.Model(curve)
        params = model.make_params(p=scp.Parameter(0.0, min=-5, max=5))
        model_options = {"model": model, "params": params}
    else:
        model_options = {
            "script": """COMMON:
$ p: 0, -5, 5
MODEL: peak
shape: customline
> p: p
""",
            "usermodels": {"customline": curve},
            "amplitude_mode": "area",
        }
    with np.errstate(over=overflow):
        fit = scp.Optimize(
            bounds_mode="native",
            native_restart=True,
            max_fun_calls=budget,
            **model_options,
        ).fit(data)
    result = fit.result

    diagnostics = result.diagnostics
    assert diagnostics["restart_status"] == "discarded"
    assert diagnostics["termination_policy"] == "zero_initial_jacobian"
    assert not diagnostics["success"]
    assert diagnostics["restart_nfev"] == 1
    assert diagnostics["solver_nfev"] + diagnostics["restart_probe_evaluations"] == 4
    np.testing.assert_array_equal(result.fitted.data, 0)
    assert result.rss == pytest.approx(51.8)


def test_native_restart_skips_unrepresentable_parameter_unit_conversions():
    def curve(x, p=0.0):
        return np.zeros_like(x)

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False, units="s")
    data = scp.NDDataset(4 * coord.data + 1.0, coordset=[coord], units="V")
    model = scp.Model(curve, input_units={"x": "s", "p": "pm"}, output_unit="V")
    params = model.make_params(
        p=scp.Parameter(
            0.0,
            min=-1e300,
            max=1e300,
            unit="m",
            backend_unit="m",
            diagnostic_reference=1.0 * scp.ur.m,
        )
    )
    result = (
        scp.Optimize(
            model=model, params=params, bounds_mode="native", native_restart=True
        )
        .fit(data)
        .result
    )

    assert result.diagnostics["restart_status"] == "no_candidate"
    assert result.fitted_parameters["p"] == 0.0
    assert result.rss == pytest.approx(144.2)


def test_native_restart_preserves_user_numpy_errors_in_selection():
    def curve(x, p=0.0):
        if p > 0.1:
            return np.exp(1000.0) * x
        return p**2 * x

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(4 * coord.data + 1.0, coordset=[coord])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(0.0, min=-5, max=5))
    optimize = scp.Optimize(
        model=model, params=params, bounds_mode="native", native_restart=True
    )

    with np.errstate(over="raise"), pytest.raises(FloatingPointError, match="overflow"):
        optimize.fit(data)


def test_native_restart_skips_nonfinite_common_sum_in_strict_numpy_mode():
    def curve(x, p=0.0):
        if p > 0.1:
            return np.full_like(x, 1e308)
        return p**2 * x

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(4 * coord.data + 1.0, coordset=[coord])
    fit = scp.Optimize(
        script="""COMMON:
$ p: 0, -5, 5
MODEL: first
shape: customline
> p: p
MODEL: second
shape: customline
> p: p
""",
        usermodels={"customline": curve},
        amplitude_mode="area",
        bounds_mode="native",
        native_restart=True,
    )

    with np.errstate(over="raise"):
        result = fit.fit(data).result

    assert result.diagnostics["restart_status"] == "accepted"
    assert result.diagnostics["success"]
    assert result.rss == pytest.approx(21.0)


def test_native_restart_rejects_nonfinite_parameters_before_calling_the_model():
    def curve(x, p=0.0):
        assert np.isfinite(p)
        scaled = p / 1e160
        return np.full_like(x, 1e150 * (1 + scaled if scaled > 0.01 else 2.0))

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(coord.data, coordset=[coord])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(0.0, min=-1e160, max=1e160))
    result = (
        scp.Optimize(
            model=model,
            params=params,
            bounds_mode="native",
            native_restart=True,
            max_fun_calls=50,
        )
        .fit(data)
        .result
    )

    assert result.diagnostics["restart_status"] == "discarded"
    assert result.diagnostics["termination_policy"] == "zero_initial_jacobian"
    assert result.fitted_parameters["p"] == 0.0
    assert result.rss == pytest.approx(8.4e301)


@pytest.mark.parametrize("frontend", ["python", "common"])
@pytest.mark.parametrize("expression", ["q*q", "q**2"])
def test_native_restart_skips_unrepresentable_linked_parameters(frontend, expression):
    def curve(x, p=0.0):
        assert np.isfinite(p)
        return np.zeros_like(x)

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(4 * coord.data + 1.0, coordset=[coord])
    if frontend == "python":
        model = scp.Model(curve)
        params = model.make_params(p=scp.Parameter(expr=expression))
        params.add("q", value=0.0, min=-1e160, max=1e160)
        options = {"model": model, "params": params}
    else:
        options = {
            "script": f"""COMMON:
$ q: 0, -1e160, 1e160
MODEL: first
shape: customline
> p: {expression}
""",
            "usermodels": {"customline": curve},
            "amplitude_mode": "area",
        }
    result = (
        scp.Optimize(bounds_mode="native", native_restart=True, **options)
        .fit(data)
        .result
    )

    assert result.diagnostics["restart_status"] == "no_candidate"
    assert result.diagnostics["termination_policy"] == "zero_initial_jacobian"
    assert result.rss == pytest.approx(144.2)


@pytest.mark.parametrize("frontend", ["python", "common", "common_legacy"])
def test_native_restart_checks_linked_values_before_resolving_dependents(frontend):
    def curve(x, p=1.0):
        assert np.isfinite(p)
        return np.zeros_like(x)

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(4 * coord.data + 1.0, coordset=[coord])
    if frontend == "python":
        model = scp.Model(curve)
        params = model.make_params(p=scp.Parameter(expr="(1/a)**(-0.5)"))
        params.add("a", expr="1+q*q")
        params.add("q", value=0.0, min=-1e160, max=1e160)
        options = {"model": model, "params": params}
    else:
        expression = (
            "1/(1/a)+sin(q)" if frontend == "common_legacy" else "(1/a)**(-0.5)"
        )
        options = {
            "script": f"""COMMON:
$ q: 0, -1e160, 1e160
> a: 1+q*q
MODEL: first
shape: customline
> p: {expression}
""",
            "usermodels": {"customline": curve},
            "amplitude_mode": "area",
        }
    result = (
        scp.Optimize(bounds_mode="native", native_restart=True, **options)
        .fit(data)
        .result
    )

    assert result.diagnostics["restart_status"] == "no_candidate"
    assert result.diagnostics["termination_policy"] == "zero_initial_jacobian"
    assert result.rss == pytest.approx(144.2)


def test_native_restart_does_not_hide_a_linked_expression_domain_error():
    def curve(x, p=0.0):
        return np.zeros_like(x)

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(4 * coord.data + 1.0, coordset=[coord])
    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(expr="1/(q-0.5)"))
    params.add("q", value=0.0, min=-5, max=5)

    with pytest.raises(ZeroDivisionError):
        scp.Optimize(
            model=model, params=params, bounds_mode="native", native_restart=True
        ).fit(data)


@pytest.mark.parametrize("expression", ["1/(sin(q)-sin(0.5))", "log(0.1-q)+sin(q)"])
def test_native_restart_preserves_strict_numpy_domains_in_common(expression):
    def curve(x, p=0.0):
        return np.zeros_like(x)

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(4 * coord.data + 1.0, coordset=[coord])
    fit = scp.Optimize(
        script=f"""COMMON:
$ q: 0, -5, 5
MODEL: first
shape: customline
> p: {expression}
""",
        usermodels={"customline": curve},
        amplitude_mode="area",
        bounds_mode="native",
        native_restart=True,
    )

    with (
        np.errstate(divide="raise", invalid="raise"),
        pytest.raises(FloatingPointError),
    ):
        fit.fit(data)


def test_native_restart_does_not_change_a_nested_fit_inside_the_model():
    def inner_curve(x, p=0.0):
        return np.full_like(x, p)

    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    data = scp.NDDataset(4 * coord.data + 1.0, coordset=[coord])
    inner_model = scp.Model(inner_curve)
    inner_params = inner_model.make_params(p=scp.Parameter(expr="1/(1+q*q)"))
    inner_params.add("q", value=1e160, min=0.0, max=2e160)
    inner = scp.Optimize(
        model=inner_model, params=inner_params, bounds_mode="native", max_fun_calls=1
    )
    inner_rss = []

    def curve(x, p=0.0):
        if p == 0.5:
            inner.fit(data)
            inner_rss.append(inner.result.rss)
        return p**2 * x

    model = scp.Model(curve)
    params = model.make_params(p=scp.Parameter(0.0, min=-5, max=5))
    result = (
        scp.Optimize(
            model=model, params=params, bounds_mode="native", native_restart=True
        )
        .fit(data)
        .result
    )

    assert inner_rss
    np.testing.assert_allclose(inner_rss, np.full(len(inner_rss), 144.2))
    assert result.diagnostics["restart_status"] == "accepted"


@pytest.mark.parametrize("stage", ["candidate", "jacobian"])
@pytest.mark.parametrize("frontend", ["python", "common", "typed"])
def test_native_restart_does_not_hide_an_error_from_a_nested_fit(stage, frontend):
    coord = scp.Coord.linspace(-1, 1, 21, rounding=False)
    if frontend == "typed":
        coord.units = "s"
    data = scp.NDDataset(
        4 * coord.data + 1.0,
        coordset=[coord],
        units="V" if frontend == "typed" else None,
    )

    def inner_curve(x, p=0.0):
        return np.full_like(x, np.nan)

    inner_model = scp.Model(inner_curve)
    inner = scp.Optimize(
        model=inner_model, params=inner_model.make_params(), bounds_mode="native"
    )

    def curve(x, p=0.0):
        if (stage == "candidate" and p == 0.5) or (
            stage == "jacobian" and 0.5 < p < 0.51
        ):
            inner.fit(data)
        return p**2 * x

    if frontend == "common":
        options = {
            "script": """COMMON:
$ p: 0, -5, 5
MODEL: first
shape: customline
> p: p
""",
            "usermodels": {"customline": curve},
            "amplitude_mode": "area",
        }
    elif frontend == "typed":
        model = scp.Model(
            curve, input_units={"x": "s", "p": "dimensionless"}, output_unit="V"
        )
        options = {
            "model": model,
            "params": model.make_params(
                p=scp.Parameter(
                    0.0,
                    min=-5,
                    max=5,
                    unit="dimensionless",
                    backend_unit="dimensionless",
                    diagnostic_reference=1.0 * scp.ur.dimensionless,
                )
            ),
        }
    else:
        model = scp.Model(curve)
        options = {
            "model": model,
            "params": model.make_params(p=scp.Parameter(0.0, min=-5, max=5)),
        }
    fit = scp.Optimize(bounds_mode="native", native_restart=True, **options)

    with pytest.raises(ValueError, match="Model functions must return a finite"):
        fit.fit(data)
