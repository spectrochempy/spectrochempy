"""Independent references for private declared/backend unit transport."""

import pickle
from copy import deepcopy
from dataclasses import FrozenInstanceError
from dataclasses import replace

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._callable_units import _bind_callable_units
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._parameter_coordinates import (
    _ParameterCoordinates,
)
from spectrochempy.analysis.curvefitting._parameter_units import _bind_parameter_units
from spectrochempy.analysis.curvefitting._prepared_parameter import _ParameterLayout
from spectrochempy.analysis.curvefitting._prepared_parameter import _PreparedParameter
from spectrochempy.analysis.curvefitting._stationarity import _bound_neighborhood
from spectrochempy.core.units import ur

TAU = ("components", "signal", "tau")
AMPL = ("components", "signal", "ampl")
FIXED = ("common", "offset")


def records():
    return [
        _PreparedParameter(TAU, "tau_signal", 400.0, (100.0, 2000.0), unit="ms"),
        _PreparedParameter(FIXED, "offset", 25.0, (0.0, 100.0), True, "percent"),
        _PreparedParameter(AMPL, "ampl_signal", 50.0, (1.0, None), unit="percent"),
    ]


def binding(parameters=None):
    return _bind_parameter_units(
        records() if parameters is None else parameters,
        {TAU: "s", FIXED: "dimensionless", AMPL: "dimensionless"},
    )


def test_configuration_order_bounds_metadata_and_ownership():
    original = records()
    supplied = {TAU: "s", FIXED: "dimensionless", AMPL: "dimensionless"}
    bound = _bind_parameter_units(original, supplied)
    supplied[TAU] = "kg"
    original[0] = replace(original[0], value=123)
    assert bound.declared_layout.free_names == ("tau_signal", "ampl_signal")
    assert bound.declared_layout.free_values == (400, 50)
    assert bound.backend_layout.free_values == (0.4, 0.5)
    assert bound.backend_layout.free_bounds == ((0.1, 2), (0.01, None))
    assert bound.backend_layout.free_units == (ur.s, ur.dimensionless)
    assert bound.backend_layout.parameters[1].value == 0.25
    assert bound.backend_layout.parameters[1].fixed
    assert bound.declared_layout.free_scales == (1, 1)
    assert bound.backend_layout.free_scales == (1, 1)
    with pytest.raises(FrozenInstanceError):
        bound.backend_layout = None
    independent_bindings = (deepcopy(bound), pickle.loads(pickle.dumps(bound)))  # noqa: S301
    for independent in independent_bindings:
        x = np.array([750.0, 80.0])
        y = independent.to_backend(x)
        np.testing.assert_allclose(y, [0.75, 0.8])
        y[:] = -1
        np.testing.assert_array_equal(x, [750, 80])
        np.testing.assert_array_equal(bound.backend_layout.free_values, [0.4, 0.5])
    np.testing.assert_allclose(bound.to_declared([0.75, 0.8]), [750, 80])


def test_native_endpoints_and_log_reference_conversion():
    bound = binding()
    np.testing.assert_array_equal(bound.to_declared([0.1, 0.01]), [100, 1])
    assert bound.backend_references((1000, None)) == (1, None)
    numerical = _ParameterCoordinates(
        _ParameterLayout(bound.backend_layout.parameters, (2.0, 0.5)),
        ("log", "lin"),
        bound.backend_references((1000, None)),
    )
    expected = [np.log(0.4) / 2, 1]
    np.testing.assert_allclose(numerical.initial, expected)
    z = numerical.to_solver(bound.to_backend([600, 75]))
    np.testing.assert_allclose(bound.to_declared(numerical.to_physical(z)), [600, 75])
    jr_backend = np.array([[1.0, -3.0], [2.0, 5.0]])
    covariance = np.array([[0.04, -0.003], [-0.003, 0.01]])
    derivative = np.array([1.2, 0.5])
    jr_solver = jr_backend * derivative
    covariance_solver = covariance / derivative[:, None] / derivative[None, :]
    expected_j = jr_backend * [0.001, 0.01]
    inverse = np.array([1000.0, 100.0])
    expected_c = covariance * inverse[:, None] * inverse[None, :]
    np.testing.assert_allclose(
        bound.declared_jacobian(numerical.physical_jacobian(jr_solver, z)), expected_j
    )
    np.testing.assert_allclose(
        bound.declared_covariance(numerical.physical_covariance(covariance_solver, z)),
        expected_c,
    )
    np.testing.assert_array_equal(covariance, [[0.04, -0.003], [-0.003, 0.01]])


@pytest.mark.parametrize("unit", [None, "degC", "dB", "kg", 1 * ur.ms])
def test_unknown_affine_logarithmic_incompatible_or_quantity_units_refused(unit):
    with pytest.raises(ValueError):
        binding(
            [replace(p, unit=unit) if p.identifier == TAU else p for p in records()]
        )


@pytest.mark.parametrize(
    "units", [{}, {TAU: "s"}, {TAU: "s", FIXED: "1", AMPL: "1", ("other",): "1"}]
)
def test_backend_units_require_complete_canonical_identities(units):
    with pytest.raises(ValueError, match="every canonical identifier"):
        _bind_parameter_units(records(), units)


@pytest.mark.parametrize(
    "value", [True, np.nan, np.inf, 1j, [4.0], 2**60, np.int64(-(2**63))]
)
def test_invalid_initial_scalar_values_refused(value):
    with pytest.raises(ValueError):
        binding(
            [replace(p, value=value) if p.identifier == TAU else p for p in records()]
        )


@pytest.mark.parametrize(
    "bounds", [(2000, 100), (400, 400), (500, None), (None, 300), (0, np.inf)]
)
def test_invalid_or_nonfinite_declared_bounds_refused(bounds):
    with pytest.raises(ValueError):
        binding(
            [replace(p, bounds=bounds) if p.identifier == TAU else p for p in records()]
        )


@pytest.mark.parametrize(
    "value",
    [
        [1.0],
        [True, False],
        [np.nan, 1],
        [1j, 2],
        [2**60, 1],
        np.ma.array([1, 2]),
        scp.NDDataset([1, 2]),
    ],
)
def test_trial_vector_gates_and_unchanged_next_call(value):
    bound = binding()
    for method in (bound.to_backend, bound.to_declared):
        with pytest.raises(ValueError):
            method(value)
    np.testing.assert_allclose(bound.to_backend([400, 50]), [0.4, 0.5])


@pytest.mark.parametrize(
    "references", [(1,), (0, None), (-1, None), (True, None), (np.inf, None)]
)
def test_invalid_log_references_refused(references):
    with pytest.raises(ValueError):
        binding().backend_references(references)


@pytest.mark.parametrize(
    "matrix",
    [
        np.ones((2, 3)),
        np.array([[np.inf, 1], [1, 2]]),
        np.full((2, 2), 2**60),
        np.ma.ones((2, 2)),
    ],
)
def test_matrix_shape_precision_and_finitude_gates(matrix):
    bound = binding()
    for method in (bound.declared_jacobian, bound.declared_covariance):
        with pytest.raises(ValueError):
            method(matrix)


def test_nonzero_underflow_overflow_and_empty_free_layout_refused():
    tiny = _PreparedParameter(TAU, "tau", 1e-300, unit="ms")
    with pytest.raises(ValueError):
        _bind_parameter_units([tiny], {TAU: "ys"}).to_declared([np.nextafter(0.0, 1.0)])
    bound = binding()
    with pytest.raises(ValueError):
        bound.to_declared([1e308, 1])
    with pytest.raises(ValueError):
        bound.declared_covariance(np.diag([1e308, 1]))
    with pytest.raises(ValueError):
        bound.to_backend([np.nextafter(0.0, 1.0), 50])
    with pytest.raises(ValueError):
        _bind_parameter_units([replace(tiny, fixed=True)], {TAU: "s"})


def line(time, slope=1.0, intercept=0.5):
    return slope * time + intercept


@pytest.mark.parametrize("logarithmic", [False, True])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize(
    "slope_unit,intercept_unit", [("1/s", "dimensionless"), ("1/ms", "percent")]
)
def test_fit_and_analytical_covariance_under_configuration_unit_changes(
    monkeypatch, descending, slope_unit, intercept_unit, logarithmic
):
    ids = [("components", "signal", name) for name in ("slope", "intercept")]
    slope_scale = float((1 * ur("1/s")).to(slope_unit).magnitude)
    intercept_scale = float((1 * ur.dimensionless).to(intercept_unit).magnitude)
    declarations = [
        _PreparedParameter(
            ids[0],
            "slope_signal",
            slope_scale,
            (0.1 * slope_scale, 5 * slope_scale),
            unit=slope_unit,
        ),
        _PreparedParameter(
            ids[1], "intercept_signal", 0.2 * intercept_scale, unit=intercept_unit
        ),
    ]
    bound = _bind_parameter_units(
        declarations, dict(zip(ids, ["1/s", "dimensionless"], strict=True))
    )
    if logarithmic:
        import spectrochempy.analysis.curvefitting.optimize as module

        original = module._optimize
        reference = dict(
            zip(
                bound.backend_layout.free_names,
                bound.backend_references((slope_scale, None)),
                strict=True,
            )
        )

        def run(*args, **kwargs):
            plan = kwargs["parameter_plan"]
            free = tuple(p for p in plan.parameters if not p.fixed)
            coordinates = _ParameterCoordinates(
                _ParameterLayout(
                    plan.parameters,
                    tuple(2 if p.name.startswith("slope") else 0.5 for p in free),
                ),
                tuple("log" if p.name.startswith("slope") else "lin" for p in free),
                tuple(reference[p.name] for p in free),
            )
            return original(*args, **kwargs, parameter_coordinates=coordinates)

        monkeypatch.setattr(module, "_optimize", run)
    callback = _bind_callable_units(
        line,
        input_units={"time": "s", "slope": "1/s", "intercept": "dimensionless"},
        output_unit="dimensionless",
        coordinate_unit="ms",
        observation_unit="percent",
        parameter_units={"slope": "1/s", "intercept": "dimensionless"},
    )
    x = np.array([0, 100, 300, 600, 1000, 1500], dtype=float)
    if descending:
        x = x[::-1]
    mask = np.array([False, True, False, False, False, False])
    y = 100 * (2 * x / 1000 + 0.5) + np.array([0.3, -0.2, 0.1, -0.4, 0.2, -0.1])
    ds = scp.NDDataset(
        y, coordset=[scp.Coord(x, units="ms")], units="percent", mask=mask
    )
    parameters = {
        p.identifier[-1]: _ParamSpec(p.identifier[-1], p.value, bounds=p.bounds)
        for p in bound.backend_layout.parameters
    }
    options = {"label": "signal", "bounds_mode": "native", "method": "least_squares"}
    opt = scp.Optimize._from_callable(callback, parameters, **options).fit(ds)
    free_names = tuple(name for name in sorted(opt.fp) if not opt.fp.fixed[name])
    indices = [free_names.index(name) for name in bound.backend_layout.free_names]
    values = np.array([opt.fp[name] for name in bound.backend_layout.free_names])
    declared = bound.to_declared(values)
    design = np.column_stack([0.1 * x[~mask], np.full((~mask).sum(), 100)])
    expected = np.linalg.lstsq(design, y[~mask], rcond=None)[0]
    np.testing.assert_allclose(
        declared, expected * [slope_scale, intercept_scale], rtol=1e-6
    )
    residual = y[~mask] - opt.result.fitted.data.ravel()[~mask]
    covariance = (
        np.linalg.inv(design.T @ design) * (residual @ residual) / ((~mask).sum() - 2)
    )
    scales = np.array([slope_scale, intercept_scale])
    expected_cov = covariance * scales[:, None] * scales[None, :]
    actual_cov = bound.declared_covariance(
        opt.result.covariance[np.ix_(indices, indices)]
    )
    np.testing.assert_allclose(actual_cov, expected_cov, rtol=2e-5)
    np.testing.assert_allclose(
        np.sqrt(np.diag(actual_cov)), opt.result.stderr[indices] * scales, rtol=2e-5
    )
    np.testing.assert_allclose(bound.declared_jacobian(design), design / scales)
    assert opt.result.diagnostics["physical_stationarity_status"] == "satisfied"
    assert declarations[0].value == slope_scale
    second = scp.Optimize._from_callable(callback, parameters, **options).fit(ds)
    np.testing.assert_array_equal(second.result.covariance, opt.result.covariance)
    np.testing.assert_array_equal(ds.mask, mask)


def test_backend_unit_choice_is_not_a_stationarity_policy():
    lower, upper = np.array([0.0]), np.array([np.inf])
    seconds = _bound_neighborhood(np.array([1e-8]), lower, upper)[0]
    milliseconds = _bound_neighborhood(np.array([1e-5]), lower, upper)[0]
    assert bool(seconds[0]) and not bool(milliseconds[0])


@pytest.mark.parametrize(
    "mutation", ["duplicate_name", "duplicate_identifier", "fixed_flag", "fixed_bounds"]
)
def test_layout_configuration_is_refused_before_any_fit(mutation):
    parameters = records()
    if mutation == "duplicate_name":
        parameters[2] = replace(parameters[2], name=parameters[0].name)
    elif mutation == "duplicate_identifier":
        parameters.append(parameters[0])
    elif mutation == "fixed_flag":
        parameters[0] = replace(parameters[0], fixed="no")
    else:
        parameters[1] = replace(parameters[1], value=200)
    with pytest.raises(ValueError):
        binding(parameters)


def test_covariance_exclusions_remain_with_the_existing_backend():
    slope = ("components", "signal", "slope")
    intercept = ("components", "signal", "intercept")
    bound = _bind_parameter_units(
        [
            _PreparedParameter(slope, "slope_signal", 0.001, unit="1/ms"),
            _PreparedParameter(intercept, "intercept_signal", 25, unit="percent"),
        ],
        {slope: "1/s", intercept: "dimensionless"},
    )
    callback = _bind_callable_units(
        line,
        input_units={"time": "s", "slope": "1/s", "intercept": "dimensionless"},
        parameter_units={"slope": "1/s", "intercept": "dimensionless"},
        coordinate_unit="s",
        output_unit="dimensionless",
        observation_unit="dimensionless",
    )
    ds = scp.NDDataset(
        [2.6, 2.61, 2.58, 2.62],
        coordset=[scp.Coord([1.0, 1.0, 1.0, 1.0], units="s")],
        units="dimensionless",
    )
    parameters = {
        p.identifier[-1]: _ParamSpec(p.identifier[-1], p.value, bounds=p.bounds)
        for p in bound.backend_layout.parameters
    }
    result = (
        scp.Optimize._from_callable(
            callback,
            parameters,
            label="signal",
            bounds_mode="native",
            method="least_squares",
        )
        .fit(ds)
        .result
    )
    assert result.covariance is None
    assert result.stderr is None
    assert result.diagnostics["covariance_reason"] == "rank_deficient"


def test_backend_trials_return_to_m4b_link_units_before_callable_evaluation():
    from spectrochempy.analysis.curvefitting._callable_spec import _callable_models_spec
    from spectrochempy.analysis.curvefitting._unit_parameter_plan import (
        _compile_unit_parameter_plan,
    )

    def decay(time, ampl, tau):
        return ampl * np.exp(-time / tau)

    callback = _bind_callable_units(
        decay,
        input_units={"time": "s", "ampl": "dimensionless", "tau": "s"},
        parameter_units={"ampl": "dimensionless", "tau": "s"},
        output_unit="dimensionless",
        coordinate_unit="ms",
        observation_unit="percent",
    )
    spec, _ = _callable_models_spec(
        {"signal": callback},
        {
            "signal": {
                "ampl": _ParamSpec("ampl", vary=False, reference="strength"),
                "tau": _ParamSpec("tau", vary=False, reference="duration"),
            }
        },
        common_params={
            "duration": _ParamSpec("duration", 600, bounds=(100, 2000)),
            "strength": _ParamSpec("strength", 50, bounds=(1, 100)),
        },
    )
    duration, strength = ("common", "duration"), ("common", "strength")
    units = {
        duration: "ms",
        strength: "percent",
        ("components", "signal", "ampl"): "dimensionless",
        ("components", "signal", "tau"): "s",
    }
    plan = _compile_unit_parameter_plan(spec, units)
    bound = _bind_parameter_units(
        [
            replace(p, unit=units[p.identifier])
            for p in plan.plan.parameters
            if p.identifier[0] == "common"
        ],
        {duration: "s", strength: "dimensionless"},
    )
    x = np.array([0, 100, 500, 1400], dtype=float)

    def evaluate(values):
        trial = deepcopy(spec)
        for p, value in zip(
            bound.declared_layout.free_parameters,
            bound.to_declared(values),
            strict=True,
        ):
            trial.common_params[p.identifier[-1]].value = value
        prepared = plan.resolve(trial).components[0].params
        return callback(x, prepared["ampl"].value, prepared["tau"].value)

    values = bound.to_backend(bound.declared_layout.free_values)
    np.testing.assert_allclose(evaluate(values), 50 * np.exp(-x / 600))
    jacobian = []
    for index in range(2):
        delta = np.zeros(2)
        delta[index] = 1e-5
        jacobian.append((evaluate(values + delta) - evaluate(values - delta)) / 2e-5)
    expected = np.column_stack([50 * np.exp(-x / 600) * x / 600**2, np.exp(-x / 600)])
    np.testing.assert_allclose(
        bound.declared_jacobian(np.array(jacobian).T), expected, rtol=2e-8, atol=1e-10
    )
    assert spec.common_params["duration"].value == 600
    assert spec.components[0].params["tau"].reference == "duration"


@pytest.mark.parametrize("fixed", [False, True])
def test_converted_bounds_must_remain_distinct_even_for_fixed_records(fixed):
    low, high = 1.9999999999999996, 1.9999999999999998
    parameters = [
        _PreparedParameter(TAU, "duration", low, (low, high), fixed, "ms"),
        _PreparedParameter(AMPL, "strength", 0.5, unit="dimensionless"),
    ]
    with pytest.raises(ValueError, match="collapse"):
        _bind_parameter_units(parameters, {TAU: "s", AMPL: "dimensionless"})


@pytest.mark.parametrize("fixed", [False, True])
def test_distinct_value_and_endpoint_cannot_collapse_after_unit_conversion(fixed):
    low, value = 1.9999999999999996, 1.9999999999999998
    parameters = [
        _PreparedParameter(TAU, "duration", value, (low, 3.0), fixed, "ms"),
        _PreparedParameter(AMPL, "strength", 0.5, unit="dimensionless"),
    ]
    with pytest.raises(ValueError, match="anchors collapse"):
        _bind_parameter_units(parameters, {TAU: "s", AMPL: "dimensionless"})


@pytest.mark.parametrize("value", [2**53 + 1, True, np.uint64(2**64 - 1), 1 * ur.ms])
def test_original_scalars_in_mixed_sequences_are_validated_before_coercion(value):
    bound = binding()
    for vector in ([value, 0.5], (value, 0.5)):
        for method in (bound.to_backend, bound.to_declared):
            with pytest.raises(ValueError):
                method(vector)
    for matrix in ([[value, 0.5], [0.5, 1.0]], ((value, 0.5), (0.5, 1.0))):
        for method in (bound.declared_jacobian, bound.declared_covariance):
            with pytest.raises(ValueError):
                method(matrix)
    np.testing.assert_allclose(bound.to_backend([400, 50.0]), [0.4, 0.5])


def test_safe_mixed_integer_float_sequences_retain_the_scalar_boundary():
    bound = binding()
    values = [2**53, 0.5]
    np.testing.assert_allclose(bound.to_backend(values), np.array(values) / [1000, 100])
    np.testing.assert_allclose(
        bound.declared_jacobian([[2, 0.5], [0, 1.0]]), [[0.002, 0.005], [0, 0.01]]
    )


def test_numeric_array_transport_keeps_strides_and_readonly_inputs_intact():
    bound = binding()
    original = np.arange(16.0).reshape(4, 4)
    matrix = original[:, ::2]
    matrix.setflags(write=False)
    before = original.copy()
    converted = bound.declared_jacobian(matrix)
    np.testing.assert_allclose(converted, matrix * [0.001, 0.01])
    converted[:] = -1
    np.testing.assert_array_equal(original, before)
    vector = np.array([400.0, 50.0])
    vector.setflags(write=False)
    bound.to_backend(vector)[:] = -1
    np.testing.assert_array_equal(vector, [400, 50])
