"""Private unit binding qualification, without changing public estimator entry."""

import inspect
import math
import pickle
from copy import deepcopy
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._callable_spec import _callable_models_spec
from spectrochempy.analysis.curvefitting._callable_units import _bind_callable_units
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._unit_parameter_plan import (
    _compile_unit_parameter_plan,
)
from spectrochempy.core.units import ur


def decay(time, ampl=0.5, tau=0.5):
    if tau <= 0:
        raise ValueError("decay requires positive tau")
    return ampl * np.exp(-time / tau)


def binding(function=decay, **overrides):
    options = {
        "input_units": {"time": "s", "ampl": "dimensionless", "tau": "s"},
        "output_unit": "dimensionless",
        "parameter_units": {"ampl": "percent", "tau": "ms"},
        "coordinate_unit": "ms",
        "observation_unit": "percent",
    }
    options.update(overrides)
    return _bind_callable_units(function, **options)


def test_values_defaults_and_independent_derivative_factors():
    bound = binding()
    x = np.array([0.0, 500.0, 1000.0])
    expected = 50 * np.exp(-x / 500)
    np.testing.assert_allclose(bound(x), expected, rtol=1e-14)
    assert inspect.signature(bound).parameters["ampl"].default == 50
    assert inspect.signature(bound).parameters["tau"].default == 500
    for index, name, expected_derivative in [
        (0, "ampl", np.exp(-x / 500)),
        (1, "tau", 50 * np.exp(-x / 500) * x / 500**2),
    ]:
        plus, minus = [50.0, 500.0], [50.0, 500.0]
        h = 0.001
        plus[index] += h
        minus[index] -= h
        observed = (bound(x, *plus) - bound(x, *minus)) / (2 * h)
        np.testing.assert_allclose(
            observed, expected_derivative, rtol=1e-8, atol=1e-9, err_msg=name
        )
    h = 0.001
    np.testing.assert_allclose(
        (bound(x + h) - bound(x - h)) / (2 * h), -expected / 500, rtol=1e-8
    )
    assert np.array_equal(x, [0, 500, 1000])


def test_metadata_arrays_copies_and_pickle_are_owned():
    inputs = {"time": "s", "ampl": "dimensionless", "tau": "s"}
    parameters = {"ampl": "percent", "tau": "ms"}
    bound = binding(input_units=inputs, parameter_units=parameters)
    inputs["time"] = "kg"
    parameters["tau"] = "m"
    x = np.array([0.0, 1000.0])
    for copied in [bound, deepcopy(bound), pickle.loads(pickle.dumps(bound))]:  # noqa: S301
        np.testing.assert_allclose(copied(x, 50, 500), [50, 50 * math.exp(-2)])
        assert not np.shares_memory(copied(x), x)
    with pytest.raises(FrozenInstanceError):
        bound.output_factor = 1


def test_function_can_modify_its_owned_vector_but_cannot_resize_the_grid():
    def mutate(time, ampl=1):
        time[:] = ampl
        return time

    bound = _bind_callable_units(
        mutate,
        input_units={"time": "s", "ampl": "dimensionless"},
        parameter_units={"ampl": "dimensionless"},
        output_unit="dimensionless",
        coordinate_unit="s",
        observation_unit="dimensionless",
    )
    x = np.arange(4, dtype=float)
    result = bound(x, 2)
    np.testing.assert_array_equal(x, np.arange(4))
    np.testing.assert_array_equal(result, [2, 2, 2, 2])

    def resize(time, ampl=1):
        time.resize(2, refcheck=False)
        return time

    changed = _bind_callable_units(
        resize,
        input_units={"time": "s", "ampl": "dimensionless"},
        parameter_units={"ampl": "dimensionless"},
        output_unit="dimensionless",
        coordinate_unit="s",
        observation_unit="dimensionless",
    )
    with pytest.raises(ValueError, match="preserve"):
        changed(x)
    np.testing.assert_array_equal(x, np.arange(4))


@pytest.mark.parametrize("bad", [None, True, object(), 1 * ur.s])
def test_invalid_unit_declaration_is_not_inferred(bad):
    with pytest.raises((ValueError, TypeError)):
        binding(coordinate_unit=bad)


@pytest.mark.parametrize(
    "field,value",
    [
        ("coordinate_unit", "kg"),
        ("observation_unit", "s"),
        ("output_unit", "s"),
        ("coordinate_unit", "degC"),
        ("coordinate_unit", "dB"),
        ("input_units", {"time": "s", "ampl": "dimensionless"}),
        (
            "input_units",
            {"time": "s", "ampl": "dimensionless", "tau": "s", "extra": "s"},
        ),
        ("parameter_units", {"ampl": "percent"}),
    ],
)
def test_incompatible_partial_and_nonmultiplicative_contracts(field, value):
    with pytest.raises(ValueError):
        binding(**{field: value})


def test_foreign_registry_and_contextual_dimension_change_are_refused():
    import pint

    with pytest.raises(ValueError, match="registry"):
        binding(coordinate_unit=pint.UnitRegistry().ms)
    with ur.context("spectroscopy"):
        assert ur.Quantity(1, "Hz").to("m").magnitude > 0
        with pytest.raises(ValueError, match="dimensions"):
            binding(
                coordinate_unit="Hz",
                input_units={"time": "m", "ampl": "dimensionless", "tau": "s"},
            )


@pytest.mark.parametrize(
    "bad",
    [
        np.array([np.nan]),
        np.array([np.inf]),
        np.array([1j]),
        np.array([True]),
        np.array([[1.0]]),
        np.array([]),
        np.ma.array([1.0], mask=[True]),
        scp.Coord([1.0], units="ms"),
        np.array([np.iinfo(np.int64).min]),
        np.array([2**53 + 1]),
    ],
)
def test_invalid_coordinate_vectors_are_refused(bad):
    with pytest.raises(ValueError):
        binding()(bad)


@pytest.mark.parametrize(
    "bad",
    [
        True,
        np.array(2.0),
        float("nan"),
        float("inf"),
        1j,
        np.int64(-(2**63)),
        2**53 + 1,
    ],
)
def test_invalid_parameters_are_refused(bad):
    with pytest.raises(ValueError):
        binding()(np.array([0.0, 1.0]), bad, 500)


def test_domain_and_conversion_range_errors_do_not_modify_the_input():
    x = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="positive"):
        binding()(x, 50, -1)
    with pytest.raises(ValueError, match="range"):
        binding()(np.array([1e-323]), 50, 500)
    huge = binding(coordinate_unit="Ys")
    with pytest.raises(ValueError, match="range"):
        huge(np.array([1e308]), 50, 500)
    np.testing.assert_array_equal(x, [1, 2])
    assert binding()(x, 50, 500).shape == x.shape


@pytest.mark.parametrize(
    "function", [lambda x, **kw: x, lambda x, *p: x, lambda x, *, a=1: x]
)
def test_variadic_and_keyword_only_contracts_are_refused(function):
    with pytest.raises(ValueError, match="positional"):
        binding(function)


def test_axis_name_positional_only_and_keyword_calls_use_the_same_contract():
    def personal(axis, /, tau=1):
        return np.exp(-axis / tau)

    bound = _bind_callable_units(
        personal,
        input_units={"axis": "s", "tau": "s"},
        parameter_units={"tau": "ms"},
        coordinate_unit="ms",
        output_unit="dimensionless",
        observation_unit="percent",
    )
    np.testing.assert_allclose(bound(np.array([1000.0]), tau=1000), [100 / math.e])
    with pytest.raises(TypeError):
        bound(axis=np.array([1000.0]))
    with pytest.raises(TypeError):
        bound()


def test_extended_precision_is_not_silently_truncated():
    if np.finfo(np.longdouble).eps >= np.finfo(float).eps:
        pytest.skip("no wider floating type on this platform")
    exact = np.longdouble(1) + np.finfo(np.longdouble).eps
    with pytest.raises(ValueError, match="precision"):
        binding()(np.array([exact], dtype=np.longdouble))
    with pytest.raises(ValueError, match="precision"):
        binding()(np.array([1.0]), exact, 500)


def test_m4b_linked_parameter_values_feed_the_existing_canonical_binding():
    bound = binding()
    spec, _ = _callable_models_spec(
        {"signal": bound},
        {
            "signal": {
                "ampl": _ParamSpec("ampl", vary=False, reference="ampl"),
                "tau": _ParamSpec("tau", vary=False, reference="duration"),
            }
        },
        common_params={
            "ampl": _ParamSpec("ampl", 0.5),
            "duration": _ParamSpec("duration", 0.5),
        },
    )
    units = {
        ("common", "ampl"): "dimensionless",
        ("common", "duration"): "s",
        ("components", "signal", "ampl"): "percent",
        ("components", "signal", "tau"): "ms",
    }
    plan = _compile_unit_parameter_plan(spec, units)
    x = np.array([0.0, 1000.0])

    def evaluate(current):
        parameters = plan.resolve(current).components[0].params
        return bound(x, parameters["ampl"].value, parameters["tau"].value)

    np.testing.assert_allclose(evaluate(spec), 50 * np.exp(-x / 500))
    trial = deepcopy(spec)
    trial.common_params["duration"].value = 1
    np.testing.assert_allclose(evaluate(trial), 50 * np.exp(-x / 1000))
    assert spec.common_params["duration"].value == 0.5
    plus, minus = deepcopy(spec), deepcopy(spec)
    plus.common_params["duration"].value += 1e-5
    minus.common_params["duration"].value -= 1e-5
    derivative = (evaluate(plus) - evaluate(minus)) / 2e-5
    np.testing.assert_allclose(
        derivative, 50 * np.exp(-x / 500) * (x / 1000) / 0.5**2, rtol=1e-8, atol=1e-9
    )


def straight(time, slope=1, intercept=0.5):
    return slope * time + intercept


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("container", [np.asarray, list, tuple])
def test_fit_covariance_reference_at_fixed_backend_units(descending, container):
    x = np.array([0.0, 100.0, 250.0, 600.0, 1000.0, 1400.0])
    if descending:
        x = x[::-1]
    mask = np.array([False, True, False, False, False, False])
    noise = np.array([0.3, -0.1, 0.2, -0.4, 0.1, 0.2])
    observed = 100 * (2 * x / 1000 + 0.5) + noise
    ds = scp.NDDataset(
        observed, coordset=[scp.Coord(x, units="ms")], units="percent", mask=mask
    )

    def numerical(time, slope=1, intercept=0.5):
        return container(straight(time, slope, intercept))

    bound = _bind_callable_units(
        numerical,
        input_units={"time": "s", "slope": "1/s", "intercept": "dimensionless"},
        parameter_units={"slope": "1/s", "intercept": "dimensionless"},
        coordinate_unit="ms",
        output_unit="dimensionless",
        observation_unit="percent",
    )

    def reference(time, slope=1, intercept=0.5):
        return 100 * (slope * time / 1000 + intercept)

    options = {"bounds_mode": "native", "method": "least_squares"}
    actual = scp.Optimize._from_callable(bound, **options).fit(ds)
    expected = scp.Optimize._from_callable(reference, **options).fit(ds)
    np.testing.assert_allclose(
        actual.result.fitted.data, expected.result.fitted.data, rtol=1e-8
    )
    np.testing.assert_array_equal(
        actual.result.fitted.mask, expected.result.fitted.mask
    )
    j = np.column_stack([x[~mask] * 0.1, np.full((~mask).sum(), 100.0)])
    residual = observed[~mask] - actual.result.fitted.data.ravel()[~mask]
    covariance = np.linalg.inv(j.T @ j) * np.sum(residual**2) / ((~mask).sum() - 2)
    names = tuple(name for name in sorted(actual.fp) if not actual.fp.fixed[name])
    order = [0 if name.startswith("slope") else 1 for name in names]
    np.testing.assert_allclose(
        actual.result.covariance, covariance[np.ix_(order, order)], rtol=1e-5
    )
    assert (
        actual.result.diagnostics["physical_stationarity_status"]
        == expected.result.diagnostics["physical_stationarity_status"]
    )
    assert ds.units == ur.percent
    assert ds.x.units == ur.ms
    np.testing.assert_array_equal(ds.mask, mask)


@pytest.mark.parametrize(
    "bad",
    [
        np.array([np.nan]),
        np.array([np.inf]),
        np.array([1j]),
        np.ma.array([1.0], mask=[True]),
        scp.NDDataset([1.0], units="dimensionless"),
        np.array(1.0),
        np.array([]),
        np.array([1.0, 2.0, 3.0]),
    ],
)
def test_invalid_model_results_are_not_relabeled_as_observations(bad):
    def wrong(time, ampl=0.5, tau=0.5):
        return bad

    with pytest.raises(ValueError):
        binding(wrong)(np.array([0.0, 1.0]))


def slow_milliseconds(time, ampl=50.0, tau=500.0):
    return ampl * np.exp(-time / tau)


def fast_seconds(time, ampl=0.25, tau=0.5):
    return ampl * np.exp(-2 * time / tau)


@pytest.mark.parametrize("descending", [False, True])
def test_composed_unit_contracts_explicit_shared_parameter_and_independent_fits(
    descending,
):
    slow = _bind_callable_units(
        slow_milliseconds,
        input_units={"time": "ms", "ampl": "percent", "tau": "ms"},
        output_unit="percent",
        parameter_units={"ampl": "dimensionless", "tau": "s"},
        coordinate_unit="ms",
        observation_unit="percent",
    )
    fast = _bind_callable_units(
        fast_seconds,
        input_units={"time": "s", "ampl": "dimensionless", "tau": "s"},
        output_unit="dimensionless",
        parameter_units={"ampl": "dimensionless", "tau": "s"},
        coordinate_unit="ms",
        observation_unit="percent",
    )
    shared = _ParamSpec("duration", 0.4, bounds=(0.1, 2))
    parameters = {
        label: {
            "ampl": _ParamSpec("ampl", ampl, vary=False),
            "tau": _ParamSpec("tau", vary=False, reference="duration"),
        }
        for label, ampl in [("slow", 0.5), ("fast", 0.25)]
    }
    common = {"duration": shared}
    x = np.linspace(0, 1, 41) ** 1.3 * 2000
    if descending:
        x = x[::-1]
    mask = np.zeros(x.size, dtype=bool)
    mask[[5, 20]] = True

    def reference(time, tau=0.4):
        return 50 * np.exp(-time / (1000 * tau)) + 25 * np.exp(-2 * time / (1000 * tau))

    observed = reference(x, 0.6) + 0.05 * np.sin(np.arange(x.size))
    ds = scp.NDDataset(
        observed, coordset=[scp.Coord(x, units="ms")], units="percent", mask=mask
    )
    options = {"bounds_mode": "native", "method": "least_squares"}
    actual = scp.Optimize._from_callables(
        {"slow": slow, "fast": fast}, parameters, common_params=common, **options
    ).fit(ds)
    expected = scp.Optimize._from_callable(
        reference, {"tau": _ParamSpec("tau", 0.4, bounds=(0.1, 2))}, **options
    ).fit(ds)
    np.testing.assert_allclose(
        actual.result.fitted.data, expected.result.fitted.data, rtol=1e-8
    )
    assert actual.result.covariance is not None, actual.result.diagnostics
    assert expected.result.covariance is not None, expected.result.diagnostics
    np.testing.assert_allclose(
        actual.result.covariance, expected.result.covariance, rtol=1e-5
    )
    assert actual.fp["duration"] == pytest.approx(0.6, abs=1e-3)
    assert shared.value == 0.4
    assert parameters["slow"]["tau"].reference == "duration"
    second_ds = scp.NDDataset(
        reference(x, 0.9),
        coordset=[scp.Coord(x, units="ms")],
        units="percent",
        mask=mask,
    )
    second = scp.Optimize._from_callables(
        {"slow": slow, "fast": fast}, parameters, common_params=common, **options
    ).fit(second_ds)
    assert second.fp["duration"] == pytest.approx(0.9, abs=1e-6)
    assert actual.fp["duration"] == pytest.approx(0.6, abs=1e-3)
    assert shared.value == 0.4
    assert (
        actual.result.diagnostics["physical_stationarity_status"]
        == expected.result.diagnostics["physical_stationarity_status"]
    )


def identity_binding(function):
    return _bind_callable_units(
        function,
        input_units={"time": "dimensionless"},
        parameter_units={},
        coordinate_unit="dimensionless",
        output_unit="dimensionless",
        observation_unit="dimensionless",
    )


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize(
    "bad",
    [2**53 + 1, True, np.bool_(False), np.uint64(2**64 - 1), 1 * ur.ms, scp.MASKED],
)
def test_original_mixed_coordinate_scalars_fail_before_calling_model(container, bad):
    calls = []

    def model(time):
        calls.append(time)
        return time

    bound = identity_binding(model)
    with pytest.raises(ValueError):
        bound(container([bad, 0.5]))
    assert calls == []
    np.testing.assert_array_equal(bound(container([1, 0.5])), [1, 0.5])
    assert len(calls) == 1


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize(
    "bad",
    [2**53 + 1, True, np.bool_(False), np.uint64(2**64 - 1), 1 * ur.ms, scp.MASKED],
)
def test_original_mixed_result_scalars_fail_without_mutating_the_grid(container, bad):
    def model(time):
        return container([bad, 0.5])

    coordinate = np.array([0.0, 1.0])
    with pytest.raises(ValueError):
        identity_binding(model)(coordinate)
    np.testing.assert_array_equal(coordinate, [0, 1])


@pytest.mark.parametrize("container", [list, tuple])
def test_safe_mixed_sequences_preserve_precision_and_owned_results(container):
    bound = identity_binding(lambda time: container(time))
    value = container([2**53, 0.5, -2])
    result = bound(value)
    np.testing.assert_array_equal(result, [2**53, 0.5, -2])
    result[:] = -1
    assert value == container([2**53, 0.5, -2])


def test_numeric_arrays_are_validated_as_provided_without_inferring_source_types():
    supplied = np.array([2**53 + 1, 0.5])
    supplied.setflags(write=False)
    bound = identity_binding(lambda time: time)
    result = bound(supplied)
    np.testing.assert_array_equal(result, supplied)
    assert not np.shares_memory(result, supplied)
    result[:] = 0
    assert supplied[1] == 0.5
    matrix = np.arange(20.0).reshape(10, 2)
    strided = matrix[:, 0]
    np.testing.assert_array_equal(bound(strided), strided)
    assert not np.shares_memory(bound(strided), matrix)


@pytest.mark.parametrize("dtype", [np.float16, np.float64, np.longdouble])
@pytest.mark.parametrize("boundary", ["coordinate", "result"])
def test_typed_memoryviews_preserve_numeric_dtype_validation_and_owned_results(
    dtype, boundary
):
    original = np.array([1.0, 0.5], dtype=dtype)
    original.setflags(write=False)
    view = memoryview(original)
    bound = identity_binding(lambda time: view if boundary == "result" else time)
    result = bound(view if boundary == "coordinate" else np.array([0.0, 1.0]))
    np.testing.assert_array_equal(result, [1.0, 0.5])
    result[:] = -1
    np.testing.assert_array_equal(original, [1.0, 0.5])
    assert result.dtype == np.float64


@pytest.mark.parametrize("boundary", ["coordinate", "result"])
@pytest.mark.parametrize(
    "bad", [np.array([2**53 + 1, 0], dtype=np.int64), np.array([True, False])]
)
def test_unsafe_typed_memoryviews_remain_refused(boundary, bad):
    view = memoryview(bad)
    bound = identity_binding(lambda time: view if boundary == "result" else time)
    with pytest.raises(ValueError):
        bound(view if boundary == "coordinate" else np.array([0.0, 1.0]))


@pytest.mark.parametrize("boundary", ["coordinate", "result"])
def test_memoryview_extended_precision_is_not_silently_truncated(boundary):
    if np.finfo(np.longdouble).nmant <= np.finfo(float).nmant:
        pytest.skip("Extended mantissa unavailable")
    original = np.array(
        [np.longdouble(1) + np.finfo(np.longdouble).eps, 0.5], dtype=np.longdouble
    )
    view = memoryview(original)
    bound = identity_binding(lambda time: view if boundary == "result" else time)
    with pytest.raises(ValueError, match="precision"):
        bound(view if boundary == "coordinate" else np.array([0.0, 1.0]))


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("dtype", [float, np.float16, np.float32, np.float64])
def test_float_sequences_convert_both_boundaries_and_keep_owned_arrays(
    container, dtype
):
    seen = []
    output = container([dtype(0.5), dtype(1.0)])

    def model(time, ampl=0.5, tau=0.5):
        seen.append(time.copy())
        time[:] = -1
        return output

    coordinate = container([dtype(500), dtype(1000)])
    result = binding(model)(coordinate)
    np.testing.assert_array_equal(seen[0], [0.5, 1.0])
    np.testing.assert_array_equal(result, [50.0, 100.0])
    assert result.dtype == np.float64
    assert result.flags.owndata
    result[:] = -2
    assert coordinate == container([500, 1000])
    assert output == container([0.5, 1.0])


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("boundary", ["coordinate", "result"])
@pytest.mark.parametrize("bad", [float("nan"), np.float32("inf"), np.float64("-inf")])
def test_nonfinite_float_sequences_remain_refused(container, boundary, bad):
    values = container([0.5, bad])

    def model(time):
        return values if boundary == "result" else time

    with pytest.raises(ValueError, match="finite"):
        identity_binding(model)(values if boundary == "coordinate" else [0.0, 1.0])


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("boundary", ["coordinate", "result"])
def test_mixed_extended_sequences_fail_before_dtype_inference(container, boundary):
    if np.finfo(np.longdouble).nmant <= np.finfo(float).nmant:
        pytest.skip("Extended mantissa unavailable")
    exact = np.longdouble(1) + np.finfo(np.longdouble).eps
    values = container([0.5, exact])

    def model(time):
        return values if boundary == "result" else time

    with pytest.raises(ValueError, match="precision"):
        identity_binding(model)(values if boundary == "coordinate" else [0.0, 1.0])


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("boundary", ["coordinate", "result"])
@pytest.mark.parametrize("value,unit", [(1e-323, "ms"), (1e308, "Ys")])
def test_float_sequence_conversion_range_is_checked(container, boundary, value, unit):
    values = container([0.5, value])

    def model(time, ampl=0.5, tau=0.5):
        return values if boundary == "result" else time

    options = (
        {"coordinate_unit": unit}
        if boundary == "coordinate"
        else {"output_unit": unit, "observation_unit": "s"}
    )
    with pytest.raises(ValueError, match="range"):
        binding(model, **options)(values if boundary == "coordinate" else [0.0, 1.0])
