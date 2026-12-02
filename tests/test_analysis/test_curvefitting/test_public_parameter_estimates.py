"""Public named fitted estimates reuse the canonical result and its covariance."""

import pickle
from copy import deepcopy
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis._base._result import FitResult


def pickle_roundtrip(value):
    """Deserialize only the bytes just produced locally in this test."""
    return pickle.loads(pickle.dumps(value))  # noqa: S301


def ramp(x, gain=2.0, offset=1.0, fixed=0.0):
    return gain * x + offset + fixed


def problem():
    model = scp.Model(ramp)
    params = model.make_params(
        gain=scp.Parameter(expr="alpha+beta"),
        offset=scp.Parameter(expr="alpha-beta"),
        fixed=scp.Parameter(value=0, vary=False),
    )
    params.add("alpha", value=1.5)
    params.add("beta", value=0.7)
    x = scp.Coord.linspace(3, 0, 31, rounding=False)
    ds = scp.NDDataset(3 * x.data + 1, coordset=[x])
    ds += scp.normal(scale=0.01, size=ds.shape, seed=18, coordset=[x])
    ds[[3, 17]] = scp.MASKED
    return model, params, ds


@pytest.mark.parametrize("transport", [deepcopy, pickle_roundtrip])
def test_owned_readonly_view_survives_result_serialization_and_refitting(transport):
    model, params, ds = problem()
    first = scp.Optimize(model=model, params=params).fit(ds)
    second = scp.Optimize(model=model, params=params).fit(ds * 1.2)
    original = first.result
    result = transport(original)
    assert tuple(result.params) == tuple(params)
    assert dict(result.params) == dict(original.params)
    assert result.params["gain"].unit is None
    assert result.params["fixed"].kind == "fixed"
    assert result.params["fixed"].stderr is None
    assert result.params["gain"].stderr > 0
    for index, name in enumerate(result.parameter_names):
        assert result.params[name].stderr == result.stderr[index]
    np.testing.assert_array_equal(result.covariance, original.covariance)
    np.testing.assert_array_equal(
        result.confidence_intervals, original.confidence_intervals
    )
    assert result.confidence_intervals.shape == (2, 2)
    original.fitted_parameters["gain"] = 999
    original.parameters["initial_params"] = None
    first.fit(ds * 1.1)
    assert result.params["gain"].value != first.result.params["gain"].value
    assert result.params["gain"].value != second.result.params["gain"].value
    assert params["alpha"].value == first.initial_params["alpha"].value == 1.5
    assert result.params["gain"].value == result.fitted_parameters["gain"]
    with pytest.raises(TypeError):
        result.params["gain"] = None
    with pytest.raises(FrozenInstanceError):
        result.params["gain"].stderr = 0
    with pytest.raises(AttributeError):
        result.params = {}


def test_partial_propagation_does_not_invent_error_for_variable_power():
    model = scp.Model(ramp)
    params = model.make_params(
        gain=scp.Parameter(expr="(alpha)**beta"),
        offset=scp.Parameter(expr="alpha+beta"),
        fixed=scp.Parameter(expr="2*constant"),
    )
    params.add("alpha", value=2, min=1.2, max=4)
    params.add("beta", value=1.5, min=1.1, max=3)
    params.add("constant", value=0, vary=False)
    _, _, ds = problem()
    ds += ds.x.data + 3
    opt = scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds)
    result = opt.result
    assert result.covariance is not None
    assert result.derived_uncertainty_status == "partial"
    assert result.params["gain"].stderr is None
    assert result.params["gain"].uncertainty_status == "unsupported_relation"
    assert result.params["offset"].stderr > 0
    assert result.params["offset"].uncertainty_status == "available_first_order"
    assert result.params["fixed"].uncertainty_status == "constant_relation"
    assert result.params["fixed"].stderr is None
    assert "unsupported_relation" in opt.report()
    assert "local first-order approximations" in opt.report()


def test_legacy_expression_fallback_preserves_public_result():
    model = scp.LinearModel()
    params = model.make_params(
        slope=scp.Parameter(expr="link0"),
        intercept=scp.Parameter(value=1, vary=False),
    )
    for index in range(13):
        params.add(f"link{index}", expr=f"link{index+1}+link{index+1}")
    params.add("link13", value=0.001)
    x = scp.Coord.linspace(0, 1, 21)
    ds = scp.NDDataset(1 + 8.192 * x.data, coordset=[x])
    opt = scp.Optimize(model=model, params=params).fit(ds)
    assert opt._parameter_plan.fallback_reason == "expression_expansion_limit"
    result = opt.result
    assert result.covariance is not None
    assert result.params["slope"].value == result.fitted_parameters["slope"]
    assert result.params["slope"].stderr is None
    assert result.params["slope"].uncertainty_status == "unsupported_relation"
    assert result.params["link13"].kind == "free"
    assert result.params["link13"].stderr == result.stderr[0]
    assert result.params["intercept"].uncertainty_status == "fixed"
    assert result.derived_uncertainty_status == "unavailable"


@pytest.mark.parametrize(
    "expr,status",
    [
        ("alpha-alpha", "first_order_flat"),
        ("(alpha)**0", "first_order_flat"),
        ("2*constant", "constant_relation"),
    ],
)
def test_flat_and_constant_relations_are_not_zero_error_estimates(expr, status):
    model = scp.Model(ramp)
    params = model.make_params(
        gain=scp.Parameter(expr="alpha"),
        offset=scp.Parameter(expr=expr),
        fixed=scp.Parameter(value=0, vary=False),
    )
    params.add("alpha", value=1.5)
    if "constant" in expr:
        params.add("constant", value=1, vary=False)
    _, _, ds = problem()
    result = scp.Optimize(model=model, params=params).fit(ds).result
    assert result.params["offset"].stderr is None
    assert result.params["offset"].uncertainty_status == status
    assert result.params["gain"].uncertainty_status == "available_first_order"
    assert result.derived_uncertainty_status == (
        "partial" if status == "first_order_flat" else "available"
    )


def test_old_or_unrelated_results_retain_named_output_fallback():
    result = FitResult(estimator="legacy")
    assert not hasattr(result, "params")
    assert not hasattr(pickle_roundtrip(result), "params")
    result.outputs["params"] = "legacy output"
    assert result.params == "legacy output"


@pytest.mark.parametrize("transport", [deepcopy, pickle_roundtrip])
def test_typed_estimates_serialize_declared_units_and_source_errors(transport):
    model = scp.Model(
        ramp,
        input_units={"x": "s", "gain": "V/s", "offset": "V", "fixed": "V"},
        output_unit="V",
    )
    params = model.make_params(
        gain=scp.Parameter(expr="2*source", unit="mV/s", backend_unit="V/s"),
        offset=scp.Parameter(
            value=1, unit="V", backend_unit="mV", diagnostic_reference=1 * scp.ur.V
        ),
        fixed=scp.Parameter(value=0, unit="V", backend_unit="V", vary=False),
    )
    params.add(
        "source",
        value=1000,
        unit="mV/s",
        backend_unit="V/s",
        diagnostic_reference=1 * scp.ur.V / scp.ur.s,
    )
    _, _, original = problem()
    ds = scp.NDDataset(
        original.data * 1000,
        coordset=[scp.Coord(original.x.data * 1000, units="ms", rounding=False)],
        units="mV",
        mask=original.mask,
    )
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds).result
    )
    copied = transport(result)
    assert copied.params["gain"].unit == scp.ur.mV / scp.ur.s
    assert copied.params["gain"].value == result.fitted_parameters["gain"]
    index = result.parameter_names.index("source")
    assert copied.params["gain"].stderr == pytest.approx(2 * result.stderr[index])
    assert copied.params["fixed"].unit == scp.ur.V
    assert copied.params["fixed"].stderr is None


def test_quadratic_link_at_zero_does_not_report_zero_experimental_error():
    model = scp.Model(ramp)
    params = model.make_params(
        gain=scp.Parameter(expr="alpha"),
        offset=scp.Parameter(expr="(alpha)**2"),
        fixed=scp.Parameter(value=0, vary=False),
    )
    params.add("alpha", value=0)
    x = scp.Coord.linspace(-1, 1, 21)
    result = (
        scp.Optimize(model=model, params=params).fit(scp.zeros(21, coordset=[x])).result
    )
    np.testing.assert_array_equal(result.covariance, [[0]])
    assert result.params["gain"].stderr == 0
    assert result.params["gain"].uncertainty_status == "available_first_order"
    assert result.params["offset"].value == 0
    assert result.params["offset"].stderr is None
    assert result.params["offset"].uncertainty_status == "first_order_flat"
    assert result.derived_uncertainty_status == "partial"
