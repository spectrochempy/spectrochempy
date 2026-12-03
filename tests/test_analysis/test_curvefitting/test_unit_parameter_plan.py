"""Candidate M4 rules, deliberately outside every public estimator entry."""

import math
import pickle
from copy import deepcopy

import pytest

from spectrochempy.analysis.curvefitting._expression_functions import _FUNCTIONS
from spectrochempy.analysis.curvefitting._modelspec import _ComponentSpec
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._parameter_plan import _compile_parameter_plan
from spectrochempy.analysis.curvefitting._unit_parameter_plan import (
    _compile_unit_parameter_plan,
)


def bank(expression="source", value=500, source_unit="ms", target_unit="s"):
    spec = _FitModelSpec(
        common_params={
            "source": _ParamSpec("source", value, bounds=(1, 2000)),
            "linked": _ParamSpec("linked", reference=expression),
        }
    )
    units = {("common", "source"): source_unit, ("common", "linked"): target_unit}
    return spec, units


def value(plan, spec, name="linked"):
    return plan.resolve(spec).common_params[name].value


def test_conversion_reference_derivative_and_owned_configuration():
    spec, units = bank()
    plan = _compile_unit_parameter_plan(spec, units)
    assert value(plan, spec) == 0.5
    h = 0.01
    plus, minus = deepcopy(spec), deepcopy(spec)
    plus.common_params["source"].value += h
    minus.common_params["source"].value -= h
    assert (value(plan, plus) - value(plan, minus)) / (2 * h) == pytest.approx(1e-3)
    units[("common", "source")] = "kg"
    assert value(plan, spec) == 0.5
    assert spec.common_params["linked"].reference == "source"
    assert spec.common_params["linked"].value == 0
    result = plan.resolve(spec)
    assert result.common_params["source"].bounds == (1, 2000)
    assert not result.common_params["linked"].vary
    result.common_params["source"].value = 999
    for copied in [deepcopy(plan), pickle.loads(pickle.dumps(plan))]:  # noqa: S301
        assert value(copied, spec) == 0.5
    plus.common_params["source"].bounds = (0, 1)
    with pytest.raises(ValueError, match="configuration changed"):
        plan.resolve(plus)
    plus = deepcopy(spec)
    plus.common_params["linked"].reference = "2*source"
    with pytest.raises(ValueError, match="definition changed"):
        plan.resolve(plus)


@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_units_chains_and_components(reverse):
    spec, units = bank("source + other")
    spec.common_params["other"] = _ParamSpec("other", 2)
    units[("common", "other")] = "s"
    spec.components = [
        _ComponentSpec(
            "peak",
            "gaussianmodel",
            {
                "width": _ParamSpec("width", reference="linked"),
            },
        )
    ]
    units[("components", "peak", "width")] = "ms"
    if reverse:
        spec.common_params = dict(reversed(list(spec.common_params.items())))
    plan = _compile_unit_parameter_plan(spec, units)
    result = plan.resolve(spec)
    assert result.common_params["linked"].value == 2.5
    assert result.components[0].params["width"].value == 2500


@pytest.mark.parametrize(
    "expression", ["source + 1", "source + 0", "exp(source)", "log(source)"]
)
def test_dimensioned_literals_and_function_arguments_rejected(expression):
    spec, units = bank(expression)
    with pytest.raises(ValueError):
        _compile_unit_parameter_plan(spec, units)


@pytest.mark.parametrize("function", _FUNCTIONS, ids=lambda f: f.name)
def test_percent_function_and_independent_local_derivative(function):
    spec, units = bank(f"{function.name}(source)", 50, "percent", "dimensionless")
    plan = _compile_unit_parameter_plan(spec, units)
    assert value(plan, spec) == pytest.approx(getattr(math, function.name)(0.5))
    h = 0.0001
    plus, minus = deepcopy(spec), deepcopy(spec)
    plus.common_params["source"].value += h
    minus.common_params["source"].value -= h
    assert (value(plan, plus) - value(plan, minus)) / (2 * h) == pytest.approx(
        function.derivative(0.5) * 0.01, rel=1e-7
    )
    plus.common_params["source"].value = float("inf")
    with pytest.raises(ValueError):
        plan.resolve(plus)
    assert value(plan, spec) == pytest.approx(getattr(math, function.name)(0.5))


def test_sqrt_dimensioned_and_zero_derivative_is_not_regular():
    spec, units = bank("sqrt(source)", 40000, "cm**2", "m")
    plan = _compile_unit_parameter_plan(spec, units)
    assert value(plan, spec) == 2
    spec.common_params["source"].value = 0
    assert value(plan, spec) == 0
    with pytest.raises(ValueError, match="nonregular"):
        _FUNCTIONS[2].derivative(0)
    spec.common_params["source"].value = -1
    with pytest.raises(ValueError, match="domain"):
        plan.resolve(spec)


def test_function_position_collision_and_default_language_preservation():
    spec, units = bank("exp(exp) + source", 2, "dimensionless", "percent")
    spec.common_params["exp"] = _ParamSpec("exp", 0)
    units[("common", "exp")] = "dimensionless"
    assert _compile_parameter_plan(spec).fallback
    plan = _compile_unit_parameter_plan(spec, units)
    assert value(plan, spec) == 300
    assert plan.plan.dependencies == (("linked", ("exp", "source")),)


@pytest.mark.parametrize(
    "expression",
    [
        "np.exp(source)",
        "other(source)",
        "exp(source, source)",
        "exp(x=source)",
        "source[0]",
        "__import__('os')",
        "F0(source)",
    ],
)
def test_restricted_language(expression):
    spec, units = bank(expression, 1, "dimensionless", "dimensionless")
    with pytest.raises(ValueError):
        _compile_unit_parameter_plan(spec, units)


@pytest.mark.parametrize("unit", [None, "degC", "dB", "degF"])
def test_unknown_affine_and_log_units_are_not_multiplicative(unit):
    spec, units = bank(source_unit=unit)
    with pytest.raises(ValueError):
        _compile_unit_parameter_plan(spec, units)


def test_missing_extra_incompatible_and_foreign_units():
    spec, units = bank()
    with pytest.raises(ValueError):
        _compile_unit_parameter_plan(spec, {})
    units[("common", "missing")] = "s"
    with pytest.raises(ValueError):
        _compile_unit_parameter_plan(spec, units)
    del units[("common", "missing")]
    units[("common", "linked")] = "J"
    with pytest.raises(ValueError, match="incompatible"):
        _compile_unit_parameter_plan(spec, units)
    import pint

    units[("common", "linked")] = pint.UnitRegistry().second
    with pytest.raises(ValueError, match="registry"):
        _compile_unit_parameter_plan(spec, units)


@pytest.mark.parametrize(
    "expression,value_",
    [
        ("exp(source)", 1000),
        ("exp(source)", -1000),
        ("log(source)", 0),
        ("log(source)", -1),
        ("sqrt(source)", -1),
        ("source * source", 1e200),
        ("source / 0", 1),
    ],
)
def test_domains_and_nonfinite_trial_results(expression, value_):
    spec, units = bank(expression, 1, "dimensionless", "dimensionless")
    if expression == "source / 0":
        with pytest.raises(ZeroDivisionError):
            _compile_unit_parameter_plan(spec, units)
        return
    plan = _compile_unit_parameter_plan(spec, units)
    spec.common_params["source"].value = value_
    with pytest.raises(ValueError):
        plan.resolve(spec)
    with pytest.raises(ValueError):
        _compile_unit_parameter_plan(spec, units)


def test_cycles_powers_precision_and_signed_parentheses():
    spec, units = bank("source**2", -2, "m", "m**2")
    with pytest.raises(ValueError, match="signed_literal_precedence"):
        _compile_unit_parameter_plan(spec, units)
    spec.common_params["linked"].reference = "(source)**2"
    assert value(_compile_unit_parameter_plan(spec, units), spec) == 4
    spec.common_params["linked"].reference = "(source)**0.5"
    with pytest.raises(ValueError, match="integer"):
        _compile_unit_parameter_plan(spec, units)
    spec.common_params["linked"].reference = "source"
    spec.common_params["source"].reference = "linked"
    with pytest.raises(ValueError, match="Cyclic"):
        _compile_unit_parameter_plan(spec, units)
    spec, units = bank(value=1e-320, source_unit="nm", target_unit="m")
    with pytest.raises(ValueError, match="range"):
        _compile_unit_parameter_plan(spec, units)


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("exp((source))**2", math.exp(1)),
        ("sqrt((source)**2)", 0.5),
        ("log(exp(source))", 0.5),
    ],
)
def test_function_parentheses_nested_and_serialized(expression, expected):
    spec, units = bank(expression, 0.5, "dimensionless", "dimensionless")
    plan = _compile_unit_parameter_plan(spec, units)
    restored = pickle.loads(pickle.dumps(plan))  # noqa: S301
    assert value(restored, spec) == pytest.approx(expected)


@pytest.mark.parametrize("reverse", [False, True])
def test_textual_forward_reference_parity_in_dimensionless_bank(reverse):
    common = {
        "linked": _ParamSpec("linked", reference="twice * 3"),
        "twice": _ParamSpec("twice", reference="source + 1"),
        "source": _ParamSpec("source", -2),
    }
    if reverse:
        common = dict(reversed(list(common.items())))
    spec = _FitModelSpec(common_params=common)
    units = {("common", name): "dimensionless" for name in common}
    regular = _compile_parameter_plan(spec).resolve(spec)
    typed = _compile_unit_parameter_plan(spec, units).resolve(spec)
    assert {k: p.value for k, p in regular.common_params.items()} == {
        k: p.value for k, p in typed.common_params.items()
    }


@pytest.mark.parametrize(
    "source_unit", ["degree", "radian", "percent", "dimensionless"]
)
def test_dimensionless_scales_convert_before_math(source_unit):
    from spectrochempy.core.units import ur

    spec, units = bank("exp(source)", 0.5, source_unit, "dimensionless")
    expected = math.exp(ur.Quantity(0.5, source_unit).to("").magnitude)
    assert value(_compile_unit_parameter_plan(spec, units), spec) == pytest.approx(
        expected
    )


@pytest.mark.parametrize("name,x", [("exp", 0.5), ("log", 0.5), ("sqrt", 4)])
def test_local_derivative_against_independent_central_difference(name, x):
    function = next(f for f in _FUNCTIONS if f.name == name)
    h = 1e-5
    expected = (getattr(math, name)(x + h) - getattr(math, name)(x - h)) / (2 * h)
    assert function.derivative(x) == pytest.approx(expected, rel=1e-8)
