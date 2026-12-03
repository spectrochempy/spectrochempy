"""Private point/interval hypotheses; no estimator or public metadata activation."""

import math
import pickle
from copy import deepcopy
from dataclasses import FrozenInstanceError

import pytest

from spectrochempy.analysis.curvefitting._affine_parameter_plan import (
    _AffineDeclaration,
)
from spectrochempy.analysis.curvefitting._affine_parameter_plan import (
    _compile_affine_parameter_plan,
)
from spectrochempy.analysis.curvefitting._modelspec import _ComponentSpec
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._parameter_plan import _compile_parameter_plan
from spectrochempy.analysis.curvefitting._unit_parameter_plan import (
    _compile_unit_parameter_plan,
)
from spectrochempy.core.units import ur


def bank(expression="hot-cold", target="delta_degC", role="interval"):
    spec = _FitModelSpec(
        common_params={
            "hot": _ParamSpec("hot", 30, bounds=(-50, 100)),
            "cold": _ParamSpec("cold", 68, vary=False),
            "gap": _ParamSpec("gap", 18),
            "linked": _ParamSpec("linked", reference=expression),
        }
    )
    declarations = {
        ("common", "hot"): _AffineDeclaration("degC", "point"),
        ("common", "cold"): _AffineDeclaration("degF", "point"),
        ("common", "gap"): _AffineDeclaration("delta_degF", "interval"),
        ("common", "linked"): _AffineDeclaration(target, role),
    }
    return spec, declarations


def value(plan, spec, name="linked"):
    return plan.resolve(spec).common_params[name].value


@pytest.mark.parametrize(
    "target,expected", [("K", 10), ("delta_degC", 10), ("delta_degF", 18)]
)
def test_point_difference_units_and_derivatives(target, expected):
    spec, declarations = bank(target=target)
    plan = _compile_affine_parameter_plan(spec, declarations)
    assert value(plan, spec) == pytest.approx(expected, abs=1e-12)
    for name, derivative in [("hot", expected / 10), ("cold", -expected / 18)]:
        plus, minus = deepcopy(spec), deepcopy(spec)
        h = 1e-3
        plus.common_params[name].value += h
        minus.common_params[name].value -= h
        observed = (value(plan, plus) - value(plan, minus)) / (2 * h)
        assert observed == pytest.approx(derivative, rel=1e-8)


@pytest.mark.parametrize(
    "expression,expected",
    [
        ("hot+gap", 104),
        ("gap+hot", 104),
        ("hot-gap", 68),
        ("+hot", 86),
    ],
)
def test_point_shift_and_cross_offset_conversion(expression, expected):
    spec, declarations = bank(expression, "degF", "point")
    plan = _compile_affine_parameter_plan(spec, declarations)
    assert value(plan, spec) == pytest.approx(expected, abs=1e-12)
    plus, minus = deepcopy(spec), deepcopy(spec)
    plus.common_params["hot"].value += 1e-3
    minus.common_params["hot"].value -= 1e-3
    assert (value(plan, plus) - value(plan, minus)) / 2e-3 == pytest.approx(
        1.8, rel=1e-8
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_chains_copies_serialization_and_components(reverse):
    spec, declarations = bank("hot+gap", "degF", "point")
    spec.common_params["difference"] = _ParamSpec("difference", reference="linked-cold")
    declarations[("common", "difference")] = _AffineDeclaration(
        "delta_degC", "interval"
    )
    spec.components = [
        _ComponentSpec(
            "peak",
            "gaussianmodel",
            {
                "width": _ParamSpec("width", reference="difference"),
            },
        )
    ]
    declarations[("components", "peak", "width")] = _AffineDeclaration("K", "interval")
    if reverse:
        spec.common_params = dict(reversed(list(spec.common_params.items())))
    plan = _compile_affine_parameter_plan(spec, declarations)
    for owned in [plan, deepcopy(plan), pickle.loads(pickle.dumps(plan))]:  # noqa: S301
        out = owned.resolve(spec)
        assert out.common_params["linked"].value == pytest.approx(104)
        assert out.common_params["difference"].value == pytest.approx(20)
        assert out.components[0].params["width"].value == pytest.approx(20)
        assert out.common_params["hot"].bounds == (-50, 100)
        assert out.common_params["cold"].vary is False
        assert out.common_params["linked"].vary is False
    assert spec.common_params["linked"].reference == "hot+gap"
    assert spec.common_params["linked"].value == 0
    assert spec.common_params["hot"].value == 30
    declarations[("common", "hot")] = _AffineDeclaration("m", "point")
    assert value(plan, spec) == pytest.approx(104)
    with pytest.raises(FrozenInstanceError):
        plan.configuration = ()
    out.common_params["hot"].value = 999
    assert value(plan, spec) == pytest.approx(104)


@pytest.mark.parametrize(
    "expression",
    [
        "hot+cold",
        "gap-hot",
        "-hot",
        "2*hot",
        "hot/2",
        "hot/hot",
        "(hot)**2",
        "sqrt(hot)",
        "log(hot)",
        "exp(hot)",
    ],
)
def test_unqualified_point_operations(expression):
    spec, declarations = bank(expression)
    with pytest.raises(ValueError):
        _compile_affine_parameter_plan(spec, declarations)


@pytest.mark.parametrize(
    "expression,role", [("hot-cold", "point"), ("hot+gap", "interval"), ("0", "point")]
)
def test_role_does_not_follow_target_or_zero(expression, role):
    spec, declarations = bank(expression, "K", role)
    with pytest.raises(ValueError, match="role incompatible"):
        _compile_affine_parameter_plan(spec, declarations)


@pytest.mark.parametrize(
    "unit,role",
    [
        ("degC", "interval"),
        ("dB", "point"),
        ("dBm", "interval"),
        ("delta_degC", "point"),
        ("degC/m", "point"),
        (None, "point"),
        ("K", "unknown"),
    ],
)
def test_explicit_roles_and_non_affine_declarations(unit, role):
    spec, declarations = bank()
    declarations[("common", "hot")] = _AffineDeclaration(unit, role)
    with pytest.raises(ValueError):
        _compile_affine_parameter_plan(spec, declarations)


def test_pint_compound_celsius_is_an_interval_only_when_explicitly_declared():
    assert ur.Unit("degC/m") == ur.Unit("delta_degC/m")
    spec = _FitModelSpec(
        common_params={
            "source": _ParamSpec("source", 2),
            "linked": _ParamSpec("linked", reference="source"),
        }
    )
    declarations = {
        ("common", "source"): _AffineDeclaration("degC/m", "interval"),
        ("common", "linked"): _AffineDeclaration("delta_degF/m", "interval"),
    }
    assert value(
        _compile_affine_parameter_plan(spec, declarations), spec
    ) == pytest.approx(3.6)


def test_default_multiplicative_bank_and_m1_remain_unchanged():
    spec, declarations = bank()
    with pytest.raises(ValueError, match="multiplicative"):
        _compile_unit_parameter_plan(spec, {k: v.unit for k, v in declarations.items()})
    assert (
        _compile_parameter_plan(spec).resolve(spec).common_params["linked"].value == -38
    )
    spec.common_params["linked"].reference = "exp(hot)"
    assert _compile_parameter_plan(spec).fallback


def test_unknown_units_incompatible_dimensions_and_foreign_registry():
    import pint

    spec, declarations = bank()
    with pytest.raises(ValueError):
        _compile_affine_parameter_plan(spec, {})
    declarations[("common", "hot")] = _AffineDeclaration(
        pint.UnitRegistry().degC, "point"
    )
    with pytest.raises(ValueError, match="registry"):
        _compile_affine_parameter_plan(spec, declarations)
    declarations[("common", "hot")] = _AffineDeclaration("m", "point")
    with pytest.raises(ValueError, match="compatible"):
        _compile_affine_parameter_plan(spec, declarations)


def test_configuration_errors_cycles_and_trial_ranges():
    spec, declarations = bank()
    plan = _compile_affine_parameter_plan(spec, declarations)
    for bad in [float("nan"), float("inf"), -float("inf")]:
        trial = deepcopy(spec)
        trial.common_params["hot"].value = bad
        with pytest.raises(ValueError):
            plan.resolve(trial)
        with pytest.raises(ValueError):
            _compile_affine_parameter_plan(trial, declarations)
    for field, new in [("bounds", (0, 20)), ("vary", False)]:
        trial = deepcopy(spec)
        setattr(trial.common_params["hot"], field, new)
        with pytest.raises(ValueError, match="configuration changed"):
            plan.resolve(trial)
    trial = deepcopy(spec)
    del trial.common_params["cold"]
    with pytest.raises(ValueError, match="definition changed"):
        plan.resolve(trial)
    spec.common_params["hot"].reference = "linked"
    with pytest.raises(ValueError, match="Cyclic"):
        _compile_affine_parameter_plan(spec, declarations)


@pytest.mark.parametrize(
    "expression,expected",
    [("sqrt((hot-cold)**2)", 10), ("exp((hot-cold)/gap)", math.exp(1))],
)
def test_functions_of_intervals_reuse_m4b(expression, expected):
    unit = "K" if expression.startswith("sqrt") else "dimensionless"
    spec, declarations = bank(expression, unit)
    assert value(
        _compile_affine_parameter_plan(spec, declarations), spec
    ) == pytest.approx(expected)


def test_forward_alias_expansion_keeps_m1_precedence_and_role_gate():
    spec, declarations = bank("2*difference")
    spec.common_params["difference"] = _ParamSpec("difference", reference="hot-cold")
    declarations[("common", "difference")] = _AffineDeclaration("K", "interval")
    with pytest.raises(ValueError, match="Products"):
        _compile_affine_parameter_plan(spec, declarations)
    spec.common_params["linked"].reference = "2*(difference)"
    assert value(
        _compile_affine_parameter_plan(spec, declarations), spec
    ) == pytest.approx(20)


def test_kelvin_point_and_interval_roles_are_explicit():
    spec, declarations = bank("hot+gap", "K", "point")
    spec.common_params["hot"].value = 300
    declarations[("common", "hot")] = _AffineDeclaration("K", "point")
    assert value(
        _compile_affine_parameter_plan(spec, declarations), spec
    ) == pytest.approx(310)


def test_point_cancellation_float64_limit_is_not_centered_solver_precision():
    spec, declarations = bank("hot-cold", "m")
    spec.common_params["hot"].value = 1e16
    spec.common_params["hot"].bounds = (None, None)
    spec.common_params["cold"].value = 1e16 + 1
    declarations[("common", "hot")] = _AffineDeclaration("m", "point")
    declarations[("common", "cold")] = _AffineDeclaration("m", "point")
    declarations[("common", "gap")] = _AffineDeclaration("m", "interval")
    assert value(_compile_affine_parameter_plan(spec, declarations), spec) == 0


@pytest.mark.parametrize(
    "source_unit,x,target,y",
    [
        ("degC", 0, "degF", 32),
        ("degF", 0, "degC", -160 / 9),
        ("K", 273.15, "degC", 0),
        ("degF", 32, "K", 273.15),
        ("degree_Celsius", -40, "degF", -40),
    ],
)
def test_point_alias_offsets_and_original_roundtrip(source_unit, x, target, y):
    spec, declarations = bank("hot", target, "point")
    spec.common_params["hot"].value = x
    declarations[("common", "hot")] = _AffineDeclaration(source_unit, "point")
    plan = _compile_affine_parameter_plan(spec, declarations)
    assert value(plan, spec) == pytest.approx(y, abs=1e-12)
    assert plan.resolve(spec).common_params["hot"].value == x


@pytest.mark.parametrize("expression", ["sqrt(hot-cold)", "log((hot-cold)/gap)"])
def test_domains_after_point_conversion_at_preparation_and_trials(expression):
    spec, declarations = bank(
        expression, "K**0.5" if expression.startswith("sqrt") else "dimensionless"
    )
    plan = _compile_affine_parameter_plan(spec, declarations)
    spec.common_params["hot"].value = 10
    with pytest.raises(ValueError, match="domain"):
        plan.resolve(spec)
    with pytest.raises(ValueError, match="domain"):
        _compile_affine_parameter_plan(spec, declarations)


def test_two_preparations_share_no_runtime_values():
    spec, declarations = bank()
    first = _compile_affine_parameter_plan(spec, declarations)
    second_spec = deepcopy(spec)
    second_spec.common_params["hot"].value = 40
    second = _compile_affine_parameter_plan(second_spec, declarations)
    assert value(first, spec) == pytest.approx(10)
    assert value(second, second_spec) == pytest.approx(20)
    trial = deepcopy(spec)
    trial.common_params["hot"].value = 50
    assert value(first, trial) == pytest.approx(30)
    assert value(second, second_spec) == pytest.approx(20)
    assert value(first, spec) == pytest.approx(10)


def test_finite_affine_terms_overflow_without_clipping():
    ur.define("m4c_extreme_point = kelvin; offset: 1e308")
    spec, declarations = bank("hot", "K", "point")
    declarations[("common", "hot")] = _AffineDeclaration("m4c_extreme_point", "point")
    spec.common_params["hot"].value = 1e308
    with pytest.raises(ValueError, match="range"):
        _compile_affine_parameter_plan(spec, declarations)
    assert spec.common_params["hot"].value == 1e308


def test_offset_converter_over_log_reference_is_not_an_affine_unit():
    ur.define("m4c_nonaffine_point = decibel; offset: 1")
    spec, declarations = bank("hot", "dimensionless", "point")
    declarations[("common", "hot")] = _AffineDeclaration("m4c_nonaffine_point", "point")
    with pytest.raises(ValueError, match="multiplicative"):
        _compile_affine_parameter_plan(spec, declarations)


def test_alias_of_explicit_delta_unit_cannot_declare_a_point():
    ur.define("m4c_interval_alias = delta_degree_Celsius")
    spec, declarations = bank("hot", "K", "point")
    declarations[("common", "hot")] = _AffineDeclaration("m4c_interval_alias", "point")
    with pytest.raises(ValueError, match="delta units"):
        _compile_affine_parameter_plan(spec, declarations)


def test_bare_offset_point_can_use_an_interval_as_its_reference_spacing():
    ur.define("m4c_shifted_interval = delta_degree_Celsius; offset: 273.15")
    spec, declarations = bank("hot", "K", "point")
    declarations[("common", "hot")] = _AffineDeclaration(
        "m4c_shifted_interval", "point"
    )
    assert value(
        _compile_affine_parameter_plan(spec, declarations), spec
    ) == pytest.approx(303.15)
