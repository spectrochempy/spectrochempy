"""Private per-plan functions through canonical values, units, M3 and fitting."""

import math
import pickle
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pytest
from scipy.special import voigt_profile

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._callable_spec import _callable_model_spec
from spectrochempy.analysis.curvefitting._expression_functions import _FUNCTIONS
from spectrochempy.analysis.curvefitting._expression_functions import (
    _PrivateExpressionFunction,
)
from spectrochempy.analysis.curvefitting._linked_uncertainty import (
    _LinkedUncertaintyError,
)
from spectrochempy.analysis.curvefitting._linked_uncertainty import (
    _prepare_linked_parameter_map,
)
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._parameter_plan import _compile_parameter_plan
from spectrochempy.analysis.curvefitting._unit_parameter_plan import (
    _compile_unit_parameter_plan,
)
from spectrochempy.analysis.curvefitting._voigt_center import _VoigtCenterDensity


def functions():
    return (_PrivateExpressionFunction("voigtcenter", 2, _VoigtCenterDensity()),)


def bank(expression="area*voigtcenter(sigma,gamma)", typed=True):
    spec = _FitModelSpec(
        common_params={
            "area": _ParamSpec("area", 2800 if typed else 2.8),
            "sigma": _ParamSpec(
                "sigma",
                0.0007 if typed else 0.7,
                bounds=(0.0001, 0.003) if typed else (0.1, 3),
            ),
            "gamma": _ParamSpec(
                "gamma",
                400 if typed else 0.4,
                bounds=(10, 2000) if typed else (0.01, 2),
            ),
            "height": _ParamSpec("height", vary=False, reference=expression),
        }
    )
    units = {
        ("common", n): u
        for n, u in [
            ("area", "mV*Hz"),
            ("sigma", "kHz"),
            ("gamma", "mHz"),
            ("height", "mV"),
        ]
    }
    return spec, units


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize(
    "expression", ["area*voigtcenter(sigma,gamma)", "area/(1/voigtcenter(sigma,gamma))"]
)
def test_values_units_correlated_covariance_and_named_argument_order(typed, expression):
    spec, units = bank(expression, typed)
    plan = (
        _compile_unit_parameter_plan(spec, units, expression_functions=functions())
        if typed
        else _compile_parameter_plan(spec, expression_functions=functions())
    )
    result = plan.resolve(spec)
    assert result.common_params["height"].value == pytest.approx(
        (1000 if typed else 1) * 2.8 * voigt_profile(0, 0.7, 0.4), rel=2e-13
    )
    mapped = _prepare_linked_parameter_map(plan, spec, (("common", "height"),))
    c = _VoigtCenterDensity()
    ds, dg = c.gradient(0.7, 0.4)
    physical = {"area": c(0.7, 0.4), "sigma": 2.8 * ds, "gamma": 2.8 * dg}
    input_factors = (
        {"area": 0.001, "sigma": 1000, "gamma": 0.001}
        if typed
        else dict.fromkeys(physical, 1)
    )
    output_factor = 1000 if typed else 1
    gradient = np.array(
        [
            physical[identifier[1]] * input_factors[identifier[1]] * output_factor
            for identifier in mapped.free_identifiers
        ]
    )
    np.testing.assert_allclose(mapped.jacobian[0], gradient, rtol=2e-13, atol=0)
    scale = np.array([1 / input_factors[i[1]] for i in mapped.free_identifiers])
    covariance = (
        np.array([[2, 0.2, -0.3], [0.2, 1, 0.4], [-0.3, 0.4, 3]])
        * scale[:, None]
        * scale[None, :]
        * 1e-6
    )
    expected = gradient @ covariance @ gradient
    assert mapped.propagate(covariance)[0, 0] == pytest.approx(expected, rel=2e-13)
    assert not np.isclose(
        expected, np.sum(gradient**2 * np.diag(covariance)), rtol=0.01, atol=0
    )
    for copied in (
        deepcopy(plan),
        pickle.loads(pickle.dumps(plan)),  # noqa: S301
    ):
        assert (
            copied.resolve(spec).common_params["height"].value
            == result.common_params["height"].value
        )
    assert tuple(f.name for f in _FUNCTIONS) == ("exp", "log", "sqrt")


@pytest.mark.parametrize("typed", [False, True])
def test_inverse_height_to_area_keeps_width_cross_terms(typed):
    spec, units = bank(typed=typed)
    spec.common_params["height"] = _ParamSpec("height", 1200 if typed else 1.2)
    spec.common_params["area"] = _ParamSpec(
        "area", vary=False, reference="height/voigtcenter(sigma,gamma)"
    )
    plan = (
        _compile_unit_parameter_plan(spec, units, expression_functions=functions())
        if typed
        else _compile_parameter_plan(spec, expression_functions=functions())
    )
    mapped = _prepare_linked_parameter_map(plan, spec, (("common", "area"),))
    expected = 1.2 / voigt_profile(0, 0.7, 0.4) * (1000 if typed else 1)
    assert mapped.values[0] == pytest.approx(expected, rel=2e-13)
    for column, identifier in enumerate(mapped.free_identifiers):
        parameter = spec.common_params[identifier[1]]
        initial = parameter.value
        step = initial * 1e-5
        parameter.value = initial + step
        plus = plan.resolve(spec).common_params["area"].value
        parameter.value = initial - step
        minus = plan.resolve(spec).common_params["area"].value
        parameter.value = initial
        assert mapped.jacobian[0, column] == pytest.approx(
            (plus - minus) / (2 * step), rel=2e-8
        )
    covariance = np.eye(len(mapped.free_identifiers)) * 1e-6
    assert mapped.propagate(covariance)[0, 0] == pytest.approx(
        mapped.jacobian[0] @ covariance @ mapped.jacobian[0]
    )


def test_repeated_argument_and_nested_public_function_chain():
    spec, units = bank("area*voigtcenter(sigma,sqrt(sigma*sigma))")
    plan = _compile_unit_parameter_plan(spec, units, expression_functions=functions())
    mapped = _prepare_linked_parameter_map(plan, spec, (("common", "height"),))
    columns = {identifier[1]: i for i, identifier in enumerate(mapped.free_identifiers)}
    value = mapped.values[0]
    assert mapped.jacobian[0, columns["sigma"]] == pytest.approx(
        -value / 0.0007, rel=2e-13
    )
    assert mapped.jacobian[0, columns["gamma"]] == 0


@pytest.mark.parametrize(
    "expression",
    [
        "voigtcenter(sigma)",
        "voigtcenter(sigma,gamma,area)",
        "voigtcenter(sigma,gamma=gamma)",
        "np.voigtcenter(sigma,gamma)",
        "unknown(sigma,gamma)",
    ],
)
def test_private_context_invalid_syntax_fails_closed(expression):
    spec, _ = bank(expression, False)
    with pytest.raises(ValueError, match="private expression context"):
        _compile_parameter_plan(spec, expression_functions=functions())


@pytest.mark.parametrize(
    "name,arity",
    [("exp", 2), ("bad_name", 2), ("voigtcenter", 0), ("voigtcenter", True)],
)
def test_invalid_or_reserved_declarations(name, arity):
    spec, _ = bank(typed=False)
    with pytest.raises(ValueError, match="private function declaration"):
        _compile_parameter_plan(
            spec,
            expression_functions=(
                _PrivateExpressionFunction(name, arity, _VoigtCenterDensity()),
            ),
        )


def test_duplicate_declarations_and_parameter_collisions():
    spec, _ = bank(typed=False)
    with pytest.raises(ValueError, match="private function declaration"):
        _compile_parameter_plan(spec, expression_functions=functions() * 2)
    spec.common_params["voigtcenter"] = _ParamSpec("voigtcenter", 1)
    with pytest.raises(ValueError, match="collide"):
        _compile_parameter_plan(spec, expression_functions=functions())


def test_context_not_admitted_by_ordinary_compilers_or_public_model():
    spec, units = bank()
    assert _compile_parameter_plan(spec).fallback
    with pytest.raises(ValueError, match="Unqualified unit expression"):
        _compile_unit_parameter_plan(spec, units)

    def signal(x, a):
        return a * x

    model = scp.Model(signal)
    params = model.make_params(a=scp.Parameter(expr="voigtcenter(b,b)"))
    params["b"] = scp.Parameter(1)
    with pytest.raises(ValueError, match="Expressions accept"):
        scp.Optimize(model=model, params=params)


@dataclass
class ScaledCenter:
    factor: float = 1

    def __call__(self, sigma, gamma):
        return self.factor * _VoigtCenterDensity()(sigma, gamma)

    def gradient(self, sigma, gamma):
        return tuple(
            self.factor * g for g in _VoigtCenterDensity().gradient(sigma, gamma)
        )

    def output_unit(self, sigma, gamma):
        return _VoigtCenterDensity().output_unit(sigma, gamma)


def test_caller_configuration_and_two_contexts_are_independent():
    spec, units = bank()
    source = ScaledCenter()
    declared = [_PrivateExpressionFunction("voigtcenter", 2, source)]
    first = _compile_unit_parameter_plan(spec, units, expression_functions=declared)
    source.factor = 2
    second = _compile_unit_parameter_plan(spec, units, expression_functions=declared)
    declared.clear()
    value = first.resolve(spec).common_params["height"].value
    assert second.resolve(spec).common_params["height"].value == 2 * value
    assert first.resolve(spec).common_params["height"].value == value


def test_domain_units_and_cycle_errors():
    spec, units = bank()
    units[("common", "gamma")] = "s"
    with pytest.raises(ValueError, match="compatible dimensions"):
        _compile_unit_parameter_plan(spec, units, expression_functions=functions())
    spec, units = bank()
    spec.common_params["sigma"].value = -0.0007
    with pytest.raises(ValueError, match="nonnegative"):
        _compile_unit_parameter_plan(spec, units, expression_functions=functions())
    spec, _ = bank(typed=False)
    spec.common_params["sigma"] = _ParamSpec("sigma", vary=False, reference="height")
    with pytest.raises(ValueError, match="Cyclic"):
        _compile_parameter_plan(spec, expression_functions=functions())


def test_value_survives_local_differential_refusal_and_fixed_calls_skip_gradient():
    spec = _FitModelSpec(
        common_params={
            "sigma": _ParamSpec("sigma", 1e-300),
            "gamma": _ParamSpec("gamma", 1e-300, vary=False),
            "height": _ParamSpec(
                "height", vary=False, reference="voigtcenter(sigma,gamma)"
            ),
        }
    )
    plan = _compile_parameter_plan(spec, expression_functions=functions())
    value = plan.resolve(spec).common_params["height"].value
    assert math.isfinite(value)
    with pytest.raises(_LinkedUncertaintyError, match="range"):
        _prepare_linked_parameter_map(plan, spec, (("common", "height"),))
    assert plan.resolve(spec).common_params["height"].value == value
    spec.common_params["sigma"].vary = False
    fixed = _compile_parameter_plan(spec, expression_functions=functions())
    mapped = _prepare_linked_parameter_map(fixed, spec, (("common", "height"),))
    assert mapped.jacobian.shape == (1, 0)


def backend(derived=True):
    common = {
        n: _ParamSpec(
            n, v, bounds=(0.05, 2) if n in ("sigma", "gamma") else (None, None)
        )
        for n, v in [("area", 2.3), ("sigma", 0.55), ("gamma", 0.3)]
    }
    if derived:
        common["height"] = _ParamSpec(
            "height", vary=False, reference="area*voigtcenter(sigma,gamma)"
        )

    def line(x, area, sigma, gamma):
        return area * voigt_profile(x - 0.2, sigma, gamma)

    spec, registry = _callable_model_spec(
        line,
        {n: _ParamSpec(n, vary=False, reference=n) for n in ("area", "sigma", "gamma")},
        common_params=common,
    )
    units = {
        ("common", n): ("V*Hz" if n == "area" else "V" if n == "height" else "Hz")
        for n in common
    }
    units.update(
        {
            ("components", "model", n): units[("common", n)]
            for n in ("area", "sigma", "gamma")
        }
    )
    refs = {
        ("common", n): 1 * scp.ur(units[("common", n)])
        for n in ("area", "sigma", "gamma")
    }
    fit = scp.Optimize._from_unit_model_spec(
        spec,
        backend_units=units,
        diagnostic_references=refs,
        expression_functions=functions() if derived else (),
        usermodels=registry,
    )
    return fit, spec


def test_real_private_backend_fit_preserves_free_arrays_and_uses_same_m3_plan():
    x = np.linspace(-4, 4, 121)[::-1]
    ds = scp.NDDataset(
        2.8 * voigt_profile(x - 0.2, 0.7, 0.4) + 0.0001 * np.cos(np.arange(x.size)),
        coordset=[scp.Coord(x, units="Hz", rounding=False)],
        units="V",
        mask=np.arange(x.size) % 17 == 0,
    )
    fit, definition = backend()
    plain, _ = backend(False)
    fit.fit(ds)
    plain.fit(ds)
    np.testing.assert_array_equal(fit.result.covariance, plain.result.covariance)
    np.testing.assert_array_equal(
        fit.result.residuals.data, plain.result.residuals.data
    )
    np.testing.assert_array_equal(fit.jacobian, plain.jacobian)
    resolved = fit._parameter_plan.resolve(fit._model_spec)
    expected = resolved.common_params["area"].value * voigt_profile(
        0, resolved.common_params["sigma"].value, resolved.common_params["gamma"].value
    )
    assert resolved.common_params["height"].value == pytest.approx(expected, rel=2e-13)
    differential = _prepare_linked_parameter_map(
        fit._parameter_plan, fit._model_spec, (("common", "height"),)
    )
    assert differential.propagate(fit.result.covariance)[0, 0] > 0
    assert definition.common_params["area"].value == 2.3
    before = resolved.common_params["height"].value
    fit.fit(ds * 1.2)
    assert fit._parameter_plan.resolve(fit._model_spec).common_params[
        "height"
    ].value == pytest.approx(before * 1.2, rel=1e-5)
