"""Independent local references for the opt-in private M3 differential bank."""

from copy import deepcopy

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._linked_uncertainty import (
    _prepare_linked_parameter_map,
)
from spectrochempy.analysis.curvefitting._modelspec import _ComponentSpec
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._parameter_plan import _compile_parameter_plan
from spectrochempy.analysis.curvefitting._unit_parameter_plan import (
    _compile_unit_parameter_plan,
)


def bank(expressions, *, reverse=False, math_functions=False):
    common = {
        "alpha": _ParamSpec("alpha", 2.0),
        "beta": _ParamSpec("beta", 3.0),
        "fixed": _ParamSpec("fixed", 4.0, vary=False),
    }
    common.update(
        {
            name: _ParamSpec(name, vary=False, reference=source)
            for name, source in expressions.items()
        }
    )
    if reverse:
        common = dict(reversed(list(common.items())))
    spec = _FitModelSpec(common_params=common)
    return spec, _compile_parameter_plan(spec, math_functions=math_functions)


def targets(*names):
    return tuple(("common", name) for name in names)


@pytest.mark.parametrize("reverse", [False, True])
def test_linear_correlated_links_chains_order_and_owned_arrays(reverse):
    spec, plan = bank(
        {
            "difference": "alpha - beta",
            "chain": "difference + 2*beta",
            "constant": "fixed",
        },
        reverse=reverse,
    )
    before = deepcopy(spec)
    mapped = _prepare_linked_parameter_map(
        plan, spec, targets("chain", "difference", "constant")
    )
    expected = np.array([[1.0, 1.0], [1.0, -1.0], [0.0, 0.0]])
    covariance = np.array([[4.0, 1.5], [1.5, 9.0]])
    snapshot = covariance.copy()
    result = mapped.propagate(covariance)
    assert mapped.free_identifiers == targets("alpha", "beta")
    assert mapped.identifiers == targets("chain", "difference", "constant")
    np.testing.assert_array_equal(mapped.values, [5.0, -1.0, 4.0])
    np.testing.assert_array_equal(mapped.jacobian, expected)
    np.testing.assert_allclose(result, expected @ covariance @ expected.T, atol=1e-14)
    assert result[0, 0] == pytest.approx(16)
    assert result[1, 1] == pytest.approx(10)
    assert result[0, 1] == pytest.approx(-5)
    assert not result.flags.writeable
    assert not mapped.values.flags.writeable and not mapped.jacobian.flags.writeable
    np.testing.assert_array_equal(covariance, snapshot)
    covariance[:] = 999
    spec.common_params["alpha"].value = 777
    np.testing.assert_array_equal(mapped.values, [5.0, -1.0, 4.0])
    assert (
        before.common_params["chain"].reference == spec.common_params["chain"].reference
    )
    assert mapped.propagate(None) is None


@pytest.mark.parametrize(
    "source,value,gradient",
    [
        ("alpha*beta", 6, [3, 2]),
        ("alpha/beta", 2 / 3, [1 / 3, -2 / 9]),
        ("fixed/alpha", 2, [-1, 0]),
        ("-alpha + (+beta)", 1, [-1, 1]),
        ("(alpha)**3", 8, [12, 0]),
        ("(alpha)**(-2)", 0.25, [-0.25, 0]),
        ("(alpha)**0", 1, [0, 0]),
        ("(alpha)**0.5", np.sqrt(2), [0.5 / np.sqrt(2), 0]),
        ("exp(alpha)", np.exp(2), [np.exp(2), 0]),
        ("log(alpha)", np.log(2), [0.5, 0]),
        ("sqrt(alpha)", np.sqrt(2), [0.5 / np.sqrt(2), 0]),
        ("exp(log(alpha)) + sqrt(beta)", 2 + np.sqrt(3), [1, 0.5 / np.sqrt(3)]),
    ],
)
def test_smooth_expressions_match_analytic_and_finite_difference_references(
    source, value, gradient
):
    spec, plan = bank({"linked": source}, math_functions=True)
    mapped = _prepare_linked_parameter_map(plan, spec, targets("linked"))
    np.testing.assert_allclose(mapped.values, [value], rtol=1e-14)
    np.testing.assert_allclose(mapped.jacobian, [gradient], rtol=1e-14)
    numerical = []
    for name in ("alpha", "beta"):
        plus, minus = deepcopy(spec), deepcopy(spec)
        plus.common_params[name].value += 1e-5
        minus.common_params[name].value -= 1e-5
        numerical.append(
            (
                plan.resolve(plus).common_params["linked"].value
                - plan.resolve(minus).common_params["linked"].value
            )
            / 2e-5
        )
    np.testing.assert_allclose(mapped.jacobian, [numerical], rtol=1e-8, atol=1e-9)
    covariance = np.array([[4.0, 1.5], [1.5, 9.0]])
    assert mapped.propagate(covariance)[0, 0] == pytest.approx(
        np.array(gradient) @ covariance @ gradient
    )


def test_forward_textual_precedence_is_preserved_instead_of_algebraic_substitution():
    spec, plan = bank({"linked": "chain*beta", "chain": "alpha + 1"})
    mapped = _prepare_linked_parameter_map(plan, spec, targets("linked", "chain"))
    np.testing.assert_array_equal(mapped.values, [5, 3])
    np.testing.assert_array_equal(mapped.jacobian, [[1, 1], [1, 0]])
    resolved = plan.resolve(spec)
    assert resolved.common_params["linked"].value == 5


def test_components_and_explicit_aliases_use_canonical_identifiers():
    spec, plan = bank({"linked": "2*alpha"})
    spec.components = [
        _ComponentSpec(
            "peak",
            "gaussianmodel",
            {
                "width": _ParamSpec("width", vary=False, reference="linked"),
                "pos": _ParamSpec("pos", 5.0),
            },
        )
    ]
    plan = _compile_parameter_plan(spec)
    mapped = _prepare_linked_parameter_map(
        plan, spec, (("components", "peak", "width"),)
    )
    assert mapped.free_identifiers == (
        ("common", "alpha"),
        ("common", "beta"),
        ("components", "peak", "pos"),
    )
    np.testing.assert_array_equal(mapped.jacobian, [[2, 0, 0]])
    assert mapped.propagate(np.diag([4.0, 9.0, 16.0]))[0, 0] == pytest.approx(16)


def test_dimensioned_chain_converts_both_free_columns_and_target_rows():
    spec, plan = bank(
        {
            "linked": "alpha + beta",
            "seconds": "linked",
            "dimensionless": "exp(fraction)",
        }
    )
    spec.common_params["fraction"] = _ParamSpec("fraction", 50.0)
    units = {p.identifier: "s" for p in _compile_parameter_plan(spec).parameters}
    units.update(
        {
            ("common", "alpha"): "ms",
            ("common", "beta"): "s",
            ("common", "linked"): "ms",
            ("common", "seconds"): "s",
            ("common", "fraction"): "percent",
            ("common", "dimensionless"): "dimensionless",
        }
    )
    unit_plan = _compile_unit_parameter_plan(spec, units)
    mapped = _prepare_linked_parameter_map(
        unit_plan, spec, targets("seconds", "linked", "dimensionless")
    )
    assert mapped.free_identifiers == targets("alpha", "beta", "fraction")
    expected = np.array([[0.001, 1, 0], [1, 1000, 0], [0, 0, np.exp(0.5) * 0.01]])
    np.testing.assert_allclose(mapped.jacobian, expected)
    np.testing.assert_allclose(mapped.values, [3.002, 3002, np.exp(0.5)])
    covariance = np.array([[4, 1.5, 0], [1.5, 9, 0], [0, 0, 16.0]])
    np.testing.assert_allclose(
        mapped.propagate(covariance),
        expected @ covariance @ expected.T,
        rtol=1e-14,
        atol=1e-10,
    )
    backend = unit_plan.as_backend_plan()
    np.testing.assert_array_equal(
        _prepare_linked_parameter_map(backend, spec, targets("linked")).jacobian,
        mapped.jacobian[1:2],
    )


def test_definition_configuration_targets_and_fallback_are_refused():
    spec, plan = bank({"linked": "alpha + beta"})
    for requested in [
        (),
        targets("alpha"),
        targets("missing"),
        targets("linked", "linked"),
    ]:
        with pytest.raises(ValueError, match="Targets"):
            _prepare_linked_parameter_map(plan, spec, requested)
    for attribute, value in [
        ("bounds", (0, 4)),
        ("vary", False),
        ("reference", "beta"),
    ]:
        changed = deepcopy(spec)
        setattr(changed.common_params["alpha"], attribute, value)
        with pytest.raises(ValueError, match="changed|configuration"):
            _prepare_linked_parameter_map(plan, changed, targets("linked"))
    spec.common_params["linked"].reference = "abs(alpha)"
    fallback = _compile_parameter_plan(spec)
    with pytest.raises(ValueError, match="qualified canonical"):
        _prepare_linked_parameter_map(fallback, spec, targets("linked"))


@pytest.mark.parametrize(
    "source,alpha",
    [
        ("sqrt(alpha)", 0),
        ("(alpha)**0.5", 0),
        ("(alpha)**beta", 2),
        ("fixed**alpha", 2),
        ("log(alpha)", -1),
        ("alpha/beta", 2),
    ],
)
def test_nonregular_variable_power_and_invalid_domains_are_explicit(source, alpha):
    spec, plan = bank({"linked": source}, math_functions=True)
    spec.common_params["alpha"].value = alpha
    if source == "alpha/beta":
        spec.common_params["beta"].value = 0
    with pytest.raises((ValueError, ArithmeticError)):
        _prepare_linked_parameter_map(plan, spec, targets("linked"))


def test_unselected_nonregular_link_does_not_block_regular_differential():
    spec, plan = bank(
        {"linked": "2*alpha", "singular": "sqrt(beta)"}, math_functions=True
    )
    spec.common_params["beta"].value = 0
    mapped = _prepare_linked_parameter_map(plan, spec, targets("linked"))
    np.testing.assert_array_equal(mapped.jacobian, [[2, 0]])


def test_zero_differential_is_only_first_order_not_exact_experimental_precision():
    spec, plan = bank({"linked": "(alpha)**2", "constant": "fixed"})
    spec.common_params["alpha"].value = 0
    mapped = _prepare_linked_parameter_map(plan, spec, targets("linked", "constant"))
    np.testing.assert_array_equal(mapped.jacobian, np.zeros((2, 2)))
    np.testing.assert_array_equal(mapped.propagate(np.eye(2)), np.zeros((2, 2)))
    shifted = deepcopy(spec)
    shifted.common_params["alpha"].value = 0.1
    assert plan.resolve(shifted).common_params["linked"].value > mapped.values[0]
    assert not hasattr(mapped, "stderr")


@pytest.mark.parametrize(
    "covariance",
    [
        np.eye(3),
        [[True, 0.0], [0.0, 1.0]],
        [[2**53 + 1, 0.1], [0.1, 1.0]],
        np.array([[np.inf, 0], [0, 1.0]]),
        np.array([[1.0, 1.0], [0.0, 1.0]]),
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        np.ones((2, 2)),
        np.diag([-1.0, 1.0]),
        np.ma.array(np.eye(2), mask=False),
        np.eye(2) * scp.ur.s**2,
    ],
)
def test_invalid_or_unqualified_source_covariances_are_refused(covariance):
    spec, plan = bank({"linked": "alpha + beta"})
    mapped = _prepare_linked_parameter_map(plan, spec, targets("linked"))
    with pytest.raises(ValueError):
        mapped.propagate(covariance)


def test_roundoff_asymmetry_and_zero_source_covariance_have_explicit_private_semantics():
    spec, plan = bank({"linked": "alpha + beta"})
    mapped = _prepare_linked_parameter_map(plan, spec, targets("linked"))
    covariance = np.array([[4, 1.5], [np.nextafter(1.5, 2), 9.0]])
    np.testing.assert_allclose(mapped.propagate(covariance), [[16.0]])
    np.testing.assert_array_equal(mapped.propagate(np.zeros((2, 2))), [[0.0]])


def test_all_fixed_definitions_do_not_invent_covariance():
    spec, plan = bank({"linked": "alpha + beta"})
    spec.common_params["alpha"].vary = spec.common_params["beta"].vary = False
    plan = _compile_parameter_plan(spec)
    mapped = _prepare_linked_parameter_map(plan, spec, targets("linked"))
    assert mapped.free_identifiers == ()
    assert mapped.jacobian.shape == (1, 0)
    assert mapped.propagate(None) is None
    with pytest.raises(ValueError, match="all-fixed"):
        mapped.propagate(np.zeros((0, 0)))


@pytest.mark.parametrize(
    "mode,log", [("transform", False), ("native", False), ("native", True)]
)
def test_covariance_after_actual_fit_reuses_physical_m2_transport_once(mode, log):
    def ramp(x, slope=1.0, offset=0.0):
        return slope * x + offset

    model = scp.Model(ramp)
    params = model.make_params(
        slope=scp.Parameter(expr="alpha + beta"),
        offset=scp.Parameter(expr="alpha - beta"),
    )
    params.add("alpha", value=1.5, min=0.1, max=5)
    params.add("beta", value=0.7, min=0.1, max=2)
    if log:
        params["alpha"].set(scale="log", log_reference=1.0)
    x = np.array([3, 2, 1.3, 0.6, 0.2, 0.0])
    mask = np.array([False, True, False, False, False, False])
    y = 3 * x + 1 + 0.01 * np.sin(np.arange(x.size))
    data = scp.NDDataset(
        y, coordset=[scp.Coord(x, units="s", rounding=False)], units="V", mask=mask
    )
    opt = scp.Optimize(model=model, params=params, bounds_mode=mode).fit(data)
    result = opt.result
    names = opt._python_model_configuration[2]
    selected = targets(names["slope"], names["offset"])
    mapped = _prepare_linked_parameter_map(
        opt._parameter_plan, opt._model_spec, selected
    )
    snapshot = result.covariance.copy()
    propagated = mapped.propagate(result.covariance)
    design = np.column_stack([x[~mask], np.ones((~mask).sum())])
    residual = y[~mask] - result.fitted.data.ravel()[~mask]
    expected = np.linalg.inv(design.T @ design) * sum(residual**2) / ((~mask).sum() - 2)
    np.testing.assert_allclose(propagated, expected, rtol=2e-5)
    np.testing.assert_allclose(
        mapped.values,
        [result.fitted_parameters["slope"], result.fitted_parameters["offset"]],
    )
    np.testing.assert_array_equal(result.covariance, snapshot)
    assert result.stderr.shape == (2,)
    assert result.diagnostics["derived_uncertainty_status"] == "not_propagated"
    assert opt.result.diagnostics["derived_uncertainty_status"] == "not_propagated"
    assert result.parameter_names == ("alpha", "beta")
    assert opt.initial_params["alpha"].value == 1.5


def test_typed_fit_uses_declared_covariance_with_an_explicit_matching_declared_plan():
    from spectrochempy.analysis.curvefitting._model_units import _parameter_unit_maps
    from spectrochempy.analysis.curvefitting.model import _prepare_public_model

    def ramp(time, gain=2.0, offset=0.5):
        return gain * time + offset

    model = scp.Model(
        ramp, input_units={"time": "s", "gain": "V/s", "offset": "V"}, output_unit="V"
    )
    params = model.make_params(
        gain=scp.Parameter(expr="alpha + beta", unit="mV/s", backend_unit="V/s"),
        offset=scp.Parameter(
            expr="(alpha - beta)*duration", unit="mV", backend_unit="V"
        ),
    )
    params.add(
        "alpha",
        value=1500,
        min=100,
        max=5000,
        unit="mV/s",
        backend_unit="V/s",
        diagnostic_reference=2 * scp.ur.V / scp.ur.s,
        scale="log",
        log_reference=1 * scp.ur.V / scp.ur.s,
    )
    params.add(
        "beta",
        value=0.7,
        min=0.1,
        max=2,
        unit="V/s",
        backend_unit="mV/s",
        diagnostic_reference=1 * scp.ur.V / scp.ur.s,
    )
    params.add("duration", value=1000, unit="ms", backend_unit="s", vary=False)
    x = np.array([3000, 2000, 1300, 600, 200, 0.0])
    y = 3 * x + 1000 + np.sin(np.arange(x.size))
    data = scp.NDDataset(
        y, coordset=[scp.Coord(x, units="ms", rounding=False)], units="mV"
    )
    opt = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    result = opt.result
    definition, initial, names, spec, _ = _prepare_public_model(model, params)
    for name, value in result.fitted_parameters.items():
        spec.common_params[names[name]].value = value
    declared = _parameter_unit_maps(definition, initial, names)[0]
    plan = _compile_unit_parameter_plan(spec, declared)
    mapped = _prepare_linked_parameter_map(
        plan, spec, targets(names["gain"], names["offset"])
    )
    np.testing.assert_allclose(mapped.jacobian, [[1, 1000], [1, -1000]])
    design = np.column_stack([x / 1000, np.ones(x.size)])
    residual = y - result.fitted.data.ravel()
    expected = np.linalg.inv(design.T @ design) * sum(residual**2) / (x.size - 2)
    np.testing.assert_allclose(mapped.propagate(result.covariance), expected, rtol=1e-4)
    assert result.diagnostics["derived_uncertainty_status"] == "not_propagated"
    assert result.parameter_units == (scp.ur.mV / scp.ur.s, scp.ur.V / scp.ur.s)


@pytest.mark.parametrize("cause", ["active_bounds", "rank_deficient", "not_converged"])
def test_source_covariance_exclusions_are_not_replaced_by_derived_precision(cause):
    def line(x, slope=1.0, echo=2.0):
        return (slope + echo) * x

    model = scp.Model(line)
    params = model.make_params(echo=scp.Parameter(expr="2*slope"))
    params["slope"].set(value=1, min=0)
    if cause == "active_bounds":
        params["slope"].set(value=1.5, min=1)
    if cause == "rank_deficient":
        params.add("alpha", value=1, min=0)
        params.add("beta", value=1, min=0)
        params["slope"].set(expr="alpha + beta")
    x = np.linspace(0, 2, 31)
    y = -x if cause == "active_bounds" else 6 * x + 0.01 * np.sin(np.arange(x.size))
    data = scp.NDDataset(y, coordset=[scp.Coord(x, units="s")], units="V")
    options = {"max_fun_calls": 1} if cause == "not_converged" else {}
    opt = scp.Optimize(model=model, params=params, bounds_mode="native", **options).fit(
        data
    )
    result = opt.result
    assert result.covariance is None, result.diagnostics
    assert result.diagnostics["covariance_reason"] == cause
    names = opt._python_model_configuration[2]
    mapped = _prepare_linked_parameter_map(
        opt._parameter_plan, opt._model_spec, targets(names["echo"])
    )
    assert mapped.propagate(result.covariance) is None
    assert result.diagnostics["derived_uncertainty_status"] == "not_propagated"


@pytest.mark.parametrize(
    "source,alpha",
    [
        ("alpha*1e-300", 1e-100),
        ("alpha/1e300", 1e-100),
        ("(alpha)**3", 1e-200),
        ("(alpha*1e-200 + 2)*1e-200", 1.0),
        ("(alpha)**(-1)", 1e-200),
    ],
)
def test_unrepresentable_differentials_or_values_are_not_replaced_by_zero(
    source, alpha
):
    spec, plan = bank({"linked": source})
    spec.common_params["alpha"].value = alpha
    with pytest.raises((ValueError, ArithmeticError)):
        _prepare_linked_parameter_map(plan, spec, targets("linked"))


@pytest.mark.parametrize(
    "source,covariance",
    [
        ("alpha*1e200", np.eye(2)),
        ("alpha*1e-200", np.eye(2)),
    ],
)
def test_nonrepresentable_covariance_is_refused_without_touching_inputs(
    source, covariance
):
    spec, plan = bank({"linked": source})
    mapped = _prepare_linked_parameter_map(plan, spec, targets("linked"))
    original = covariance.copy()
    with pytest.raises(ValueError):
        mapped.propagate(covariance)
    np.testing.assert_array_equal(covariance, original)


def test_mixed_extended_covariance_sequences_are_checked_before_dtype_inference():
    if np.finfo(np.longdouble).nmant <= np.finfo(float).nmant:
        pytest.skip("No wider floating-point type")
    spec, plan = bank({"linked": "alpha + beta"})
    mapped = _prepare_linked_parameter_map(plan, spec, targets("linked"))
    value = np.longdouble(1) + np.finfo(np.longdouble).eps
    with pytest.raises(ValueError, match="precision"):
        mapped.propagate([[value, 0.0], [0.0, 1.0]])


def test_negative_base_integer_powers_and_zero_integer_powers_are_regular():
    spec, plan = bank(
        {"cube": "(alpha)**3", "linear": "(alpha)**1", "constant": "(alpha)**0"}
    )
    spec.common_params["alpha"].value = -2
    np.testing.assert_allclose(
        _prepare_linked_parameter_map(plan, spec, targets("cube")).jacobian, [[12, 0]]
    )
    spec.common_params["alpha"].value = 0
    mapped = _prepare_linked_parameter_map(
        plan, spec, targets("cube", "linear", "constant")
    )
    np.testing.assert_array_equal(mapped.jacobian, [[0, 0], [1, 0], [0, 0]])


def test_covariance_normalization_handles_large_mixed_physical_scales_with_correlations():
    spec, plan = bank({"linked": "alpha*1e-150 + beta*1e150"})
    mapped = _prepare_linked_parameter_map(plan, spec, targets("linked"))
    covariance = np.array([[1e300, 0.1], [0.1, 1e-300]])
    np.testing.assert_allclose(mapped.propagate(covariance), [[2.2]], rtol=1e-14)


def test_covariance_factorization_avoids_squaring_a_large_target_derivative_first():
    spec, plan = bank({"linked": "alpha*1e200"})
    mapped = _prepare_linked_parameter_map(plan, spec, targets("linked"))
    np.testing.assert_allclose(
        mapped.propagate(np.diag([1e-300, 1.0])), [[1e100]], rtol=1e-14
    )


def test_variable_exponent_is_not_treated_as_fixed_when_its_gradient_vanishes():
    spec, plan = bank({"linked": "(alpha)**(2 + beta*beta)"})
    spec.common_params["alpha"].value = -2
    spec.common_params["beta"].value = 0
    assert plan.resolve(spec).common_params["linked"].value == 4
    with pytest.raises(ValueError, match="Variable exponents"):
        _prepare_linked_parameter_map(plan, spec, targets("linked"))


def test_constant_zero_sqrt_requires_no_independent_derivative():
    spec, plan = bank({"linked": "sqrt(fixed)"}, math_functions=True)
    spec.common_params["fixed"].value = 0
    mapped = _prepare_linked_parameter_map(plan, spec, targets("linked"))
    np.testing.assert_array_equal(mapped.values, [0])
    np.testing.assert_array_equal(mapped.jacobian, [[0, 0]])


@pytest.mark.parametrize("value", [1.6e-162, 2.0**-520])
def test_subnormal_power_is_refused_instead_of_polluting_derivative_and_covariance(
    value,
):
    spec, plan = bank({"power": "(alpha)**2", "product": "alpha*alpha"})
    spec.common_params["alpha"].value = value
    resolved = plan.resolve(spec)
    assert (
        resolved.common_params["power"].value == resolved.common_params["product"].value
    )
    assert 0 < resolved.common_params["power"].value < np.finfo(float).tiny
    for selected in (targets("power", "product"), targets("power"), targets("product")):
        with pytest.raises(ValueError, match="Subnormal computed"):
            _prepare_linked_parameter_map(plan, spec, selected)


def test_identity_power_keeps_its_exact_derivative_even_at_a_subnormal_value():
    spec, plan = bank({"linked": "(alpha)**1"})
    spec.common_params["alpha"].value = np.nextafter(0.0, 1.0)
    mapped = _prepare_linked_parameter_map(plan, spec, targets("linked"))
    np.testing.assert_array_equal(mapped.jacobian, [[1, 0]])
    np.testing.assert_array_equal(mapped.propagate(np.eye(2)), [[1]])


@pytest.mark.parametrize(
    "source,value", [("sqrt(alpha*alpha)", 1.6e-162), ("exp(alpha)", -744.0)]
)
def test_rounded_subnormal_intermediates_do_not_reenter_regular_derivatives(
    source, value
):
    spec, plan = bank({"linked": source}, math_functions=True)
    spec.common_params["alpha"].value = value
    with pytest.raises(ValueError, match="Subnormal computed"):
        _prepare_linked_parameter_map(plan, spec, targets("linked"))


def test_subnormal_free_unit_normalization_is_outside_the_differential_bank():
    spec, plan = bank({"linked": "alpha"})
    spec.common_params["alpha"].value = 1e-23
    units = {p.identifier: "dimensionless" for p in plan.parameters}
    units[("common", "alpha")] = "percent**150"
    typed = _compile_unit_parameter_plan(spec, units)
    with pytest.raises(ValueError, match="Subnormal computed"):
        _prepare_linked_parameter_map(typed, spec, targets("linked"))
