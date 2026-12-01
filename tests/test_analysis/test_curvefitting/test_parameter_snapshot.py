"""Private named estimates checked against independent physical references."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
from dataclasses import replace

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._parameter_plan import _compile_parameter_plan
from spectrochempy.analysis.curvefitting._parameter_snapshot import (
    _PhysicalFreeCovariance,
)
from spectrochempy.analysis.curvefitting._parameter_snapshot import (
    _prepare_parameter_snapshot,
)
from spectrochempy.analysis.curvefitting._unit_parameter_plan import (
    _compile_unit_parameter_plan,
)


def bank(expressions, *, alpha=2.0):
    spec = _FitModelSpec(
        common_params={
            "alpha": _ParamSpec("alpha", alpha),
            "beta": _ParamSpec("beta", 3.0),
            "fixed": _ParamSpec("fixed", 4.0, vary=False),
            **{
                n: _ParamSpec(n, vary=False, reference=e)
                for n, e in expressions.items()
            },
        }
    )
    return spec, _compile_parameter_plan(spec, math_functions=True)


def binding(spec, plan, matrix, reason=None, units=None):
    base = getattr(plan, "plan", plan)
    free = tuple(p.identifier for p in base.parameters if not p.fixed)
    units = units or dict.fromkeys(s[2] for s in base.sources)
    names = {"p_" + s[0]: s[2] for s in base.sources}
    source = _PhysicalFreeCovariance(
        free,
        tuple(units[i] for i in free),
        [spec.common_params[i[1]].value for i in free],
        matrix,
        reason,
    )
    return {"names": names, "units": units, "covariance": source}


def test_correlated_links_and_fixed_values_with_owned_readonly_snapshot():
    spec, plan = bank(
        {
            "sum": "alpha + beta",
            "difference": "alpha - beta",
            "constant": "fixed",
            "alias": "sum",
        }
    )
    matrix = np.array([[4.0, 1.5], [1.5, 9.0]])
    inputs = binding(spec, plan, matrix)
    snapshot = _prepare_parameter_snapshot(plan, spec, **inputs)
    assert tuple(snapshot.params) == tuple(inputs["names"])
    assert snapshot.derived_uncertainty_status == "available"
    assert snapshot.params["p_sum"].stderr == pytest.approx(4)
    assert snapshot.params["p_difference"].stderr == pytest.approx(np.sqrt(10))
    assert snapshot.params["p_alias"].stderr == pytest.approx(4)
    assert snapshot.params["p_alpha"].stderr == 2
    assert snapshot.params["p_sum"].kind == "linked"
    assert snapshot.params["p_fixed"].kind == "fixed"
    for key, status in [("p_fixed", "fixed"), ("p_constant", "constant_relation")]:
        assert snapshot.params[key].stderr is None
        assert snapshot.params[key].uncertainty_status == status
    assert snapshot.params["p_sum"].unit is None
    with pytest.raises(TypeError):
        snapshot.params["p_sum"] = None
    with pytest.raises(FrozenInstanceError):
        snapshot.params["p_sum"].value = 999
    with pytest.raises(KeyError):
        snapshot.params["sum"]
    matrix[:] = 0
    spec.common_params["alpha"].value = 100
    inputs["names"].clear()
    assert snapshot.params["p_sum"].value == 5
    assert snapshot.params["p_sum"].stderr == pytest.approx(4)
    assert not inputs["covariance"].matrix.flags.writeable


@pytest.mark.parametrize(
    "reason", ["near_bounds", "rank_deficient", "not_converged", "missing_jacobian"]
)
def test_source_absence_has_priority_without_losing_constants(reason):
    spec, plan = bank({"root": "sqrt(alpha)", "constant": "fixed"}, alpha=0)
    snapshot = _prepare_parameter_snapshot(
        plan, spec, **binding(spec, plan, None, reason)
    )
    for name in ("p_alpha", "p_root"):
        entry = snapshot.params[name]
        assert entry.stderr is None
        assert entry.uncertainty_status == "source_unavailable"
        assert entry.source_reason == reason
    assert snapshot.params["p_constant"].uncertainty_status == "constant_relation"
    assert snapshot.derived_uncertainty_status == "unavailable"


@pytest.mark.parametrize(
    "expression,status",
    [
        ("(alpha)**2", "first_order_flat"),
        ("alpha - alpha", "first_order_flat"),
        ("(alpha)**0", "first_order_flat"),
        ("sqrt(alpha)", "nonregular_relation"),
        ("(alpha)**beta", "unsupported_relation"),
    ],
)
def test_flat_nonregular_and_unsupported_target_do_not_hide_regular_alias(
    expression, status
):
    spec, plan = bank({"target": expression, "alias": "beta"}, alpha=0)
    snapshot = _prepare_parameter_snapshot(
        plan, spec, **binding(spec, plan, np.diag([4.0, 9.0]))
    )
    assert snapshot.params["p_target"].stderr is None
    assert snapshot.params["p_target"].uncertainty_status == status
    assert snapshot.params["p_alias"].stderr == 3
    assert snapshot.derived_uncertainty_status == "partial"


def test_subnormal_intermediate_refusal_is_structured_numeric_range():
    spec, plan = bank({"tiny": "(alpha)**2", "alias": "beta"}, alpha=1.6e-162)
    snapshot = _prepare_parameter_snapshot(
        plan, spec, **binding(spec, plan, np.diag([1e308, 9.0]))
    )
    assert snapshot.params["p_tiny"].uncertainty_status == "numeric_range"
    assert snapshot.params["p_alias"].stderr == 3


def test_zero_source_covariance_is_distinct_from_flat_relation():
    spec, plan = bank({"alias": "alpha", "flat": "alpha-alpha"})
    snapshot = _prepare_parameter_snapshot(
        plan, spec, **binding(spec, plan, np.zeros((2, 2)))
    )
    assert snapshot.params["p_alpha"].stderr == snapshot.params["p_alias"].stderr == 0
    assert snapshot.params["p_alias"].uncertainty_status == "available_first_order"
    assert snapshot.params["p_flat"].stderr is None


@pytest.mark.parametrize(
    "matrix",
    [
        np.eye(3),
        [[1, 2], [0, 1]],
        [[1, 1], [1, 1]],
        [[-1, 0], [0, 1]],
        [[True, 0], [0, 1]],
        np.ma.array(np.eye(2)),
        np.eye(2) * scp.ur.s,
    ],
)
def test_bad_source_covariance_is_configuration_error(matrix):
    spec, plan = bank({"alias": "alpha"})
    with pytest.raises(ValueError):
        binding(spec, plan, matrix)


@pytest.mark.parametrize(
    "change",
    ["order", "units", "values", "names", "missing_unit", "configuration", "reference"],
)
def test_binding_and_stale_plan_errors_are_not_swallowed(change):
    spec, plan = bank({"alias": "alpha"})
    inputs = binding(spec, plan, np.eye(2))
    source = inputs["covariance"]
    if change == "order":
        inputs["covariance"] = _PhysicalFreeCovariance(
            tuple(reversed(source.identifiers)),
            source.units,
            source.values[::-1],
            source.matrix,
        )
    elif change == "units":
        inputs["covariance"] = _PhysicalFreeCovariance(
            source.identifiers, (scp.ur.s, None), source.values, source.matrix
        )
    elif change == "values":
        spec.common_params["alpha"].value = 88
    elif change == "names":
        inputs["names"]["extra"] = ("common", "alpha")
    elif change == "missing_unit":
        inputs["units"].pop(("common", "fixed"))
    elif change == "configuration":
        spec.common_params["alpha"].bounds = (0, 10)
    else:
        spec.common_params["alias"].reference = "beta"
    with pytest.raises(ValueError):
        _prepare_parameter_snapshot(plan, spec, **inputs)


def test_dimensioned_chain_in_declared_units_and_wrong_backend_binding_refused():
    spec, _ = bank({"total": "alpha+beta", "seconds": "total"})
    units = {("common", n): scp.ur.s for n in spec.common_params}
    units[("common", "alpha")] = units[("common", "total")] = scp.ur.ms
    plan = _compile_unit_parameter_plan(spec, units)
    snapshot = _prepare_parameter_snapshot(
        plan, spec, **binding(spec, plan, [[4, 1.5], [1.5, 9]], units=units)
    )
    variance = 4 + 2 * 1000 * 1.5 + 1000**2 * 9
    assert snapshot.params["p_total"].value == pytest.approx(3002)
    assert snapshot.params["p_total"].stderr == pytest.approx(np.sqrt(variance))
    assert snapshot.params["p_seconds"].stderr == pytest.approx(
        np.sqrt(variance) / 1000
    )
    assert snapshot.params["p_seconds"].unit == scp.ur.s
    wrong = binding(spec, plan, np.eye(2), units=units)
    wrong["units"][("common", "alpha")] = scp.ur.s
    with pytest.raises(ValueError, match="exactly match"):
        _prepare_parameter_snapshot(plan, spec, **wrong)


def test_all_fixed_model_has_no_fictitious_covariance_or_experimental_precision():
    spec, _ = bank({"constant": "alpha+beta"})
    spec.common_params["alpha"].vary = spec.common_params["beta"].vary = False
    plan = _compile_parameter_plan(spec)
    snapshot = _prepare_parameter_snapshot(
        plan, spec, **binding(spec, plan, None, "no_free_parameters")
    )
    assert snapshot.derived_uncertainty_status == "not_applicable"
    assert all(p.stderr is None for p in snapshot.params.values())


@pytest.mark.parametrize(
    "mode,log", [("transform", False), ("native", False), ("native", True)]
)
def test_actual_fits_keep_public_arrays_and_snapshots_independent(mode, log):
    def ramp(x, slope=1.0, offset=0.0):
        return slope * x + offset

    model = scp.Model(ramp)
    params = model.make_params(
        slope=scp.Parameter(expr="alpha+beta"), offset=scp.Parameter(expr="alpha-beta")
    )
    params.add("alpha", value=1.5, min=0.1, max=5)
    params.add("beta", value=0.7, min=0.1, max=2)
    if log:
        params["alpha"].set(scale="log", log_reference=1)
    x = np.array([3, 2, 1.3, 0.6, 0.2, 0])
    y = 3 * x + 1 + 0.01 * np.sin(np.arange(x.size))
    data = scp.NDDataset(
        y,
        coordset=[scp.Coord(x, rounding=False)],
        mask=[False, True, False, False, False, False],
    )
    opt = scp.Optimize(model=model, params=params, bounds_mode=mode).fit(data)
    result = opt.result
    names = {
        n: ("common", key) for n, key in opt._python_model_configuration[2].items()
    }
    units = dict.fromkeys(s[2] for s in opt._parameter_plan.sources)
    source = _PhysicalFreeCovariance(
        tuple(names[n] for n in result.parameter_names),
        (None, None),
        [result.fitted_parameters[n] for n in result.parameter_names],
        result.covariance,
    )
    before = deepcopy(result.outputs)
    snapshot = _prepare_parameter_snapshot(
        opt._parameter_plan,
        opt._model_spec,
        names=names,
        units=units,
        covariance=source,
    )
    retained = x[[0, 2, 3, 4, 5]]
    design = np.column_stack([retained, np.ones(5)])
    residual = result.residuals.data.ravel()[[0, 2, 3, 4, 5]]
    expected = np.linalg.inv(design.T @ design) * sum(residual**2) / 3
    assert snapshot.params["slope"].stderr == pytest.approx(
        np.sqrt(expected[0, 0]), rel=2e-5
    )
    assert snapshot.params["offset"].stderr == pytest.approx(
        np.sqrt(expected[1, 1]), rel=2e-5
    )
    assert tuple(snapshot.params) == tuple(result.fitted_parameters)
    np.testing.assert_array_equal(
        result.stderr, [snapshot.params[n].stderr for n in result.parameter_names]
    )
    assert result.covariance.shape == (2, 2)
    assert result.derived_uncertainty_status == "not_propagated"
    assert not hasattr(result, "params")
    assert result.fitted_parameters == before["fitted_parameters"]
    value = snapshot.params["slope"].value
    result.fitted_parameters["slope"] = 999
    opt.fit(data * 2)
    assert snapshot.params["slope"].value == value
    assert params["alpha"].value == 1.5


def test_available_source_without_links_and_unavailable_source_reason_validation():
    spec, plan = bank({})
    snap = _prepare_parameter_snapshot(plan, spec, **binding(spec, plan, np.eye(2)))
    assert snap.derived_uncertainty_status == "not_applicable"
    with pytest.raises(ValueError, match="requires a reason"):
        binding(spec, plan, None)
    with pytest.raises(ValueError, match="absence reason"):
        binding(spec, plan, np.eye(2), "rank_deficient")
    fallback = deepcopy(plan)
    with pytest.raises(ValueError, match="qualified canonical"):
        _prepare_parameter_snapshot(
            replace(fallback, fallback=True), spec, **binding(spec, plan, np.eye(2))
        )


def test_dimensioned_additive_fit_binds_declared_units_and_public_names():
    from spectrochempy.analysis.curvefitting._model_units import _parameter_unit_maps
    from spectrochempy.analysis.curvefitting.model import _prepare_public_model

    def slope(time, gain=1.0):
        return gain * time

    def baseline(time, offset=0.5):
        return offset + 0 * time

    model = scp.Model(
        slope, prefix="peak_", input_units={"time": "s", "gain": "V/s"}, output_unit="V"
    ) + scp.Model(
        baseline,
        prefix="bg_",
        input_units={"time": "s", "offset": "V"},
        output_unit="V",
    )
    params = model.make_params(
        peak_gain=scp.Parameter(expr="alpha+beta", unit="mV/s", backend_unit="V/s"),
        bg_offset=scp.Parameter(
            expr="(alpha-beta)*duration", unit="mV", backend_unit="V"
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
    data = scp.NDDataset(
        3 * x + 1000 + np.sin(np.arange(x.size)),
        coordset=[scp.Coord(x, units="ms", rounding=False)],
        units="mV",
        mask=[False, True, False, False, False, False],
    )
    opt = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    result = opt.result
    definition, initial, public, spec, _ = _prepare_public_model(model, params)
    for name, value in result.fitted_parameters.items():
        spec.common_params[public[name]].value = value
    units = _parameter_unit_maps(definition, initial, public)[0]
    plan = _compile_unit_parameter_plan(spec, units)
    names = {name: ("common", key) for name, key in public.items()}
    source = _PhysicalFreeCovariance(
        tuple(names[n] for n in result.parameter_names),
        result.parameter_units,
        [result.fitted_parameters[n] for n in result.parameter_names],
        result.covariance,
    )
    snap = _prepare_parameter_snapshot(
        plan, spec, names=names, units=units, covariance=source
    )
    valid = np.array([0, 2, 3, 4, 5])
    design = np.column_stack([x[valid] / 1000, np.ones(5)])
    residual = result.residuals.data.ravel()[valid]
    expected = np.linalg.inv(design.T @ design) * sum(residual**2) / 3
    assert snap.params["peak_gain"].stderr == pytest.approx(
        np.sqrt(expected[0, 0]), rel=1e-4
    )
    assert snap.params["bg_offset"].stderr == pytest.approx(
        np.sqrt(expected[1, 1]), rel=1e-4
    )
    assert snap.params["peak_gain"].unit == scp.ur.mV / scp.ur.s
    assert snap.params["bg_offset"].unit == scp.ur.mV
    assert snap.params["duration"].stderr is None
    np.testing.assert_allclose(
        [snap.params[n].value for n in public],
        [result.fitted_parameters[n] for n in public],
        rtol=8 * np.finfo(float).eps,
        atol=0,
    )
    assert result.stderr.shape == (2,)
    assert result.derived_uncertainty_status == "not_propagated"


def test_free_binding_refuses_precision_loss_masks_and_wrong_shapes():
    ids = (("common", "alpha"),)
    for values in ([True], [2**53 + 1], [1j], np.ma.array([1.0]), [[1.0]], [np.inf]):
        with pytest.raises(ValueError):
            _PhysicalFreeCovariance(ids, (None,), values, [[1.0]])


@pytest.mark.parametrize("reverse", [False, True])
def test_unrelated_subnormal_source_conversion_does_not_contaminate_regular_target(
    reverse,
):
    spec, _ = bank({"tiny": "alpha", "regular": "beta"}, alpha=1e-305)
    if reverse:
        spec.common_params = dict(reversed(list(spec.common_params.items())))
    units = {("common", n): scp.ur.s for n in spec.common_params}
    units[("common", "alpha")] = units[("common", "tiny")] = scp.ur.ms
    plan = _compile_unit_parameter_plan(spec, units)
    snapshot = _prepare_parameter_snapshot(
        plan, spec, **binding(spec, plan, np.eye(2), units=units)
    )
    assert snapshot.params["p_tiny"].uncertainty_status == "numeric_range"
    assert snapshot.params["p_tiny"].stderr is None
    assert snapshot.params["p_regular"].uncertainty_status == "available_first_order"
    assert snapshot.params["p_regular"].stderr == 1
    assert snapshot.derived_uncertainty_status == "partial"
