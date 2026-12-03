"""Private unit resolver in the canonical backend, with no public route selection."""

import pickle
from copy import deepcopy
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._callable_spec import _callable_model_spec
from spectrochempy.analysis.curvefitting._callable_units import _bind_callable_units
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._parameter_coordinates import (
    _ParameterCoordinates,
)
from spectrochempy.analysis.curvefitting._parameter_plan import _ParameterPlan
from spectrochempy.analysis.curvefitting._prepared_parameter import _ParameterLayout
from spectrochempy.analysis.curvefitting._unit_parameter_plan import (
    _compile_unit_parameter_plan,
)
from spectrochempy.core.units import ur


def _magnitude(value, source, target):
    return float(ur.Quantity(value, source).to(target).magnitude)


def _ramp(time, slope, offset):
    return slope * time + offset


def _prepare(axis="ms", observed="mV", gradient="mV/s", floor="mV", **overrides):
    function = _bind_callable_units(
        _ramp,
        input_units={"time": "s", "slope": "V/s", "offset": "V"},
        parameter_units={"slope": "V/s", "offset": "V"},
        coordinate_unit=axis,
        output_unit="V",
        observation_unit=observed,
    )
    common = {
        "gradient": _ParamSpec(
            "gradient",
            _magnitude(1.7, "V/s", gradient),
            bounds=tuple(_magnitude(v, "V/s", gradient) for v in (0.5, 5)),
        ),
        "floor": _ParamSpec(
            "floor",
            _magnitude(0.15, "V", floor),
            bounds=tuple(_magnitude(v, "V", floor) for v in (0, 0.5)),
        ),
        "pedestal": _ParamSpec("pedestal", 0.4, vary=False),
    }
    spec, registry = _callable_model_spec(
        function,
        {
            "slope": _ParamSpec("slope", vary=False, reference="gradient"),
            "offset": _ParamSpec("offset", vary=False, reference="floor + pedestal"),
        },
        label="signal",
        common_params=common,
    )
    units = {
        ("common", "gradient"): gradient,
        ("common", "floor"): floor,
        ("common", "pedestal"): "V",
        ("components", "signal", "slope"): "V/s",
        ("components", "signal", "offset"): "V",
    }
    prepared = _compile_unit_parameter_plan(spec, units)
    configuration = {
        "backend_units": units,
        "diagnostic_references": {
            ("common", "gradient"): 2 * ur.V / ur.s,
            ("common", "floor"): 0.1 * ur.V,
        },
        "usermodels": registry,
    }
    configuration.update(overrides)
    opt = scp.Optimize._from_unit_model_spec(spec, **configuration)
    return opt, prepared, units


def test_backend_adapter_retains_layout_resolver_and_owned_snapshots():
    opt, qualified, _ = _prepare()
    plan = qualified.as_backend_plan()
    assert isinstance(plan, _ParameterPlan)
    assert plan.parameters == qualified.plan.parameters
    assert plan.sources == qualified.plan.sources
    assert plan.definition_signature == qualified.plan.definition_signature
    assert plan.math_functions
    assert plan.vector_compatible
    for copied in (plan, deepcopy(plan), pickle.loads(pickle.dumps(plan))):  # noqa: S301
        resolved = copied.resolve(opt._model_spec)
        assert resolved.components[0].params["slope"].value == pytest.approx(1.7)
        assert resolved.components[0].params["offset"].value == pytest.approx(0.55)
        resolved.common_params["gradient"].value = -1
    assert opt._model_spec.common_params["gradient"].value == 1700
    with pytest.raises(FrozenInstanceError):
        plan.unit_plan = None
    changed = deepcopy(opt._model_spec)
    changed.common_params["floor"].bounds = (-1, 1000)
    with pytest.raises(ValueError, match="configuration changed"):
        plan.resolve(changed)
    changed = deepcopy(opt._model_spec)
    changed.components[0].params["slope"].reference = "2*gradient"
    with pytest.raises(ValueError, match="definition changed"):
        plan.resolve(changed)


@pytest.mark.parametrize(
    "axis,observed,gradient,floor",
    [("ms", "mV", "mV/s", "mV"), ("s", "V", "V/s", "V"), ("us", "uV", "uV/s", "uV")],
)
@pytest.mark.parametrize("mode", ["native", "lin", "log"])
@pytest.mark.parametrize("descending", [False, True])
def test_unit_backend_fit_covariance_and_reference_diagnostic(
    monkeypatch, axis, observed, gradient, floor, mode, descending
):
    import spectrochempy.analysis.curvefitting.optimize as module

    opt, qualified, units = _prepare(axis, observed, gradient, floor)
    original_optimize = module._optimize
    contexts = []

    def optimize(*args, **kwargs):
        plan = kwargs["parameter_plan"]
        assert plan.unit_plan.declarations == qualified.declarations
        context = kwargs["reference_stationarity"]
        assert kwargs["reference_covariance"] is True
        contexts.append(context)
        if mode != "native":
            free = tuple(p for p in plan.parameters if not p.fixed)
            kwargs["parameter_coordinates"] = _ParameterCoordinates(
                _ParameterLayout(plan.parameters),
                tuple(
                    "log" if mode == "log" and p.name == "gradient" else "lin"
                    for p in free
                ),
                tuple(
                    _magnitude(2, "V/s", gradient)
                    if mode == "log" and p.name == "gradient"
                    else None
                    for p in free
                ),
            )
        return original_optimize(*args, **kwargs)

    monkeypatch.setattr(module, "_optimize", optimize)
    seconds = np.array([0, 0.1, 0.25, 0.6, 1, 1.4, 2])
    if descending:
        seconds = seconds[::-1]
    x = seconds * _magnitude(1, "s", axis)
    volts = 2 * seconds + 0.5 + 0.001 * np.cos(np.arange(x.size))
    y = volts * _magnitude(1, "V", observed)
    mask = np.array([False, True, False, False, False, False, False])
    data = scp.NDDataset(
        y, coordset=[scp.Coord(x, units=axis)], units=observed, mask=mask
    )
    opt.fit(data)
    result = opt.result
    assert len(contexts) == 1
    assert result.covariance is not None, result.diagnostics
    assert result.diagnostics["covariance_reason"] is None
    np.testing.assert_array_equal(result.fitted.mask.ravel(), mask)
    residual = y[~mask] - result.fitted.data.ravel()[~mask]
    j = np.column_stack(
        [
            np.full((~mask).sum(), _magnitude(1, floor, observed)),
            seconds[~mask] * _magnitude(1, gradient, f"{observed}/s"),
        ]
    )
    covariance = np.linalg.inv(j.T @ j) * np.sum(residual**2) / ((~mask).sum() - 2)
    np.testing.assert_allclose(result.covariance, covariance, rtol=2e-4)
    np.testing.assert_allclose(result.stderr, np.sqrt(np.diag(covariance)), rtol=2e-4)
    np.testing.assert_array_equal(data.mask, mask)
    assert data.units == ur.Unit(observed)
    assert data.x.units == ur.Unit(axis)
    assert qualified.plan.parameters == contexts[0].plan.parameters


@pytest.mark.parametrize(
    "options",
    [
        {"bounds_mode": "transform"},
        {"method": "simplex"},
        {"autobase": True},
        {"autoampl": True},
        {"amplitude_mode": "height"},
        {"warm_start": True},
        {"script": ""},
        {"peaks": []},
        {"diagnostic_references": {}},
        {"diagnostic_references": {("common", "floor"): 0.1 * ur.V}},
        {"backend_units": {}},
        {"model": scp.LinearModel()},
        {"model": lambda template, value: template},
        {"params": scp.Parameters()},
        {"parameters": {}},
        {"parameter_coordinates": {}},
        {"solver_options": {}},
        {"linear_amplitudes": True},
    ],
)
def test_private_constructor_refuses_incompatible_or_incomplete_configuration(options):
    with pytest.raises(ValueError):
        _prepare(**options)


@pytest.mark.parametrize("reference", [0 * ur.V, -1 * ur.V, 1 * ur.s, 1.0, True])
def test_private_constructor_requires_physical_positive_compatible_references(
    reference,
):
    with pytest.raises((ValueError, TypeError)):
        _prepare(
            diagnostic_references={
                ("common", "gradient"): 2 * ur.V / ur.s,
                ("common", "floor"): reference,
            }
        )


def test_configurations_and_reference_contexts_are_independent_across_fits():
    prototype, _, units = _prepare()
    supplied = deepcopy(prototype._model_spec)
    references = {
        ("common", "gradient"): 2 * ur.V / ur.s,
        ("common", "floor"): 0.1 * ur.V,
    }
    registry = {name: model() for name, model in prototype.usermodels.items()}
    first, second = (
        scp.Optimize._from_unit_model_spec(
            supplied,
            backend_units=units,
            diagnostic_references=references,
            usermodels=registry,
        )
        for _ in range(2)
    )
    units[("common", "gradient")] = "kg"
    references[("common", "floor")].ito("mV")
    references[("common", "floor")] = 0 * ur.kg
    supplied.common_params["gradient"].value = -1
    x = np.array([0, 100, 250, 600, 1000, 1400, 2000.0])
    one = scp.NDDataset(2 * x + 500, coordset=[scp.Coord(x, units="ms")], units="mV")
    two = scp.NDDataset(1.5 * x + 600, coordset=[scp.Coord(x, units="ms")], units="mV")
    first.fit(one)
    before = first.result
    first_context = first._parameter_plan
    second.fit(two)
    assert first.fp["gradient"] == pytest.approx(2000, rel=1e-8)
    assert second.fp["gradient"] == pytest.approx(1500, rel=1e-8)
    assert first.fp["floor"] == pytest.approx(100, rel=1e-8)
    assert second.fp["floor"] == pytest.approx(200, rel=1e-8)
    assert before.covariance is not None, before.diagnostics
    first.fit(two)
    assert first._parameter_plan is not first_context
    assert first.fp["gradient"] == pytest.approx(1500, rel=1e-8)
    np.testing.assert_allclose(before.fitted.data.ravel(), one.data, rtol=1e-8)
    assert prototype._model_spec.common_params["gradient"].value == 1700


def test_runtime_option_mutation_is_rejected_before_unit_model_evaluation():
    opt, _, _ = _prepare()
    opt.autoampl = True
    data = scp.NDDataset(
        [1.0, 2.0, 3.0], coordset=[scp.Coord([0.0, 1.0, 2.0], units="ms")], units="mV"
    )
    with pytest.raises(ValueError, match="Unit-aware"):
        opt.fit(data)
    assert not opt._fitted


def test_declared_to_backend_to_declared_free_covariance_uses_one_variance_factor():
    from dataclasses import replace

    from spectrochempy.analysis.curvefitting._parameter_units import (
        _bind_parameter_units,
    )
    from spectrochempy.analysis.curvefitting._unit_parameter_plan import _parameter

    prototype, qualified, units = _prepare()
    records = tuple(
        replace(p, unit=units[p.identifier]) for p in qualified.plan.parameters
    )
    backend_units = dict(units)
    backend_units[("common", "gradient")] = "V/s"
    backend_units[("common", "floor")] = "V"
    binding = _bind_parameter_units(records, backend_units)
    definition = deepcopy(prototype._model_spec)
    for record in binding.backend_layout.parameters:
        parameter = _parameter(definition, record.identifier)
        parameter.value, parameter.bounds = record.value, record.bounds
    opt = scp.Optimize._from_unit_model_spec(
        definition,
        backend_units=backend_units,
        diagnostic_references={
            ("common", "gradient"): 2 * ur.V / ur.s,
            ("common", "floor"): 0.1 * ur.V,
        },
        usermodels={name: model() for name, model in prototype.usermodels.items()},
    )
    seconds = np.array([2, 1.4, 1, 0.6, 0.25, 0.1, 0])
    y = 2000 * seconds + 500 + np.sin(np.arange(seconds.size))
    mask = np.array([False, True, False, False, False, False, False])
    data = scp.NDDataset(
        y, coordset=[scp.Coord(seconds * 1000, units="ms")], units="mV", mask=mask
    )
    opt.fit(data)
    result = opt.result
    assert result.covariance is not None, result.diagnostics
    values = binding.to_declared(
        [opt.fp[name] for name in binding.backend_layout.free_names]
    )
    j = np.column_stack([np.ones((~mask).sum()), seconds[~mask]])
    expected_values = np.linalg.lstsq(j, y[~mask] - 400, rcond=None)[0]
    np.testing.assert_allclose(values, expected_values, rtol=1e-8)
    residual = y[~mask] - result.fitted.data.ravel()[~mask]
    expected_covariance = (
        np.linalg.inv(j.T @ j) * np.sum(residual**2) / ((~mask).sum() - 2)
    )
    np.testing.assert_allclose(
        binding.declared_covariance(result.covariance), expected_covariance, rtol=1e-5
    )
    np.testing.assert_allclose(binding.declared_jacobian(opt.jacobian), -j, rtol=1e-6)
    assert prototype._model_spec.common_params["gradient"].value == 1700


def test_all_fixed_unit_model_is_evaluated_without_solver_or_reference_coordinates():
    prototype, _, units = _prepare()
    supplied = deepcopy(prototype._model_spec)
    supplied.common_params["gradient"].vary = False
    supplied.common_params["floor"].vary = False
    registry = {name: model() for name, model in prototype.usermodels.items()}
    opt = scp.Optimize._from_unit_model_spec(
        supplied, backend_units=units, diagnostic_references={}, usermodels=registry
    )
    x = np.array([0, 100, 250, 600, 1000, 1400, 2000.0])
    data = scp.NDDataset(1.7 * x + 550, coordset=[scp.Coord(x, units="ms")], units="mV")
    opt.fit(data)
    result = opt.result
    np.testing.assert_allclose(result.fitted.data.ravel(), data.data, rtol=1e-12)
    assert result.diagnostics["optimization_performed"] is False
    assert result.covariance is None
    assert opt._solver_artifacts["jacobian"] is None
    with pytest.raises(ValueError, match="Fixed parameters"):
        scp.Optimize._from_unit_model_spec(
            supplied,
            backend_units=units,
            diagnostic_references={("common", "floor"): 0.1 * ur.V},
            usermodels=registry,
        )


def test_two_components_convert_axes_outputs_and_share_only_explicit_links():
    from spectrochempy.analysis.curvefitting._callable_spec import _callable_models_spec

    def slope(time, gain):
        return gain * time

    def background(time, offset, drift):
        return offset + drift * time

    functions = {
        "signal": _bind_callable_units(
            slope,
            input_units={"time": "s", "gain": "V/s"},
            parameter_units={"gain": "V/s"},
            coordinate_unit="ms",
            output_unit="V",
            observation_unit="mV",
        ),
        "background": _bind_callable_units(
            background,
            input_units={"time": "ms", "offset": "mV", "drift": "mV/ms"},
            parameter_units={"offset": "V", "drift": "mV/ms"},
            coordinate_unit="ms",
            output_unit="mV",
            observation_unit="mV",
        ),
    }
    common = {
        "gradient": _ParamSpec("gradient", 1700, bounds=(500, 5000)),
        "floor": _ParamSpec("floor", 150, bounds=(0, 500)),
        "pedestal": _ParamSpec("pedestal", 0.4, vary=False),
    }
    spec, registry = _callable_models_spec(
        functions,
        {
            "signal": {"gain": _ParamSpec("gain", vary=False, reference="gradient")},
            "background": {
                "offset": _ParamSpec(
                    "offset", vary=False, reference="floor + pedestal"
                ),
                "drift": _ParamSpec("drift", vary=False, reference="gradient"),
            },
        },
        common_params=common,
    )
    units = {
        ("common", "gradient"): "mV/s",
        ("common", "floor"): "mV",
        ("common", "pedestal"): "V",
        ("components", "signal", "gain"): "V/s",
        ("components", "background", "offset"): "V",
        ("components", "background", "drift"): "mV/ms",
    }
    opt = scp.Optimize._from_unit_model_spec(
        spec,
        backend_units=units,
        diagnostic_references={
            ("common", "gradient"): 2 * ur.V / ur.s,
            ("common", "floor"): 0.1 * ur.V,
        },
        usermodels=registry,
    )
    seconds = np.array([2, 1.4, 1, 0.6, 0.25, 0.1, 0])
    y = 4000 * seconds + 500 + np.sin(np.arange(seconds.size))
    mask = np.array([False, True, False, False, False, False, False])
    data = scp.NDDataset(
        y, coordset=[scp.Coord(seconds * 1000, units="ms")], units="mV", mask=mask
    )
    opt.fit(data)
    result = opt.result
    j = np.column_stack([np.ones((~mask).sum()), 2 * seconds[~mask]])
    expected_values = np.linalg.lstsq(j, y[~mask] - 400, rcond=None)[0]
    np.testing.assert_allclose(
        [opt.fp["floor"], opt.fp["gradient"]], expected_values, rtol=1e-8
    )
    residual = y[~mask] - result.fitted.data.ravel()[~mask]
    expected_covariance = (
        np.linalg.inv(j.T @ j) * np.sum(residual**2) / ((~mask).sum() - 2)
    )
    np.testing.assert_allclose(result.covariance, expected_covariance, rtol=1e-5)
    assert common["gradient"].value == 1700
    assert spec.components[1].params["drift"].reference == "gradient"


def test_math_function_link_is_qualified_in_the_same_backend():
    prototype, _, units = _prepare(gradient="V/s", floor="V")
    spec = deepcopy(prototype._model_spec)
    del spec.common_params["gradient"]
    spec.common_params["root"] = _ParamSpec("root", np.log(1.7), bounds=(-2, 2))
    spec.common_params["calibration"] = _ParamSpec("calibration", 1, vary=False)
    spec.components[0].params["slope"].reference = "calibration*exp(root)"
    del units[("common", "gradient")]
    units[("common", "root")] = "dimensionless"
    units[("common", "calibration")] = "V/s"
    opt = scp.Optimize._from_unit_model_spec(
        spec,
        backend_units=units,
        diagnostic_references={
            ("common", "root"): 1 * ur.dimensionless,
            ("common", "floor"): 0.1 * ur.V,
        },
        usermodels={name: model() for name, model in prototype.usermodels.items()},
    )
    seconds = np.array([0, 0.1, 0.25, 0.6, 1, 1.4, 2])
    y = 2000 * seconds + 500 + np.sin(np.arange(seconds.size))
    data = scp.NDDataset(
        y, coordset=[scp.Coord(seconds * 1000, units="ms")], units="mV"
    )
    opt.fit(data)
    result = opt.result
    gain = np.exp(opt.fp["root"])
    assert gain == pytest.approx(2, abs=1e-3)
    j = np.column_stack([np.full(seconds.size, 1000), 1000 * gain * seconds])
    residual = y - result.fitted.data.ravel()
    expected_covariance = (
        np.linalg.inv(j.T @ j) * np.sum(residual**2) / (seconds.size - 2)
    )
    np.testing.assert_allclose(result.covariance, expected_covariance, rtol=1e-4)
    assert opt._parameter_plan.math_functions
    assert result.stderr.shape == (2,)


@pytest.mark.parametrize(
    "bad",
    [
        True,
        2**53 + 1,
        np.uint64(2**64 - 1),
        np.nan,
        np.inf,
        pytest.param(
            np.longdouble(1) + np.finfo(np.longdouble).eps,
            marks=pytest.mark.skipif(
                np.finfo(np.longdouble).nmant <= np.finfo(float).nmant,
                reason="Extended mantissa unavailable",
            ),
        ),
    ],
)
def test_fully_fixed_values_keep_the_float64_precision_and_range_gates(bad):
    prototype, _, units = _prepare()
    supplied = deepcopy(prototype._model_spec)
    supplied.common_params["gradient"].vary = False
    supplied.common_params["floor"].vary = False
    supplied.common_params["gradient"].bounds = (None, None)
    supplied.common_params["gradient"].value = bad
    with pytest.raises(ValueError):
        scp.Optimize._from_unit_model_spec(
            supplied,
            backend_units=units,
            diagnostic_references={},
            usermodels={name: model() for name, model in prototype.usermodels.items()},
        )
