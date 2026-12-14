"""Private estimator/result binding, with independent covariance references."""

from copy import deepcopy
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis._base._analysisbase import NotFittedError
from spectrochempy.analysis.curvefitting._python_result_snapshot import (
    _prepare_python_result_snapshot,
)


def data():
    x = np.array([3, 2, 1.3, 0.6, 0.2, 0.0])
    return scp.NDDataset(
        3 * x + 1 + 0.01 * np.sin(np.arange(x.size)),
        coordset=[scp.Coord(x, rounding=False)],
        mask=[False, True, False, False, False, False],
    )


def model_and_params(typed=False):
    def ramp(x, gain=2.0, offset=1.0):
        return gain * x + offset

    if not typed:
        model = scp.Model(ramp, prefix="p_")
        params = model.make_params(
            p_gain=scp.Parameter(expr="alpha+beta"),
            p_offset=scp.Parameter(expr="alpha-beta"),
        )
        params.add("alpha", value=1.5, min=0.1, max=5)
        params.add("beta", value=0.7, min=0.1, max=2)
    else:
        model = scp.Model(
            ramp,
            prefix="p_",
            input_units={"x": "s", "gain": "V/s", "offset": "V"},
            output_unit="V",
        )
        params = model.make_params(
            p_gain=scp.Parameter(expr="alpha+beta", unit="mV/s", backend_unit="V/s"),
            p_offset=scp.Parameter(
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
    return model, params


@pytest.mark.parametrize(
    "typed,mode,log",
    [
        (False, "transform", False),
        (False, "native", False),
        (False, "native", True),
        (True, "native", False),
        (True, "native", True),
    ],
)
def test_private_route_projects_canonical_values_and_free_arrays_exactly(
    typed, mode, log, monkeypatch
):
    model, params = model_and_params(typed)
    if log:
        params["alpha"].set(
            scale="log", log_reference=1 * scp.ur.V / scp.ur.s if typed else 1
        )
    ds = data()
    if typed:
        ds = scp.NDDataset(
            ds.data * 1000,
            coordset=[scp.Coord(ds.x.data * 1000, units="ms", rounding=False)],
            units="mV",
            mask=ds.mask,
        )
    opt = scp.Optimize(model=model, params=params, bounds_mode=mode).fit(ds)
    from spectrochempy.analysis.curvefitting import optimize as module

    covariance_calls = []
    original = module._compute_covariance_matrix

    def counted(*args, **kwargs):
        covariance_calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "_compute_covariance_matrix", counted)
    result, snap = opt._result_with_parameter_snapshot()
    assert len(covariance_calls) == 1
    assert tuple(snap.params) == tuple(opt.initial_params)
    assert all(snap.params[n].value == v for n, v in result.fitted_parameters.items())
    assert snap.params["p_gain"].kind == "linked"
    assert snap.derived_uncertainty_status == "available"
    assert result.derived_uncertainty_status == "available"
    assert hasattr(result, "params")
    np.testing.assert_array_equal(
        result.stderr, [snap.params[n].stderr for n in result.parameter_names]
    )
    assert result.covariance.shape == (2, 2)
    valid = np.array([0, 2, 3, 4, 5])
    x = ds.x.data[valid] / (1000 if typed else 1)
    design = np.column_stack([x, np.ones(5)])
    residual = result.residuals.data.ravel()[valid]
    expected = np.linalg.inv(design.T @ design) * sum(residual**2) / 3
    assert snap.params["p_gain"].stderr == pytest.approx(
        np.sqrt(expected[0, 0]), rel=1e-4
    )
    assert snap.params["p_offset"].stderr == pytest.approx(
        np.sqrt(expected[1, 1]), rel=1e-4
    )
    if typed:
        assert snap.params["p_gain"].unit == scp.ur.mV / scp.ur.s
        assert snap.params["duration"].stderr is None
    retained = {n: p.value for n, p in snap.params.items()}
    result.fitted_parameters["p_gain"] = 999
    params["alpha"].set(value=1 if not typed else 1000)
    opt.fit(ds * 1.1)
    assert {n: p.value for n, p in snap.params.items()} == retained
    with pytest.raises(TypeError):
        snap.params["new"] = None
    with pytest.raises(FrozenInstanceError):
        snap.params["p_gain"].value = 0


@pytest.mark.parametrize("cause", ["active_bounds", "rank_deficient", "not_converged"])
def test_source_exclusions_keep_the_existing_result_reason(cause):
    def line(x, slope=1.0, echo=2.0):
        return (slope + echo) * x

    model = scp.Model(line)
    params = model.make_params(slope=1, echo=scp.Parameter(expr="slope"))
    if cause == "active_bounds":
        params["slope"].set(min=0, max=5)
    if cause == "rank_deficient":
        params["echo"].set(expr=None, value=2, vary=True)
    x = np.linspace(0, 2, 31)
    ds = scp.NDDataset(
        -x if cause == "active_bounds" else 6 * x + 0.01 * np.sin(np.arange(x.size)),
        coordset=[scp.Coord(x)],
    )
    opt = scp.Optimize(
        model=model,
        params=params,
        bounds_mode="native",
        **({"max_fun_calls": 1} if cause == "not_converged" else {}),
    ).fit(ds)
    result, snap = opt._result_with_parameter_snapshot()
    assert result.covariance is None
    assert result.covariance_reason == cause
    for n in result.parameter_names:
        assert snap.params[n].stderr is None
        assert snap.params[n].source_reason == cause
    if cause != "rank_deficient":
        assert snap.params["echo"].source_reason == cause


@pytest.mark.parametrize(
    "matrix", [np.ones((2, 2)), np.diag([0.0, 1.0]), [[1, 2], [2, 1]]]
)
def test_source_outside_private_bank_preserves_free_errors_without_repair(matrix):
    model, params = model_and_params()
    opt = scp.Optimize(model=model, params=params).fit(data())
    result = opt.result
    result._covariance = np.array(matrix, dtype=float)
    original = result.covariance.copy()
    snap = _prepare_python_result_snapshot(
        opt._python_model_configuration, opt._model_spec, result
    )
    for index, name in enumerate(result.parameter_names):
        assert snap.params[name].stderr == result.stderr[index]
        assert snap.params[name].uncertainty_status == "available"
    assert snap.params["p_gain"].stderr is None
    assert snap.params["p_gain"].source_reason == "source_outside_bank"
    assert snap.derived_uncertainty_status == "unavailable"
    np.testing.assert_array_equal(result.covariance, original)
    assert result.derived_uncertainty_status == "available"


@pytest.mark.parametrize(
    "kind",
    [
        "shape",
        "units",
        "order",
        "values",
        "asymmetry",
        "reason",
        "asymmetry_zero",
        "asymmetry_negative",
        "asymmetry_overflow",
    ],
)
def test_bad_bindings_remain_errors(kind):
    model, params = model_and_params()
    opt = scp.Optimize(model=model, params=params).fit(data())
    result = opt.result
    config = deepcopy(opt._python_model_configuration)
    if kind == "shape":
        result._covariance = np.eye(3)
    elif kind == "units":
        config[1]["alpha"]._unit = scp.ur.s
    elif kind == "order":
        result.outputs["parameter_names"] = tuple(reversed(result.parameter_names))
    elif kind == "values":
        result.outputs["fitted_parameters"] = {"unknown": 1}
    elif kind == "reason":
        result.diagnostics["covariance_reason"] = "rank_deficient"
    elif kind == "asymmetry_zero":
        result._covariance = np.array([[0, 1], [0, 1]])
    elif kind == "asymmetry_negative":
        result._covariance = np.array([[-1, 1], [0, 1]])
    elif kind == "asymmetry_overflow":
        result._covariance = np.array([[1e-300, 1e300], [0, 1e-300]])
    else:
        result._covariance = np.array([[1, 0.5], [0, 1]])
    with pytest.raises((ValueError, TypeError)):
        _prepare_python_result_snapshot(config, opt._model_spec, result)


def test_all_fixed_and_dry_results_do_not_create_covariance():
    model, params = model_and_params()
    params["alpha"].set(vary=False)
    params["beta"].set(vary=False)
    opt = scp.Optimize(model=model, params=params).fit(data())
    result, snap = opt._result_with_parameter_snapshot()
    assert result.covariance is None
    assert snap.derived_uncertainty_status == "not_applicable"
    assert all(p.stderr is None for p in snap.params.values())
    model, params = model_and_params()
    result, snap = (
        scp.Optimize(model=model, params=params, dry=True)
        .fit(data())
        ._result_with_parameter_snapshot()
    )
    assert result.covariance is None
    assert snap.params["p_gain"].stderr is None


def test_common_and_prefit_are_not_private_python_entries():
    with pytest.raises(NotFittedError, match="fit method"):
        scp.Optimize()._result_with_parameter_snapshot()
    script = """MODEL: line
shape: gaussianmodel
$ ampl: 1.0, 0.0, none
* pos: 1.0, -10, 10
* width: 1.0, 0.1, 10
"""
    opt = scp.Optimize(script=script).fit(data())
    with pytest.raises(ValueError, match="Python 1D Model"):
        opt._result_with_parameter_snapshot()
    assert not hasattr(opt.result, "params")


def test_linked_value_projection_retains_last_bit_and_does_not_call_user_function():
    model, params = model_and_params(True)
    ds = data()
    ds = scp.NDDataset(
        ds.data * 1000,
        coordset=[scp.Coord(ds.x.data * 1000, units="ms", rounding=False)],
        units="mV",
        mask=ds.mask,
    )
    opt = scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds)
    result = opt.result
    result.fitted_parameters["p_gain"] = np.nextafter(
        result.fitted_parameters["p_gain"], np.inf
    )
    canonical = dict(result.fitted_parameters)
    model, initial, public = opt._python_model_configuration

    def forbidden(*args, **kwargs):
        raise AssertionError("Snapshot preparation must not evaluate the user model")

    model._parts = tuple(
        (forbidden, prefix, defaults) for _, prefix, defaults in model._parts
    )
    snapshot = _prepare_python_result_snapshot(
        (model, initial, public), opt._model_spec, result
    )
    assert {n: p.value for n, p in snapshot.params.items()} == canonical


def test_nd_callback_result_is_preserved_and_private_python_route_rejected():
    ds = scp.NDDataset(
        np.full((4, 6), 2.0),
        coordset=[scp.Coord(np.arange(4)), scp.Coord(np.arange(6))],
    )

    def callback(template, gain):
        return np.full(template.shape, gain)

    opt = scp.Optimize(model=callback, parameters={"gain": {"value": 1.0}}).fit(ds)
    before = opt.result
    with pytest.raises(ValueError, match="Python 1D Model"):
        opt._result_with_parameter_snapshot()
    assert opt.result.parameter_names == before.parameter_names
    np.testing.assert_array_equal(opt.result.fitted.data, before.fitted.data)
    assert not hasattr(opt.result, "params")


@pytest.mark.parametrize("typed", [False, True])
def test_old_result_cannot_be_bound_to_a_different_fit_state(typed):
    model, params = model_and_params(typed)
    ds = data()
    if typed:
        ds = scp.NDDataset(
            ds.data * 1000,
            coordset=[scp.Coord(ds.x.data * 1000, units="ms", rounding=False)],
            units="mV",
            mask=ds.mask,
        )
    opt = scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds)
    old = opt.result
    opt.fit(ds * 1.1)
    with pytest.raises(ValueError, match="fitted state"):
        _prepare_python_result_snapshot(
            opt._python_model_configuration, opt._model_spec, old
        )


def test_canonical_root_survives_declared_roundtrip_outside_domain():
    def root_profile(x, height=1.0):
        return height + np.zeros_like(x)

    model = scp.Model(
        root_profile, input_units={"x": "s", "height": "s**0.5"}, output_unit="s**0.5"
    )
    params = model.make_params(
        height=scp.Parameter(
            expr="sqrt(alpha+beta-gamma)", unit="s**0.5", backend_unit="s**0.5"
        )
    )
    params.add(
        "alpha",
        value=float.fromhex("0x1.fea3eaa996dd6p+12"),
        unit="ms",
        backend_unit="s",
        vary=False,
    )
    params.add(
        "beta",
        value=float.fromhex("0x1.cc085de4d7956p+2"),
        unit="s",
        backend_unit="ms",
        vary=False,
    )
    params.add(
        "gamma",
        value=float.fromhex("0x1.dff20b2d88b2ap+13"),
        unit="ms",
        backend_unit="s",
        vary=False,
    )
    ds = scp.NDDataset(
        np.zeros(6), coordset=[scp.Coord(np.arange(6), units="s")], units="s**0.5"
    )
    opt = scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds)
    canonical = opt.result
    assert np.isfinite(canonical.fitted_parameters["height"])
    reported = canonical.fitted_parameters
    assert reported["alpha"] * 0.001 + reported["beta"] - reported["gamma"] * 0.001 < 0
    result, snap = opt._result_with_parameter_snapshot()
    assert snap.params["height"].value == result.fitted_parameters["height"]
    assert snap.params["height"].uncertainty_status == "constant_relation"


@pytest.mark.parametrize("typed", [False, True])
def test_public_selected_estimate_renders_with_bound_name_and_survives_copy(typed):
    from dataclasses import asdict
    from dataclasses import fields
    from pickle import dumps
    from pickle import loads

    model, params = model_and_params(typed)
    dataset = data()
    if typed:
        dataset.units = "V"
        dataset.x.units = "s"
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native")
        .fit(dataset)
        .result
    )
    estimate = result.params["p_gain"]
    original = asdict(estimate)
    html = estimate._repr_html_()
    assert "p_gain" in html
    assert "local first-order approximation" in html
    if typed:
        assert estimate.unit == scp.ur.mV / scp.ur.s
        assert format(estimate.unit, "~") in html
    else:
        assert estimate.unit is None and "not declared" in html
    assert "p_gain" in repr(estimate)
    assert asdict(estimate) == original
    assert [field.name for field in fields(estimate)] == [
        "value",
        "unit",
        "kind",
        "stderr",
        "uncertainty_status",
        "source_reason",
    ]
    for restored in (deepcopy(result), loads(dumps(result))):
        selected = restored.params["p_gain"]
        assert asdict(selected) == original
        assert selected._repr_html_() == html
        with pytest.raises(FrozenInstanceError):
            selected.value = 0
    assert estimate.value == result.fitted_parameters["p_gain"]
