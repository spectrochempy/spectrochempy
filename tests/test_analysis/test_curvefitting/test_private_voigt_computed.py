"""Private Voigt-owned height through composition, units and named snapshots."""

import math
from copy import deepcopy

import numpy as np
import pytest
from scipy.special import voigt_profile

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._computed_model import (
    _with_computed_quantities,
)
from spectrochempy.analysis.curvefitting._continuous_profiles import _voigt_area_model
from spectrochempy.analysis.curvefitting._expression_functions import (
    _PrivateExpressionFunction,
)
from spectrochempy.analysis.curvefitting._voigt_center import _VoigtCenterDensity


def peak(typed=False, prefix="p_"):
    return _voigt_area_model(
        prefix=prefix, **({"axis_unit": "Hz", "signal_unit": "V"} if typed else {})
    )


def configured(model, typed=False):
    factors = {"area": 0.001, "center": 0.001, "sigma": 1000, "gamma": 0.001}
    units = {"area": "mV*Hz", "center": "mHz", "sigma": "kHz", "gamma": "mHz"}
    params = model.make_params(
        **{
            "p_" + name: scp.Parameter(
                value / factors[name],
                unit=units[name],
                backend_unit="V*Hz" if name == "area" else "Hz",
                diagnostic_reference=1 * scp.ur("V*Hz" if name == "area" else "Hz"),
            )
            if typed
            else value
            for name, value in [
                ("area", 2.3),
                ("center", 0.1),
                ("sigma", 0.55),
                ("gamma", 0.3),
            ]
        }
    )
    for name in ("sigma", "gamma"):
        params["p_" + name].set(
            min=0.05 / (factors[name] if typed else 1),
            max=2 / (factors[name] if typed else 1),
        )
    return params


def dataset(typed=False, sign=1):
    x = np.linspace(-5, 5, 121)[::-1]
    y = sign * 2.8 * voigt_profile(x - 0.2, 0.7, 0.4) + 0.0001 * np.cos(
        np.arange(x.size)
    )
    return scp.NDDataset(
        y * (1000 if typed else 1),
        units="mV" if typed else None,
        coordset=[
            scp.Coord(
                x * (1000 if typed else 1),
                units="mHz" if typed else None,
                rounding=False,
            )
        ],
        mask=np.arange(x.size) % 17 == 0,
    )


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_owned_height_value_and_covariance_include_all_width_terms(typed, sign):
    model = peak(typed)
    params = configured(model, typed)
    params["p_area"].set(value=params["p_area"].value * sign)
    ds = dataset(typed, sign)
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds)
    result = fit.result
    height = result.params["p_height"]
    factors = (
        {"p_area": 0.001, "p_center": 0.001, "p_sigma": 1000, "p_gamma": 0.001}
        if typed
        else dict.fromkeys(result.parameter_names, 1)
    )
    a, s, g = (
        result.params["p_" + n].value * factors["p_" + n]
        for n in ("area", "sigma", "gamma")
    )
    c = voigt_profile(0, s, g)

    def derivative(index):
        widths = [s, g]
        h = widths[index] * 1e-4
        values = []
        for step in (2, 1, -1, -2):
            v = widths.copy()
            v[index] += step * h
            values.append(voigt_profile(0, *v))
        return (-values[0] + 8 * values[1] - 8 * values[2] + values[3]) / (12 * h)

    physical = {
        "p_area": c,
        "p_center": 0,
        "p_sigma": a * derivative(0),
        "p_gamma": a * derivative(1),
    }
    gradient = np.array([physical[n] * factors[n] for n in result.parameter_names])
    assert height.value == pytest.approx(a * c, rel=2e-13)
    assert height.stderr == pytest.approx(
        math.sqrt(gradient @ result.covariance @ gradient), rel=2e-7
    )
    assert (
        height.kind == "linked" and height.uncertainty_status == "available_first_order"
    )
    assert height.unit == (scp.ur.V if typed else None)
    diagonal = math.sqrt(np.sum(gradient**2 * np.diag(result.covariance)))
    assert not np.isclose(height.stderr, diagonal, rtol=0.01, atol=0)
    plain = params.copy()
    for name in model._computed_quantities:
        del plain[name]
    reference = scp.Optimize(
        model=model._source_model, params=plain, bounds_mode="native"
    ).fit(ds)
    np.testing.assert_array_equal(result.covariance, reference.result.covariance)
    np.testing.assert_array_equal(result.stderr, reference.result.stderr)
    np.testing.assert_array_equal(fit.jacobian, reference.jacobian)
    np.testing.assert_array_equal(
        result.residuals.data, reference.result.residuals.data
    )
    retained = result.params
    copied = deepcopy(fit)
    copied.fit(ds * 1.2)
    assert copied.result.params["p_height"].value == pytest.approx(
        height.value * 1.2, rel=2e-5
    )
    assert retained["p_height"].value == height.value
    assert params["p_area"].value == sign * (2300 if typed else 2.3)
    assert "p_height" in fit.report()


@pytest.mark.parametrize("typed", [False, True])
def test_two_components_bind_distinct_contexts_and_explicit_shared_widths(typed):
    p, q = peak(typed), peak(typed, "q_")
    model = p + q
    params = model.make_params(
        p_area=2,
        p_center=-1,
        p_sigma=0.7,
        p_gamma=0.4,
        q_area=1.5,
        q_center=1,
        q_sigma=0.7,
        q_gamma=0.4,
    )
    for name, param in params.items():
        if typed and param.vary:
            param.set(backend_unit=param.unit, diagnostic_reference=1 * param.unit)
        if name.endswith(("sigma", "gamma")) and param.expr is None:
            param.set(min=0.05, max=2)
    params["q_sigma"].set(expr="p_sigma")
    params["q_gamma"].set(expr="p_gamma")
    x = np.linspace(-6, 6, 151)
    ds = scp.NDDataset(
        2.3 * voigt_profile(x + 1, 0.7, 0.4)
        + 1.4 * voigt_profile(x - 1, 0.7, 0.4)
        + 0.0001 * np.cos(np.arange(x.size)),
        coordset=[scp.Coord(x, units="Hz" if typed else None, rounding=False)],
        units="V" if typed else None,
    )
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds)
    for prefix in ("p_", "q_"):
        h, a = (fit.result.params[prefix + n] for n in ("height", "area"))
        assert h.value == pytest.approx(
            a.value
            * voigt_profile(
                0,
                fit.result.params["p_sigma"].value,
                fit.result.params["p_gamma"].value,
            ),
            rel=2e-13,
        )
        assert h.stderr > 0
    assert len({f.name for f in model._expression_functions}) == 2
    assert len(p._expression_functions) == len(q._expression_functions) == 1


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("zero", ["sigma", "gamma", "area"])
def test_fixed_pure_limits_zero_area_and_no_statistical_precision(typed, zero):
    model = peak(typed)
    params = configured(model, typed)
    for p in params.values():
        if p.expr is None:
            p.set(vary=False)
    params["p_" + zero].set(value=0, min=None, max=None)
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(
        dataset(typed)
    )
    result = fit.result.params
    factors = (
        {"area": 0.001, "sigma": 1000, "gamma": 0.001}
        if typed
        else dict.fromkeys(("area", "sigma", "gamma"), 1)
    )
    a, s, g = (result["p_" + n].value * factors[n] for n in ("area", "sigma", "gamma"))
    assert result["p_height"].value == pytest.approx(
        a * voigt_profile(0, s, g), rel=2e-13
    )
    assert result["p_height"].stderr is None
    assert result["p_height"].uncertainty_status == "constant_relation"


def test_private_context_names_do_not_leak_and_owned_roles_are_preserved():
    model = peak()
    params = configured(model)
    expression = params["p_height"].expr
    with pytest.raises(ValueError, match="Cannot override"):
        model.make_params(p_height=1)
    params["p_area"].set(expr="p_height")
    with pytest.raises(ValueError, match="Result-only|Cyclic"):
        scp.Optimize(model=model, params=params, bounds_mode="native")
    plain = model._source_model
    params = configured(plain)
    params["extra"] = scp.Parameter(expr=expression)
    with pytest.raises(ValueError, match="Expressions accept"):
        scp.Optimize(model=plain, params=params, bounds_mode="native")
    with pytest.raises(ValueError, match="private function declaration"):
        _with_computed_quantities(
            model, {}, expression_functions=model._expression_functions
        )
    with pytest.raises(ValueError, match="collide"):
        _with_computed_quantities(
            _voigt_area_model()._source_model,
            {},
            expression_functions=(
                _PrivateExpressionFunction("area", 2, _VoigtCenterDensity()),
            ),
        )


@pytest.mark.parametrize(
    "expression",
    [
        "density(sigma)",
        "density(sigma,gamma,area)",
        "density(sigma,gamma=gamma)",
        "np.density(sigma,gamma)",
    ],
)
def test_private_model_rejects_malformed_calls_before_fitting(expression):
    source = _voigt_area_model()._source_model
    model = _with_computed_quantities(
        source,
        {"derived": scp.Parameter(expr=expression)},
        expression_functions=(
            _PrivateExpressionFunction("density", 2, _VoigtCenterDensity()),
        ),
    )
    params = model.make_params(area=1, center=0, sigma=1, gamma=1)
    params["sigma"].set(min=0.1)
    params["gamma"].set(min=0.1)
    with pytest.raises(ValueError, match="Expressions accept"):
        scp.Optimize(model=model, params=params, bounds_mode="native")
