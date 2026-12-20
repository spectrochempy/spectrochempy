"""Public elementary models reuse canonical fitting and explicit conventions."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.special import expit

import spectrochempy as scp


def data(x, y, mask=None, axis_unit=None, unit=None):
    return scp.NDDataset(
        y,
        coordset=[scp.Coord(x, units=axis_unit, rounding=False)],
        units=unit,
        mask=mask,
    )


def fixed_result(model, params, x):
    for p in params.values():
        if p.expr is None:
            p.set(vary=False)
    return scp.Optimize(model=model, params=params).fit(data(x, np.ones(len(x)))).result


@pytest.mark.parametrize("degree", [0, 1, 2, 5, 10])
@pytest.mark.parametrize("reverse", [False, True])
def test_polynomial_definition_subgrids_and_fixed_metadata(degree, reverse):
    x = 1e9 + np.array([-3.0, -1.7, -0.2, 0.1, 1.0, 2.4, 3.0])
    if reverse:
        x = x[::-1]
    model = scp.PolynomialModel(degree, origin=1e9, axis_scale=4, prefix="bg_")
    coefficients = np.arange(1, degree + 2) / 10
    params = model.make_params(**{f"bg_c{i}": v for i, v in enumerate(coefficients)})
    result = fixed_result(model, params, x)
    expected = sum(c * ((x - 1e9) / 4) ** i for i, c in enumerate(coefficients))
    np.testing.assert_allclose(result.fitted.data.ravel(), expected, rtol=2e-14)
    subset = fixed_result(model, params.copy(), x[[0, 2, 4, 6]])
    np.testing.assert_allclose(
        subset.fitted.data.ravel(), expected[[0, 2, 4, 6]], rtol=2e-14
    )
    assert result.n_varying_parameters == 0
    for name in ("degree", "origin", "axis_scale"):
        assert result.params["bg_" + name].kind == "fixed"
        assert result.params["bg_" + name].stderr is None
    assert result.params["bg_origin"].value == 1e9


def test_constant_and_degree_zero_are_equivalent_and_preserve_signed_levels():
    x = np.linspace(-2, 2, 17)
    for level in (-3.5, 0.0, 4.1):
        constant = scp.ConstantModel(level=level)
        polynomial = scp.PolynomialModel(0, origin=1e300, axis_scale=1e-300)
        a = fixed_result(constant, constant.make_params(), x)
        b = fixed_result(polynomial, polynomial.make_params(c0=level), x)
        np.testing.assert_array_equal(a.fitted.data, b.fitted.data)
        np.testing.assert_array_equal(a.fitted.data.ravel(), np.full(x.shape, level))
        assert "area" not in a.params and "height" not in a.params


@pytest.mark.parametrize(
    "x,scale,coefficient",
    [
        (np.array([-1e-300, 1e-300]), 1e300, 1e300),
        (np.array([-1e308, 1e308]), 1e-300, 1),
        (np.array([2.0, 3.0]), 1, 1e308),
    ],
)
def test_polynomial_refuses_unrepresentable_coordinates_and_intermediates(
    x, scale, coefficient
):
    model = scp.PolynomialModel(1, origin=0, axis_scale=scale)
    with pytest.raises(ValueError, match="Polynomial"):
        fixed_result(model, model.make_params(c0=0, c1=coefficient), x)


@pytest.mark.parametrize("step", [-3.0, 0.0, 2.0])
def test_sigmoid_plateaus_midpoint_and_qualified_overflow_saturation(step):
    x = np.array([-1e308, -2.0, 0.0, 2.0, 1e308])
    model = scp.SigmoidModel(step=step, center=0, width=0.25)
    result = fixed_result(model, model.make_params(), x)
    expected = step * expit(x / 0.25)
    np.testing.assert_allclose(result.fitted.data.ravel(), expected)
    assert result.fitted.data.ravel()[2] == step / 2
    assert "area" not in result.params and "fwhm" not in result.params
    model = scp.SigmoidModel(step=step, center=-1e308, width=1e308)
    result = fixed_result(model, model.make_params(), np.array([0.0, 1e308]))
    np.testing.assert_allclose(result.fitted.data.ravel(), step * expit([1.0, 2.0]))


SCRIPT = """CONVENTIONS: continuous-1
MODEL: bg
shape: ConstantModel
$ level: 0.3, -2, 2
MODEL: p
shape: PolynomialModel
* degree: 2
* origin: 1
* axis_scale: 2
* c0: 0
$ c1: 0.1, -1, 1
$ c2: 0.01, -1, 1
MODEL: s
shape: SigmoidModel
$ step: 1.6, -4, 4
* center: 0.4
$ width: 0.6, 0.1, 2
"""


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_three_model_composition_python_script_parity_roundtrip_and_copies(
    reverse, masked
):
    x = np.linspace(-3, 4, 71) + 0.002 * np.sin(np.arange(71))
    if reverse:
        x = x[::-1]
    z = (x - 1) / 2
    y = 0.45 - 0.12 * z + 0.04 * z * z + 2.1 * expit((x - 0.4) / 0.38)
    y += 0.0001 * np.cos(np.arange(x.size))
    ds = data(x, y, np.arange(x.size) % 17 == 0 if masked else None)
    model = (
        scp.ConstantModel(prefix="bg_")
        + scp.PolynomialModel(2, origin=1, axis_scale=2, prefix="p_")
        + scp.SigmoidModel(prefix="s_")
    )
    params = model.make_params(
        bg_level=scp.Parameter(0.3, min=-2, max=2),
        p_c0=scp.Parameter(0, vary=False),
        p_c1=scp.Parameter(0.1, min=-1, max=1),
        p_c2=scp.Parameter(0.01, min=-1, max=1),
        s_step=scp.Parameter(1.6, min=-4, max=4),
        s_center=scp.Parameter(0.4, vary=False),
        s_width=scp.Parameter(0.6, min=0.1, max=2),
    )
    snapshot = {name: deepcopy(vars(p)) for name, p in params.items()}
    opt = scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds)
    scripted = scp.Optimize(script=SCRIPT, bounds_mode="native").fit(ds)
    first, second = opt.result, scripted.result
    assert first.n_varying_parameters == second.n_varying_parameters == 5
    assert first.parameter_names == second.parameter_names
    for name in first.params:
        assert first.params[name].value == pytest.approx(
            second.params[name].value, rel=1e-7, abs=1e-10
        )
    np.testing.assert_allclose(
        first.fitted.data, second.fitted.data, rtol=1e-8, atol=1e-10
    )
    np.testing.assert_array_equal(first.fitted.mask, second.fitted.mask)
    np.testing.assert_allclose(
        first.covariance, second.covariance, rtol=1e-5, atol=1e-12
    )
    restored = scp.Optimize(script=scripted.script, bounds_mode="native", dry=True).fit(
        ds
    )
    np.testing.assert_allclose(
        restored.result.fitted.data, second.fitted.data, rtol=1e-10, atol=1e-12
    )
    assert scripted.initial_script == SCRIPT
    assert "PolynomialModel" in scripted.script and "axis_scale" in scripted.script
    assert all(vars(params[n]) == p for n, p in snapshot.items())
    assert opt.initial_params["p_origin"].value == 1
    assert "bg_level" in opt.report() and "p_axis_scale" in opt.report()
    if not reverse and not masked:
        other = scp.Optimize(model=model, params=params, bounds_mode="native").fit(
            ds * 1.2
        )
        assert other.result.params["s_step"].value != pytest.approx(
            first.params["s_step"].value
        )
        opt.fit(ds * 0.9)
        assert first.params["s_step"].value != pytest.approx(
            opt.result.params["s_step"].value
        )
        assert all(vars(params[n]) == p for n, p in snapshot.items())


def test_typed_polynomial_sigmoid_link_and_covariance_match_linear_reference():
    x = np.linspace(0, 2000, 61)
    z = x / 1000 - 1
    basis = np.column_stack((1 - expit(z / 0.4), z))
    y = basis @ [2000, 300] + 0.05 * np.cos(np.arange(x.size))
    ds = data(x, y, axis_unit="ms", unit="mV")
    model = scp.PolynomialModel(
        1,
        origin=1000 * scp.ur.ms,
        axis_scale=1 * scp.ur.s,
        prefix="p_",
        axis_unit="s",
        signal_unit="V",
    ) + scp.SigmoidModel(prefix="s_", axis_unit="s", signal_unit="V")

    def coefficient(value):
        return scp.Parameter(
            value, unit="mV", backend_unit="V", diagnostic_reference=1 * scp.ur.V
        )

    params = model.make_params(
        p_c0=coefficient(1800),
        p_c1=coefficient(250),
        s_step=scp.Parameter(expr="-p_c0", unit="V", backend_unit="V"),
        s_center=scp.Parameter(1, unit="s", backend_unit="s", vary=False),
        s_width=scp.Parameter(0.4, unit="s", backend_unit="s", vary=False),
    )
    opt = scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds)
    result = opt.result
    expected = np.linalg.lstsq(basis, y, rcond=None)[0]
    residual = y - basis @ expected
    covariance = np.linalg.inv(basis.T @ basis) * (residual @ residual / (len(x) - 2))
    assert result.parameter_names == ("p_c0", "p_c1")
    np.testing.assert_allclose(
        [result.params[n].value for n in result.parameter_names], expected, rtol=1e-8
    )
    np.testing.assert_allclose(result.covariance, covariance, rtol=3e-4, atol=1e-12)
    assert result.params["s_step"].value == pytest.approx(-expected[0] / 1000)
    assert result.params["s_step"].stderr == pytest.approx(
        result.stderr[0] / 1000, rel=1e-5
    )
    assert result.params["p_origin"].value == 1
    assert result.params["p_axis_scale"].kind == "fixed"
    assert result.params["p_c0"].unit == scp.ur.mV


@pytest.mark.parametrize("degree", [True, -1, 1.5, 11])
def test_invalid_degrees_are_rejected(degree):
    with pytest.raises(ValueError, match="degree"):
        scp.PolynomialModel(degree, origin=0, axis_scale=1)


def test_linear_origin_units_and_pickle():
    import pickle

    model = scp.LinearModel(origin=1000 * scp.ur.ms, axis_unit="s", signal_unit="V")
    restored = pickle.loads(pickle.dumps(model))  # noqa: S301
    func = restored._parts[0][0]
    np.testing.assert_allclose(func(np.array([1.0, 2.0]), 3.0, 4.0), [4, 7])
    params = restored.make_params()
    assert params["slope"].unit == scp.ur.V / scp.ur.s
    assert params["intercept"].unit == scp.ur.V
    with pytest.raises(ValueError, match="explicit"):
        scp.LinearModel(axis_unit="s")


def test_linear_origin_fit():
    x = np.linspace(0, 2, 41)
    y = 3 * (x - 1) + 4 + 0.001 * np.cos(np.arange(x.size))
    model = scp.LinearModel(origin=1)
    result = (
        scp.Optimize(model=model, params=model.make_params()).fit(data(x, y)).result
    )
    assert result.params["slope"].value == pytest.approx(3, abs=1e-3)
    assert result.params["intercept"].value == pytest.approx(4, abs=1e-3)
    assert result.stderr[0] > 0


def test_typed_linear_origin_fit():
    x = np.linspace(0, 2000, 61)
    z = x / 1000 - 1
    y = 3000 * z + 4000 + 0.1 * np.cos(np.arange(x.size))
    model = scp.LinearModel(origin=1 * scp.ur.s, axis_unit="s", signal_unit="V")
    params = model.make_params(
        slope=scp.Parameter(
            2,
            unit="V/s",
            backend_unit="V/s",
            diagnostic_reference=1 * scp.ur.V / scp.ur.s,
        ),
        intercept=scp.Parameter(expr="baseline", unit="V", backend_unit="V"),
    )
    params.add(
        "baseline", 4, unit="V", backend_unit="V", diagnostic_reference=1 * scp.ur.V
    )
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native")
        .fit(data(x, y, axis_unit="ms", unit="mV"))
        .result
    )
    assert result.params["slope"].value == pytest.approx(3, abs=1e-3)
    assert result.params["intercept"].value == pytest.approx(4, abs=1e-3)
    assert result.params["intercept"].stderr == pytest.approx(
        result.params["baseline"].stderr
    )
    assert all(value > 0 for value in result.stderr)


@pytest.mark.parametrize(
    "name,change",
    [
        ("degree", {"value": 2}),
        ("degree", {"vary": True}),
        ("origin", {"vary": True}),
        ("axis_scale", {"vary": True}),
        ("axis_scale", {"value": 0}),
        ("origin", {"expr": "c0"}),
        ("axis_scale", {"min": 0.1}),
    ],
)
def test_fixed_polynomial_configuration_cannot_be_fitted_or_linked(name, change):
    model = scp.PolynomialModel(1, origin=0, axis_scale=1)
    params = model.make_params(c0=1, c1=2)
    params[name].set(**change)
    with pytest.raises(ValueError, match="Polynomial"):
        scp.Optimize(model=model, params=params)


@pytest.mark.parametrize(
    "width",
    [scp.Parameter(0, vary=False), scp.Parameter(-1, vary=False), scp.Parameter(1)],
)
def test_sigmoid_width_domain_is_explicit(width):
    model = scp.SigmoidModel(step=2, center=0, width=width)
    with pytest.raises(ValueError, match="width"):
        scp.Optimize(model=model)


def test_missing_values_collisions_typed_contracts_and_legacy_conventions():
    with pytest.raises(ValueError, match="initial"):
        scp.ConstantModel().make_params()
    with pytest.raises(ValueError, match="initial"):
        scp.PolynomialModel(2, origin=0, axis_scale=1).make_params(c0=1, c1=2)
    with pytest.raises(ValueError, match="prefix"):
        scp.ConstantModel(level=1) + scp.SigmoidModel(step=1, center=0, width=1)
    with pytest.raises(ValueError, match="both|explicit"):
        scp.ConstantModel(axis_unit="s")
    with pytest.raises(ValueError, match="typed and untyped"):
        scp.ConstantModel(level=1, axis_unit="s", signal_unit="V") + scp.LinearModel(
            prefix="bg_"
        )
    x = np.array([0.0, 1.0, 2.0])
    np.testing.assert_array_equal(scp.polynomial(x, c_2=1), [1, 0, 1])
    np.testing.assert_allclose(
        scp.sigmoid(x, ampl=2, pos=1, asym=3), 2 / (1 + np.exp(3 * (x - 1) / 2))
    )


def test_linked_sigmoid_width_and_domain_validation_survive_composition_orders():
    def line(x, slope=0):
        return slope * x

    transition = scp.SigmoidModel(step=2, center=0, width=0.5, prefix="s_")
    for model in (
        scp.Model(line, prefix="bg_") + transition,
        transition + scp.Model(line, prefix="bg_"),
    ):
        params = model.make_params()
        params.add("shared", 0.5, min=0.1, max=2)
        params["s_width"].set(expr="shared")
        params["s_center"].set(vary=False)
        params["s_step"].set(vary=False)
        params["bg_slope"].set(vary=False)
        x = np.linspace(-2, 2, 41)
        ds = data(x, 2 * expit(x / 0.7) + 0.0001 * np.cos(np.arange(x.size)))
        result = (
            scp.Optimize(model=model, params=params, bounds_mode="native")
            .fit(ds)
            .result
        )
        assert result.params["s_width"].value == pytest.approx(0.7, abs=1e-4)
        assert result.params["s_width"].stderr == pytest.approx(
            result.params["shared"].stderr
        )
        params["shared"].set(value=-0.5, min=-1, max=2)
        with pytest.raises(ValueError, match="width"):
            scp.Optimize(model=model, params=params)


def test_constant_units_and_polynomial_rank_deficiency_are_explicit():
    model = scp.ConstantModel(
        level=scp.Parameter(
            1, unit="V", backend_unit="V", diagnostic_reference=1 * scp.ur.V
        ),
        axis_unit="s",
        signal_unit="V",
    )
    ds = data(
        np.linspace(0, 1000, 21),
        2000 + np.cos(np.arange(21)),
        axis_unit="ms",
        unit="mV",
    )
    result = scp.Optimize(model=model, bounds_mode="native").fit(ds).result
    assert result.params["level"].value == pytest.approx(np.mean(ds.data) / 1000)
    assert result.params["level"].unit == scp.ur.V
    x = np.linspace(-1, 1, 31)
    model = scp.ConstantModel(level=1, prefix="bg_") + scp.PolynomialModel(
        0, origin=0, axis_scale=1, prefix="p_"
    )
    result = (
        scp.Optimize(
            model=model, params=model.make_params(p_c0=1), bounds_mode="native"
        )
        .fit(data(x, 3 + 0.001 * np.cos(np.arange(x.size))))
        .result
    )
    assert result.covariance is None
    assert result.diagnostics["covariance_reason"] == "rank_deficient"


@pytest.mark.parametrize(
    "old,new",
    [
        ("* degree: 2", "$ degree: 2"),
        ("* origin: 1", "> origin: bg_level"),
        ("* axis_scale: 2", "* axis_scale: 0"),
        ("$ c2: 0.01, -1, 1", "$ c3: 0.01, -1, 1"),
        ("$ width: 0.6, 0.1, 2", "$ width: 0.6"),
    ],
)
def test_continuous_script_rejects_ambiguous_or_invalid_elementary_declarations(
    old, new
):
    with pytest.raises(ValueError):
        scp.Optimize(script=SCRIPT.replace(old, new))


def test_initial_params_alias_preserves_fit_and_rejects_both():
    model = scp.ConstantModel(level=2.0)
    params = model.make_params()
    params["level"].set(vary=False)
    dataset = data(np.arange(5.0), np.ones(5))
    old = scp.Optimize(model=model, params=params).fit(dataset).result
    new = scp.Optimize(model=model, initial_params=params).fit(dataset).result
    np.testing.assert_array_equal(new.fitted.data, old.fitted.data)
    assert new.params["level"].value == old.params["level"].value
    with pytest.raises(ValueError, match="only one"):
        scp.Optimize(model=model, params=params, initial_params=params)
    with pytest.raises(ValueError, match="requires a composable Model"):
        scp.Optimize(initial_params=params)
