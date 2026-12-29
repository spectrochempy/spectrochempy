"""User configuration for the explicit multiplicative 1D model contract."""

from copy import deepcopy

import numpy as np
import pytest

import spectrochempy as scp


def ramp(time, gain=2.0, offset=0.5):
    return gain * time + offset


def typed_model(prefix=""):
    return scp.Model(
        ramp,
        prefix=prefix,
        input_units={"time": "s", "gain": "V/s", "offset": "V"},
        output_unit="V",
    )


def configured(model=None):
    model = typed_model() if model is None else model
    return model.make_params(
        gain=scp.Parameter(
            1500,
            unit="mV/s",
            backend_unit="V/s",
            diagnostic_reference=2 * scp.ur.V / scp.ur.s,
        ),
        offset=scp.Parameter(
            100, unit="mV", backend_unit="V", diagnostic_reference=0.1 * scp.ur.V
        ),
    )


@pytest.mark.parametrize("backend", ["V", "mV"])
def test_native_covariance_probes_use_physical_diagnostic_reference(backend):
    h = np.finfo(float).eps ** (1 / 3)
    slope = 1000 * (2**-51 / h)

    def curve(x, p=0.0):
        return slope * p * np.sign(x)

    model = scp.Model(curve, input_units={"x": "s", "p": "V"}, output_unit="V")
    coord = scp.Coord([-2.0, -1.0, 1.0, 2.0], units="s", rounding=False)
    data = scp.NDDataset([1.0, 1.0, 1.0, 1.0], units="V", coordset=[coord])
    params = model.make_params(
        p=scp.Parameter(
            0.0, unit="V", backend_unit=backend, diagnostic_reference=1.0 * scp.ur.V
        )
    )
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.diagnostics["covariance_reason"] is None
    np.testing.assert_allclose(
        result.covariance, [[result.rss / (3 * 4 * slope**2)]], rtol=0.02
    )


@pytest.mark.parametrize("expression", ["exp(q)", "1e2*q"])
def test_native_restart_skips_unrepresentable_typed_linked_parameters(expression):
    def curve(x, p=0.0):
        assert np.isfinite(p)
        return np.zeros_like(x)

    if expression == "exp(q)":
        declared = backend = q_unit = "dimensionless"
        bound = 1e4
    else:
        declared, backend, q_unit = "pm", "m", "m"
        bound = 1e300
    model = scp.Model(curve, input_units={"x": "s", "p": backend}, output_unit="V")
    params = model.make_params(
        p=scp.Parameter(expr=expression, unit=declared, backend_unit=backend),
    )
    params.add(
        "q",
        value=0.0,
        min=-bound,
        max=bound,
        unit=q_unit,
        backend_unit=q_unit,
        diagnostic_reference=1.0 * scp.ur.Unit(q_unit),
    )
    coord = scp.Coord.linspace(-1, 1, 21, rounding=False, units="s")
    data = scp.NDDataset(4 * coord.data + 1.0, coordset=[coord], units="V")
    result = (
        scp.Optimize(
            model=model, params=params, bounds_mode="native", native_restart=True
        )
        .fit(data)
        .result
    )

    assert result.diagnostics["restart_status"] == "no_candidate"
    assert result.diagnostics["termination_policy"] == "zero_initial_jacobian"
    assert result.rss == pytest.approx(144.2)


def test_quantity_configuration_keeps_declared_units_and_atomic_updates():
    p = scp.Parameter(
        0.5 * scp.ur.s,
        min=100 * scp.ur.ms,
        max=2 * scp.ur.s,
        unit="ms",
        backend_unit="s",
        diagnostic_reference=10 * scp.ur.ns,
        scale="log",
        log_reference=1 * scp.ur.s,
    )
    assert p.value == 500
    assert p.min == 100
    assert p.max == 2000
    assert p.log_reference == 1000
    assert p.unit == scp.ur.ms
    assert p.backend_unit == scp.ur.s
    assert p.diagnostic_reference.to("ns").magnitude == pytest.approx(10)
    p.set(value=0.75 * scp.ur.s, backend_unit="us")
    assert p.value == 750
    assert p.backend_unit == scp.ur.us
    with pytest.raises(ValueError):
        p.set(backend_unit="kg")
    assert p.backend_unit == scp.ur.us
    assert p.value == 750
    with pytest.raises(ValueError):
        p.set(value=1 * scp.ur.kg)
    assert p.value == 750
    with pytest.raises(AttributeError):
        p.unit = scp.ur.s
    with pytest.raises(TypeError):
        p.set(unit="s")
    q = p.diagnostic_reference
    q.ito("s")
    assert p.diagnostic_reference.units == scp.ur.ms
    p.set(vary=False)
    assert p.diagnostic_reference is None


@pytest.mark.parametrize("unit", ["degC", "dB", 1 * scp.ur.s])
def test_nonmultiplicative_and_quantity_unit_declarations_are_refused(unit):
    with pytest.raises(ValueError):
        scp.Parameter(1, unit=unit)


@pytest.mark.parametrize("bad", [True, 2**53 + 1, np.inf, np.nan, 1j, np.array(1.0)])
def test_typed_parameters_require_qualified_float64_scalars(bad):
    with pytest.raises(ValueError):
        scp.Parameter(bad, unit="s")


@pytest.mark.parametrize(
    "reference", [0 * scp.ur.s, -1 * scp.ur.s, 1 * scp.ur.kg, 1.0, True]
)
def test_invalid_physical_references_are_refused(reference):
    with pytest.raises((ValueError, TypeError)):
        scp.Parameter(1, unit="s", backend_unit="ms", diagnostic_reference=reference)


def test_contract_and_parameters_are_owned_and_partial_configurations_are_refused():
    inputs = {"time": "s", "gain": "V/s", "offset": "V"}
    model = scp.Model(ramp, input_units=inputs, output_unit="V")
    inputs["gain"] = "kg"
    defaults = model.make_params()
    assert defaults["gain"].unit == scp.ur.V / scp.ur.s
    defaults["gain"].set(
        backend_unit="mV/s", diagnostic_reference=2 * scp.ur.V / scp.ur.s
    )
    defaults["offset"].set(backend_unit="V", diagnostic_reference=1 * scp.ur.V)
    assert model.make_params()["gain"].backend_unit is None
    params = configured(model)
    opt = scp.Optimize(model=model, params=params, bounds_mode="native")
    params["gain"].set(value=2300)
    assert opt.initial_params["gain"].value == 1500
    copy = opt.initial_params
    copy["gain"].set(value=3000)
    assert opt.initial_params["gain"].value == 1500
    with pytest.raises(ValueError, match="backend_unit"):
        scp.Optimize(model=model)
    with pytest.raises(ValueError, match="diagnostic_reference"):
        params["gain"].set(diagnostic_reference=None)
        scp.Optimize(model=model, params=params)
    with pytest.raises(ValueError, match="explicit unit"):
        model.make_params(gain=scp.Parameter(1))


@pytest.mark.parametrize(
    "options",
    [
        {"input_units": {"time": "s", "gain": "V/s"}, "output_unit": "V"},
        {"input_units": {"time": "s", "gain": "V/s", "offset": "V"}},
        {"output_unit": "V"},
    ],
)
def test_model_contract_requires_all_arguments_and_output(options):
    with pytest.raises(ValueError):
        scp.Model(ramp, **options)


def test_typed_and_untyped_contracts_cannot_be_mixed():
    with pytest.raises(ValueError, match="typed"):
        typed_model("signal_") + scp.LinearModel(prefix="background_")
    with pytest.raises(ValueError, match="typed Model"):
        scp.Optimize(model=scp.Model(ramp), params=configured())
    model = typed_model("one_") + typed_model("two_")
    assert tuple(model.make_params()) == (
        "one_gain",
        "one_offset",
        "two_gain",
        "two_offset",
    )
    assert deepcopy(model).make_params()["one_gain"].unit == scp.ur.V / scp.ur.s


def _magnitude(value, source, target):
    return float((value * scp.ur.Unit(source)).to(target).magnitude)


@pytest.mark.parametrize("axis,observed", [("ms", "mV"), ("s", "V"), ("us", "uV")])
@pytest.mark.parametrize("backend_gain,backend_offset", [("V/s", "V"), ("mV/s", "mV")])
@pytest.mark.parametrize("log", [False, True])
def test_user_fit_returns_declared_values_covariance_and_raw_solver_jacobian(
    axis, observed, backend_gain, backend_offset, log
):
    model = typed_model()
    params = configured(model)
    params["gain"].set(min=500, max=5000, backend_unit=backend_gain)
    params["offset"].set(value=400, min=0, max=1000, backend_unit=backend_offset)
    if log:
        params["gain"].set(scale="log", log_reference=1 * scp.ur.V / scp.ur.s)
    seconds = np.array([2, 1.4, 1, 0.6, 0.25, 0.1, 0])
    x = seconds * _magnitude(1, "s", axis)
    volts = 2 * seconds + 0.5 + 0.001 * np.sin(np.arange(seconds.size))
    y = volts * _magnitude(1, "V", observed)
    mask = np.array([False, True, False, False, False, False, False])
    data = scp.NDDataset(
        y, coordset=[scp.Coord(x, units=axis)], units=observed, mask=mask
    )
    opt = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    result = opt.result
    j = (
        0.001
        * _magnitude(1, "V", observed)
        * np.column_stack([seconds[~mask], np.ones((~mask).sum())])
    )
    expected = np.linalg.lstsq(j, y[~mask], rcond=None)[0]
    actual = np.array(
        [result.fitted_parameters[name] for name in result.parameter_names]
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-7)
    residual = y[~mask] - result.fitted.data.ravel()[~mask]
    covariance = np.linalg.inv(j.T @ j) * np.sum(residual**2) / ((~mask).sum() - 2)
    assert result.covariance is not None, result.diagnostics
    np.testing.assert_allclose(result.covariance, covariance, rtol=2e-4)
    np.testing.assert_allclose(result.stderr, np.sqrt(np.diag(covariance)), rtol=2e-4)
    np.testing.assert_allclose(
        result.confidence_intervals.mean(axis=1), actual, rtol=1e-8
    )
    assert result.parameter_names == ("gain", "offset")
    assert result.parameter_units == (scp.ur.mV / scp.ur.s, scp.ur.mV)
    raw_j = _magnitude(1, "V", observed) * np.column_stack(
        [
            seconds[~mask]
            * (
                _magnitude(actual[0], "mV/s", "V/s")
                if log
                else _magnitude(1, backend_gain, "V/s")
            ),
            np.full((~mask).sum(), _magnitude(1, backend_offset, "V")),
        ]
    )
    np.testing.assert_allclose(opt.jacobian, -raw_j, rtol=1e-5, atol=1e-8)
    assert not opt.jacobian.flags.writeable
    assert result.diagnostics["jacobian_coordinates"] == (
        "solver" if log else "backend_physical"
    )
    assert result.diagnostics["covariance_coordinates"] == "physical"
    assert result.diagnostics["physical_stationarity_status"] == "satisfied"
    assert result.parameters["initial_params"]["gain"].value == 1500
    assert result.parameters["initial_params"]["gain"].backend_unit == scp.ur.Unit(
        backend_gain
    )
    result.parameters["initial_params"]["gain"].set(value=3000)
    assert opt.initial_params["gain"].value == 1500
    assert opt.result.parameters["initial_params"]["gain"].value == 1500
    assert params["gain"].value == 1500
    assert params["offset"].value == 400
    np.testing.assert_array_equal(data.mask, mask)
    np.testing.assert_array_equal(result.fitted.mask.ravel(), mask)
    assert result.fitted.units == scp.ur.Unit(observed)
    assert result.fitted.x.units == scp.ur.Unit(axis)
    assert f"{scp.ur.mV/scp.ur.s:~}" in opt.report()


def test_personal_decay_with_quantity_configuration_and_log_time_constant():
    def decay(time, amplitude=1.5, tau=0.5, offset=0.1):
        return amplitude * np.exp(-time / tau) + offset

    model = scp.Model(
        decay,
        input_units={"time": "s", "amplitude": "V", "tau": "s", "offset": "V"},
        output_unit="V",
    )
    params = model.make_params(
        amplitude=scp.Parameter(
            1500,
            min=100,
            max=3000,
            unit="mV",
            backend_unit="V",
            diagnostic_reference=2 * scp.ur.V,
        ),
        tau=scp.Parameter(
            0.5 * scp.ur.s,
            min=10 * scp.ur.ms,
            max=2 * scp.ur.s,
            unit="ms",
            backend_unit="s",
            diagnostic_reference=500 * scp.ur.ms,
            scale="log",
            log_reference=1 * scp.ur.s,
        ),
        offset=scp.Parameter(
            50, unit="mV", backend_unit="mV", diagnostic_reference=100 * scp.ur.mV
        ),
    )
    time = np.linspace(0, 2500, 101)
    observed = 2000 * np.exp(-time / 600) + 100 + 0.1 * np.sin(np.arange(time.size))
    mask = np.zeros(time.size, dtype=bool)
    mask[10:13] = True
    data = scp.NDDataset(
        observed, coordset=[scp.Coord(time, units="ms")], units="mV", mask=mask
    )
    opt = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    result = opt.result
    fitted = result.fitted_parameters
    assert fitted["tau"] == pytest.approx(600, abs=0.1)
    assert fitted["amplitude"] == pytest.approx(2000, abs=0.1)
    assert fitted["offset"] == pytest.approx(100, abs=0.1)
    t = time[~mask]
    e = np.exp(-t / fitted["tau"])
    j = np.column_stack(
        [e, np.ones(t.size), fitted["amplitude"] * e * t / fitted["tau"] ** 2]
    )
    residual = observed[~mask] - result.fitted.data.ravel()[~mask]
    expected = np.linalg.inv(j.T @ j) * np.sum(residual**2) / (t.size - 3)
    np.testing.assert_allclose(result.covariance, expected, rtol=2e-4)
    assert result.parameter_names == ("amplitude", "offset", "tau")
    assert result.diagnostics["jacobian_coordinates"] == "solver"
    assert params["tau"].value == 500


def test_math_links_constants_and_untyped_common_parity_use_the_same_results():
    model = typed_model()
    params = configured(model)
    params["offset"].set(min=0, max=1000)
    params.add(
        "root",
        value=np.log(1.7),
        min=-2,
        max=2,
        unit="dimensionless",
        backend_unit="dimensionless",
        diagnostic_reference=1 * scp.ur.dimensionless,
    )
    params.add("calibration", value=1, unit="V/s", backend_unit="V/s", vary=False)
    params["gain"].set(expr="calibration*exp(root)")
    x = np.array([0, 100, 250, 600, 1000, 1400, 2000.0])
    y = 2 * x + 500 + np.sin(np.arange(x.size))
    mask = np.array([False, True, False, False, False, False, False])
    data = scp.NDDataset(y, coordset=[scp.Coord(x, units="ms")], units="mV", mask=mask)
    typed = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    result = typed.result
    assert result.parameter_names == ("offset", "root")
    gain = result.fitted_parameters["gain"]
    assert gain == pytest.approx(2000, abs=1)
    j = np.column_stack([np.ones((~mask).sum()), gain * x[~mask] / 1000])
    residual = y[~mask] - result.fitted.data.ravel()[~mask]
    expected = np.linalg.inv(j.T @ j) * np.sum(residual**2) / ((~mask).sum() - 2)
    np.testing.assert_allclose(result.covariance, expected, rtol=1e-4)
    assert result.diagnostics["derived_uncertainty_status"] == "available"

    def numerical(time, gain, offset):
        return gain * time / 1000 + offset

    ordinary = scp.Optimize(
        usermodels={"numerical": numerical},
        autobase=False,
        autoampl=False,
        amplitude_mode="area",
        bounds_mode="native",
    )
    ordinary.script = "COMMON:\n$ root: 0.5306282510621704, -2, 2\nMODEL: signal\nshape: numerical\n> gain: 1000*exp(root)\n$ offset:100,0,1000"
    ordinary.fit(data)
    np.testing.assert_allclose(
        result.fitted.data, ordinary.result.fitted.data, rtol=1e-8
    )
    np.testing.assert_allclose(result.covariance, ordinary.result.covariance, rtol=2e-4)
    np.testing.assert_array_equal(result.fitted.mask, ordinary.result.fitted.mask)
    assert (
        ordinary.result.diagnostics["physical_stationarity_status"]
        == result.diagnostics["physical_stationarity_status"]
    )


def test_composed_models_convert_each_axis_and_output_with_an_explicit_link():
    def trend(time, gain=2):
        return gain * time

    def background(time, offset=500, drift=2):
        return offset + drift * time

    model = scp.Model(
        trend,
        prefix="signal_",
        input_units={"time": "s", "gain": "V/s"},
        output_unit="V",
    ) + scp.Model(
        background,
        prefix="bg_",
        input_units={"time": "ms", "offset": "mV", "drift": "mV/ms"},
        output_unit="mV",
    )
    params = model.make_params(
        signal_gain=scp.Parameter(
            1500,
            min=500,
            max=5000,
            unit="mV/s",
            backend_unit="V/s",
            diagnostic_reference=2 * scp.ur.V / scp.ur.s,
        ),
        bg_offset=scp.Parameter(
            0, unit="mV", backend_unit="V", expr="floor + pedestal"
        ),
        bg_drift=scp.Parameter(0, unit="V/s", backend_unit="mV/ms", expr="signal_gain"),
    )
    params.add(
        "floor",
        value=150,
        min=0,
        max=500,
        unit="mV",
        backend_unit="V",
        diagnostic_reference=0.1 * scp.ur.V,
    )
    params.add("pedestal", value=0.4, unit="V", backend_unit="mV", vary=False)
    x = np.array([2000, 1400, 1000, 600, 250, 100, 0.0])
    y = 4 * x + 500 + np.sin(np.arange(x.size))
    mask = np.array([False, True, False, False, False, False, False])
    data = scp.NDDataset(y, coordset=[scp.Coord(x, units="ms")], units="mV", mask=mask)
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    result = fit.result
    j = np.column_stack([np.ones((~mask).sum()), 2 * x[~mask] / 1000])
    expected_values = np.linalg.lstsq(j, y[~mask] - 400, rcond=None)[0]
    np.testing.assert_allclose(
        [result.fitted_parameters[n] for n in result.parameter_names],
        expected_values,
        rtol=1e-8,
    )
    assert result.fitted_parameters["bg_drift"] == pytest.approx(
        result.fitted_parameters["signal_gain"] / 1000
    )
    assert result.fitted_parameters["bg_offset"] == pytest.approx(
        result.fitted_parameters["floor"] + 400
    )
    residual = y[~mask] - result.fitted.data.ravel()[~mask]
    expected = np.linalg.inv(j.T @ j) * np.sum(residual**2) / ((~mask).sum() - 2)
    np.testing.assert_allclose(result.covariance, expected, rtol=1e-5)
    assert params["bg_drift"].expr == "signal_gain"
    assert result.parameter_names == ("floor", "signal_gain")


def test_all_fixed_models_and_independent_estimates_keep_configuration_owned():
    model = typed_model()
    params = configured(model)
    x = np.array([0, 100, 250, 600, 1000, 1400, 2000.0])
    first_data = scp.NDDataset(
        2 * x + 500, coordset=[scp.Coord(x, units="ms")], units="mV"
    )
    second_data = scp.NDDataset(
        3 * x + 600, coordset=[scp.Coord(x, units="ms")], units="mV"
    )
    first = scp.Optimize(model=model, params=params, bounds_mode="native")
    second = scp.Optimize(model=model, params=params, bounds_mode="native")
    params["gain"].set(value=800)
    first.fit(first_data)
    before = first.result
    second.fit(second_data)
    assert before.fitted_parameters["gain"] == pytest.approx(2000, rel=1e-8)
    assert second.result.fitted_parameters["gain"] == pytest.approx(3000, rel=1e-8)
    assert first.initial_params["gain"].value == 1500
    assert second.initial_params["gain"].value == 1500
    first.fit(second_data)
    assert first.result.fitted_parameters["gain"] == pytest.approx(3000, rel=1e-8)
    np.testing.assert_allclose(before.fitted.data.ravel(), first_data.data, rtol=1e-8)
    fixed = configured(model)
    fixed["gain"].set(value=2000, vary=False)
    fixed["offset"].set(value=500, vary=False)
    evaluated = scp.Optimize(model=model, params=fixed, bounds_mode="native").fit(
        first_data
    )
    result = evaluated.result
    assert result.fitted_parameters == {"gain": 2000, "offset": 500}
    assert result.parameter_names == result.parameter_units == ()
    assert result.diagnostics["optimization_performed"] is False
    assert result.covariance is result.stderr is evaluated.jacobian is None


def test_unrepresentable_declared_covariance_preserves_the_fitted_model():
    def small_response(axis, duration=1e150, calibration=1e-150):
        return axis * duration * calibration

    model = scp.Model(
        small_response,
        input_units={"axis": "dimensionless", "duration": "s", "calibration": "V/s"},
        output_unit="V",
    )
    params = model.make_params(
        duration=scp.Parameter(
            1e174,
            min=0,
            unit="ys",
            backend_unit="s",
            diagnostic_reference=2e150 * scp.ur.s,
        ),
        calibration=scp.Parameter(1e-150, unit="V/s", backend_unit="V/s", vary=False),
    )
    x = np.array([0.1, 0.3, 0.7, 1, 1.4, 2, 2.7])
    y = 2 * x + 0.01 * np.sin(np.arange(x.size))
    data = scp.NDDataset(y, coordset=[scp.Coord(x, units="dimensionless")], units="V")
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    result = fit.result
    assert result.fitted_parameters["duration"] == pytest.approx(2e174, rel=0.01)
    assert result.covariance is result.stderr is result.confidence_intervals is None
    assert result.diagnostics["covariance_reason"] == "numeric_range"
    assert result.diagnostics["success"]
    np.testing.assert_allclose(result.fitted.data.ravel(), 2 * x, rtol=0.01)


@pytest.mark.parametrize(
    ("unit", "duration", "reason"),
    [
        ("s", 2e150, "unresolved_parameter_sensitivity"),
        ("ys", 2e174, "numeric_range"),
    ],
)
def test_declared_covariance_range_takes_precedence_over_unresolved_sensitivity(
    unit, duration, reason
):
    def cubic(x, duration=2e150):
        return (duration / 1e150 - 2) ** 3 * x

    model = scp.Model(
        cubic,
        input_units={"x": "dimensionless", "duration": "s"},
        output_unit="V",
    )
    params = model.make_params(
        duration=scp.Parameter(
            duration,
            min=0,
            unit=unit,
            backend_unit="s",
            diagnostic_reference=2e150 * scp.ur.s,
        ),
    )
    x = np.array([-2.0, -1.0, 1.0, 2.0])
    y = 1e-10 * np.array([1.0, -1.0, -1.0, 1.0])
    data = scp.NDDataset(y, coordset=[scp.Coord(x, units="dimensionless")], units="V")
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )

    assert result.diagnostics["success"]
    assert result.fitted_parameters["duration"] == pytest.approx(duration)
    assert result.covariance is result.stderr is result.confidence_intervals is None
    assert result.diagnostics["covariance_reason"] == reason


def test_two_custom_peaks_share_width_with_different_component_units():
    def peak(x, height=1, center=1600, width=10):
        if width <= 0:
            raise ValueError("width must be positive")
        return height * np.exp(-4 * np.log(2) * ((x - center) / width) ** 2)

    def baseline(x, slope=1e-6, intercept=-0.1):
        return slope * x + intercept

    model = (
        scp.Model(
            peak,
            prefix="p1_",
            input_units={"x": "1/cm", "height": "V", "center": "1/cm", "width": "1/cm"},
            output_unit="V",
        )
        + scp.Model(
            peak,
            prefix="p2_",
            input_units={"x": "1/m", "height": "mV", "center": "1/m", "width": "1/m"},
            output_unit="mV",
        )
        + scp.Model(
            baseline,
            prefix="bg_",
            input_units={"x": "1/m", "slope": "V*m", "intercept": "V"},
            output_unit="V",
        )
    )
    params = model.make_params(
        p1_height=scp.Parameter(
            1500,
            min=0,
            max=5000,
            unit="mV",
            backend_unit="V",
            diagnostic_reference=2 * scp.ur.V,
        ),
        p1_center=scp.Parameter(1600, unit="1/cm", backend_unit="1/cm", vary=False),
        p1_width=scp.Parameter(
            12,
            min=1,
            max=30,
            unit="1/cm",
            backend_unit="1/m",
            diagnostic_reference=10 / scp.ur.cm,
            scale="log",
            log_reference=10 / scp.ur.cm,
        ),
        p2_height=scp.Parameter(
            0.8,
            min=0,
            max=3,
            unit="V",
            backend_unit="mV",
            diagnostic_reference=1 * scp.ur.V,
        ),
        p2_center=scp.Parameter(1630, unit="1/cm", backend_unit="1/m", vary=False),
        p2_width=scp.Parameter(0, unit="1/cm", backend_unit="1/cm", expr="p1_width"),
        bg_slope=scp.Parameter(
            0.05,
            unit="mV*cm",
            backend_unit="V*m",
            diagnostic_reference=0.1 * scp.ur.mV * scp.ur.cm,
        ),
        bg_intercept=scp.Parameter(
            -50, unit="mV", backend_unit="V", diagnostic_reference=100 * scp.ur.mV
        ),
    )
    x = np.linspace(1560, 1680, 481)
    y = 1000 * (
        peak(x, 2, 1600, 10) + peak(x, 1, 1630, 10) + 0.0001 * x - 0.1
    ) + 0.1 * np.sin(np.arange(x.size))
    mask = np.zeros(x.size, dtype=bool)
    mask[40:45] = True
    data = scp.NDDataset(
        y, coordset=[scp.Coord(x, units="1/cm", rounding=False)], units="mV", mask=mask
    )
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    result = fit.result
    assert result.fitted_parameters["p1_width"] == pytest.approx(10, abs=0.001)
    assert result.fitted_parameters["p2_width"] == pytest.approx(
        result.fitted_parameters["p1_width"]
    )
    assert result.fitted_parameters["p1_height"] == pytest.approx(2000, abs=0.1)
    assert result.fitted_parameters["p2_height"] == pytest.approx(1, abs=0.0001)
    assert result.fitted_parameters["bg_slope"] == pytest.approx(0.1, abs=0.001)
    assert "p2_width" not in result.parameter_names
    assert result.covariance.shape == (5, 5)
    assert result.diagnostics["derived_uncertainty_status"] == "available"
    np.testing.assert_array_equal(result.fitted.mask.ravel(), mask)
    assert params["p1_width"].value == 12


def test_dimensioned_integer_power_is_kept_and_dimensionless_zero_is_not_promoted():
    model = typed_model()
    params = configured(model)
    params.add(
        "acceleration", value=0.5, unit="V/s**3", backend_unit="mV/s**3", vary=False
    )
    params.add("duration", value=2, unit="s", backend_unit="ms", vary=False)
    params["gain"].set(expr="acceleration*duration**2")
    x = np.array([0, 100, 250, 600, 1000, 1400, 2000.0])
    data = scp.NDDataset(
        2 * x + 500 + 0.1 * np.sin(x), coordset=[scp.Coord(x, units="ms")], units="mV"
    )
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    assert fit.result.fitted_parameters["gain"] == pytest.approx(2000)
    bad = configured(model)
    bad.add("basegain", value=2, unit="V/s", backend_unit="V/s", vary=False)
    bad["gain"].set(expr="basegain + 0")
    with pytest.raises(ValueError, match="compatible units"):
        scp.Optimize(model=model, params=bad, bounds_mode="native")
    bad["gain"].set(expr="basegain*exp(duration)")
    bad.add("duration", value=1, unit="s", backend_unit="s", vary=False)
    with pytest.raises(ValueError, match="dimensionless"):
        scp.Optimize(model=model, params=bad, bounds_mode="native")


@pytest.mark.parametrize(
    "kind",
    [
        "coordinate_unit",
        "observation_unit",
        "wrong_axis",
        "wrong_output",
        "array",
        "nd",
        "empty",
    ],
)
def test_data_configuration_errors_fail_before_calling_a_function(kind):
    calls = []

    def counted(time, gain=2, offset=0.5):
        calls.append(time)
        return gain * time + offset

    model = scp.Model(
        counted,
        input_units={"time": "s", "gain": "V/s", "offset": "V"},
        output_unit="V",
    )
    fit = scp.Optimize(model=model, params=configured(model), bounds_mode="native")
    axis = (
        None if kind == "coordinate_unit" else ("Hz" if kind == "wrong_axis" else "ms")
    )
    observed = (
        None
        if kind == "observation_unit"
        else ("kg" if kind == "wrong_output" else "mV")
    )
    data = scp.NDDataset(
        [1.0, 2.0, 3.0],
        coordset=[scp.Coord([0.0, 1.0, 2.0], units=axis)],
        units=observed,
    )
    if kind == "empty":
        data = scp.NDDataset()
    elif kind == "array":
        data = [1.0, 2.0, 3.0]
    elif kind == "nd":
        data = scp.NDDataset(
            np.ones((2, 3)),
            coordset=[
                scp.Coord([0.0, 1.0], units="s"),
                scp.Coord([0.0, 1.0, 2.0], units="ms"),
            ],
            units="mV",
        )
    with pytest.raises((ValueError, TypeError, NotImplementedError)):
        fit.fit(data)
    assert calls == []
    assert not fit._fitted


@pytest.mark.parametrize(
    "options",
    [
        {"script": ""},
        {"peaks": []},
        {"parameters": {}},
        {"linear_amplitudes": True},
        {"warm_start": True},
        {"solver_options": {}},
        {"constraints": {}},
        {"bounds_mode": "transform"},
        {"autobase": True},
        {"autoampl": True},
        {"amplitude_mode": "height"},
    ],
)
def test_typed_model_refuses_incompatible_historical_or_nd_options(options):
    model = typed_model()
    settings = {"model": model, "params": configured(model), "bounds_mode": "native"}
    settings.update(options)
    with pytest.raises(ValueError):
        scp.Optimize(**settings)


def test_parameter_pickle_and_pre_unit_model_state_keep_the_untyped_contract():
    import pickle

    p = scp.Parameter(
        500, unit="ms", backend_unit="s", diagnostic_reference=1 * scp.ur.s
    )
    copied = pickle.loads(pickle.dumps(p))  # noqa: S301
    assert copied.unit == p.unit
    assert copied.backend_unit == p.backend_unit
    assert copied.diagnostic_reference == p.diagnostic_reference
    copied.set(value=600)
    assert p.value == 500
    old = scp.Parameter(1)
    for key in ("_unit", "_backend_unit", "_diagnostic_reference"):
        del old.__dict__[key]
    restored = pickle.loads(pickle.dumps(old))  # noqa: S301
    assert (
        restored.unit is restored.backend_unit is restored.diagnostic_reference is None
    )
    restored.set(value=2)
    model = scp.Model(ramp)
    del model._unit_contracts
    assert model.make_params(gain=restored)["gain"].value == 2


@pytest.mark.parametrize("boundary", ["coordinate", "observation"])
@pytest.mark.parametrize("exact", [False, True])
def test_extended_dataset_precision_is_checked_before_estimator_coercion(
    boundary, exact
):
    if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
        pytest.skip("No wider floating-point type on this platform")
    x = np.arange(5, dtype=np.longdouble)
    y = 2 * x + 500
    values = x if boundary == "coordinate" else y
    if not exact:
        values[1] += np.finfo(np.longdouble).eps * 1024
    data = scp.NDDataset(
        y,
        dtype=np.longdouble,
        coordset=[scp.Coord(x, dtype=np.longdouble, units="ms", rounding=False)],
        units="mV",
    )
    data.x._data = x.copy()
    original_values, original_axis, original_dtype = (
        data.data.copy(),
        data.x.data.copy(),
        data.dtype,
    )
    fit = scp.Optimize(model=typed_model(), params=configured(), bounds_mode="native")
    if exact:
        fit.fit(data)
        assert fit.result.fitted_parameters["gain"] == pytest.approx(2000, rel=1e-5)
    else:
        with pytest.raises(ValueError, match="precision"):
            fit.fit(data)
        assert not fit._fitted
    np.testing.assert_array_equal(data.data, original_values)
    np.testing.assert_array_equal(data.x.data, original_axis)
    assert data.dtype == original_dtype


def test_typed_function_defaults_remain_numerical_magnitudes():
    def quantity_default(time, gain=2 * scp.ur.V / scp.ur.s):
        return gain * time

    with pytest.raises(ValueError, match="scalar"):
        scp.Model(
            quantity_default, input_units={"time": "s", "gain": "V/s"}, output_unit="V"
        )
