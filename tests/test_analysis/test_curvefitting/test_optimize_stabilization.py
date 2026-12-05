"""Constructor, ND warning and report regressions across fitting routes."""

import warnings
from copy import deepcopy

import numpy as np
import pytest

import spectrochempy as scp


def customline(x, a, b):
    return a * x + b


SCRIPT = """COMMON:
 $ slope: 0.5, -4, 4
 $ intercept: 0.1, -4, 4
 * fixed: 7
 > linked: slope*2
MODEL: line
shape: customline
 > a: slope
 > b: intercept
"""


def spectrum():
    x = np.linspace(-2, 2, 31)
    y = 1.7 * x - 0.4 + 0.001 * np.cos(np.arange(x.size))
    return scp.NDDataset(y, coordset=[scp.Coord(x, rounding=False)])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("warm_start", [False, True])
def test_constructor_registers_user_functions_before_script(reverse, warm_start):
    functions = {"CustomLine": customline}
    settings = {"script": SCRIPT, "usermodels": functions}
    if reverse:
        settings = dict(reversed(list(settings.items())))
    opt = scp.Optimize(
        **settings, amplitude_mode="area", bounds_mode="native", warm_start=warm_start
    ).fit(spectrum())
    assert opt.fp["slope"] == pytest.approx(1.7, abs=1e-4)
    assert opt.fp["intercept"] == pytest.approx(-0.4, abs=1e-4)
    assert functions == {"CustomLine": customline}
    assert opt.usermodels["customline"].f is customline
    assert opt.validate_script() == []
    with pytest.raises(ValueError, match="not found"):
        opt.script = SCRIPT.replace("customline", "missingline")


def test_constructor_still_rejects_unknown_shapes_with_user_models():
    with pytest.raises(ValueError, match="not found"):
        scp.Optimize(script=SCRIPT, usermodels={"anotherline": customline})


def test_common_report_resolved_values_errors_and_kinds_preserve_result_contract():
    data = spectrum()
    opt = scp.Optimize(
        script=SCRIPT,
        usermodels={"customline": customline},
        amplitude_mode="area",
        bounds_mode="native",
    ).fit(data)
    before = opt.result
    script = opt.script
    report = opt.report()
    rows = dict(line.split(": ", 1) for line in report.splitlines() if ": " in line)
    assert float(rows["slope"].split()[0]) == pytest.approx(opt.fp["slope"], rel=1e-7)
    assert float(rows["linked"].split()[0]) == pytest.approx(
        2 * opt.fp["slope"], rel=1e-7
    )
    assert rows["fixed"] == "7 [fixed]"
    assert rows["linked"].endswith("[linked]")
    assert "+/-" not in rows["linked"]
    assert "+/-" not in rows["fixed"]
    for index, name in enumerate(("intercept", "slope")):
        error = float(rows[name].split("+/- ")[1].split()[0])
        assert error == pytest.approx(before.stderr[index], rel=5e-4)
        assert rows[name].endswith("[free]")
    assert "a_line" in rows and "b_line" in rows
    assert "+/-" not in rows["a_line"]
    assert "fitted_parameters" not in opt.result.outputs
    assert "parameter_names" not in opt.result.outputs
    np.testing.assert_array_equal(opt.result.covariance, before.covariance)
    assert opt.script == script


def test_common_report_without_covariance_does_not_invent_errors():
    opt = scp.Optimize(
        script=SCRIPT,
        usermodels={"customline": customline},
        amplitude_mode="area",
        dry=True,
    ).fit(spectrum())
    assert opt.result.stderr is None
    report = opt.report()
    assert "slope: 0.5 [free]" in report
    assert "linked: 1 [linked]" in report
    assert "+/-" not in report
    assert "covariance_reason:" in report


@pytest.mark.parametrize("all_fixed", [False, True])
def test_nd_report_uses_free_physical_values_units_and_uncertainty(all_fixed):
    x = np.linspace(-2, 2, 21)
    y = np.linspace(-2, 2, 17)
    observed = 2.3 * np.exp(-4 * np.log(2) * y[:, None] ** 2)
    observed = observed / (1 + 4 * (x[None, :] - 0.15) ** 2)
    observed += 0.0001 * np.cos(np.arange(observed.size)).reshape(observed.shape)
    data = scp.NDDataset(
        observed,
        units="V",
        coordset=[scp.Coord(y, units="ppm"), scp.Coord(x, units="Hz")],
    )
    peaks = [
        {
            "height": {"value": 2.3, "fixed": True}
            if all_fixed
            else {"value": 2, "bounds": (0, 4)},
            "axes": {
                "x": {
                    "model": "lorentzian",
                    "center": {"value": 0.15, "fixed": True}
                    if all_fixed
                    else {"value": 0.1, "bounds": (-0.5, 0.5)},
                    "width": {"value": 1, "fixed": True},
                },
                "y": {
                    "model": "gaussian",
                    "center": {"value": 0, "fixed": True},
                    "width": {"value": 1, "fixed": True},
                },
            },
        }
    ]
    config = deepcopy(peaks)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        opt = scp.Optimize(peaks=peaks).fit(data)
    before = opt.result
    report = opt.report()
    if all_fixed:
        assert "No free parameters" in report
        assert "+/-" not in report
    else:
        rows = dict(line.split(": ", 1) for line in report.splitlines() if ": " in line)
        assert before.stderr is not None
        for index, name in enumerate(before.parameter_names):
            row = rows[name]
            error = float(row.split("+/- ")[1].split()[0])
            assert error == pytest.approx(before.stderr[index], rel=5e-4)
            assert row.endswith(f"{before.parameter_units[index]:~}")
        height = rows["peaks[0].height"]
        center = rows["peaks[0].axes['x'].center"]
        assert float(height.split()[0]) == pytest.approx(2.3, rel=1e-4)
        assert float(center.split()[0]) == pytest.approx(0.15, rel=1e-4)
    assert "fitted_parameters" not in opt.result.outputs
    np.testing.assert_array_equal(opt.result.fitted.data, before.fitted.data)
    assert peaks == config


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_nd_simulation_keeps_profile_values_without_internal_deprecations(rank):
    data = scp.NDDataset(
        np.zeros((3,) * rank), coordset=[scp.Coord([-1, 0, 1]) for _ in range(rank)]
    )
    axes = {
        dim: {
            "model": "gaussian" if i % 2 == 0 else "lorentzian",
            "center": 0,
            "width": 2,
        }
        for i, dim in enumerate(data.dims)
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        result = scp.simulate_peaks(data, [{"height": -4, "axes": axes}])
    expected = -4 * 0.5 ** np.count_nonzero(np.indices(data.shape) != 1, axis=0)
    np.testing.assert_allclose(result.data, expected, rtol=1e-14)
    with pytest.warns(DeprecationWarning):
        scp.gaussian(np.array([-1, 0, 1]), normalized=False)


def test_callback_report_handles_fixed_units_and_projected_amplitudes():
    data = scp.NDDataset(
        np.full((5, 7), 2.0),
        coordset=[scp.Coord.linspace(0, 1, 5), scp.Coord.linspace(0, 1, 7)],
    )
    fixed = scp.Optimize(
        model=lambda template, rate: np.full(template.shape, rate),
        parameters={"rate": {"value": 2 * scp.ur.Hz, "unit": "Hz", "fixed": True}},
    ).fit(data)
    assert "rate: 2 Hz" in fixed.report()
    assert "Hz Hz" not in fixed.report()
    projected = scp.Optimize(
        model=lambda template: {"signal": np.ones(template.shape)},
        linear_amplitudes=True,
    ).fit(data)
    assert "amplitude[signal]: 2 dimensionless [projected]" in projected.report()
    assert "covariance_reason: profiled_amplitudes" in projected.report()
    assert "+/-" not in projected.report()
