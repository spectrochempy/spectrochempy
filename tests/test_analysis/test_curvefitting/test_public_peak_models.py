"""Public continuous-profile contracts and complete fitting workflows."""

import math
from copy import deepcopy

import numpy as np
import pytest
from scipy.special import voigt_profile
from scipy.stats import cauchy
from scipy.stats import norm

import spectrochempy as scp

CASES = (
    [(scp.GaussianModel, i, w) for i in ("area", "height") for w in ("fwhm", "sigma")]
    + [
        (scp.LorentzianModel, i, w)
        for i in ("area", "height")
        for w in ("fwhm", "gamma")
    ]
    + [
        (cls, i, "fwhm" if cls is scp.PseudoVoigtModel else "sigma")
        for cls in (scp.PseudoVoigtModel, scp.VoigtModel)
        for i in ("area", "height")
    ]
)
F = math.sqrt(8 * math.log(2))


def reference(cls, intensity, width, x, value, center, size):
    if cls is scp.GaussianModel:
        scale = size / F if width == "fwhm" else size
        density = norm.pdf(x, loc=center, scale=scale)
        peak = norm.pdf(center, loc=center, scale=scale)
    elif cls is scp.LorentzianModel:
        scale = size / 2 if width == "fwhm" else size
        density = cauchy.pdf(x, loc=center, scale=scale)
        peak = cauchy.pdf(center, loc=center, scale=scale)
    elif cls is scp.PseudoVoigtModel:
        density = 0.4 * norm.pdf(x, loc=center, scale=size / F) + 0.6 * cauchy.pdf(
            x, loc=center, scale=size / 2
        )
        peak = 0.4 * norm.pdf(0, scale=size / F) + 0.6 * cauchy.pdf(0, scale=size / 2)
    else:
        density = voigt_profile(x - center, size, 0.3)
        peak = voigt_profile(0, size, 0.3)
    return value * density / (peak if intensity == "height" else 1)


def configured(cls, intensity, width, *, typed=False, prefix="p_"):
    extras = (
        {"gaussian_fraction": scp.Parameter(0.4, vary=False)}
        if cls is scp.PseudoVoigtModel
        else {"gamma": scp.Parameter(0.3, vary=False)}
        if cls is scp.VoigtModel
        else {}
    )
    values = {
        intensity: 2.3,
        width: scp.Parameter(0.7, min=0.1, max=2),
        "center": scp.Parameter(0.2, vary=False),
        **extras,
    }
    if typed:
        for name, value in values.items():
            parameter = (
                deepcopy(value)
                if isinstance(value, scp.Parameter)
                else scp.Parameter(value)
            )
            unit = (
                "V*Hz"
                if name == "area"
                else "V"
                if name == "height"
                else "dimensionless"
                if name == "gaussian_fraction"
                else "Hz"
            )
            parameter = scp.Parameter(
                parameter.value,
                min=parameter.min,
                max=parameter.max,
                vary=parameter.vary,
                expr=parameter.expr,
                unit=unit,
                backend_unit=unit,
                diagnostic_reference=1 * scp.ur(unit) if parameter.vary else None,
            )
            values[name] = parameter
    return cls(
        prefix=prefix,
        **values,
        **({"axis_unit": "Hz", "signal_unit": "V"} if typed else {}),
    )


@pytest.mark.parametrize("cls,intensity,width", CASES)
@pytest.mark.parametrize("typed", [False, True])
def test_every_public_parameterization_fits_independent_reference_and_reports(
    cls, intensity, width, typed
):
    model = configured(cls, intensity, width, typed=typed)
    x = np.linspace(-4, 4, 121)[::-1]
    x += 0.002 * np.sin(np.arange(x.size))
    y = reference(cls, intensity, width, x, 2.8, 0.2, 0.8) + 0.0001 * np.cos(
        np.arange(x.size)
    )
    ds = scp.NDDataset(
        y,
        coordset=[scp.Coord(x, units="Hz" if typed else None, rounding=False)],
        units="V" if typed else None,
        mask=np.arange(x.size) % 17 == 0,
    )
    params = model.make_params()
    fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds)
    result = fit.result
    assert isinstance(model, scp.Model)
    assert result.params["p_" + intensity].value == pytest.approx(2.8, rel=0.002)
    assert result.params["p_" + width].value == pytest.approx(0.8, rel=0.002)
    computed = "p_height" if intensity == "area" else "p_area"
    assert result.params[computed].kind == "linked"
    assert result.params[computed].uncertainty_status == "available_first_order"
    assert result.params[computed].stderr > 0
    assert computed in fit.report()
    assert params["p_" + intensity].value == 2.3
    assert fit.initial_params["p_" + intensity].value == 2.3
    with pytest.raises((AttributeError, TypeError)):
        result.params[computed].value = 0


@pytest.mark.parametrize(
    "cls",
    [scp.GaussianModel, scp.LorentzianModel, scp.PseudoVoigtModel, scp.VoigtModel],
)
def test_missing_or_conflicting_modes_and_initial_values(cls):
    extra = (
        {"fwhm": 1, "gaussian_fraction": 0.4}
        if cls is scp.PseudoVoigtModel
        else {"sigma": 1, "gamma": 0.2}
        if cls is scp.VoigtModel
        else {"fwhm": 1}
    )
    with pytest.raises(ValueError, match="exactly one"):
        cls(**extra)
    with pytest.raises(ValueError, match="exactly one"):
        cls(area=1, height=1, **extra)
    model = cls(area=1, **extra)
    with pytest.raises(ValueError, match="initial value"):
        model.make_params()
    assert model.make_params(center=0)["center"].value == 0
    with pytest.raises(ValueError, match="Unknown model"):
        model.make_params(center=0, amplitude=1)
    with pytest.raises(ValueError, match="model-owned"):
        model.make_params(center=0, height=2)


@pytest.mark.parametrize(
    "cls,kwargs",
    [
        (scp.GaussianModel, {"fwhm": 1, "sigma": 1}),
        (scp.LorentzianModel, {"fwhm": 1, "gamma": 0.5}),
    ],
)
def test_conflicting_widths_are_rejected_even_when_consistent(cls, kwargs):
    with pytest.raises(ValueError, match="exactly one"):
        cls(area=1, **kwargs)


def test_composed_public_initial_values_links_baseline_isolation_and_source_exclusions():
    first = scp.GaussianModel(
        prefix="p_",
        height=2.3,
        fwhm=scp.Parameter(1.1, min=0.2, max=2),
        center=scp.Parameter(-1, vary=False),
    )
    second = scp.GaussianModel(
        prefix="q_",
        area=1.2,
        sigma=scp.Parameter(expr="p_sigma"),
        center=scp.Parameter(1.2, vary=False),
    )
    model = first + second + scp.LinearModel(prefix="bg_")
    params = model.make_params(bg_intercept=0.03)
    assert params["p_height"].value == 2.3
    assert params["q_sigma"].expr == "p_sigma"
    x = np.linspace(-4, 4, 151)
    y = (
        reference(scp.GaussianModel, "height", "fwhm", x, 2.8, -1, 1.4)
        + reference(scp.GaussianModel, "area", "sigma", x, 1.7, 1.2, 1.4 / F)
        + 0.03
        + 0.002 * x
        + 0.0001 * np.cos(np.arange(x.size))
    )
    ds = scp.NDDataset(y, coordset=[scp.Coord(x, rounding=False)])
    fit = scp.Optimize(model=model, params=params, bounds_mode="native")
    other = scp.Optimize(model=model, params=params, bounds_mode="native")
    result = fit.fit(ds).result
    assert result.params["q_sigma"].value == pytest.approx(
        result.params["p_sigma"].value
    )
    assert result.params["q_sigma"].stderr == pytest.approx(
        result.params["p_sigma"].stderr
    )
    _ = fit.plot()
    other.fit(ds * 1.2)
    assert result.params["p_area"].value != pytest.approx(
        other.result.params["p_area"].value
    )
    assert params["p_height"].value == 2.3
    assert first.make_params()["p_height"].value == 2.3
    failed = (
        scp.Optimize(model=model, params=params, bounds_mode="native", max_fun_calls=1)
        .fit(ds)
        .result
    )
    assert failed.params["q_sigma"].stderr is None
    assert failed.params["q_sigma"].source_reason == "not_converged"


def test_public_owned_links_reject_cycles_units_and_mutation():
    p = configured(scp.GaussianModel, "height", "fwhm", typed=True)
    q = configured(scp.GaussianModel, "area", "sigma", typed=True, prefix="q_")
    model = p + q
    params = model.make_params()
    params["q_sigma"].set(expr="p_sigma")
    scp.Optimize(model=model, params=params, bounds_mode="native")
    for name, expr, pattern in (
        ("p_fwhm", "q_fwhm", "Cyclic"),
        ("q_sigma", "p_area", "unit|dimension"),
        ("p_sigma", "p_fwhm", "model-owned"),
    ):
        bad = params.copy()
        bad[name].set(expr=expr)
        with pytest.raises(ValueError, match=pattern):
            scp.Optimize(model=model, params=bad, bounds_mode="native")
    with pytest.raises(ValueError, match="axis_unit and signal_unit"):
        scp.GaussianModel(area=1, sigma=1, axis_unit="Hz")


def test_same_continuous_callable_has_exact_python_common_parity():
    model = scp.GaussianModel(area=2.3, center=0.1, sigma=0.7)
    kernel = model._parts[0][0]

    def gaussian(x, area, center, sigma):
        return kernel(x, area, center, sigma)

    x = np.linspace(-4, 4, 121)[::-1]
    ds = scp.NDDataset(
        gaussian(x, 2.8, 0.2, 0.8) + 0.0001 * np.cos(np.arange(x.size)),
        coordset=[scp.Coord(x, rounding=False)],
        mask=np.arange(x.size) % 17 == 0,
    )
    params = model.make_params(
        area=scp.Parameter(2.3, min=0, max=5),
        center=0.1,
        sigma=scp.Parameter(0.7, min=0.1, max=2),
    )
    python = scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds)
    script = scp.Optimize(
        script="",
        usermodels={"continuous": gaussian},
        autobase=False,
        autoampl=False,
        amplitude_mode="area",
        bounds_mode="native",
    )
    script.script = "MODEL: peak\nshape: continuous\n$ area: 2.3, 0, 5\n$ center: 0.1\n$ sigma: 0.7, 0.1, 2\n"
    script.fit(ds)
    for name in ("fitted", "components", "residuals"):
        np.testing.assert_array_equal(
            getattr(python.result, name).data, getattr(script.result, name).data
        )
        np.testing.assert_array_equal(
            getattr(python.result, name).mask, getattr(script.result, name).mask
        )
    np.testing.assert_array_equal(python.result.covariance, script.result.covariance)
