"""Private result-only model quantities through the real estimator pipeline."""

from copy import deepcopy

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._computed_model import (
    _with_computed_quantities,
)

CG = float(np.sqrt(4 * np.log(2) / np.pi))
FWHM_PER_SIGMA = float(np.sqrt(8 * np.log(2)))


def gaussian(x, height=2.0, center=0.1, fwhm=1.2):
    return height * np.exp(-4 * np.log(2) * ((x - center) / fwhm) ** 2)


def baseline(x, offset=0.1):
    return np.full_like(x, offset)


def profile(prefix="p_", typed=False):
    kwargs = (
        {
            "input_units": {"x": "Hz", "height": "V", "center": "Hz", "fwhm": "Hz"},
            "output_unit": "V",
        }
        if typed
        else {}
    )
    source = scp.Model(gaussian, prefix=prefix, **kwargs)
    quantities = {
        prefix + "area": scp.Parameter(
            expr=f"{prefix}height*{prefix}fwhm/{CG!r}",
            **({"unit": "mV*Hz", "backend_unit": "V*Hz"} if typed else {}),
        ),
        prefix + "sigma": scp.Parameter(
            expr=f"{prefix}fwhm/{FWHM_PER_SIGMA!r}",
            **({"unit": "Hz", "backend_unit": "Hz"} if typed else {}),
        ),
    }
    return _with_computed_quantities(source, quantities), source


def dataset(typed=False, factor=1):
    x = np.linspace(-3, 3, 121)[::-1]
    x += 0.003 * np.sin(np.arange(x.size))
    y = factor * gaussian(x, 2.8, 0.2, 1.4) + 0.001 * np.cos(np.arange(x.size))
    return scp.NDDataset(
        y,
        coordset=[scp.Coord(x, units="Hz" if typed else None, rounding=False)],
        units="V" if typed else None,
        mask=np.arange(x.size) % 17 == 0,
    )


def configured(model, typed=False):
    params = model.make_params()
    for name in ("p_height", "p_center", "p_fwhm"):
        if typed:
            unit = "V" if name.endswith("height") else "Hz"
            params[name].set(backend_unit=unit, diagnostic_reference=1 * scp.ur(unit))
    params["p_fwhm"].set(min=0.1, max=3)
    return params


@pytest.mark.parametrize("typed", [False, True])
def test_computed_results_preserve_fit_covariance_and_use_physical_formulas(typed):
    model, source = profile(typed=typed)
    params = configured(model, typed)
    plain = configured(source, typed)
    ds = dataset(typed)
    options = {"bounds_mode": "native"}
    fit = scp.Optimize(model=model, params=params, **options).fit(ds)
    reference = scp.Optimize(model=source, params=plain, **options).fit(ds)
    result, expected = fit.result, reference.result
    assert result.parameter_names == expected.parameter_names
    np.testing.assert_array_equal(result.covariance, expected.covariance)
    np.testing.assert_array_equal(result.stderr, expected.stderr)
    np.testing.assert_array_equal(result.residuals.data, expected.residuals.data)
    h, f = (result.params[n].value for n in ("p_height", "p_fwhm"))
    scale = 1000 if typed else 1
    area = result.params["p_area"]
    assert area.value == pytest.approx(scale * h * f / CG)
    assert area.kind == "linked"
    assert area.uncertainty_status == "available_first_order"
    gradient = np.array(
        [
            scale * f / CG
            if n == "p_height"
            else scale * h / CG
            if n == "p_fwhm"
            else 0
            for n in result.parameter_names
        ]
    )
    assert area.stderr == pytest.approx(
        np.sqrt(gradient @ result.covariance @ gradient), rel=1e-5
    )
    assert result.params["p_sigma"].value == pytest.approx(f / FWHM_PER_SIGMA)
    assert result.params["p_sigma"].stderr == pytest.approx(
        result.params["p_fwhm"].stderr / FWHM_PER_SIGMA, rel=1e-5
    )
    if typed:
        assert area.unit == scp.ur.mV * scp.ur.Hz
    assert params["p_height"].value == 2
    assert fit.initial_params["p_area"].expr == params["p_area"].expr
    assert "p_area" in fit.report()


@pytest.mark.parametrize("position", ["left", "right", "both"])
def test_composition_chains_links_and_independent_estimators(position):
    first, _ = profile("p1_")
    second, _ = profile("p2_")
    bg = scp.Model(baseline, prefix="bg_")
    if position == "left":
        model = first + bg
    elif position == "right":
        model = bg + first
    else:
        model = first + second + bg
    model = _with_computed_quantities(
        model,
        {
            "total_area": scp.Parameter(
                expr="p1_area+p2_area" if position == "both" else "p1_area"
            )
        },
    )
    params = model.make_params()
    params["p1_fwhm"].set(min=0.1, max=3)
    params["p1_center"].set(value=-0.7, vary=False)
    if position == "both":
        params["p2_center"].set(value=0.9, vary=False)
        params["p2_fwhm"].set(expr="p1_fwhm")
    x = np.linspace(-4, 4, 151)
    y = gaussian(x, 3, -0.7, 1.4) + 0.2
    if position == "both":
        y += gaussian(x, 1.2, 0.9, 1.4)
    ds = scp.NDDataset(
        y + 0.001 * np.sin(np.arange(x.size)), coordset=[scp.Coord(x, rounding=False)]
    )
    one = scp.Optimize(model=model, params=params, bounds_mode="native")
    two = scp.Optimize(model=model, params=params, bounds_mode="native")
    before = deepcopy(params["p1_height"])
    one.fit(ds)
    retained = one.result.params
    two.fit(ds * 1.3)
    assert vars(params["p1_height"]) == vars(before)
    assert retained["total_area"].value != pytest.approx(
        two.result.params["total_area"].value
    )
    if position == "both":
        assert one.result.params["total_area"].value == pytest.approx(
            one.result.params["p1_area"].value + one.result.params["p2_area"].value
        )
    assert retained["total_area"].uncertainty_status == "available_first_order"
    assert retained["p1_center"].stderr is None
    one.fit(ds * 0.9)
    assert retained["total_area"].value != pytest.approx(
        one.result.params["total_area"].value
    )


@pytest.mark.parametrize(
    "change", ["expr", "free", "value", "missing", "feedback", "unused"]
)
def test_invalid_configurations_fail_before_fitting(change):
    model, _ = profile()
    params = configured(model)
    if change == "expr":
        params["p_area"].set(expr="p_height")
    elif change == "free":
        params["p_area"].set(expr=None)
    elif change == "value":
        params["p_area"].set(value=5)
    elif change == "missing":
        del params["p_area"]
    elif change == "feedback":
        params["p_center"].set(expr="p_area")
    else:
        params.add("extra", 2)
    with pytest.raises(
        ValueError, match="model-owned|Missing model|Result-only|Unused auxiliary"
    ):
        scp.Optimize(model=model, params=params)


@pytest.mark.parametrize(
    "quantities,pattern",
    [
        ({"p_height": scp.Parameter(expr="p_center")}, "collide"),
        ({"area": scp.Parameter(1)}, "requires an expression"),
        ({"area": scp.Parameter(expr="unknown")}, "Unknown expression"),
        ({"area": scp.Parameter(expr="area")}, "Cyclic"),
        (
            {"area": scp.Parameter(expr="sigma"), "sigma": scp.Parameter(expr="area")},
            "Cyclic",
        ),
    ],
)
def test_declaration_errors(quantities, pattern):
    with pytest.raises(ValueError, match=pattern):
        model = _with_computed_quantities(scp.Model(gaussian, prefix="p_"), quantities)
        scp.Optimize(model=model)


def test_owned_declarations_are_copied_and_do_not_relax_generic_auxiliaries():
    source = scp.Model(gaussian, prefix="p_")
    declaration = scp.Parameter(expr="p_height*p_fwhm")
    model = _with_computed_quantities(source, {"area": declaration})
    declaration.set(expr="p_height")
    assert model.make_params()["area"].expr == "p_height*p_fwhm"
    with pytest.raises(ValueError, match="model-owned"):
        model.make_params(area=2)
    with pytest.raises(ValueError, match="collide"):
        _with_computed_quantities(model, {"area": declaration})
    with pytest.raises(ValueError, match="unique"):
        model + source
    params = source.make_params()
    params.add("area", expr="p_height*p_fwhm")
    with pytest.raises(ValueError, match="Unused auxiliary"):
        scp.Optimize(model=source, params=params)
    model = _with_computed_quantities(
        source, {"area": scp.Parameter(expr="extra*p_height")}
    )
    params = model.make_params()
    params.add("extra", 2, vary=False)
    with pytest.raises(ValueError, match="Unused auxiliary"):
        scp.Optimize(model=model, params=params)


def test_composition_with_existing_model_subclasses_preserves_computed_roots():
    model, _ = profile()
    for composed in (
        scp.LinearModel(prefix="bg_") + model,
        model + scp.LinearModel(prefix="bg_"),
    ):
        assert "p_area" in composed.make_params()
        scp.Optimize(model=composed, params=composed.make_params())
    with pytest.raises(ValueError, match="collide"):
        _with_computed_quantities(
            scp.Model(gaussian, prefix="p_"),
            {"bg_offset": scp.Parameter(expr="p_height")},
        ) + scp.Model(baseline, prefix="bg_")


@pytest.mark.parametrize("shape", ["gaussian", "lorentz", "pseudovoigt"])
@pytest.mark.parametrize("parameterization", ["area", "height"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_alternative_continuous_quantities_match_analytic_correlated_errors(
    shape, parameterization, sign
):
    cl = 2 / np.pi

    def peak(x, intensity=2.0, fwhm=1.2, fraction=0.4):
        z = x / fwhm
        g = CG * np.exp(-4 * np.log(2) * z**2) / fwhm
        lorentz = cl / (fwhm * (1 + 4 * z**2))
        d = fraction * CG + (1 - fraction) * cl
        if shape == "gaussian":
            density, d = g, CG
        elif shape == "lorentz":
            density, d = lorentz, cl
        else:
            density = fraction * g + (1 - fraction) * lorentz
        return intensity * density * (fwhm / d if parameterization == "height" else 1)

    if shape == "pseudovoigt":
        d = f"(fraction*{CG!r}+(1-fraction)*{float(cl)!r})"
    else:
        d = repr(CG if shape == "gaussian" else float(cl))
    expression = (
        f"intensity*fwhm/{d}" if parameterization == "height" else f"intensity*{d}/fwhm"
    )
    name = "area" if parameterization == "height" else "height"
    model = _with_computed_quantities(
        scp.Model(peak), {name: scp.Parameter(expr=expression)}
    )
    params = model.make_params(intensity=sign * 2)
    params["fwhm"].set(min=0.2, max=3)
    params["fraction"].set(vary=shape == "pseudovoigt", min=0.05, max=0.95)
    x = np.linspace(-5, 5, 171)[::-1]
    x += 0.001 * np.sin(np.arange(x.size))
    y = peak(x, sign * 2.8, 1.4, 0.6) + 0.0003 * np.cos(np.arange(x.size))
    ds = scp.NDDataset(y, coordset=[scp.Coord(x, rounding=False)])
    ds[::19] = scp.MASKED
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds).result
    )
    v = result.params
    intensity, width, fraction = (v[n].value for n in ("intensity", "fwhm", "fraction"))
    delta = CG - cl if shape == "pseudovoigt" else 0
    normalization = (
        fraction * CG + (1 - fraction) * cl
        if shape == "pseudovoigt"
        else CG
        if shape == "gaussian"
        else cl
    )
    if parameterization == "height":
        expected = intensity * width / normalization
        derivatives = {
            "intensity": width / normalization,
            "fwhm": intensity / normalization,
            "fraction": -intensity * width * delta / normalization**2,
        }
    else:
        expected = intensity * normalization / width
        derivatives = {
            "intensity": normalization / width,
            "fwhm": -intensity * normalization / width**2,
            "fraction": intensity * delta / width,
        }
    gradient = np.array([derivatives[n] for n in result.parameter_names])
    assert v[name].value == pytest.approx(expected)
    assert np.sign(v[name].value) == sign
    assert v[name].stderr == pytest.approx(
        np.sqrt(gradient @ result.covariance @ gradient), rel=1e-5
    )


def test_unit_errors_and_source_exclusions_keep_existing_diagnostics():
    model, _ = profile(typed=True)
    bad = _with_computed_quantities(
        model,
        {"wrong": scp.Parameter(expr="p_height*p_fwhm", unit="s", backend_unit="s")},
    )
    with pytest.raises(ValueError):
        scp.Optimize(model=bad, params=configured(bad, True), bounds_mode="native")
    model, _ = profile()
    result = (
        scp.Optimize(
            model=model, params=configured(model), bounds_mode="native", max_fun_calls=1
        )
        .fit(dataset())
        .result
    )
    assert result.covariance_reason == "not_converged"
    for name in ("p_area", "p_sigma"):
        assert result.params[name].stderr is None
        assert result.params[name].source_reason == "not_converged"
    params = configured(model)
    params["p_fwhm"].set(vary=False)
    result = scp.Optimize(model=model, params=params).fit(dataset()).result
    assert result.params["p_sigma"].stderr is None
    assert result.params["p_sigma"].uncertainty_status == "constant_relation"
