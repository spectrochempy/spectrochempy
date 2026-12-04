"""Private continuous declarations share Python's graph, not legacy substitution."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.stats import cauchy
from scipy.stats import norm

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._continuous_spec import (
    _lower_continuous_profiles,
)
from spectrochempy.analysis.curvefitting._modelspec import _ComponentSpec
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._modelspec import prepare_model


def source():
    return _FitModelSpec(
        [
            _ComponentSpec(
                "left",
                "gaussianmodel",
                {
                    "height": _ParamSpec("height", reference="strength"),
                    "center": _ParamSpec("center", -0.8, vary=False),
                    "sigma": _ParamSpec("sigma", reference="shared"),
                },
            ),
            _ComponentSpec(
                "right",
                "lorentzianmodel",
                {
                    "area": _ParamSpec("area", 1.1, bounds=(0.1, 4)),
                    "center": _ParamSpec("center", 1.1, vary=False),
                    "gamma": _ParamSpec("gamma", reference="left_sigma"),
                },
            ),
        ],
        common_params={
            "strength": _ParamSpec("strength", 1.6, bounds=(0.1, 5)),
            "shared": _ParamSpec("shared", 0.6, bounds=(0.1, 1.5)),
        },
    )


@pytest.mark.parametrize(
    "reverse,masked", [(False, False), (False, True), (True, True)]
)
def test_lowering_python_fit_parity_and_owned_errors(reverse, masked):
    x = np.linspace(-4, 4, 91) + 0.002 * np.sin(np.arange(91))
    if reverse:
        x = x[::-1]
    y = (
        2.3 * norm.pdf(x, loc=-0.8, scale=0.4) / norm.pdf(0, scale=0.4)
        + 1.4 * cauchy.pdf(x, loc=1.1, scale=0.4)
        + 1e-4 * np.cos(np.arange(91))
    )
    data = scp.NDDataset(
        y,
        coordset=[scp.Coord(x, rounding=False)],
        mask=np.arange(91) % 13 == 0 if masked else None,
    )
    spec = source()
    snapshot = deepcopy(vars(spec))
    draft = _lower_continuous_profiles(spec)
    model = scp.GaussianModel(
        prefix="left_",
        height=scp.Parameter(expr="strength"),
        center=scp.Parameter(-0.8, vary=False),
        sigma=scp.Parameter(expr="shared"),
    ) + scp.LorentzianModel(
        prefix="right_",
        area=scp.Parameter(1.1, min=0.1, max=4),
        center=scp.Parameter(1.1, vary=False),
        gamma=scp.Parameter(expr="left_sigma"),
    )
    params = model.make_params()
    params.add("strength", 1.6, min=0.1, max=5)
    params.add("shared", 0.6, min=0.1, max=1.5)
    fitted = scp.Optimize(
        model=draft.model, params=draft.params, bounds_mode="native"
    ).fit(data)
    reference = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )
    result = fitted.result
    assert vars(spec) == snapshot
    assert result.parameter_names == reference.parameter_names
    assert result.n_varying_parameters == 3
    np.testing.assert_array_equal(result.fitted.mask, reference.fitted.mask)
    np.testing.assert_allclose(
        result.fitted.data, reference.fitted.data, rtol=2e-12, atol=2e-14
    )
    np.testing.assert_allclose(
        result.covariance, reference.covariance, rtol=2e-10, atol=1e-14
    )
    for name in ("left_area", "left_fwhm", "right_height", "right_gamma"):
        assert result.params[name].value == pytest.approx(
            reference.params[name].value, rel=1e-12
        )
        assert result.params[name].stderr == pytest.approx(
            reference.params[name].stderr, rel=1e-9
        )
    spec.common_params["shared"].value = 1.4
    assert draft.source.common_params["shared"].value == 0.6
    p = draft.params
    p["shared"].set(value=1.2)
    assert draft.params["shared"].value == 0.6
    if not reverse and not masked:
        other = scp.Optimize(
            model=draft.model, params=draft.params, bounds_mode="native"
        ).fit(data * 1.3)
        assert other.result.params["strength"].value != pytest.approx(
            result.params["strength"].value
        )
        fitted.fit(data * 0.9)
        assert draft.params["strength"].value == 1.6


def test_canonical_expression_precedence_does_not_change_legacy_resolver():
    spec = _FitModelSpec(
        [
            _ComponentSpec(
                "peak",
                "gaussianmodel",
                {
                    "height": _ParamSpec("height", reference="first"),
                    "center": _ParamSpec("center", 0, vary=False),
                    "sigma": _ParamSpec("sigma", 1, vary=False),
                },
            )
        ],
        common_params={
            "first": _ParamSpec("first", reference="2*later"),
            "later": _ParamSpec("later", reference="base+1"),
            "base": _ParamSpec("base", 2, vary=False),
        },
    )
    draft = _lower_continuous_profiles(spec)
    x = np.array([-1.0, 0.0, 1.0])
    result = (
        scp.Optimize(model=draft.model, params=draft.params)
        .fit(scp.NDDataset(np.ones(3), coordset=[x]))
        .result
    )
    assert result.params["first"].value == 6
    assert result.fitted.data.ravel()[1] == 6
    legacy = deepcopy(spec)
    legacy.components[0].params = {
        "ampl": _ParamSpec("ampl", reference="first"),
        "pos": _ParamSpec("pos", 0, vary=False),
        "width": _ParamSpec("width", 1, vary=False),
    }
    assert prepare_model(legacy).common_params["first"].value == 5


@pytest.mark.parametrize(
    "kind",
    [
        "legacy",
        "ambiguous",
        "unknown",
        "shape",
        "constraints",
        "nd",
        "name",
        "collision",
        "cycle",
        "unused",
        "unit",
        "duplicate",
        "undefined",
    ],
)
def test_explicit_private_admission_and_existing_validation(kind):
    spec = source()
    if kind == "duplicate":
        spec.components[1].label = "left"
    if kind == "undefined":
        spec.common_params["strength"].reference = "missing"
    if kind == "legacy":
        spec.components[0].params["ampl"] = spec.components[0].params.pop("height")
    if kind == "ambiguous":
        spec.components[0].params["area"] = _ParamSpec("area", 1)
    if kind == "unknown":
        spec.components[0].params["extra"] = _ParamSpec("extra", 1)
    if kind == "shape":
        spec.components[0].model_name = "asymmetricvoigtmodel"
    if kind == "constraints":
        spec.constraints = {}
    if kind == "nd":
        spec.expnumber = 2
    if kind == "name":
        spec.components[0].params["height"].name = "wrong"
    if kind == "collision":
        spec.common_params["left_area"] = _ParamSpec("left_area", 1)
    if kind == "cycle":
        spec.common_params["strength"].reference = "left_height"
    if kind == "unused":
        spec.common_params["unused"] = _ParamSpec("unused", 1)
    if kind == "unit":
        spec.common_params["shared"].value = scp.Quantity(1, "s")
    with pytest.raises((ValueError, TypeError)):
        _lower_continuous_profiles(spec)
    with pytest.raises(TypeError, match="canonical declaration"):
        _lower_continuous_profiles("COMMON:")


@pytest.mark.parametrize(
    "shape,width,value",
    [
        ("gaussianmodel", "sigma", 0.4),
        ("gaussianmodel", "fwhm", 1.2),
        ("lorentzianmodel", "gamma", 0.4),
        ("lorentzianmodel", "fwhm", 1.2),
    ],
)
@pytest.mark.parametrize("intensity", ["height", "area"])
def test_all_exclusive_modes_signed_fixed_and_owned_protection(
    shape, width, value, intensity
):
    spec = _FitModelSpec(
        [
            _ComponentSpec(
                "peak",
                shape,
                {
                    intensity: _ParamSpec(intensity, -2, vary=False),
                    width: _ParamSpec(width, value, vary=False),
                    "center": _ParamSpec("center", 0.4, vary=False),
                },
            )
        ]
    )
    draft = _lower_continuous_profiles(spec)
    x = np.array([-2.0, -0.7, 0.4, 1.2, 3.0])
    if shape == "gaussianmodel":
        size = value if width == "sigma" else value / np.sqrt(8 * np.log(2))
        distribution = norm(loc=0.4, scale=size)
    else:
        size = value if width == "gamma" else value / 2
        distribution = cauchy(loc=0.4, scale=size)
    expected = -2 * distribution.pdf(x)
    if intensity == "height":
        expected /= distribution.pdf(0.4)
    data = scp.NDDataset(expected, coordset=[scp.Coord(x, rounding=False)])
    result = scp.Optimize(model=draft.model, params=draft.params).fit(data).result
    np.testing.assert_allclose(
        result.fitted.data.ravel(), expected, rtol=2e-14, atol=1e-14
    )
    assert result.n_varying_parameters == 0
    params = draft.params
    other = "peak_area" if intensity == "height" else "peak_height"
    params[other].set(expr="1")
    with pytest.raises(ValueError, match="model-owned"):
        scp.Optimize(model=draft.model, params=params)
