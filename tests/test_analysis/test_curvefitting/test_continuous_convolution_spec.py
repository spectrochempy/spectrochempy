"""Private canonical convolution declarations retain the Python profile graph."""

import math
import pickle
from copy import deepcopy

import numpy as np
import pytest
from scipy.special import voigt_profile
from scipy.stats import cauchy
from scipy.stats import norm

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._continuous_spec import (
    _lower_continuous_profiles,
)
from spectrochempy.analysis.curvefitting._modelspec import _ComponentSpec
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec

F = math.sqrt(8 * math.log(2))


def declaration(name, value=0.0, *, bounds=(None, None), vary=False, expr=None):
    return _ParamSpec(name, value, vary=vary, bounds=bounds, reference=expr)


def fixed_source(family, intensity, value, **shape):
    return _FitModelSpec(
        [
            _ComponentSpec(
                "peak",
                family + "model",
                {
                    intensity: declaration(intensity, value),
                    "center": declaration("center", 0.15),
                    **{n: declaration(n, v) for n, v in shape.items()},
                },
            )
        ]
    )


@pytest.mark.parametrize(
    "family,shape",
    [
        ("pseudovoigt", {"fwhm": 1.2, "gaussian_fraction": 0.0}),
        ("pseudovoigt", {"fwhm": 1.2, "gaussian_fraction": 0.35}),
        ("pseudovoigt", {"fwhm": 1.2, "gaussian_fraction": 1.0}),
        ("voigt", {"sigma": 0.4, "gamma": 0.3}),
        ("voigt", {"sigma": 0.0, "gamma": 0.3}),
        ("voigt", {"sigma": 0.4, "gamma": 0.0}),
    ],
)
@pytest.mark.parametrize("intensity", ["area", "height"])
@pytest.mark.parametrize("value", [-2.0, 0.0, 2.0])
def test_signed_fixed_profiles_and_owned_outputs(family, shape, intensity, value):
    x = np.array([3.0, 1.4, 0.15, -0.7, -3.0])
    spec = fixed_source(family, intensity, value, **shape)
    draft = _lower_continuous_profiles(spec)
    if family == "pseudovoigt":
        frac = shape["gaussian_fraction"]
        sigma = shape["fwhm"] / F
        gamma = shape["fwhm"] / 2
        density = frac * norm.pdf(x, loc=0.15, scale=sigma) + (1 - frac) * cauchy.pdf(
            x, loc=0.15, scale=gamma
        )
        center = frac * norm.pdf(0, scale=sigma) + (1 - frac) * cauchy.pdf(
            0, scale=gamma
        )
    else:
        density = voigt_profile(x - 0.15, shape["sigma"], shape["gamma"])
        center = voigt_profile(0, shape["sigma"], shape["gamma"])
    expected = value * density / (center if intensity == "height" else 1)
    data = scp.NDDataset(expected, coordset=[scp.Coord(x, rounding=False)])
    result = scp.Optimize(model=draft.model, params=draft.params).fit(data).result
    np.testing.assert_allclose(
        result.fitted.data.ravel(), expected, rtol=3e-14, atol=1e-14
    )
    assert result.n_varying_parameters == 0
    other = "peak_height" if intensity == "area" else "peak_area"
    expected_other = value * center if intensity == "area" else value / center
    assert result.params[other].value == pytest.approx(
        expected_other, rel=3e-14, abs=1e-14
    )
    assert result.params[other].stderr is None
    if family == "voigt":
        assert "peak_fwhm" not in result.params
        assert "peak_gaussian_fraction" not in result.params
        assert result.params["peak_gaussian_fwhm"].value == pytest.approx(
            F * shape["sigma"]
        )
        assert result.params["peak_lorentzian_fwhm"].value == pytest.approx(
            2 * shape["gamma"]
        )
    params = draft.params
    params[other].set(expr="1")
    with pytest.raises(ValueError, match="model-owned"):
        scp.Optimize(model=draft.model, params=params)


def mixed_source():
    return _FitModelSpec(
        [
            _ComponentSpec(
                "left",
                "voigtmodel",
                {
                    "area": declaration("area", 1.8, vary=True, bounds=(0.1, 5)),
                    "center": declaration("center", -0.8),
                    "sigma": declaration("sigma", expr="width"),
                    "gamma": declaration("gamma", expr="tail"),
                },
            ),
            _ComponentSpec(
                "right",
                "voigtmodel",
                {
                    "height": declaration("height", expr="left_height/2"),
                    "center": declaration("center", 1.1),
                    "sigma": declaration("sigma", expr="width"),
                    "gamma": declaration("gamma", expr="tail"),
                },
            ),
            _ComponentSpec(
                "mix",
                "pseudovoigtmodel",
                {
                    "height": declaration("height", 1.2, vary=True, bounds=(0.1, 3)),
                    "center": declaration("center", 2.5),
                    "fwhm": declaration("fwhm", expr=f"width*{F!r}"),
                    "gaussian_fraction": declaration(
                        "gaussian_fraction", expr="fraction"
                    ),
                },
            ),
        ],
        common_params={
            "width": declaration("width", 0.6, vary=True, bounds=(0.1, 1.2)),
            "tail": declaration("tail", 0.3, vary=True, bounds=(0.05, 0.7)),
            "fraction": declaration("fraction", 0.4, vary=True, bounds=(0.05, 0.95)),
        },
    )


def python_configuration():
    model = (
        scp.VoigtModel(
            prefix="left_",
            area=scp.Parameter(1.8, min=0.1, max=5),
            center=scp.Parameter(-0.8, vary=False),
            sigma=scp.Parameter(expr="width"),
            gamma=scp.Parameter(expr="tail"),
        )
        + scp.VoigtModel(
            prefix="right_",
            height=scp.Parameter(expr="left_height/2"),
            center=scp.Parameter(1.1, vary=False),
            sigma=scp.Parameter(expr="width"),
            gamma=scp.Parameter(expr="tail"),
        )
        + scp.PseudoVoigtModel(
            prefix="mix_",
            height=scp.Parameter(1.2, min=0.1, max=3),
            center=scp.Parameter(2.5, vary=False),
            fwhm=scp.Parameter(expr=f"width*{F!r}"),
            gaussian_fraction=scp.Parameter(expr="fraction"),
        )
    )
    params = model.make_params()
    params.add("width", 0.6, min=0.1, max=1.2)
    params.add("tail", 0.3, min=0.05, max=0.7)
    params.add("fraction", 0.4, min=0.05, max=0.95)
    return model, params


@pytest.mark.parametrize(
    "reverse,masked", [(False, False), (False, True), (True, True)]
)
def test_mixed_fit_covariance_owned_links_and_independent_contexts(reverse, masked):
    x = np.linspace(-4, 4, 91) + 0.002 * np.sin(np.arange(91))
    if reverse:
        x = x[::-1]
    sigma = 0.4
    gamma = 0.25
    frac = 0.65
    pv = frac * norm.pdf(x, loc=2.5, scale=sigma) + (1 - frac) * cauchy.pdf(
        x, loc=2.5, scale=sigma * F / 2
    )
    norm0 = frac * norm.pdf(0, scale=sigma) + (1 - frac) * cauchy.pdf(
        0, scale=sigma * F / 2
    )
    y = (
        2.3 * voigt_profile(x + 0.8, sigma, gamma)
        + 1.15 * voigt_profile(x - 1.1, sigma, gamma)
        + 1.4 * pv / norm0
        + 1e-4 * np.cos(np.arange(91))
    )
    data = scp.NDDataset(
        y,
        coordset=[scp.Coord(x, rounding=False)],
        mask=np.arange(91) % 13 == 0 if masked else None,
    )
    spec = mixed_source()
    snapshot = deepcopy(vars(spec))
    draft = _lower_continuous_profiles(spec)
    model, params = python_configuration()
    configured = draft.params
    before = {n: deepcopy(vars(p)) for n, p in configured.items()}
    target = scp.Optimize(
        model=draft.model, params=configured, bounds_mode="native"
    ).fit(data)
    reference = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )
    result = target.result
    assert vars(spec) == snapshot
    assert all(vars(configured[n]) == v for n, v in before.items())
    assert result.parameter_names == reference.parameter_names
    assert result.n_varying_parameters == 5
    np.testing.assert_array_equal(result.fitted.mask, reference.fitted.mask)
    np.testing.assert_allclose(
        result.fitted.data, reference.fitted.data, rtol=2e-11, atol=2e-13
    )
    np.testing.assert_allclose(
        result.covariance, reference.covariance, rtol=2e-8, atol=1e-13
    )
    for name in (
        "left_height",
        "right_height",
        "right_area",
        "left_gaussian_fwhm",
        "right_lorentzian_fwhm",
        "mix_area",
    ):
        estimate = result.params[name]
        ref = reference.params[name]
        assert estimate.value == pytest.approx(ref.value, rel=2e-10)
        assert (
            estimate.uncertainty_status
            == ref.uncertainty_status
            == "available_first_order"
        )
        assert estimate.stderr == pytest.approx(ref.stderr, rel=2e-7)
    assert result.params["right_area"].value == pytest.approx(
        result.params["left_area"].value / 2, rel=2e-13
    )
    contexts = draft.model._expression_functions
    assert len(contexts) == len({f.name for f in contexts}) == 2
    spec.common_params["tail"].value = 0.6
    assert draft.source.common_params["tail"].value == 0.3
    if not reverse and not masked:
        restored = pickle.loads(pickle.dumps(draft))  # noqa: S301
        other = scp.Optimize(
            model=restored.model, params=restored.params, bounds_mode="native"
        ).fit(data * 1.1)
        assert other.result.params["left_area"].value != pytest.approx(
            result.params["left_area"].value
        )
        target.fit(data * 0.9)
        assert draft.params["left_area"].value == 1.8


@pytest.mark.parametrize(
    "family,changes",
    [
        ("pseudovoigt", {"gaussian_fraction": -0.1}),
        ("pseudovoigt", {"gaussian_fraction": 1.1}),
        ("pseudovoigt", {"fwhm": 0}),
        ("pseudovoigt", {"sigma": 0.4}),
        ("pseudovoigt", {"ratio": 0.3}),
        ("voigt", {"sigma": 0, "gamma": 0}),
        ("voigt", {"sigma": -0.1}),
        ("voigt", {"gamma": -0.1}),
        ("voigt", {"fwhm": 1.2}),
        ("voigt", {"ratio": 0.3}),
    ],
)
def test_unqualified_shapes_and_domains_refused(family, changes):
    shape = (
        {"fwhm": 1.2, "gaussian_fraction": 0.35}
        if family == "pseudovoigt"
        else {"sigma": 0.4, "gamma": 0.3}
    )
    shape.update(changes)
    with pytest.raises(ValueError):
        _lower_continuous_profiles(fixed_source(family, "height", 1, **shape))


@pytest.mark.parametrize(
    "family,name",
    [("pseudovoigt", "gaussian_fraction"), ("voigt", "sigma"), ("voigt", "gamma")],
)
def test_free_domain_declarations_follow_public_models(family, name):
    shape = (
        {"fwhm": 1.2, "gaussian_fraction": 0.35}
        if family == "pseudovoigt"
        else {"sigma": 0.4, "gamma": 0.3}
    )
    spec = fixed_source(family, "height", 1, **shape)
    spec.components[0].params[name].vary = True
    with pytest.raises(ValueError, match="bounds|min > 0"):
        _lower_continuous_profiles(spec)


@pytest.mark.parametrize("family", ["pseudovoigt", "voigt"])
def test_canonical_precedence_with_owned_function_contexts(family):
    shape = (
        {"fwhm": 1.2, "gaussian_fraction": 0.35}
        if family == "pseudovoigt"
        else {"sigma": 0.4, "gamma": 0.3}
    )
    spec = fixed_source(family, "height", 0, **shape)
    spec.components[0].params["height"].reference = "first"
    spec.common_params = {
        "first": declaration("first", expr="2*later"),
        "later": declaration("later", expr="base+1"),
        "base": declaration("base", 2),
    }
    draft = _lower_continuous_profiles(spec)
    x = np.array([-1.0, 0.15, 1.0])
    result = (
        scp.Optimize(model=draft.model, params=draft.params)
        .fit(scp.NDDataset(np.ones(3), coordset=[x]))
        .result
    )
    assert result.params["first"].value == 6
    assert result.fitted.data.ravel()[1] == pytest.approx(6)


def test_unavailable_source_errors_remain_unavailable():
    x = np.linspace(-4, 4, 91)
    draft = _lower_continuous_profiles(mixed_source())
    result = (
        scp.Optimize(
            model=draft.model,
            params=draft.params,
            bounds_mode="native",
            max_fun_calls=1,
        )
        .fit(scp.NDDataset(np.sin(x), coordset=[x]))
        .result
    )
    for name in ("left_height", "right_area", "mix_area"):
        assert result.params[name].stderr is None
        assert result.params[name].source_reason == "not_converged"


def test_equal_local_width_names_do_not_share_free_state():
    parts = []
    shared_declaration = declaration("sigma", 0.6, vary=True, bounds=(0.1, 1.2))
    for label, center, area in [("left", -0.8, 1.8), ("right", 1.1, 0.9)]:
        parts.append(
            _ComponentSpec(
                label,
                "voigtmodel",
                {
                    "area": declaration("area", area),
                    "center": declaration("center", center),
                    "sigma": shared_declaration,
                    "gamma": declaration("gamma", 0.25),
                },
            )
        )
    assert parts[0].params["sigma"] is parts[1].params["sigma"]
    draft = _lower_continuous_profiles(_FitModelSpec(parts))
    x = np.linspace(-4, 4, 91)
    observed = (
        1.8 * voigt_profile(x + 0.8, 0.25, 0.25)
        + 0.9 * voigt_profile(x - 1.1, 0.55, 0.25)
        + 1e-5 * np.cos(np.arange(x.size))
    )
    data = scp.NDDataset(observed, coordset=[scp.Coord(x, rounding=False)])
    result = (
        scp.Optimize(model=draft.model, params=draft.params, bounds_mode="native")
        .fit(data)
        .result
    )
    assert result.n_varying_parameters == 2
    assert set(result.parameter_names) == {"left_sigma", "right_sigma"}
    assert result.params["left_sigma"].value == pytest.approx(0.25, abs=1e-3)
    assert result.params["right_sigma"].value == pytest.approx(0.55, abs=1e-3)
    for name in ("left_height", "right_height"):
        assert result.params[name].uncertainty_status == "available_first_order"
        assert result.params[name].stderr > 0
