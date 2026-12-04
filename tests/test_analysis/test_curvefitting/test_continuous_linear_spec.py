"""Private continuous linear declarations retain absolute-coordinate semantics."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.special import voigt_profile

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._continuous_spec import (
    _lower_continuous_profiles,
)
from spectrochempy.analysis.curvefitting._modelspec import _ComponentSpec
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec


def linear(label="bg", **params):
    return _ComponentSpec(label, "linearmodel", params)


@pytest.mark.parametrize(
    "reverse,masked", [(False, False), (False, True), (True, True)]
)
def test_peak_linear_fit_matches_python_and_keeps_copies(reverse, masked):
    x = np.linspace(95, 105, 121) + 0.001 * np.sin(np.arange(121))
    if reverse:
        x = x[::-1]
    y = 2.4 * voigt_profile(x - 100, 0.4, 0.3) + 0.02 * x - 1.5
    y += 0.0002 * np.cos(np.arange(121))
    data = scp.NDDataset(
        y,
        coordset=[scp.Coord(x, rounding=False)],
        mask=np.arange(121) % 17 == 0 if masked else None,
    )
    source = _FitModelSpec(
        [
            _ComponentSpec(
                "peak",
                "voigtmodel",
                {
                    "area": _ParamSpec("area", 2.0, bounds=(0.5, 4)),
                    "center": _ParamSpec("center", 100, vary=False),
                    "sigma": _ParamSpec("sigma", 0.4, vary=False),
                    "gamma": _ParamSpec("gamma", 0.3, vary=False),
                },
            ),
            linear(
                slope=_ParamSpec("slope", 0.015, bounds=(-0.1, 0.1)),
                intercept=_ParamSpec("intercept", -1, bounds=(-5, 5)),
            ),
        ]
    )
    snapshot = deepcopy(vars(source))
    draft = _lower_continuous_profiles(source)
    model = scp.VoigtModel(
        prefix="peak_", area=2, center=100, sigma=0.4, gamma=0.3
    ) + scp.LinearModel(prefix="bg_")
    params = model.make_params()
    params["peak_area"].set(min=0.5, max=4)
    for name in ("center", "sigma", "gamma"):
        params["peak_" + name].set(vary=False)
    params["bg_slope"].set(value=0.015, min=-0.1, max=0.1)
    params["bg_intercept"].set(value=-1, min=-5, max=5)
    opt = scp.Optimize(
        model=draft.model, params=draft.params, bounds_mode="native"
    ).fit(data)
    reference = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )
    result = opt.result
    assert vars(source) == snapshot
    assert result.n_varying_parameters == 3
    assert result.parameter_names == reference.parameter_names
    np.testing.assert_array_equal(result.fitted.mask, reference.fitted.mask)
    np.testing.assert_allclose(
        result.fitted.data, reference.fitted.data, rtol=1e-12, atol=1e-13
    )
    np.testing.assert_allclose(
        result.covariance, reference.covariance, rtol=1e-9, atol=1e-14
    )
    for name in ("peak_area", "peak_height", "bg_slope", "bg_intercept"):
        assert result.params[name].value == pytest.approx(
            reference.params[name].value, rel=1e-10
        )
        assert result.params[name].stderr == pytest.approx(
            reference.params[name].stderr, rel=1e-8
        )
    source.components[-1].params["slope"].value = 0.08
    assert draft.source.components[-1].params["slope"].value == 0.015
    copied = draft.params
    copied["bg_slope"].set(value=0.04)
    assert draft.params["bg_slope"].value == 0.015
    other = scp.Optimize(
        model=draft.model, params=draft.params, bounds_mode="native"
    ).fit(data * 1.1)
    assert other.result.params["bg_slope"].value != pytest.approx(
        result.params["bg_slope"].value
    )
    opt.fit(data * 0.9)
    assert draft.params["bg_intercept"].value == -1


def test_linear_fixed_on_absolute_coordinates_and_links_to_owned_peak():
    source = _FitModelSpec(
        [
            _ComponentSpec(
                "peak",
                "gaussianmodel",
                {
                    "height": _ParamSpec("height", 2, vary=False),
                    "center": _ParamSpec("center", 100, vary=False),
                    "sigma": _ParamSpec("sigma", 0.5, vary=False),
                },
            ),
            linear(
                slope=_ParamSpec("slope", reference="peak_area / 100"),
                intercept=_ParamSpec("intercept", -1, vary=False),
            ),
            linear(
                "second",
                slope=_ParamSpec("slope", reference="bg_slope / 2"),
                intercept=_ParamSpec("intercept", reference="bg_intercept + 0.5"),
            ),
        ]
    )
    x = np.array([98, 99.3, 100, 102])
    expected = (
        2 * np.exp(-0.5 * ((x - 100) / 0.5) ** 2)
        + (1.5 * np.sqrt(2 * np.pi) / 100) * x
        - 1.5
    )
    draft = _lower_continuous_profiles(source)
    result = (
        scp.Optimize(model=draft.model, params=draft.params)
        .fit(scp.NDDataset(expected, coordset=[scp.Coord(x)]))
        .result
    )
    np.testing.assert_allclose(
        result.fitted.data.squeeze(), expected, rtol=1e-13, atol=1e-13
    )
    assert result.n_varying_parameters == 0
    assert result.params["bg_slope"].value == pytest.approx(np.sqrt(2 * np.pi) / 100)
    assert result.params["second_slope"].value == pytest.approx(
        np.sqrt(2 * np.pi) / 200
    )
    assert result.params["bg_slope"].stderr is None


@pytest.mark.parametrize(
    "params",
    [
        {"slope": _ParamSpec("slope", 1)},
        {"intercept": _ParamSpec("intercept", 1)},
        {
            "slope": _ParamSpec("slope", 1),
            "intercept": _ParamSpec("intercept", 0),
            "area": _ParamSpec("area", 1),
        },
        {"ampl": _ParamSpec("ampl", 1), "c_0": _ParamSpec("c_0", 0)},
    ],
)
def test_linear_fields_are_explicit(params):
    with pytest.raises(ValueError, match="explicit slope and intercept"):
        _lower_continuous_profiles(_FitModelSpec([linear(**params)]))


@pytest.mark.parametrize(
    "first,second",
    [
        ("missing", None),
        ("bg_intercept", "bg_slope"),
    ],
)
def test_linear_unknown_and_circular_links_fail(first, second):
    source = _FitModelSpec(
        [
            linear(
                slope=_ParamSpec("slope", reference=first),
                intercept=_ParamSpec("intercept", 0, reference=second),
            )
        ]
    )
    with pytest.raises(ValueError, match="Unknown|[Cc]ycl"):
        _lower_continuous_profiles(source)


def test_linear_common_collision_and_duplicate_labels_fail():
    component = linear(
        slope=_ParamSpec("slope", 0), intercept=_ParamSpec("intercept", 1)
    )
    with pytest.raises(ValueError):
        _lower_continuous_profiles(_FitModelSpec([component, deepcopy(component)]))
    with pytest.raises(ValueError, match="collide"):
        _lower_continuous_profiles(
            _FitModelSpec(
                [component], common_params={"bg_slope": _ParamSpec("bg_slope", 0)}
            )
        )


def test_same_linear_parameter_object_does_not_share_coefficients():
    parameter = _ParamSpec("intercept", 1, bounds=(-3, 3))
    source = _FitModelSpec(
        [
            linear("a", slope=_ParamSpec("slope", 0, vary=False), intercept=parameter),
            linear("b", slope=_ParamSpec("slope", 0, vary=False), intercept=parameter),
        ]
    )
    draft = _lower_continuous_profiles(source)
    assert draft.params["a_intercept"].expr is None
    assert draft.params["b_intercept"].expr is None
    params = draft.params
    params["a_intercept"].set(value=2)
    assert params["b_intercept"].value == 1
    assert draft.params["a_intercept"].value == 1


def test_polynomialbaseline_is_not_reinterpreted_as_linear():
    source = _FitModelSpec(
        [_ComponentSpec("bg", "polynomialbaseline", {"c_0": _ParamSpec("c_0", 1)})]
    )
    with pytest.raises(ValueError):
        _lower_continuous_profiles(source)
