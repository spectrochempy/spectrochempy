"""Private declaration snapshots preserve configuration, never select a DSL."""

import json
from copy import deepcopy

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._continuous_definition import (
    _dump_continuous_definition,
)
from spectrochempy.analysis.curvefitting._continuous_definition import (
    _load_continuous_definition,
)
from spectrochempy.analysis.curvefitting._continuous_spec import (
    _lower_continuous_profiles,
)
from spectrochempy.analysis.curvefitting._modelspec import _ComponentSpec
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec


def declarations():
    return _FitModelSpec(
        [
            _ComponentSpec(
                "g",
                "gaussianmodel",
                {
                    "height": _ParamSpec("height", 1.7, bounds=(0, 4)),
                    "center": _ParamSpec("center", -2, vary=False),
                    "sigma": _ParamSpec("sigma", reference="shared"),
                },
            ),
            _ComponentSpec(
                "l",
                "lorentzianmodel",
                {
                    "area": _ParamSpec("area", 1.3, bounds=(0, 4)),
                    "center": _ParamSpec("center", -0.5, vary=False),
                    "fwhm": _ParamSpec("fwhm", reference="g_fwhm"),
                },
            ),
            _ComponentSpec(
                "pv",
                "pseudovoigtmodel",
                {
                    "height": _ParamSpec("height", reference="v_height / 2"),
                    "center": _ParamSpec("center", 1.1, vary=False),
                    "fwhm": _ParamSpec("fwhm", 0.8, vary=False),
                    "gaussian_fraction": _ParamSpec(
                        "gaussian_fraction", 0.3, vary=False
                    ),
                },
            ),
            _ComponentSpec(
                "v",
                "voigtmodel",
                {
                    "area": _ParamSpec("area", 1.8, bounds=(0, 4)),
                    "center": _ParamSpec("center", 2.5, vary=False),
                    "sigma": _ParamSpec("sigma", reference="shared"),
                    "gamma": _ParamSpec("gamma", 0.25, vary=False),
                },
            ),
            _ComponentSpec(
                "bg",
                "linearmodel",
                {
                    "slope": _ParamSpec("slope", reference="g_area / 1000"),
                    "intercept": _ParamSpec("intercept", 0.1, bounds=(-0.5, 0.5)),
                },
            ),
        ],
        common_params={"shared": _ParamSpec("shared", 0.4, bounds=(0.1, 0.9))},
    )


def same_source(left, right):
    assert left.common_params == right.common_params
    assert left.components == right.components
    assert left.constraints == right.constraints
    assert left.expvars == right.expvars
    assert left.expnumber == right.expnumber


@pytest.mark.parametrize(
    "reverse,masked", [(False, False), (False, True), (True, True)]
)
def test_all_profiles_background_snapshot_fit_matches_python(reverse, masked):
    source = declarations()
    snapshot = deepcopy(source)
    provenance = {
        "source": "qualification",
        "original_text": "COMMON:\n# échantillon\n",
        "notes": [None, True, 0.12345678901234568],
    }
    encoded = _dump_continuous_definition(source, provenance=provenance)
    draft, restored_provenance = _load_continuous_definition(encoded)
    same_source(source, snapshot)
    same_source(source, draft.source)
    assert restored_provenance == provenance
    assert (
        _dump_continuous_definition(draft.source, provenance=restored_provenance)
        == encoded
    )
    model = (
        scp.GaussianModel(
            prefix="g_", height=1.7, center=-2, sigma=scp.Parameter(expr="shared")
        )
        + scp.LorentzianModel(
            prefix="l_", area=1.3, center=-0.5, fwhm=scp.Parameter(expr="g_fwhm")
        )
        + scp.PseudoVoigtModel(
            prefix="pv_",
            height=scp.Parameter(expr="v_height / 2"),
            center=1.1,
            fwhm=0.8,
            gaussian_fraction=0.3,
        )
        + scp.VoigtModel(
            prefix="v_",
            area=1.8,
            center=2.5,
            sigma=scp.Parameter(expr="shared"),
            gamma=0.25,
        )
        + scp.LinearModel(prefix="bg_")
    )
    params = model.make_params()
    params.add("shared", 0.4, min=0.1, max=0.9)
    for component in source.components:
        for name, spec in component.params.items():
            if spec.reference is None:
                params[component.label + "_" + name].set(
                    value=spec.value,
                    vary=spec.vary,
                    min=spec.bounds[0],
                    max=spec.bounds[1],
                )
    params["bg_slope"].set(expr="g_area / 1000")
    truth = params.copy()
    for name, value in {
        "g_height": 2.1,
        "l_area": 1.6,
        "v_area": 2.3,
        "shared": 0.32,
        "bg_intercept": 0.08,
    }.items():
        truth[name].set(value=value)
    for name in truth:
        if truth[name].expr is None:
            truth[name].set(vary=False)
    x = np.linspace(-5, 5, 151) + 0.001 * np.sin(np.arange(151))
    if reverse:
        x = x[::-1]
    blank = scp.NDDataset(np.zeros(151), coordset=[scp.Coord(x, rounding=False)])
    generated = (
        scp.Optimize(model=model, params=truth).fit(blank).result.fitted.squeeze()
    )
    data = scp.NDDataset(
        generated.data + 1e-4 * np.cos(np.arange(151)),
        coordset=[scp.Coord(x, rounding=False)],
        mask=np.arange(151) % 17 == 0 if masked else None,
    )
    opt = scp.Optimize(
        model=draft.model, params=draft.params, bounds_mode="native"
    ).fit(data)
    reference = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(data).result
    )
    result = opt.result
    assert result.n_varying_parameters == 5
    assert result.parameter_names == reference.parameter_names
    np.testing.assert_array_equal(result.fitted.mask, reference.fitted.mask)
    np.testing.assert_allclose(
        result.fitted.data, reference.fitted.data, rtol=2e-10, atol=1e-12
    )
    np.testing.assert_allclose(
        result.covariance, reference.covariance, rtol=2e-6, atol=1e-12
    )
    for name in ("g_area", "l_height", "pv_area", "v_height", "bg_slope"):
        assert result.params[name].value == pytest.approx(
            reference.params[name].value, rel=2e-9
        )
        assert result.params[name].stderr == pytest.approx(
            reference.params[name].stderr, rel=2e-6
        )
    assert (
        _dump_continuous_definition(draft.source, provenance=restored_provenance)
        == encoded
    )
    source.common_params["shared"].value = 0.6
    restored_provenance["notes"].append("local")
    copied_params = draft.params
    copied_params["shared"].set(value=0.7)
    other = scp.Optimize(
        model=draft.model, params=draft.params, bounds_mode="native"
    ).fit(data * 1.1)
    assert other.result.params["g_height"].value != pytest.approx(
        result.params["g_height"].value
    )
    opt.fit(data * 0.9)
    assert draft.params["shared"].value == 0.4
    loaded_again, metadata_again = _load_continuous_definition(encoded)
    same_source(loaded_again.source, snapshot)
    assert metadata_again == provenance


def test_full_precision_and_signed_zero_survive_json_file(tmp_path):
    source = _FitModelSpec(
        [
            _ComponentSpec(
                "bg",
                "linearmodel",
                {
                    "slope": _ParamSpec("slope", -0.0, vary=False),
                    "intercept": _ParamSpec(
                        "intercept",
                        np.nextafter(1.0, 2.0),
                        bounds=(-1.2345678901234567, 2.345678901234567),
                    ),
                },
            )
        ]
    )
    text = _dump_continuous_definition(source)
    target = tmp_path / "private-definition.json"
    target.write_text(text, encoding="utf-8")
    loaded, provenance = _load_continuous_definition(target.read_text(encoding="utf-8"))
    same_source(source, loaded.source)
    assert np.signbit(loaded.params["bg_slope"].value)
    assert loaded.params["bg_intercept"].value == np.nextafter(1.0, 2.0)
    assert provenance is None


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(kind="legacy"),
        lambda p: p.update(options={"autobase": True}),
        lambda p: p.pop("kind"),
        lambda p: p.update(components="voigtmodel"),
        lambda p: p["components"][0].update(unit="m"),
        lambda p: p["components"][0]["params"][0].update(value=float("nan")),
        lambda p: p["components"][0]["params"][0].update(value=True),
        lambda p: p["components"][0]["params"][0].update(vary=1),
        lambda p: p["components"][0]["params"][0].update(bounds=[None]),
        lambda p: p["components"][0]["params"].append(
            deepcopy(p["components"][0]["params"][0])
        ),
        lambda p: p["components"][0]["params"][2].update(reference="missing"),
        lambda p: p.update(provenance={"bad": float("inf")}),
    ],
)
def test_invalid_or_ambiguous_snapshot_is_refused(mutate):
    payload = json.loads(_dump_continuous_definition(declarations()))
    mutate(payload)
    with pytest.raises(ValueError):
        _load_continuous_definition(json.dumps(payload))


def test_duplicate_json_fields_and_historical_script_are_not_loaded():
    with pytest.raises(ValueError, match="Duplicate"):
        _load_continuous_definition('{"kind": 1, "kind": 2}')
    with pytest.raises(ValueError):
        _load_continuous_definition(
            "COMMON:\n* height: 1\nMODEL: peak\nshape: gaussianmodel\n"
        )


@pytest.mark.parametrize(
    "metadata",
    [{1: "coerced key"}, {"unit": scp.ur.m}, {"bad": (1, 2)}, {"value": float("nan")}],
)
def test_provenance_must_be_inert_lossless_json(metadata):
    with pytest.raises(ValueError):
        _dump_continuous_definition(declarations(), provenance=metadata)


def test_unrepresented_attributes_are_not_silently_discarded():
    source = declarations()
    source.components[0].params["height"].unit = "V"
    with pytest.raises(ValueError, match="parameter fields"):
        _dump_continuous_definition(source)


def test_no_serialization_of_owned_quantities_or_executable_contexts():
    source = declarations()
    payload = json.loads(_dump_continuous_definition(source))
    assert {p["name"] for p in payload["components"][3]["params"]} == {
        "area",
        "center",
        "sigma",
        "gamma",
    }
    draft, _ = _load_continuous_definition(json.dumps(payload))
    reference = _lower_continuous_profiles(source)
    assert draft.params["v_height"].expr == reference.params["v_height"].expr
    assert draft.params["v_height"].vary is False
