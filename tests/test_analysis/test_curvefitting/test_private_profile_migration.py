"""Private script migration keeps source coordinates and canonical fit behavior."""

from copy import deepcopy

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._modelspec import prepare_model
from spectrochempy.analysis.curvefitting._profile_migration import (
    _migrate_gauss_lorentz,
)
from spectrochempy.analysis.curvefitting.optimize import _parse_script_to_modelspec
from spectrochempy.analysis.curvefitting.optimize import getmodel

SCRIPT = """# original full precision is retained
COMMON:
 $ intensity: 1.4, -4, 4
 $ width: 0.9, 0.2, 2
 > shared: width
MODEL: left
shape: gaussianmodel
 > ampl: intensity
 * pos: -0.8
 > width: shared
MODEL: right
shape: lorentzianmodel
 > ampl: intensity/2
 * pos: 1.1
 > width: shared
"""


def migrate(script, x, **options):
    return _migrate_gauss_lorentz(
        script,
        x,
        **(
            {
                "source_version": "1.4.0",
                "rtol": 1e-10,
                "atol": 1e-12,
                "amplitude_mode": "area",
                "autobase": False,
                "autoampl": False,
            }
            | options
        ),
    )


def ds(x, values, masked=False):
    return scp.NDDataset(
        values,
        coordset=[scp.Coord(x, rounding=False)],
        mask=(np.arange(x.size) % 13 == 0) if masked else None,
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("irregular", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_two_shapes_shared_sources_and_fit_parity(reverse, irregular, masked):
    x = np.linspace(-4, 4, 91)
    if irregular:
        x += 0.003 * np.sin(np.arange(x.size))
    if reverse:
        x = x[::-1]
    y = scp.gaussian(x, ampl=2.3, pos=-0.8, width=0.7) + scp.lorentzian(
        x, ampl=1.15, pos=1.1, width=0.7
    )
    y += 0.00002 * np.cos(np.arange(x.size))
    data = ds(x, y, masked)
    x = data.x.data.copy()
    proposal = migrate(SCRIPT, x)
    params = proposal.params
    snapshot = {n: deepcopy(vars(p)) for n, p in params.items()}
    target = scp.Optimize(
        model=proposal.model, params=params, bounds_mode="native"
    ).fit(data)
    source = scp.Optimize(
        script=SCRIPT, amplitude_mode="area", bounds_mode="native"
    ).fit(data)
    assert proposal.source_script == SCRIPT
    assert target.result.n_varying_parameters == source.result.n_varying_parameters == 2
    mapping = dict(proposal.name_map)
    assert set(target.result.parameter_names) == {
        mapping[n] for n in proposal.source_free_names
    }
    order = [
        target.result.parameter_names.index(mapping[n])
        for n in proposal.source_free_names
    ]
    np.testing.assert_allclose(
        target.result.fitted.data, source.result.fitted.data, rtol=1e-6, atol=2e-8
    )
    np.testing.assert_array_equal(target.result.fitted.mask, source.result.fitted.mask)
    np.testing.assert_allclose(
        target.result.covariance[np.ix_(order, order)],
        source.result.covariance,
        rtol=2e-4,
        atol=1e-10,
    )
    for name in proposal.source_free_names:
        assert target.result.params[mapping[name]].value == pytest.approx(
            source.fp[name], rel=2e-5
        )
    assert target.result.params["p0_area"].value == pytest.approx(
        target.result.params["common_intensity"].value * abs(x[1] - x[0])
    )
    assert target.result.params["p0_area"].stderr == pytest.approx(
        target.result.params["common_intensity"].stderr * abs(x[1] - x[0]), rel=1e-5
    )
    assert (
        target.result.params["p1_width"].value == target.result.params["p0_width"].value
    )
    assert all(vars(params[n]) == v for n, v in snapshot.items())
    other = scp.Optimize(
        model=proposal.model, params=proposal.params, bounds_mode="native"
    ).fit(data * 1.3)
    retained = target.result.params
    assert retained["p0_area"].value != pytest.approx(
        other.result.params["p0_area"].value
    )
    target.fit(data * 0.9)
    assert retained["p0_area"].value != pytest.approx(
        target.result.params["p0_area"].value
    )


@pytest.mark.parametrize("shape", ["gaussianmodel", "lorentzianmodel"])
@pytest.mark.parametrize("ampl", [-2, 0, 2])
def test_fixed_signed_profiles_and_owned_outputs(shape, ampl):
    x = np.array([-4.0, -2.7, -0.8, 0.2, 1.4, 4.0])
    script = f"MODEL: peak\nshape: {shape}\n* ampl: {ampl}\n* pos: 0.15\n* width: 1.7\n"
    proposal = migrate(script, x)
    fit = scp.Optimize(model=proposal.model, params=proposal.params).fit(
        ds(x, np.ones(x.size))
    )
    assert not fit.result.diagnostics["optimization_performed"]
    assert fit.result.params["p0_area"].stderr is None
    assert fit.result.params["p0_area"].uncertainty_status == "constant_relation"
    fixed = fit.result.params
    assert fixed["p0_area"].value == pytest.approx(ampl * abs(x[1] - x[0]))
    assert fixed["p0_center"].value == 0.15
    if shape == "gaussianmodel":
        assert fixed["p0_sigma"].value == pytest.approx(1.7 / 2.3548)
    else:
        assert fixed["p0_gamma"].value == 0.85
    bad = proposal.params
    bad["p0_area"].set(expr="p0_ampl")
    with pytest.raises(ValueError, match="model-owned"):
        scp.Optimize(model=proposal.model, params=bad)


def test_legacy_forward_expression_precedence_is_lowered_from_existing_plan():
    script = """COMMON:
 > first: 2*second
 > second: value+1
 * value: -2
MODEL: peak
shape: gaussianmodel
 > ampl: first
 * pos: 0
 * width: 1
"""
    x = np.linspace(-3, 3, 31)
    p = migrate(script, x)
    fit = scp.Optimize(model=p.model, params=p.params).fit(ds(x, np.zeros(x.size)))
    spec, errors = _parse_script_to_modelspec(script)
    assert not errors
    old = getmodel(
        x,
        modelname="peak",
        par=prepare_model(spec).component_view("peak"),
        amplitude_mode="area",
    )
    assert fit.result.params["p0_ampl"].value == -3
    np.testing.assert_allclose(
        fit.result.fitted.data.ravel(), old, rtol=1e-13, atol=1e-14
    )


@pytest.mark.parametrize(
    "options,pattern",
    [
        ({"source_version": "unknown"}, "source_version"),
        ({"rtol": -1}, "nonnegative"),
        ({"atol": np.inf}, "finite|range"),
        ({"rtol": True}, "finite real"),
        ({"amplitude_mode": "height"}, "raw area"),
        ({"autobase": True}, "automatic"),
        ({"autoampl": True}, "automatic"),
        ({"constraints": {}}, "constraints"),
        ({"usermodels": {}}, "usermodels"),
    ],
)
def test_incompatible_options_refused(options, pattern):
    with pytest.raises(ValueError, match=pattern):
        migrate(SCRIPT, np.linspace(-3, 3, 31), **options)


@pytest.mark.parametrize(
    "change,pattern",
    [
        (lambda s: s.replace("gaussianmodel", "voigtmodel"), "only accepts"),
        (
            lambda s: s.replace("$ width: 0.9, 0.2, 2", "$ width: 0.9, 0, 2"),
            "positive width domain",
        ),
        (lambda s: s.replace("> shared: width", "> shared: width*2"), "alias chain"),
        (
            lambda s: s.replace("> ampl: intensity/2", "> ampl: sqrt(intensity)"),
            "not qualified",
        ),
        (lambda s: s.replace("> shared: width", "> shared: shared"), "Cyclic"),
        (lambda s: s.replace("COMMON:", "COMMON:\n * unused: 1"), "Unused auxiliary"),
        (
            lambda s: s.replace(" * pos: -0.8", " * pos: -0.8\n * extra: 2"),
            "exactly ampl",
        ),
        (lambda s: s.replace(" > ampl: intensity", " > ampl: absent"), "not qualified"),
    ],
)
def test_unqualified_problems_refused(change, pattern):
    with pytest.raises(ValueError, match=pattern):
        migrate(change(SCRIPT), np.linspace(-3, 3, 31))


@pytest.mark.parametrize(
    "x",
    [
        [],
        [0],
        [0, 0, 1],
        [0, 2, 1],
        [0, np.nan, 2],
        [[0, 1], [2, 3]],
        scp.Coord([0, 1], units="Hz"),
    ],
)
def test_grid_errors_refused(x):
    with pytest.raises(ValueError):
        migrate(SCRIPT, x)


def test_large_origin_refused_initially_and_guarded_again_at_fit_and_trial():
    x = np.array([1e9 - 1, 1e9, 1e9 + 1])
    script = "MODEL: peak\nshape: lorentzianmodel\n* ampl: 1\n* pos: 1e9\n$ width: 2, 1, 1e7\n"
    with pytest.raises(ValueError, match="numerical reproduction"):
        migrate(script, x)
    proposal = migrate(script.replace("width: 2,", "width: 1e6,"), x)
    kernel = proposal.model._parts[0][0]
    with pytest.raises(ValueError, match="numerical reproduction"):
        kernel(x, 1, 1e9, 2)
    params = proposal.params
    params["p0_width"].set(value=2)
    with pytest.raises(ValueError, match="numerical reproduction"):
        scp.Optimize(model=proposal.model, params=params, bounds_mode="native").fit(
            ds(x, np.ones(3))
        )
    assert proposal.params["p0_width"].value == 1e6


def test_grid_snapshot_and_draft_copies_are_independent():
    x = np.linspace(-3, 3, 31)
    proposal = migrate(SCRIPT, x)
    saved = x.copy()
    x[0] = -8
    params = proposal.params
    params["common_intensity"].set(value=2)
    assert proposal.params["common_intensity"].value == 1.4
    model = proposal.model
    model._parts.clear()
    assert proposal.model._parts
    with pytest.raises(ValueError, match="original full evaluation grid"):
        scp.Optimize(model=proposal.model, params=proposal.params).fit(
            ds(x, np.zeros(x.size))
        )
    scp.Optimize(model=proposal.model, params=proposal.params).fit(
        ds(saved, np.zeros(saved.size))
    )


def test_ineligible_source_does_not_invent_uncertainty_and_exact_tolerance_is_explicit():
    x = np.linspace(-3, 3, 31)
    p = migrate(SCRIPT, x)
    result = (
        scp.Optimize(
            model=p.model, params=p.params, max_fun_calls=1, bounds_mode="native"
        )
        .fit(ds(x, np.sin(x)))
        .result
    )
    assert result.params["p0_area"].stderr is None
    assert result.params["p0_area"].source_reason == "not_converged"
    with pytest.raises(ValueError, match="numerical reproduction"):
        migrate(SCRIPT, x, rtol=0, atol=0)


def test_independent_components_keep_free_order_mapping_without_implicit_sharing():
    script = """MODEL: zleft
shape: gaussianmodel
$ ampl: 2, 0.1, 5
* pos: -1
$ width: 0.8, 0.2, 2
MODEL: aright
shape: lorentzianmodel
$ ampl: 1, 0.1, 5
* pos: 1.2
$ width: 0.9, 0.2, 2
"""
    x = np.linspace(-4, 4, 91)
    y = (
        scp.gaussian(x, ampl=2.3, pos=-1, width=0.6)
        + scp.lorentzian(x, ampl=1.4, pos=1.2, width=1.1)
        + 0.00002 * np.cos(np.arange(x.size))
    )
    data = ds(x, y)
    draft = migrate(script, x)
    converted = (
        scp.Optimize(model=draft.model, params=draft.params, bounds_mode="native")
        .fit(data)
        .result
    )
    original = (
        scp.Optimize(script=script, amplitude_mode="area", bounds_mode="native")
        .fit(data)
        .result
    )
    names = dict(draft.name_map)
    order = [converted.parameter_names.index(names[n]) for n in draft.source_free_names]
    assert order != list(range(4))
    assert converted.n_varying_parameters == 4
    assert converted.params["p0_width"].value != pytest.approx(
        converted.params["p1_width"].value
    )
    np.testing.assert_allclose(
        converted.covariance[np.ix_(order, order)],
        original.covariance,
        rtol=3e-4,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        converted.fitted.data, original.fitted.data, rtol=1e-6, atol=2e-8
    )


@pytest.mark.parametrize(
    "script",
    [
        "",
        "not a script",
        SCRIPT.replace("* pos: -0.8", "* pos: [1,2]"),
        SCRIPT.replace("$ intensity: 1.4, -4, 4", "* intensity: 9007199254740993"),
    ],
)
def test_non_scalar_or_unrepresentable_sources_are_refused(script):
    with pytest.raises(ValueError):
        migrate(script, np.linspace(-3, 3, 31))
