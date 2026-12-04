"""Historical pseudo-Voigt migration preserves source variables and coupled areas."""

import math
from copy import deepcopy

import numpy as np
import pytest
from scipy.stats import cauchy
from scipy.stats import norm

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._profile_functions import _pseudovoigt
from spectrochempy.analysis.curvefitting._profile_migration import (
    _migrate_gauss_lorentz,
)
from spectrochempy.analysis.curvefitting._profile_migration import _migrate_pseudovoigt

SCRIPT = """# original coupled problem
COMMON:
 $ intensity: 1.6, 0.1, 5
 $ width: 0.9, 0.2, 2
 $ fraction: 0.4, 0.1, 0.9
 > shared: width
 > mix: fraction
MODEL: left
shape: pseudovoigtmodel
 > ampl: intensity
 * pos: -0.8
 > width: shared
 > ratio: mix
MODEL: right
shape: pseudovoigtmodel
 > ampl: intensity/2
 * pos: 1.1
 > width: shared
 > ratio: mix
MODEL: extra
shape: gaussianmodel
 > ampl: intensity/5
 * pos: 2.5
 > width: shared
"""


def migrate(script, grid, **options):
    settings = {
        "source_version": "1.4.0",
        "rtol": 1e-10,
        "atol": 1e-12,
        "amplitude_mode": "area",
        "autobase": False,
        "autoampl": False,
    }
    settings.update(options)
    return _migrate_pseudovoigt(script, grid, **settings)


def dataset(x, values, masked=False):
    return scp.NDDataset(
        values,
        coordset=[scp.Coord(x, rounding=False)],
        mask=(np.arange(x.size) % 13 == 0) if masked else None,
    )


def fixed_script(ampl=2, ratio=0.35, width=1.7, pos=0.15):
    return f"MODEL: peak\nshape: pseudovoigtmodel\n* ampl: {ampl!r}\n* pos: {pos!r}\n* width: {width!r}\n* ratio: {ratio!r}\n"


@pytest.mark.parametrize(
    "reverse,irregular,masked",
    [
        (False, False, False),
        (True, False, True),
        (False, True, True),
        (True, True, False),
    ],
)
def test_mixed_shared_problem_fit_covariance_and_coupled_errors(
    reverse, irregular, masked
):
    x = np.linspace(-4, 4, 91)
    if irregular:
        x += 0.003 * np.sin(np.arange(x.size))
    if reverse:
        x = x[::-1]
    y = (
        scp.pseudovoigt(x, ampl=2.3, pos=-0.8, width=0.7, ratio=0.6)
        + scp.pseudovoigt(x, ampl=1.15, pos=1.1, width=0.7, ratio=0.6)
        + scp.gaussian(x, ampl=0.46, pos=2.5, width=0.7)
        + 0.00002 * np.cos(np.arange(x.size))
    )
    data = dataset(x, y, masked)
    x = data.x.data.copy()
    draft = migrate(SCRIPT, x)
    params = draft.params
    snapshot = {n: deepcopy(vars(p)) for n, p in params.items()}
    fit = scp.Optimize(model=draft.model, params=params, bounds_mode="native").fit(data)
    old = scp.Optimize(script=SCRIPT, amplitude_mode="area", bounds_mode="native").fit(
        data
    )
    result, source = fit.result, old.result
    names = dict(draft.name_map)
    order = [result.parameter_names.index(names[n]) for n in draft.source_free_names]
    assert result.n_varying_parameters == source.n_varying_parameters == 3
    assert set(result.parameter_names) == {names[n] for n in draft.source_free_names}
    np.testing.assert_allclose(
        result.fitted.data, source.fitted.data, rtol=2e-6, atol=2e-8
    )
    np.testing.assert_array_equal(result.fitted.mask, source.fitted.mask)
    np.testing.assert_allclose(
        result.covariance[np.ix_(order, order)],
        source.covariance,
        rtol=8e-4,
        atol=1e-10,
    )
    for name in draft.source_free_names:
        assert result.params[names[name]].value == pytest.approx(old.fp[name], rel=3e-5)
    assert all(vars(params[n]) == v for n, v in snapshot.items())
    assert draft.source_script == SCRIPT
    assert result.params["p0_ratio"].value == result.params["p1_ratio"].value
    delta = abs(x[1] - x[0])
    ampl = result.params["common_intensity"].value
    ratio = result.params["common_fraction"].value
    width = result.params["common_width"].value
    for output, derivatives in {
        "p0_gaussian_area": {
            "common_intensity": delta * ratio,
            "common_fraction": delta * ampl,
        },
        "p0_lorentzian_area": {
            "common_intensity": delta * (1 - ratio),
            "common_fraction": -delta * ampl,
        },
        "p0_height": {
            "common_intensity": delta
            * (2.3548 * ratio / math.sqrt(2 * math.pi) + 2 * (1 - ratio) / math.pi)
            / width,
            "common_fraction": delta
            * ampl
            * (2.3548 / math.sqrt(2 * math.pi) - 2 / math.pi)
            / width,
            "common_width": -delta
            * ampl
            * (2.3548 * ratio / math.sqrt(2 * math.pi) + 2 * (1 - ratio) / math.pi)
            / width**2,
        },
    }.items():
        gradient = np.array([derivatives.get(n, 0.0) for n in result.parameter_names])
        variance = gradient @ result.covariance @ gradient
        assert result.params[output].uncertainty_status == "available_first_order"
        assert result.params[output].stderr == pytest.approx(
            math.sqrt(variance), rel=2e-5
        )
    if not reverse and not irregular:
        other = scp.Optimize(
            model=draft.model, params=draft.params, bounds_mode="native"
        ).fit(data * 1.3)
        assert other.result.params["p0_area"].value != pytest.approx(
            result.params["p0_area"].value
        )
        fit.fit(data * 0.9)
        assert fit.result.params["p0_area"].value != pytest.approx(
            result.params["p0_area"].value
        )
        assert params["common_intensity"].value == 1.6


@pytest.mark.parametrize("ampl", [-2, 0, 2])
@pytest.mark.parametrize("ratio", [0, 0.35, 1])
@pytest.mark.parametrize(
    "x",
    [
        np.linspace(-4, 4, 61),
        np.array([-4.0, -2.7, -0.8, 0.2, 1.4, 4.0]),
        np.array([4.0, 1.4, 0.2, -0.8, -2.7, -4.0]),
    ],
)
def test_fixed_profiles_recompose_distinct_widths_and_protect_owned_outputs(
    ampl, ratio, x
):
    script = fixed_script(ampl, ratio)
    data = dataset(x, np.ones(x.size))
    x = data.x.data.copy()
    draft = migrate(script, x)
    result = scp.Optimize(model=draft.model, params=draft.params).fit(data).result
    area = ampl * abs(x[1] - x[0])
    sigma = 1.7 / 2.3548
    gamma = 1.7 / 2
    expected = area * ratio * norm.pdf(x, loc=0.15, scale=sigma) + area * (
        1 - ratio
    ) * cauchy.pdf(x, loc=0.15, scale=gamma)
    np.testing.assert_allclose(
        result.fitted.data.ravel(), expected, rtol=2e-14, atol=1e-14
    )
    np.testing.assert_allclose(
        result.fitted.data.ravel(),
        scp.pseudovoigt(x, ampl=ampl, pos=0.15, width=1.7, ratio=ratio),
        rtol=2e-14,
        atol=1e-14,
    )
    assert result.n_varying_parameters == 0
    assert result.params["p0_gaussian_area"].value == pytest.approx(area * ratio)
    assert result.params["p0_lorentzian_area"].value == pytest.approx(
        area * (1 - ratio)
    )
    assert result.params["p0_gaussian_area"].stderr is None
    assert result.params["p0_gaussian_fwhm"].value == pytest.approx(
        sigma * math.sqrt(8 * math.log(2))
    )
    assert result.params["p0_lorentzian_fwhm"].value == 1.7
    assert "p0_fwhm" not in result.params
    altered = draft.params
    altered["p0_gaussian_area"].set(expr="p0_area")
    with pytest.raises(ValueError, match="model-owned"):
        scp.Optimize(model=draft.model, params=altered)
    if ampl != 0 and ratio > 0:
        modern = _pseudovoigt(
            x, center=0.15, area=area, fwhm=1.7, gaussian_fraction=ratio
        )
        assert not np.allclose(
            result.fitted.data.ravel(), modern, rtol=1e-10, atol=1e-12
        )


def test_independent_ratios_and_free_order_are_not_shared():
    script = """MODEL: zleft
shape: pseudovoigtmodel
* ampl: 1.8
* pos: -0.8
* width: 1.1
$ ratio: 0.4, 0.05, 0.95
MODEL: aright
shape: pseudovoigtmodel
* ampl: 0.9
* pos: 1.1
* width: 0.8
$ ratio: 0.5, 0.05, 0.95
"""
    x = np.linspace(-4, 4, 91)
    data = dataset(
        x,
        scp.pseudovoigt(x, ampl=1.8, pos=-0.8, width=1.1, ratio=0.2)
        + scp.pseudovoigt(x, ampl=0.9, pos=1.1, width=0.8, ratio=0.7)
        + 0.00001 * np.cos(np.arange(x.size)),
    )
    draft = migrate(script, data.x.data.copy())
    target = (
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
    order = [target.parameter_names.index(names[n]) for n in draft.source_free_names]
    assert order != [0, 1]
    assert target.n_varying_parameters == 2
    assert target.params["p0_ratio"].value == pytest.approx(0.2, abs=1e-3)
    assert target.params["p1_ratio"].value == pytest.approx(0.7, abs=1e-3)
    np.testing.assert_allclose(
        target.covariance[np.ix_(order, order)],
        original.covariance,
        rtol=8e-4,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "ratio",
    [
        "* ratio: -0.1",
        "* ratio: 1.1",
        "$ ratio: 0.4, none, 1",
        "$ ratio: 0.4, 0, none",
        "$ ratio: 0.4, -0.1, 1",
        "$ ratio: 0.4, 0, 1.1",
    ],
)
def test_unqualified_ratio_domains_are_refused(ratio):
    with pytest.raises(ValueError, match="ratio"):
        migrate(fixed_script().replace("* ratio: 0.35", ratio), np.linspace(-3, 3, 31))


def test_arithmetic_ratio_expression_remains_legacy_only_and_old_entry_stays_gl_only():
    script = "COMMON:\n$ mix: 0.3, 0.1, 0.9\n" + fixed_script().replace(
        "* ratio: 0.35", "> ratio: 1-mix"
    )
    x = np.linspace(-3, 3, 61)
    with pytest.raises(ValueError, match="ratio links"):
        migrate(script, x)
    observed = dataset(
        x,
        scp.pseudovoigt(x, ampl=2, pos=0.15, width=1.7, ratio=0.6)
        + 0.00001 * np.cos(np.arange(x.size)),
    )
    source = scp.Optimize(
        script=script, amplitude_mode="area", bounds_mode="native"
    ).fit(observed)
    assert source.fp["mix"] == pytest.approx(0.4, abs=1e-3)
    with pytest.raises(ValueError, match="Gaussian/Lorentzian"):
        _migrate_gauss_lorentz(
            fixed_script(),
            x,
            source_version="1.4.0",
            rtol=1e-10,
            atol=1e-12,
            amplitude_mode="area",
            autobase=False,
            autoampl=False,
        )
    with pytest.raises(ValueError, match="pseudo-Voigt component"):
        migrate(
            fixed_script()
            .replace("pseudovoigtmodel", "gaussianmodel")
            .replace("* ratio: 0.35\n", ""),
            x,
        )


def test_numerical_reproduction_guard_checks_initial_and_later_trials():
    x = np.array([1e9 - 1, 1e9, 1e9 + 1])
    script = fixed_script(1, 0.35, 2, 1e9).replace("* width: 2", "$ width: 2, 1, 1e7")
    with pytest.raises(ValueError, match="numerical reproduction"):
        migrate(script, x)
    draft = migrate(script.replace("width: 2,", "width: 1e6,"), x)
    kernel = draft.model._parts[0][0]
    with pytest.raises(ValueError, match="numerical reproduction"):
        kernel(x, 1, 1e9, 2, 0.35)
    for ratio in (-0.1, 1.1):
        with pytest.raises(ValueError, match="ratio"):
            kernel(x, 1, 1e9, 1e6, ratio)
    params = draft.params
    params["p0_width"].set(value=2)
    with pytest.raises(ValueError, match="numerical reproduction"):
        scp.Optimize(model=draft.model, params=params, bounds_mode="native").fit(
            dataset(x, np.ones(3))
        )
    assert draft.params["p0_width"].value == 1e6
    with pytest.raises(ValueError, match="original full evaluation grid"):
        kernel(x + 1, 1, 1e9, 1e6, 0.35)
    with pytest.raises(ValueError, match="numerical reproduction"):
        migrate(fixed_script(), np.linspace(-3, 3, 31), rtol=0, atol=0)


def test_source_ineligibility_does_not_invent_coupled_uncertainty():
    x = np.linspace(-4, 4, 91)
    data = dataset(x, np.sin(x))
    draft = migrate(SCRIPT, data.x.data.copy())
    result = (
        scp.Optimize(
            model=draft.model,
            params=draft.params,
            bounds_mode="native",
            max_fun_calls=1,
        )
        .fit(data)
        .result
    )
    assert result.params["p0_gaussian_area"].stderr is None
    assert result.params["p0_gaussian_area"].source_reason == "not_converged"


@pytest.mark.parametrize(
    "options",
    [
        {"source_version": "unknown"},
        {"amplitude_mode": "height"},
        {"autobase": True},
        {"autoampl": True},
        {"usermodels": {}},
        {"constraints": {}},
        {"rtol": -1},
    ],
)
def test_new_entry_keeps_explicit_admission_restrictions(options):
    with pytest.raises(ValueError):
        migrate(fixed_script(), np.linspace(-3, 3, 31), **options)


def test_unqualified_tokens_cycles_grid_and_other_shapes_are_refused():
    x = np.linspace(-3, 3, 31)
    with pytest.raises(ValueError, match="legacy_name_tokens"):
        migrate(SCRIPT.replace("mix", "shared_fraction"), x)
    cyclic = "COMMON:\n> first: second\n> second: first\n" + fixed_script().replace(
        "* ratio: 0.35", "> ratio: first"
    )
    with pytest.raises(ValueError, match="Cyclic"):
        migrate(cyclic, x)
    with pytest.raises(ValueError, match="numerical vectors"):
        migrate(fixed_script(), scp.Coord(x, units="Hz"))
    with pytest.raises(ValueError, match="only accepts"):
        migrate(fixed_script().replace("pseudovoigtmodel", "voigtmodel"), x)


def test_modified_direct_ratio_bounds_are_revalidated_without_mutating_draft():
    x = np.linspace(-3, 3, 31)
    draft = migrate(fixed_script(), x)
    params = draft.params
    params["p0_ratio"].set(vary=True, min=-0.1, max=1.1)
    with pytest.raises(ValueError, match="ratio"):
        scp.Optimize(model=draft.model, params=params, bounds_mode="native")
    assert not draft.params["p0_ratio"].vary
