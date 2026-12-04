"""Private Voigt migration keeps the source convolution coordinates and branch."""

import math
from copy import deepcopy

import numpy as np
import pytest
from scipy.special import voigt_profile

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._profile_migration import (
    _migrate_gauss_lorentz,
)
from spectrochempy.analysis.curvefitting._profile_migration import _migrate_pseudovoigt
from spectrochempy.analysis.curvefitting._profile_migration import _migrate_voigt

SCRIPT = """COMMON:
 $ intensity: 1.6, 0.1, 5
 $ width: 0.9, 0.2, 2
 $ fraction: 0.4, 0.1, 0.9
 > shared: width
 > mix: fraction
MODEL: left
shape: voigtmodel
 > ampl: intensity
 * pos: -0.8
 > width: shared
 > ratio: mix
MODEL: right
shape: voigtmodel
 > ampl: intensity/2
 * pos: 1.1
 > width: shared
 > ratio: mix
MODEL: extra
shape: pseudovoigtmodel
 > ampl: intensity/5
 * pos: 2.5
 > width: shared
 > ratio: mix
"""


def migrate(script, x, **options):
    settings = {
        "source_version": "1.4.0",
        "rtol": 1e-10,
        "atol": 1e-12,
        "amplitude_mode": "area",
        "autobase": False,
        "autoampl": False,
    }
    settings.update(options)
    return _migrate_voigt(script, x, **settings)


def fixed(ratio=0.35, ampl=2, width=1.7, pos=0.15):
    return f"MODEL: peak\nshape: voigtmodel\n* ampl: {ampl!r}\n* pos: {pos!r}\n* width: {width!r}\n* ratio: {ratio!r}\n"


def dataset(x, values, masked=False):
    return scp.NDDataset(
        values,
        coordset=[scp.Coord(x, rounding=False)],
        mask=np.arange(x.size) % 13 == 0 if masked else None,
    )


@pytest.mark.parametrize(
    "reverse,irregular,masked",
    [
        (False, False, False),
        (True, False, True),
        (False, True, True),
        (True, True, False),
    ],
)
def test_shared_convolution_fit_and_coupled_errors(reverse, irregular, masked):
    x = np.linspace(-4, 4, 91)
    if irregular:
        x += 0.003 * np.sin(np.arange(x.size))
    if reverse:
        x = x[::-1]
    y = (
        scp.voigt(x, ampl=2.3, pos=-0.8, width=0.7, ratio=0.6)
        + scp.voigt(x, ampl=1.15, pos=1.1, width=0.7, ratio=0.6)
        + scp.pseudovoigt(x, ampl=0.46, pos=2.5, width=0.7, ratio=0.6)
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
    width = result.params["common_width"].value
    ratio = result.params["common_fraction"].value
    ampl = result.params["common_intensity"].value
    delta = abs(x[1] - x[0])
    derivatives = {
        "p0_sigma": {"common_width": ratio / 2.3548, "common_fraction": width / 2.3548},
        "p0_gamma": {"common_width": (1 - ratio) / 2, "common_fraction": -width / 2},
    }

    def height(a, w, r):
        return a * delta * voigt_profile(0.0, r * w / 2.3548, (1 - r) * w / 2)

    values = np.array([ampl, width, ratio])
    partials = []
    for i, value in enumerate(values):
        step = 1e-5 * value
        plus, minus = values.copy(), values.copy()
        plus[i] += step
        minus[i] -= step
        partials.append((height(*plus) - height(*minus)) / (2 * step))
    derivatives["p0_height"] = dict(
        zip(
            ["common_intensity", "common_width", "common_fraction"],
            partials,
            strict=True,
        )
    )
    for name, partials in derivatives.items():
        gradient = np.array([partials.get(n, 0.0) for n in result.parameter_names])
        expected = math.sqrt(gradient @ result.covariance @ gradient)
        assert result.params[name].uncertainty_status == "available_first_order"
        assert result.params[name].stderr == pytest.approx(expected, rel=3e-5)
    assert result.params["p0_height"].value == pytest.approx(height(ampl, width, ratio))
    assert result.params["p0_ratio"].value == result.params["p1_ratio"].value
    assert draft.source_script == SCRIPT
    assert all(vars(params[n]) == v for n, v in snapshot.items())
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


@pytest.mark.parametrize("ratio", [0, np.nextafter(1e-16, 0), 1e-16, 0.35, 1])
@pytest.mark.parametrize("ampl", [-2, 0, 2])
@pytest.mark.parametrize(
    "x",
    [
        np.linspace(-4, 4, 61),
        np.array([-4.0, -2.7, -0.8, 0.2, 1.4, 4.0]),
        np.array([4.0, 1.4, 0.2, -0.8, -2.7, -4.0]),
    ],
)
def test_fixed_branch_limits_and_signed_values(ratio, ampl, x):
    ratio = float(ratio)
    data = dataset(x, np.ones(x.size))
    x = data.x.data.copy()
    draft = migrate(fixed(ratio, ampl), x)
    result = scp.Optimize(model=draft.model, params=draft.params).fit(data).result
    area = ampl * abs(x[1] - x[0])
    sigma = 0 if ratio < 1e-16 else ratio * 1.7 / 2.3548
    gamma = (1 - ratio) * 1.7 / 2
    np.testing.assert_allclose(
        result.fitted.data.ravel(),
        area * voigt_profile(x - 0.15, sigma, gamma),
        rtol=3e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        result.fitted.data.ravel(),
        scp.voigt(x, ampl=ampl, pos=0.15, width=1.7, ratio=ratio),
        rtol=3e-14,
        atol=1e-14,
    )
    assert result.n_varying_parameters == 0
    for name, value in {
        "area": area,
        "sigma": sigma,
        "gamma": gamma,
        "gaussian_fwhm": sigma * math.sqrt(8 * math.log(2)),
        "lorentzian_fwhm": 2 * gamma,
        "height": area * voigt_profile(0, sigma, gamma),
    }.items():
        assert result.params["p0_" + name].value == pytest.approx(value)
        assert result.params["p0_" + name].stderr is None
    assert "p0_fwhm" not in result.params
    assert "p0_gaussian_fraction" not in result.params
    params = draft.params
    params["p0_sigma"].set(expr="1")
    with pytest.raises(ValueError, match="model-owned"):
        scp.Optimize(model=draft.model, params=params).fit(data)


@pytest.mark.parametrize(
    "declaration",
    [
        "$ ratio: 0.4, 0, 1",
        "$ ratio: 0.4, 1e-16, 0.9",
        "$ ratio: 0.4, 0.1, 1",
        "$ ratio: 0.4, None, 0.9",
        "* ratio: -0.1",
        "* ratio: 1.1",
    ],
)
def test_unqualified_ratio_domains_refused(declaration):
    script = fixed().replace("* ratio: 0.35", declaration)
    with pytest.raises(ValueError, match="ratio"):
        migrate(script, np.linspace(-3, 3, 31))


def test_alias_domains_expressions_and_admission_scopes():
    x = np.linspace(-3, 3, 31)
    with pytest.raises(ValueError, match="inside"):
        migrate(SCRIPT.replace("0.4, 0.1, 0.9", "0.4, 0, 1"), x)
    with pytest.raises(ValueError, match="alias chain"):
        migrate(SCRIPT.replace("> mix: fraction", "> mix: fraction*1"), x)
    for entry in (_migrate_gauss_lorentz, _migrate_pseudovoigt):
        with pytest.raises(ValueError, match="only accepts"):
            entry(
                fixed(),
                x,
                source_version="1.4.0",
                rtol=1e-10,
                atol=1e-12,
                amplitude_mode="area",
                autobase=False,
                autoampl=False,
            )
    with pytest.raises(ValueError, match="requires a Voigt component"):
        migrate(fixed().replace("voigtmodel", "pseudovoigtmodel"), x)
    with pytest.raises(ValueError, match="raw area"):
        migrate(fixed(), x, amplitude_mode="height")


def test_lorentz_cancellation_and_changed_branch_or_grid_refused():
    x = np.array([1e9 - 1, 1e9, 1e9 + 1])
    with pytest.raises(ValueError, match="reproduction"):
        migrate(fixed(0, pos=1e9, width=2), x)
    x = np.linspace(-3, 3, 31)
    draft = migrate(fixed(0), x)
    model = draft.model
    with pytest.raises(ValueError, match="historical ratio branch"):
        scp.Optimize(
            model=model,
            params=model.make_params(
                **{
                    **{
                        n: p
                        for n, p in draft.params.items()
                        if n in ("p0_ampl", "p0_pos", "p0_width")
                    },
                    "p0_ratio": scp.Parameter(0.4, vary=False),
                }
            ),
        ).fit(dataset(x, np.ones(x.size)))
    with pytest.raises(ValueError, match="original full evaluation grid"):
        scp.Optimize(model=draft.model, params=draft.params).fit(
            dataset(x + 0.01, np.ones(x.size))
        )


def test_independent_ratios_and_free_order_are_not_shared():
    script = """MODEL: zleft
shape: voigtmodel
* ampl: 1.8
* pos: -0.8
* width: 1.1
$ ratio: 0.4, 0.05, 0.95
MODEL: aright
shape: voigtmodel
* ampl: 0.9
* pos: 1.1
* width: 0.8
$ ratio: 0.5, 0.05, 0.95
"""
    x = np.linspace(-4, 4, 91)
    data = dataset(
        x,
        scp.voigt(x, ampl=1.8, pos=-0.8, width=1.1, ratio=0.2)
        + scp.voigt(x, ampl=0.9, pos=1.1, width=0.8, ratio=0.7)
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


def test_source_ineligibility_does_not_invent_voigt_errors():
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
    for name in ("p0_sigma", "p0_gamma", "p0_height"):
        assert result.params[name].stderr is None
        assert result.params[name].source_reason == "not_converged"


def test_edited_ratio_bounds_and_numerical_underflow_refused():
    x = np.linspace(-3, 3, 31)
    draft = migrate(fixed(), x)
    params = draft.params
    params["p0_ratio"].set(vary=True, min=0, max=1)
    with pytest.raises(ValueError, match="inside"):
        scp.Optimize(model=draft.model, params=params, bounds_mode="native")
    assert not draft.params["p0_ratio"].vary
    kernel = draft.model._parts[0][0]
    with pytest.raises(ValueError, match="numerical range"):
        kernel(x, 1, 0, np.nextafter(0.0, 1.0), 0.1)
    lorentz = migrate(fixed(0, width=1e6, pos=1e9), np.array([1e9 - 1, 1e9, 1e9 + 1]))
    with pytest.raises(ValueError, match="reproduction"):
        lorentz.model._parts[0][0](np.array([1e9 - 1, 1e9, 1e9 + 1]), 2, 1e9, 2, 0)
