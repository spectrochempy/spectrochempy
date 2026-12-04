"""Qualify existing private migration on four families sharing source variables."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.special import voigt_profile

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._profile_migration import _migrate_voigt

SCRIPT = """COMMON:
 $ intensity: 1.6, 0.1, 5
 $ width: 0.9, 0.2, 2
 $ fraction: 0.4, 0.1, 0.9
 $ shift: 0.05, -0.3, 0.3
 > shared: width
 > mix: fraction
MODEL: left
shape: gaussianmodel
 > ampl: intensity
 > pos: shift-2
 > width: shared
MODEL: middle
shape: lorentzianmodel
 > ampl: intensity*0.8
 > pos: shift-0.7
 > width: shared
MODEL: right
shape: pseudovoigtmodel
 > ampl: intensity*0.6
 > pos: shift+0.7
 > width: shared
 > ratio: mix
MODEL: last
shape: voigtmodel
 > ampl: intensity*0.7
 > pos: shift+2
 > width: shared
 > ratio: mix
"""


def reference(x, intensity, width, fraction, shift):
    sigma, gamma = width / 2.3548, width / 2
    area = intensity * abs(x[1] - x[0])
    return area * (
        voigt_profile(x - shift + 2, sigma, 0)
        + 0.8 * voigt_profile(x - shift + 0.7, 0, gamma)
        + 0.6
        * (
            fraction * voigt_profile(x - shift - 0.7, sigma, 0)
            + (1 - fraction) * voigt_profile(x - shift - 0.7, 0, gamma)
        )
        + 0.7 * voigt_profile(x - shift - 2, fraction * sigma, (1 - fraction) * gamma)
    )


def gradient(function, values):
    columns = []
    for index, value in enumerate(values):
        step = 1e-5 * max(abs(value), 0.1)
        plus, minus = values.copy(), values.copy()
        plus[index] += step
        minus[index] -= step
        columns.append((function(plus) - function(minus)) / (2 * step))
    return np.asarray(columns).T


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("irregular", [False, True])
def test_four_families_share_source_coordinates_and_full_covariance(reverse, irregular):
    x = np.linspace(-5, 5, 151)
    if irregular:
        x += 0.006 * np.sin(np.arange(x.size))
    if reverse:
        x = x[::-1]
    observed = reference(x, 2.3, 0.72, 0.63, -0.08)
    observed += 0.00002 * np.cos(np.arange(x.size))
    mask = np.arange(x.size) % 13 == 0
    data = scp.NDDataset(observed, coordset=[scp.Coord(x, rounding=False)], mask=mask)
    draft = _migrate_voigt(
        SCRIPT,
        data.x.data,
        source_version="1.4.0",
        rtol=1e-10,
        atol=1e-12,
        amplitude_mode="area",
        autobase=False,
        autoampl=False,
    )
    params = draft.params
    snapshot = {name: deepcopy(vars(p)) for name, p in params.items()}
    target = scp.Optimize(model=draft.model, params=params, bounds_mode="native")
    source = scp.Optimize(script=SCRIPT, amplitude_mode="area", bounds_mode="native")
    result, old = target.fit(data).result, source.fit(data).result
    names = ("intensity", "width", "fraction", "shift")
    mapping = dict(draft.name_map)
    order = [result.parameter_names.index(mapping[name]) for name in names]
    source_order = [draft.source_free_names.index(name) for name in names]
    values = np.array([result.params[mapping[name]].value for name in names])
    covariance = result.covariance[np.ix_(order, order)]
    assert result.n_varying_parameters == old.n_varying_parameters == 4
    np.testing.assert_allclose(
        values, [source.fp[name] for name in names], rtol=3e-5, atol=1e-7
    )
    np.testing.assert_allclose(
        result.fitted.data, old.fitted.data, rtol=2e-6, atol=2e-8
    )
    np.testing.assert_array_equal(result.fitted.mask.ravel(), data.mask.ravel())
    np.testing.assert_array_equal(result.fitted.mask, old.fitted.mask)
    np.testing.assert_allclose(
        covariance,
        old.covariance[np.ix_(source_order, source_order)],
        rtol=1e-3,
        atol=1e-12,
    )
    residual = (observed - reference(x, *values))[~mask]
    jacobian = gradient(lambda p: reference(x, *p), values)[~mask]
    expected_covariance = np.linalg.inv(jacobian.T @ jacobian)
    expected_covariance *= residual @ residual / (np.count_nonzero(~mask) - 4)
    np.testing.assert_allclose(covariance, expected_covariance, rtol=1e-3, atol=1e-12)
    assert abs(covariance[0, 1]) > 0.1 * np.sqrt(covariance[0, 0] * covariance[1, 1])
    delta = abs(x[1] - x[0])

    def quantities(p):
        intensity, width, fraction, _ = p
        return np.array(
            [
                0.6 * intensity * delta * fraction,
                fraction * width / 2.3548,
                (1 - fraction) * width / 2,
                0.7
                * intensity
                * delta
                * voigt_profile(
                    0, fraction * width / 2.3548, (1 - fraction) * width / 2
                ),
            ]
        )

    derivatives = gradient(quantities, values)
    for index, name in enumerate(
        ("p2_gaussian_area", "p3_sigma", "p3_gamma", "p3_height")
    ):
        parameter = result.params[name]
        assert parameter.value == pytest.approx(quantities(values)[index])
        assert parameter.uncertainty_status == "available_first_order"
        stderr = np.sqrt(derivatives[index] @ covariance @ derivatives[index])
        assert parameter.stderr == pytest.approx(stderr, rel=3e-5)
    assert draft.source_script == SCRIPT
    assert all(vars(params[name]) == value for name, value in snapshot.items())
    if not irregular and not reverse:
        other = scp.Optimize(
            model=draft.model, params=draft.params, bounds_mode="native"
        )
        other.fit(data * 1.2)
        assert other.result.params["p3_area"].value != pytest.approx(
            result.params["p3_area"].value
        )
        target.fit(data * 0.9)
        assert target.result.params["p3_area"].value != pytest.approx(
            result.params["p3_area"].value
        )
        assert all(vars(params[name]) == value for name, value in snapshot.items())
        assert result.params["common_intensity"].value == values[0]
