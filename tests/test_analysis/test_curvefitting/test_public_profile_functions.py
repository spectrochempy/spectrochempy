"""Continuous public helpers share model kernels and isolate legacy conventions."""

import inspect
import warnings

import numpy as np
import pytest
from scipy.special import voigt_profile
from scipy.stats import cauchy
from scipy.stats import norm

import spectrochempy as scp
from spectrochempy.analysis.curvefitting import _models

CASES = [
    ("gaussian", {"sigma": 0.4}),
    ("gaussian", {"fwhm": 1.2}),
    ("lorentzian", {"gamma": 0.4}),
    ("lorentzian", {"fwhm": 1.2}),
    ("pseudovoigt", {"fwhm": 1.2, "gaussian_fraction": 0.35}),
    ("voigt", {"sigma": 0.4, "gamma": 0.3}),
    ("voigt", {"sigma": 0, "gamma": 0.3}),
    ("voigt", {"sigma": 0.4, "gamma": 0}),
]
MODELS = {
    "gaussian": scp.GaussianModel,
    "lorentzian": scp.LorentzianModel,
    "pseudovoigt": scp.PseudoVoigtModel,
    "voigt": scp.VoigtModel,
}


@pytest.mark.parametrize("family,widths", CASES)
@pytest.mark.parametrize(
    "intensity,value", [("height", -2.0), ("area", 1.7), ("height", 0.0)]
)
def test_continuous_helpers_match_scipy_and_model(family, widths, intensity, value):
    x = np.array([-3.0, -0.5, 0.2, 0.7, 2.8])
    shape = {"center": 0.2, intensity: value, **widths}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        curve = getattr(scp, family)(x, **shape)
    assert not caught
    if family == "gaussian":
        sigma = widths.get("sigma", widths.get("fwhm", 0) / np.sqrt(8 * np.log(2)))
        density = norm.pdf(x, loc=0.2, scale=sigma)
        center_density = norm.pdf(0, scale=sigma)
    elif family == "lorentzian":
        gamma = widths.get("gamma", widths.get("fwhm", 0) / 2)
        density = cauchy.pdf(x, loc=0.2, scale=gamma)
        center_density = cauchy.pdf(0, scale=gamma)
    elif family == "pseudovoigt":
        r, f = widths["gaussian_fraction"], widths["fwhm"]
        sigma, gamma = f / np.sqrt(8 * np.log(2)), f / 2
        density = r * norm.pdf(x, loc=0.2, scale=sigma) + (1 - r) * cauchy.pdf(
            x, loc=0.2, scale=gamma
        )
        center_density = r * norm.pdf(0, scale=sigma) + (1 - r) * cauchy.pdf(
            0, scale=gamma
        )
    else:
        density = voigt_profile(x - 0.2, widths["sigma"], widths["gamma"])
        center_density = voigt_profile(0, widths["sigma"], widths["gamma"])
    expected = (
        value * density if intensity == "area" else value * density / center_density
    )
    np.testing.assert_allclose(curve, expected, rtol=2e-14, atol=1e-14)
    model = MODELS[family](**shape)
    params = model.make_params()
    for p in params.values():
        if p.expr is None:
            p.set(vary=False)
    data = scp.NDDataset(curve, coordset=[scp.Coord(x, rounding=False)])
    result = scp.Optimize(model=model, params=params).fit(data).result
    np.testing.assert_allclose(
        result.fitted.data.ravel(), curve, rtol=2e-14, atol=1e-14
    )
    np.testing.assert_allclose(
        getattr(scp, family)(x[::-1], **shape)[::-1], curve, rtol=0, atol=0
    )


@pytest.mark.parametrize("family", list(MODELS))
@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("positional", [True, False])
def test_legacy_values_and_warning_location(family, normalized, positional):
    x = np.array([3.0, 1.4, 0.1, -0.7, -3.0])
    args = [1.7, 0.2, 1.3] + ([0.35] if family in ("pseudovoigt", "voigt") else [])
    expected = getattr(_models, family + "model")().f(x, *args, normalized=normalized)
    helper = getattr(scp, family)
    with pytest.warns(
        DeprecationWarning, match="legacy parameter convention"
    ) as caught:
        if positional:
            actual = helper(x, *args, normalized)
        else:
            keys = ["ampl", "pos", "width"] + (["ratio"] if len(args) == 4 else [])
            actual = helper(
                x, **dict(zip(keys, args, strict=True)), normalized=normalized
            )
    np.testing.assert_array_equal(actual, expected)
    assert len(caught) == 1
    assert caught[0].filename == __file__
    with pytest.warns(DeprecationWarning):
        default = helper(x)
    np.testing.assert_array_equal(
        default,
        getattr(_models, family + "model")().f(
            x, 1.0, 0.0, 1.0, *([0.5] if len(args) == 4 else [])
        ),
    )
    assert "0x" not in str(inspect.signature(helper))


@pytest.mark.parametrize("family,widths", CASES[:6])
def test_typed_scp_boundary_and_independent_copies(family, widths):
    x = scp.Coord([-200.0, -50.0, 20.0, 80.0, 300.0], units="cm", rounding=False)
    data = scp.NDDataset(
        np.ones(5), coordset=[x], mask=[False, True, False, False, False]
    )
    center = scp.Quantity(20.0, "cm")
    options = dict(
        center=center,
        area=scp.Quantity(3.0, "m*s"),
        axis_unit="m",
        signal_unit="s",
        **widths,
    )
    reference = getattr(scp, family)(x.data / 100, **options)
    result = getattr(scp, family)(data, **options)
    assert isinstance(result, scp.NDDataset)
    assert str(result.units) == str(scp.ur.s)
    np.testing.assert_allclose(result.data, reference.magnitude)
    np.testing.assert_array_equal(result.x.data, x.data)
    np.testing.assert_array_equal(result.mask, data.mask)
    assert center.magnitude == 20 and str(center.units) == str(scp.ur.cm)
    result.x.ito("m")
    assert str(data.x.units) == str(scp.ur.cm)
    bare_data = scp.NDDataset(x.data, units="cm")
    fallback = getattr(scp, family)(bare_data, **options)
    np.testing.assert_allclose(fallback.data, reference.magnitude)
    np.testing.assert_array_equal(fallback.x.data, x.data)
    with pytest.raises(ValueError, match="explicit units"):
        getattr(scp, family)(x, center=0.2, height=2, **widths)
    with pytest.raises(ValueError, match="both"):
        getattr(scp, family)(x, center=0.2, height=2, axis_unit="m", **widths)


@pytest.mark.parametrize("family,widths", CASES[:6])
@pytest.mark.parametrize(
    "legacy", [{"ampl": 1}, {"pos": 0}, {"width": 1}, {"normalized": True}]
)
def test_old_new_mixes_are_rejected(family, widths, legacy):
    with pytest.raises(TypeError, match="mix legacy"):
        getattr(scp, family)([0, 1], center=0, height=1, **widths, **legacy)


@pytest.mark.parametrize(
    "options",
    [
        {"center": 0, "height": 1, "area": 1, "sigma": 1},
        {"center": 0, "height": 1, "area": None, "sigma": 1},
        {"center": 0, "height": 1, "sigma": 1, "fwhm": 2},
        {"center": 0, "height": 1},
        {"center": 0, "sigma": 1},
        {"height": 1, "sigma": 1},
    ],
)
def test_incomplete_or_contradictory_continuous_groups(options):
    with pytest.raises(TypeError):
        scp.gaussian([0, 1], **options)


@pytest.mark.parametrize("family", list(MODELS))
def test_unknown_keywords_are_never_ignored(family):
    with pytest.raises(TypeError, match="Unexpected"):
        getattr(scp, family)([0, 1], typo=1)
    with pytest.raises(TypeError, match="Unexpected"):
        getattr(scp, family)([0, 1], center=0, height=1, typo=1)


def test_legacy_gaussian_width_and_step_are_not_renamed():
    x = np.array([-1.0, 0.0, 1.0, 3.0])
    with pytest.warns(DeprecationWarning):
        old = scp.gaussian(x, ampl=2, pos=0, width=1.5)
    modern = scp.gaussian(x, area=2 * abs(x[1] - x[0]), center=0, sigma=1.5 / 2.3548)
    np.testing.assert_allclose(old, modern, rtol=2e-14, atol=1e-14)
    exact = scp.gaussian(x, area=2, center=0, fwhm=1.5)
    assert not np.array_equal(exact, old)


@pytest.mark.parametrize("profile", [scp.gaussian, scp.lorentzian])
@pytest.mark.parametrize(
    ("dtype", "origin"), [(None, 0), (np.uint8, 0), (np.uint64, 2**53)]
)
def test_legacy_profile_on_descending_unsigned_coord(profile, dtype, origin):
    values = np.array([4, 3, 2, 1, 0], dtype=np.uint64)
    dataset = scp.NDDataset(
        np.ones(5), coordset=[scp.Coord(np.uint64(origin) + values, dtype=dtype)]
    )
    with pytest.warns(DeprecationWarning):
        actual = profile(dataset.x, 1.0, origin + 2, 2.0)
    with pytest.warns(DeprecationWarning):
        expected = profile(scp.Coord(values.astype(float)), 1.0, 2.0, 2.0)

    np.testing.assert_allclose(actual.data, expected.data)


def test_polynomial_on_descending_unsigned_coord():
    dataset = scp.NDDataset(
        np.ones(5), coordset=[scp.Coord([4, 3, 2, 1, 0], dtype=np.uint8)]
    )

    result = scp.polynomial(dataset, slope=1, c_2=1)

    np.testing.assert_array_equal(result.data, [6, 2, 0, 0, 2])


def test_legacy_gaussian_preserves_fractional_center_on_wide_integer_axis():
    coord = scp.Coord([2**54, 2**53, 0], dtype=np.int64, rounding=False)

    with pytest.warns(DeprecationWarning):
        actual = scp.gaussian(coord, 1.0, 0.5, 2.0, normalized=False).data[-1]
    with pytest.warns(DeprecationWarning):
        expected = scp.gaussian(
            np.array([0.0, 1.0, 2.0]), 1.0, 0.5, 2.0, normalized=False
        )[0]

    assert actual == pytest.approx(expected)


def test_legacy_profile_accepts_vector_positions_on_integer_axis():
    values = np.arange(1, 4)
    coord = scp.Coord(values, dtype=np.uint8)

    with pytest.warns(DeprecationWarning):
        actual = scp.gaussian(coord, 1, values.astype(float), 2).data
    with pytest.warns(DeprecationWarning):
        expected = scp.gaussian(values.astype(float), 1, values.astype(float), 2)

    np.testing.assert_array_equal(actual, expected)


def test_legacy_profile_accepts_scalar_center_larger_than_uint64():
    axis = scp.Coord([2**53 - 2, 2**53, 2**53 + 2])

    with pytest.warns(DeprecationWarning):
        profile = scp.gaussian(axis, 1, 2**64, 2, normalized=False)

    np.testing.assert_array_equal(profile.data, np.zeros(3))


def test_vector_positions_on_large_integer_axis_keep_exact_distances():
    x = np.array([2**53 + 1, 2**53 + 3, 2**53 + 5], dtype=np.int64)
    positions = np.array([2**53, 2**53 + 2, 2**53 + 4], dtype=np.int64)

    with pytest.warns(DeprecationWarning):
        actual = scp.gaussian(scp.Coord(x), 1.0, positions, 2.0).data
    with pytest.warns(DeprecationWarning):
        reference = scp.gaussian(scp.Coord(x), 1.0, positions[1], 2.0).data

    np.testing.assert_array_equal(actual, np.full(3, reference[1]))


@pytest.mark.parametrize("profile", [scp.gaussian, scp.lorentzian])
@pytest.mark.parametrize("position_dtype", [np.int64, np.float64])
def test_vector_positions_preserve_local_distances_on_wide_integer_axes(
    profile, position_dtype
):
    coord = scp.Coord([0, 2**53, 2**53 + 1])
    positions = np.array([0, 2**53 + 1, 2**53], dtype=position_dtype)

    with pytest.warns(DeprecationWarning):
        actual = profile(coord, 1.0, positions, 2.0, normalized=False).data
    with pytest.warns(DeprecationWarning):
        expected = [
            profile(coord, 1.0, position, 2.0, normalized=False).data[index]
            for index, position in enumerate(positions)
        ]

    np.testing.assert_array_equal(actual, expected)
