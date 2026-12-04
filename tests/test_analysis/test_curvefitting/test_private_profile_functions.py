"""Private continuous functions share model laws and preserve SCP boundaries."""

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import cauchy
from scipy.stats import norm

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._profile_functions import _gaussian
from spectrochempy.analysis.curvefitting._profile_functions import _lorentzian

CASES = [
    (_gaussian, scp.GaussianModel, "fwhm"),
    (_gaussian, scp.GaussianModel, "sigma"),
    (_lorentzian, scp.LorentzianModel, "fwhm"),
    (_lorentzian, scp.LorentzianModel, "gamma"),
]


@pytest.mark.parametrize("function,cls,width", CASES)
@pytest.mark.parametrize("intensity", ["area", "height"])
@pytest.mark.parametrize("amplitude", [-2.0, 0.0, 2.0])
def test_kernel_law_and_canonical_model_fit_parity(
    function, cls, width, intensity, amplitude
):
    x = np.array([3.0, 1.7, 0.4, 0.2, -0.5, -2.0])
    options = {intensity: amplitude, width: 0.8, "center": 0.2}
    actual = function(x, **options)
    factor = math.sqrt(8 * math.log(2)) if cls is scp.GaussianModel else 2
    size = 0.8 / factor if width == "fwhm" else 0.8
    distribution = norm if cls is scp.GaussianModel else cauchy
    expected = amplitude * distribution.pdf(x, loc=0.2, scale=size)
    if intensity == "height":
        expected /= distribution.pdf(0.2, loc=0.2, scale=size)
    np.testing.assert_allclose(actual, expected, rtol=2e-14, atol=1e-15)
    model = cls(**{k: scp.Parameter(v, vary=False) for k, v in options.items()})
    observed = scp.NDDataset(
        expected, coordset=[scp.Coord(x, rounding=False)], mask=[0, 1, 0, 0, 0, 0]
    )
    fit = scp.Optimize(model=model, params=model.make_params()).fit(observed)
    keep = ~observed.mask
    np.testing.assert_allclose(
        fit.result.fitted.data.ravel()[keep], actual[keep], rtol=2e-14, atol=1e-15
    )
    assert not fit.result.diagnostics["optimization_performed"]


@pytest.mark.parametrize("function,cls,width", CASES)
def test_area_and_width_do_not_depend_on_grid(function, cls, width):
    options = {"area": -2.3, "center": 0.2, width: 0.8}
    integral, _ = quad(lambda x: function([x], **options)[0], -np.inf, np.inf)
    assert integral == pytest.approx(-2.3, abs=1e-9)
    x = np.array([-1.0, 0.2, 1.7])
    np.testing.assert_array_equal(
        function(x, **options), function(x[::-1], **options)[::-1]
    )
    np.testing.assert_array_equal(
        function(x, **options), function(np.r_[x, 0.8], **options)[:3]
    )
    fwhm = 0.8 * (
        math.sqrt(8 * math.log(2)) if width == "sigma" else 2 if width == "gamma" else 1
    )
    heights = function([0.2, 0.2 + fwhm / 2], center=0.2, height=2, **{width: 0.8})
    np.testing.assert_allclose(heights, [2, 1], rtol=2e-14)


@pytest.mark.parametrize("function,cls,width", CASES)
@pytest.mark.parametrize("intensity", ["area", "height"])
def test_explicit_multiplicative_units_match_typed_models_and_do_not_mutate(
    function, cls, width, intensity
):
    x = scp.Coord(
        [0.4, 0.3, 0.2, 0.1, 0.0], units="kHz", title="frequency", rounding=False
    )
    original = x.data.copy()
    center = scp.Quantity(200.0, "Hz")
    size = scp.Quantity(0.04, "kHz")
    value = scp.Quantity(2000.0, "mV*Hz" if intensity == "area" else "mV")
    output = function(
        x,
        center=center,
        **{width: size, intensity: value},
        axis_unit="Hz",
        signal_unit="V",
    )
    magnitudes = {"center": 200.0, width: 40.0, intensity: 2.0}
    values = {
        k: scp.Parameter(
            v,
            vary=False,
            unit="V*Hz" if k == "area" else "V" if k == "height" else "Hz",
            backend_unit="V*Hz" if k == "area" else "V" if k == "height" else "Hz",
        )
        for k, v in magnitudes.items()
    }
    model = cls(**values, axis_unit="Hz", signal_unit="V")
    fit = scp.Optimize(
        model=model, params=model.make_params(), bounds_mode="native"
    ).fit(output)
    np.testing.assert_allclose(
        fit.result.fitted.data.ravel(), output.data, rtol=1e-13, atol=1e-15
    )
    assert output.units == scp.ur.V
    assert output.x.units == scp.ur.kHz
    assert output.x.title == "frequency"
    assert (center.magnitude, str(center.units)) == (200.0, "Hz")
    assert (size.magnitude, str(size.units)) == (0.04, "kHz")
    assert value.magnitude == 2000.0
    output.x[0] = 9
    np.testing.assert_array_equal(x.data, original)


@pytest.mark.parametrize("function", [_gaussian, _lorentzian])
def test_dataset_uses_coordinate_and_preserves_mask_dimension_and_copies(function):
    coord = scp.Coord([3.0, 1.2, 0.0, -0.4], title="axis", rounding=False)
    x = scp.NDDataset(
        [100.0, 200.0, 300.0, 400.0], dims=["t"], coordset=[coord], mask=[0, 1, 0, 0]
    )
    out = function(x, center=0, height=-2, fwhm=1)
    expected = function(coord.data, center=0, height=-2, fwhm=1)
    np.testing.assert_array_equal(out.data, expected)
    np.testing.assert_array_equal(out.mask, x.mask)
    np.testing.assert_array_equal(out.t.data, coord.data)
    assert out.dims == ["t"]
    out.mask[0] = True
    out.t[0] = 9
    assert not x.mask[0]
    assert x.t.data[0] == 3
    assert x.data[0] == 100


def test_dataset_without_coordinate_and_quantity_vector_keep_units():
    x = scp.NDDataset([-1.0, 0.0, 1.0], units="kHz", mask=[0, 0, 1])
    options = {
        "center": 0.0,
        "height": 2.0,
        "fwhm": 1000.0,
        "axis_unit": "Hz",
        "signal_unit": "mV",
    }
    result = _gaussian(x, **options)
    np.testing.assert_array_equal(result.x.data, x.data)
    assert result.x.units == scp.ur.kHz
    np.testing.assert_array_equal(result.mask, x.mask)
    q = scp.Quantity([-1.0, 0.0, 1.0], "kHz")
    actual = _gaussian(q, **options)
    assert actual.units == scp.ur.mV
    np.testing.assert_array_equal(actual.magnitude, result.data)
    bare = _gaussian([-1000.0, 0.0, 1000.0], **options)
    np.testing.assert_array_equal(bare.magnitude, actual.magnitude)


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("function", [_gaussian, _lorentzian])
@pytest.mark.parametrize(
    "grid",
    [
        [0.123456789, 0.223456789, 0.323456789],
        [0.323456789, 0.223456789, 0.123456789],
        [0.123456789, 0.2234567891, 0.323456789],
        [0.123456789, 0.223456789, 0.424567891],
    ],
)
def test_fallback_abscissae_preserve_narrow_peak_and_exact_coordinate(
    function, typed, grid
):
    x = scp.NDDataset(grid, units="kHz" if typed else None, mask=[0, 1, 0])
    original = x.data.copy()
    expected = function(original, center=original[0], height=2, fwhm=1e-5)
    options = {"axis_unit": "Hz", "signal_unit": "V"} if typed else {}
    actual = function(
        x,
        center=scp.Quantity(original[0], "kHz") if typed else original[0],
        height=2,
        fwhm=scp.Quantity(1e-5, "kHz") if typed else 1e-5,
        **options,
    )
    assert actual.data[0] == 2
    np.testing.assert_allclose(actual.data, expected, rtol=2e-12, atol=1e-20)
    np.testing.assert_array_equal(actual.x.data, original)
    np.testing.assert_array_equal(actual.copy().x.data, original)
    np.testing.assert_array_equal(actual.mask, x.mask)
    np.testing.assert_array_equal(x.data, original)
    assert x.x is None
    cls = scp.GaussianModel if function is _gaussian else scp.LorentzianModel
    parameters = {}
    for name, value in {"center": original[0], "height": 2, "fwhm": 1e-5}.items():
        unit = "V" if name == "height" else "kHz"
        parameters[name] = scp.Parameter(
            value, vary=False, **({"unit": unit, "backend_unit": unit} if typed else {})
        )
    model = cls(
        **parameters, **({"axis_unit": "kHz", "signal_unit": "V"} if typed else {})
    )
    fit = scp.Optimize(
        model=model, params=model.make_params(), bounds_mode="native"
    ).fit(actual)
    np.testing.assert_allclose(
        fit.result.fitted.data.ravel()[[0, 2]], expected[[0, 2]], rtol=2e-12, atol=1e-20
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"height": 2, "area": 2, "fwhm": 1},
        {"height": 2},
        {"area": 2, "fwhm": 1, "sigma": 1},
    ],
)
def test_missing_or_conflicting_modes_rejected(kwargs):
    with pytest.raises(ValueError, match="exactly one"):
        _gaussian([0.0], center=0, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [{"ampl": 2}, {"pos": 1}, {"width": 1}, {"normalized": True}, {"gamma": 1}],
)
def test_historical_and_wrong_family_keywords_rejected(kwargs):
    with pytest.raises(TypeError):
        _gaussian([0.0], center=0, height=2, fwhm=1, **kwargs)
    with pytest.raises(TypeError):
        _gaussian([0.0], 2, 0, 1)


@pytest.mark.parametrize(
    "x,options",
    [
        ([], {}),
        ([[0.0, 1.0]], {}),
        ([np.nan], {}),
        ([2**53 + 1], {}),
        (np.ma.array([0.0, 1.0], mask=[0, 1]), {}),
        (scp.NDDataset([[0.0, 1.0], [2.0, 3.0]]), {}),
        (scp.Coord([0.0, 1.0], units="Hz"), {}),
        (scp.Coord([0.0, 1.0]), {"axis_unit": "Hz", "signal_unit": "V"}),
        ([0.0, 1.0], {"axis_unit": "Hz"}),
        ([0.0, 1.0], {"axis_unit": "degC", "signal_unit": "V"}),
        (scp.Coord([0.0, 1.0], units="m"), {"axis_unit": "Hz", "signal_unit": "V"}),
    ],
)
def test_abscissa_and_unit_errors_rejected(x, options):
    with pytest.raises(ValueError):
        _gaussian(x, center=0, height=2, fwhm=1, **options)


def test_multiple_abscissa_coordinates_require_an_explicit_selection():
    x = scp.NDDataset([0.0, 1.0, 2.0])
    x.set_coordset(x=(scp.Coord([0.0, 1.0, 2.0]), scp.Coord([4.0, 5.0, 6.0])))
    with pytest.raises(ValueError, match="single abscissa"):
        _gaussian(x, center=0, height=2, fwhm=1)


@pytest.mark.parametrize(
    "value", [True, np.nan, np.inf, [1.0], 2**53 + 1, scp.Quantity(1, "Hz")]
)
def test_scalar_and_quantity_boundary_errors(value):
    with pytest.raises(ValueError):
        _gaussian([0.0, 1.0], center=value, height=2, fwhm=1)
    with pytest.raises(ValueError):
        _gaussian([0.0, 1.0], center=0, height=2, fwhm=0)
    with pytest.raises(ValueError):
        _gaussian(
            [0.0, 1.0],
            center=scp.Quantity(1, "s"),
            height=2,
            fwhm=1,
            axis_unit="Hz",
            signal_unit="V",
        )


def test_untyped_coord_and_explicit_dimensionless_mode():
    x = scp.Coord([0.0, 1.0])
    assert isinstance(_gaussian(x, center=0, height=2, fwhm=1), scp.NDDataset)
    typed = scp.Coord([0.0, 1.0], units="dimensionless")
    out = _gaussian(
        typed,
        center=0,
        height=2,
        fwhm=1,
        axis_unit="dimensionless",
        signal_unit="dimensionless",
    )
    assert out.units == scp.ur.dimensionless
    assert out.x.units == scp.ur.dimensionless


def test_generated_peaks_fit_with_linked_width_and_background_independently():
    x = scp.Coord(
        np.linspace(3, -3, 121) + 0.001 * np.sin(np.arange(121)), rounding=False
    )
    data = _gaussian(x, center=-0.8, height=2.3, sigma=0.4)
    data += _lorentzian(
        x, center=0.7, height=1.4, fwhm=0.4 * math.sqrt(8 * math.log(2))
    )
    data += 0.01 * x.data + 0.05 + 0.00001 * np.cos(np.arange(121))
    data[::19] = scp.MASKED
    model = (
        scp.GaussianModel(
            prefix="g_",
            height=2,
            center=scp.Parameter(-0.8, vary=False),
            sigma=scp.Parameter(0.5, min=0.2, max=0.8),
        )
        + scp.LorentzianModel(
            prefix="l_",
            height=1,
            center=scp.Parameter(0.7, vary=False),
            fwhm=scp.Parameter(expr="g_fwhm"),
        )
        + scp.LinearModel(prefix="b_")
    )
    params = model.make_params(b_slope=0.0, b_intercept=0.0)
    first = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    second = scp.Optimize(model=model, params=params, bounds_mode="native").fit(data)
    assert first.result.params["g_sigma"].value == pytest.approx(0.4, abs=1e-5)
    assert first.result.params["l_height"].value == pytest.approx(1.4, abs=1e-4)
    assert params["g_sigma"].value == 0.5
    assert first.result.params["l_fwhm"].stderr > 0
    assert second.result.params["g_sigma"].value == first.result.params["g_sigma"].value
    first.fit(data * 1.1)
    assert second.result.params["l_height"].value == pytest.approx(1.4, abs=1e-4)
