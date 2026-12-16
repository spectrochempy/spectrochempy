# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""
Contract tests for Plot2D - parametrized testing of methods and kwargs.

This module exercises dispatch and style branches in plot2d.py using
parametrized tests with synthetic datasets.
"""

import numpy as np
import pytest


@pytest.fixture
def synthetic_2d():
    """Create a synthetic 2D dataset for testing."""
    import spectrochempy as scp

    x = np.linspace(4000, 400, 32)
    y = np.linspace(0, 60, 16)
    data = np.random.rand(16, 32)
    return scp.NDDataset(data, coords=[y, x], units="dimensionless", title="Test 2D")


def test_plot2d_image(synthetic_2d):
    """Test plot2d with image method."""
    ax = synthetic_2d.plot(method="image", show=False)
    assert ax is not None


def test_plot2d_map(synthetic_2d):
    """Test plot2d with map method."""
    ax = synthetic_2d.plot(method="map", show=False)
    assert ax is not None


def test_plot2d_contour(synthetic_2d):
    """Test plot2d with contour method."""
    ax = synthetic_2d.plot(method="contour", show=False)
    assert ax is not None


def test_plot2d_contourf(synthetic_2d):
    """Test plot2d with contourf method."""
    ax = synthetic_2d.plot(method="contourf", show=False)
    assert ax is not None


@pytest.mark.parametrize("method", ["contour", "contourf", "image", "map"])
def test_signed_contours_start_at_zero(method):
    import matplotlib.pyplot as plt

    import spectrochempy as scp

    dataset = scp.NDDataset(np.linspace(-1, 1, 25).reshape(5, 5))
    ax = dataset.plot(method=method, start=0, show=False)
    try:
        levels = ax.collections[0].levels
        assert np.all(np.diff(levels) > 0)
        assert np.count_nonzero(levels == 0) == 1
        np.testing.assert_array_equal(levels, -levels[::-1])
    finally:
        plt.close(ax.figure)


def test_plot2d_with_cmap(synthetic_2d):
    """Test plot2d with colormap."""
    ax = synthetic_2d.plot(cmap="viridis", show=False)
    assert ax is not None


def test_plot2d_with_colorbar_true(synthetic_2d):
    """Test plot2d with colorbar=True."""
    ax = synthetic_2d.plot(colorbar=True, show=False)
    assert ax is not None


def test_plot2d_with_colorbar_false(synthetic_2d):
    """Test plot2d with colorbar=False."""
    ax = synthetic_2d.plot(colorbar=False, show=False)
    assert ax is not None


def test_plot2d_transpose(synthetic_2d):
    """Test plot2d with transpose."""
    ax = synthetic_2d.plot(transpose=True, show=False)
    assert ax is not None


def test_plot2d_vmin_vmax(synthetic_2d):
    """Test plot2d with vmin/vmax."""
    ax = synthetic_2d.plot(vmin=0.2, vmax=0.8, show=False)
    assert ax is not None


def test_plot2d_custom_title(synthetic_2d):
    """Test plot2d with custom title."""
    ax = synthetic_2d.plot(title="Custom Title", show=False)
    assert ax.get_title() == "Custom Title"


def test_plot2d_custom_labels(synthetic_2d):
    """Test plot2d with custom labels."""
    ax = synthetic_2d.plot(xlabel="X Axis", ylabel="Y Axis", show=False)
    assert ax.get_xlabel() == "X Axis"
    assert ax.get_ylabel() == "Y Axis"


def test_plot2d_equal_aspect(synthetic_2d):
    """Test plot2d with equal_aspect."""
    ax = synthetic_2d.plot(equal_aspect=True, show=False)
    assert ax is not None


def test_plot2d_interpolation(synthetic_2d):
    """Test plot2d with interpolation."""
    ax = synthetic_2d.plot(interpolation="bilinear", show=False)
    assert ax is not None


def test_plot2d_alpha_alias_applies_to_contour_artists(synthetic_2d):
    """Test alpha= behaves like calpha= for contour-like plots."""
    ax = synthetic_2d.plot(method="contour", alpha=0.3, show=False)

    contour_sets = [child for child in ax.get_children() if hasattr(child, "levels")]
    assert contour_sets
    assert contour_sets[0].get_alpha() == pytest.approx(0.3)


def test_plot2d_levels_parameter_controls_contour_levels(synthetic_2d):
    """Test levels= is propagated to contour plots."""
    levels = [0.2, 0.4, 0.6]
    ax = synthetic_2d.plot(method="contour", levels=levels, show=False)

    contour_sets = [child for child in ax.get_children() if hasattr(child, "levels")]
    assert contour_sets
    assert list(contour_sets[0].levels) == pytest.approx(levels)


def test_plot2d_colormap_alias_still_sets_cmap(synthetic_2d):
    """Legacy colormap= should normalize to cmap= without changing the artist."""
    ax = synthetic_2d.plot(method="image", colormap="plasma", show=False)

    contour_sets = [child for child in ax.get_children() if hasattr(child, "get_cmap")]
    assert contour_sets
    assert contour_sets[0].get_cmap().name == "plasma"


def test_plot2d_nc_and_calpha_aliases_still_work():
    """Legacy contour aliases should normalize before rendering."""
    import spectrochempy as scp

    x = np.linspace(0, 1, 4)
    y = np.linspace(0, 1, 3)
    data = np.arange(1, 13, dtype=float).reshape(3, 4)
    dataset = scp.NDDataset(data, coords=[y, x], units="dimensionless")

    ax = dataset.plot(method="contour", nc=4, calpha=0.25, show=False)

    contour_sets = [child for child in ax.get_children() if hasattr(child, "levels")]
    assert contour_sets
    assert len(contour_sets[0].levels) == 4
    assert contour_sets[0].get_alpha() == pytest.approx(0.25)


def test_plot2d_clear_false_honors_requested_figsize(synthetic_2d):
    """A reused figure should still adopt an explicit figsize override."""
    ax1 = synthetic_2d.plot(method="map", show=False, clear=False, figsize=(12, 6))
    assert tuple(ax1.figure.get_size_inches()) == pytest.approx((12, 6))

    ax2 = synthetic_2d.plot(method="map", show=False, clear=False, figsize=(4, 10))
    assert ax2.figure is ax1.figure
    assert tuple(ax2.figure.get_size_inches()) == pytest.approx((4, 10))


def test_plot2d_default_equal_aspect_does_not_collapse_extreme_same_unit_ranges():
    """Implicit equal_aspect should not squash 2D plots with extreme X/Y ratios."""
    import spectrochempy as scp

    x = scp.Coord(np.linspace(0.0, 74048.0, 446), units="us")
    y = scp.Coord(np.linspace(0.0, 6096.0, 128), units="us")
    data = np.random.rand(128, 446)
    dataset = scp.NDDataset(data, coords=[y, x], units="dimensionless")

    ax = dataset.plot(method="map", show=False, figsize=(10, 10))

    assert ax.get_aspect() == "auto"


def test_plot2d_default_equal_aspect_does_not_collapse_moderately_anisotropic_ppm_map():
    """Implicit equal_aspect should stay readable for anisotropic ppm windows."""
    import spectrochempy as scp

    x = scp.Coord(np.linspace(-1.3, 10.7, 1024), units="ppm")
    y = scp.Coord(np.linspace(0.0, 60.0, 372), units="ppm")
    data = np.random.rand(372, 1024)
    dataset = scp.NDDataset(data, coords=[y, x], units="dimensionless")

    ax = dataset.plot(method="map", show=False)

    assert ax.get_aspect() == "auto"


@pytest.mark.parametrize("method", ["image", "contour", "contourf", "surface"])
@pytest.mark.parametrize(
    "name, parameters, classname",
    [
        ("linear", {}, "Normalize"),
        ("log", {}, "LogNorm"),
        ("symlog", {"linthresh": 0.2}, "SymLogNorm"),
        ("power", {"gamma": 0.5}, "PowerNorm"),
        ("centered", {"vcenter": 0.3, "halfrange": 0.7}, "CenteredNorm"),
    ],
)
def test_named_color_normalizations(synthetic_2d, method, name, parameters, classname):
    from matplotlib import colors

    dataset = synthetic_2d
    limits = {} if name == "centered" else {"vmin": 0.01, "vmax": 1.0}
    ax = dataset.plot(
        method=method, norm=name, colorbar=True, show=False, **parameters, **limits
    )
    mappable = ax.collections[0]
    assert isinstance(mappable.norm, getattr(colors, classname))
    for key, value in parameters.items():
        assert getattr(mappable.norm, key) == value
    expected = getattr(colors, classname)(**parameters, **limits)
    expected.autoscale_None(dataset.data)
    np.testing.assert_allclose(mappable.norm(dataset.data), expected(dataset.data))


@pytest.mark.parametrize("name", ["linear", "log", "symlog", "power"])
def test_named_normalization_limits(synthetic_2d, name):
    ax = synthetic_2d.plot_image(norm=name, vmin=0.1, vmax=0.8, show=False)
    assert ax.collections[0].norm.vmin == 0.1
    assert ax.collections[0].norm.vmax == 0.8


@pytest.mark.parametrize(
    "parameters, message",
    [
        ({"norm": "unknown"}, "Unknown color normalization"),
        ({"norm": "log", "gamma": 0.5}, "Unsupported parameters"),
        ({"gamma": 0.5}, "require a string norm"),
        ({"norm": "centered", "vmin": 0}, "uses vcenter and halfrange"),
    ],
)
def test_invalid_named_normalization(synthetic_2d, parameters, message):
    with pytest.raises(ValueError, match=message):
        synthetic_2d.plot_image(show=False, **parameters)


def test_named_normalization_preserves_auto_colormap(synthetic_2d):
    dataset = synthetic_2d - 0.5
    default = dataset.plot_image(show=False).collections[0]
    named = dataset.plot_image(norm="symlog", show=False).collections[0]
    np.testing.assert_allclose(
        default.cmap(np.linspace(0, 1, 10)), named.cmap(np.linspace(0, 1, 10))
    )


def test_normalization_instance_is_preserved(synthetic_2d):
    from matplotlib.colors import LogNorm

    norm = LogNorm(vmin=0.1, vmax=0.8)
    ax = synthetic_2d.plot_image(norm=norm, show=False)
    assert ax.collections[0].norm is norm


@pytest.mark.parametrize("method", ["image", "contour", "contourf", "surface"])
@pytest.mark.parametrize(
    "name, parameters, classname",
    [
        ("linear", {}, "Normalize"),
        ("log", {}, "LogNorm"),
        ("symlog", {"linthresh": 0.1}, "SymLogNorm"),
        ("power", {"gamma": 0.5}, "PowerNorm"),
        ("centered", {"vcenter": 1.0}, "CenteredNorm"),
    ],
)
@pytest.mark.parametrize("limits", [{}, {"vmin": 0.0001}, {"vmax": 200.0}])
def test_named_norm_autoscales_from_data(method, name, parameters, classname, limits):
    from matplotlib import colors

    import spectrochempy as scp

    if name == "centered" and limits:
        pytest.skip("CenteredNorm uses halfrange rather than vmin/vmax")
    data = np.geomspace(0.001, 100, 100).reshape(10, 10)
    dataset = scp.NDDataset(data, coords=[np.arange(10), np.arange(10)])
    expected = getattr(colors, classname)(**parameters, **limits)
    expected.autoscale_None(data)
    ax = dataset.plot(method=method, norm=name, show=False, **parameters, **limits)
    norm = ax.collections[0].norm
    assert norm.vmin == expected.vmin
    assert norm.vmax == expected.vmax
    np.testing.assert_allclose(norm(data), expected(data))


@pytest.mark.parametrize("method", ["image", "contour", "surface"])
@pytest.mark.parametrize("bipolar", [False, True])
def test_named_linear_norm_accepts_zero_limits(method, bipolar):
    from matplotlib.colors import Normalize

    import spectrochempy as scp

    data = np.linspace(-1, 1, 100).reshape(10, 10) if bipolar else np.zeros((10, 10))
    dataset = scp.NDDataset(data, coords=[np.arange(10), np.arange(10)])
    ax = dataset.plot(
        method=method,
        norm="linear",
        vmin=0,
        vmax=0,
        cmap_mode="diverging",
        levels=[-1, 0, 1],
        colorbar=False,
        show=False,
    )
    np.testing.assert_array_equal(ax.collections[0].norm(data), Normalize(0, 0)(data))


def _wavenumber_spectra(height):
    import spectrochempy as scp

    x = scp.Coord.linspace(1480.0, 1430.0, 101, title="wavenumbers", units="cm^-1")
    rows = [
        scp.gaussian(x, ampl=height, pos=pos, width=8.0, normalized=False).data
        for pos in (1452.0, 1458.0)
    ]
    return scp.NDDataset(rows, coordset=[scp.Coord([0.0, 1.0], title="spectrum"), x])


@pytest.mark.parametrize(
    ("kwargs", "decreasing"),
    [
        ({}, True),
        ({"x_reverse": True}, True),
        ({"x_reverse": False}, False),
        ({"reverse": True}, True),
        ({"reverse": False}, False),
        ({"x_reverse": False, "reverse": True}, False),
    ],
)
def test_plot2d_x_reverse_matches_plot1d(kwargs, decreasing):
    import matplotlib.pyplot as plt

    dataset = _wavenumber_spectra(1.0)
    xlim_1d = dataset[0].squeeze().plot(show=False, **kwargs).get_xlim()
    assert bool(xlim_1d[0] > xlim_1d[1]) is decreasing
    for method in ("lines", "image"):
        xlim_2d = dataset.plot(method=method, show=False, **kwargs).get_xlim()
        assert xlim_2d == pytest.approx(xlim_1d)
    plt.close("all")


@pytest.mark.parametrize("method", ["lines", "image"])
def test_plot2d_x_reverse_none_uses_coordinate_convention(method):
    import matplotlib.pyplot as plt

    dataset = _wavenumber_spectra(1.0)
    xlim = dataset.plot(method=method, x_reverse=None, show=False).get_xlim()
    assert xlim == pytest.approx((1480.0, 1430.0))
    plt.close("all")


@pytest.mark.parametrize(
    ("y_reverse", "expected"),
    [(None, (1550.0, 1350.0)), (True, (1550.0, 1350.0)), (False, (1350.0, 1550.0))],
)
def test_plot2d_y_reverse_overrides_coordinate_convention(y_reverse, expected):
    import matplotlib.pyplot as plt

    import spectrochempy as scp

    dataset = _wavenumber_spectra(1.0)
    dataset.y = scp.Coord([1500.0, 1400.0], title="wavenumbers", units="cm^-1")
    ax = dataset.plot(method="image", y_reverse=y_reverse, show=False)
    assert ax.get_ylim() == pytest.approx(expected)
    plt.close("all")


def test_plot2d_clear_false_keeps_previous_vertical_limits():
    import matplotlib.pyplot as plt

    first = _wavenumber_spectra(3.0)
    second = _wavenumber_spectra(1.0)

    ax_1d = first[0].squeeze().plot(show=False)
    second[0].squeeze().plot(ax=ax_1d, clear=False, show=False)
    ax_2d = first.plot(method="lines", show=False)
    second.plot(method="lines", ax=ax_2d, clear=False, show=False)

    for ax in (ax_1d, ax_2d):
        assert ax.get_ylim()[1] >= first.data.max()
    plt.close("all")


def test_plot2d_clear_false_respects_explicit_zlim():
    import matplotlib.pyplot as plt

    ax = _wavenumber_spectra(3.0).plot(method="lines", show=False)
    _wavenumber_spectra(1.0).plot(
        method="lines", ax=ax, clear=False, zlim=(0.0, 1.0), show=False
    )
    assert ax.get_ylim() == pytest.approx((0.0, 1.0))
    plt.close("all")


def test_plot2d_clear_false_keeps_previous_limits_in_log_scale():
    import matplotlib.pyplot as plt

    import spectrochempy as scp

    first = scp.NDDataset([[1.0, 100.0, 10.0], [1.0, 100.0, 10.0]])
    second = scp.NDDataset([[0.0, 1.0, 2.0], [0.0, 2.0, 1.0]])

    ax = first.plot(method="lines", yscale="log", show=False)
    assert ax.get_ylim() == pytest.approx((1.0, 100.0))
    second.plot(method="lines", ax=ax, clear=False, yscale="log", show=False)

    assert ax.get_ylim() == pytest.approx((0.001, 100.0))
    plt.close("all")


@pytest.mark.parametrize("method", ["lines", "contour", "image"])
@pytest.mark.parametrize("reverse", [True, False])
def test_plot2d_reused_axes_keep_both_x_ranges(method, reverse):
    import matplotlib.pyplot as plt

    dataset = _wavenumber_spectra(1.0)
    first, second = dataset[:, :40], dataset[:, 60:]
    fig, ax = plt.subplots()
    try:
        first.plot(method=method, ax=ax, x_reverse=reverse, show=False)
        assert sorted(ax.get_xlim()) == pytest.approx([1460.5, 1480.0])
        second.plot(method=method, ax=ax, x_reverse=reverse, show=False)
        expected = (1480.0, 1430.0) if reverse else (1430.0, 1480.0)
        assert ax.get_xlim() == pytest.approx(expected)
        second.plot(method=method, ax=ax, xlim=(1445.0, 1435.0), show=False)
        assert ax.get_xlim() == pytest.approx((1445.0, 1435.0))
    finally:
        plt.close(fig)


def test_plot2d_horizontal_reference_line_keeps_dataset_x_range():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        ax.axhline(0)
        dataset = _wavenumber_spectra(1.0)
        dataset.plot(method="lines", ax=ax, show=False)
        assert sorted(ax.get_xlim()) == pytest.approx([1430.0, 1480.0])
    finally:
        plt.close(fig)
