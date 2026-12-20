"""Tests for automatic ordinate limits on logarithmic 1D plots."""

import os
import pickle
import subprocess
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest

import spectrochempy as scp


def _nonpositive_ylim_warnings(caught):
    return [
        warning
        for warning in caught
        if "Attempt to set non-positive ylim" in str(warning.message)
    ]


def test_log_scatter_uses_positive_limits_across_decades(clean_figures):
    values = np.array([100.0, 1.0, 0.01, 1e-4, 1e-6])
    dataset = scp.NDDataset(values)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ax = dataset.plot_scatter(yscale="log", show=False)

    assert not _nonpositive_ylim_warnings(caught)
    lower, upper = ax.get_ylim()
    assert 0 < lower < values.min()
    assert upper > values.max()


@pytest.mark.parametrize("values", [[1e-320, 100.0], [1e-3, 1e308]])
def test_log_scatter_limits_stay_finite_for_float64_extremes(values, clean_figures):
    values = np.asarray(values)
    dataset = scp.NDDataset(values)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ax = dataset.plot_scatter(yscale="log", show=False)

    assert not _nonpositive_ylim_warnings(caught)
    lower, upper = ax.get_ylim()
    assert np.isfinite(lower) and lower > 0
    assert np.isfinite(upper)
    assert lower <= values.min()
    assert upper >= values.max()


@pytest.mark.parametrize(
    "values",
    [
        [8e307, 9.8e307],
        [1.0, 1e272],
        [4.9375e307, 9.875e307],
        [1e186, 1e300],
        [1e-3, 1e308],
        [9.99e307, 9.999e307],
        [1.7e308, 1.71e308],
        [1.7e308, 1.70000000000001e308],
    ],
)
def test_log_scatter_limits_render_for_wide_float_ranges(values, clean_figures):
    values = np.asarray(values)
    ax = scp.NDDataset(values).plot_scatter(yscale="log", show=False)

    ax.figure.canvas.draw()

    lower, upper = ax.get_ylim()
    assert lower <= values.min()
    assert upper >= values.max()


def test_log_scatter_respects_numpy_underflow_error_mode(clean_figures):
    with np.errstate(under="raise"):
        ax = scp.NDDataset([1.0, 2.0]).plot_scatter(yscale="log", show=False)
        ax.figure.canvas.draw()


def test_log_plot_figure_remains_pickleable(clean_figures):
    ax = scp.NDDataset([1.0, 2.0]).plot_scatter(
        yscale="log", ylim=(0.1, 100.0), show=False
    )

    process = subprocess.run(
        [sys.executable, "-c", "import pickle, sys; pickle.load(sys.stdin.buffer)"],
        input=pickle.dumps(ax.figure),
        capture_output=True,
        env=os.environ.copy(),
        check=False,
    )

    assert process.returncode == 0, process.stderr.decode()


def test_log_plot_keeps_padding_near_float64_max(clean_figures):
    values = np.asarray([4.9375e307, 9.875e307])
    ax = scp.NDDataset(values).plot_scatter(yscale="log", show=False)

    assert ax.get_ylim()[1] > values.max()
    ax.figure.canvas.draw()


def test_log_multiplot_sharey_keeps_shared_limits_positive(clean_figures):
    # Three datasets produce an automatic 2x2 grid with one hidden axes.
    datasets = [
        scp.NDDataset([100.0, 0.1]),
        scp.NDDataset([1e-5, 10.0]),
        scp.NDDataset([1e-3, 5.0]),
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = scp.multiplot(
            datasets,
            method="scatter",
            yscale="log",
            sharey=True,
            return_dict=True,
            show=False,
        )

    assert not _nonpositive_ylim_warnings(caught)
    limits = [ax.get_ylim() for ax in result["axes"] if ax.get_visible()]
    assert all(lower > 0 for lower, _ in limits)
    assert all(pair == pytest.approx(limits[0]) for pair in limits[1:])


def test_log_multiplot_sharey_uses_final_shared_scales(clean_figures):
    datasets = [scp.NDDataset([1e-3, 100.0]), scp.NDDataset([1e-4, 200.0])]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = scp.multiplot(
            datasets,
            method="scatter",
            sharey=True,
            panel_kwargs=[{"yscale": "linear"}, {"yscale": "log"}],
            return_dict=True,
            show=False,
        )

    assert not _nonpositive_ylim_warnings(caught)
    assert all(ax.get_yscale() == "log" for ax in result["axes"])


def test_plot_preserves_explicit_ylim_after_xlim_callback(clean_figures):
    _, ax = plt.subplots()
    ax.callbacks.connect("xlim_changed", lambda axes: axes.set_ylim(1.0, 2.0))

    ax = scp.NDDataset([10.0, 20.0]).plot_scatter(ax=ax, ylim=(9.0, 21.0), show=False)

    assert ax.get_ylim() == pytest.approx((9.0, 21.0))


def test_log_plot_keeps_minor_ticks_below_float64_max(clean_figures):
    values = np.asarray([2e307, 3e307])
    ax = scp.NDDataset(values).plot_scatter(yscale="log", show=False)

    minor_ticks = ax.yaxis.get_minorticklocs()
    assert np.all(np.isin(values, minor_ticks))
    ax.figure.canvas.draw()


@pytest.mark.parametrize("value", [1.7e308, np.finfo(float).max])
def test_log_scatter_single_point_uses_positive_finite_limits(value, clean_figures):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ax = scp.NDDataset([value]).plot_scatter(yscale="log", show=False)
        ax.figure.canvas.draw()

    lower, upper = ax.get_ylim()
    assert 0 < lower < value <= upper
    assert np.isfinite(upper)


def test_log_scatter_smallest_positive_single_point_has_distinct_limits(clean_figures):
    value = np.finfo(float).smallest_subnormal
    ax = scp.NDDataset([value]).plot_scatter(yscale="log", show=False)

    lower, upper = ax.get_ylim()
    assert 0 < lower <= value < upper
    ax.figure.canvas.draw()


def test_log_plot_multiple_keeps_single_point_series_visible(clean_figures):
    datasets = [scp.NDDataset([1.0, 1.0]), scp.NDDataset([100.0])]
    ax = scp.plot_multiple(datasets, method="scatter", yscale="log", show=False)

    lower, upper = ax.get_ylim()
    assert lower < 1.0
    assert upper > 100.0


def test_plot_scatter_accepts_iterator_for_ylim(clean_figures):
    ax = scp.NDDataset([1.0, 2.0]).plot_scatter(ylim=iter([0.1, 100.0]), show=False)

    assert ax.get_ylim() == pytest.approx((0.1, 100.0))


def test_log_plot_data_only_preserves_autoscaled_limits(clean_figures):
    values = np.asarray([1000.0, 2000.0])
    ax = scp.NDDataset(values).plot_scatter(yscale="log", data_only=True, show=False)

    lower, upper = ax.get_ylim()
    assert lower < values.min()
    assert upper > values.max()


def test_log_plot_data_only_handles_float64_max_without_warning(clean_figures):
    value = np.finfo(float).max
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ax = scp.NDDataset([value]).plot_scatter(
            yscale="log", data_only=True, show=False
        )
        ax.figure.canvas.draw()

    lower, upper = ax.get_ylim()
    assert 0 < lower < value <= upper
    assert np.isfinite(upper)


@pytest.mark.parametrize("values", [[1000.0, 2000.0], [1000.0]])
def test_log_bar_uses_positive_finite_limits(values, clean_figures):
    values = np.asarray(values)
    ax = scp.NDDataset(values).plot(method="bar", yscale="log", show=False)

    lower, upper = ax.get_ylim()
    assert 0 < lower < values.min()
    assert upper > values.max()
    ax.figure.canvas.draw()


def test_log_plot_ignores_negative_limits_from_existing_linear_axis(clean_figures):
    ax = scp.NDDataset([-2.0, 2.0]).plot_scatter(show=False)
    values = np.asarray([1e-5, 10.0])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ax = scp.NDDataset(values).plot_scatter(ax=ax, yscale="log", show=False)

    assert not _nonpositive_ylim_warnings(caught)
    lower, upper = ax.get_ylim()
    assert 0 < lower < values.min()
    assert upper > values.max()


def test_log_plot_ignores_axes_relative_guide_data(clean_figures):
    ax = scp.NDDataset([1e-8, 2e-8]).plot_scatter(yscale="log", show=False)
    ax.axvline(0.5)
    values = np.asarray([1.2e-8, 1.8e-8])
    ax = scp.NDDataset(values).plot_scatter(ax=ax, yscale="log", show=False)

    lower, upper = ax.get_ylim()
    assert 0 < lower < values.min()
    assert upper > values.max()
    assert upper < 1e-6


def test_log_plot_mask_shading_does_not_change_limits_of_next_overlay(clean_figures):
    masked = scp.NDDataset([1e-8, 2e-8, 10.0, 20.0], mask=[False, False, True, True])
    reference = masked.plot_scatter(yscale="log", show_mask=False, show=False)
    ax = masked.plot_scatter(yscale="log", show_mask=True, show=False)
    np.testing.assert_array_equal(
        ax.dataLim.get_points(), reference.dataLim.get_points()
    )
    previous_limits = ax.get_ylim()

    ax = scp.NDDataset([1e-8, 2e-8]).plot_scatter(ax=ax, yscale="log", show=False)

    assert ax.get_ylim() == pytest.approx(previous_limits)
    assert ax.get_ylim()[1] < 1e-6


def test_mask_shading_splits_at_nonfinite_coordinates(clean_figures):
    dataset = scp.NDDataset(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        coordset=[scp.Coord([0.0, 1.0, np.nan, 3.0, 4.0, 5.0, 6.0])],
        mask=[True, True, True, True, True, False, False],
    )

    ax = dataset.plot_scatter(
        show_mask=True, xlim=(0.0, 6.0), ylim=(5.5, 7.5), show=False
    )

    shading = next(
        collection for collection in ax.collections if collection.get_alpha() == 0.3
    )
    assert len(shading.get_paths()) == 2
    assert all(np.isfinite(path.vertices).all() for path in shading.get_paths())
    ax.figure.canvas.draw()
    xpixel, ypixel = ax.transData.transform((0.8, 5.8))
    pixel = np.asarray(ax.figure.canvas.buffer_rgba())[
        int(ax.figure.bbox.height - ypixel), int(xpixel)
    ]
    assert pixel[1] < 255 and pixel[2] < 255


def test_log_plot_ignores_external_axes_relative_guide_data(clean_figures):
    _, ax = plt.subplots()
    ax.axvline(0.5)
    ax.axvspan(0.6, 0.7)
    values = np.asarray([1e-8, 2e-8])
    ax = scp.NDDataset(values).plot_scatter(ax=ax, yscale="log", show=False)

    lower, upper = ax.get_ylim()
    assert 0 < lower < values.min()
    assert upper > values.max()
    assert upper < 1e-6


def test_log_plot_on_external_axis_with_negative_data_has_no_warning(clean_figures):
    _, ax = plt.subplots()
    ax.plot([0.0, 1.0], [-2.0, -1.0])

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        ax = scp.NDDataset([1e-8, 2e-8]).plot_scatter(ax=ax, yscale="log", show=False)

    lower, upper = ax.get_ylim()
    assert 0 < lower < 1e-8
    assert upper > 2e-8


@pytest.mark.parametrize("artist", ["scatter", "bar", "horizontal_line"])
def test_log_data_only_preserves_external_artists(clean_figures, artist):
    _, ax = plt.subplots()
    if artist == "scatter":
        ax.scatter([0, 1], [100.0, 200.0])
    elif artist == "bar":
        ax.bar([0, 1], [1e-8, -2.0])
    else:
        ax.plot([0, 1], [-2.0, -1.0])
        ax.axhline(1e-8)

    ax = scp.NDDataset([100.0, 200.0]).plot_scatter(
        ax=ax, yscale="log", data_only=True, show=False
    )

    lower, upper = ax.get_ylim()
    assert lower < 100.0
    assert upper > 200.0
    if artist != "scatter":
        assert lower < 1e-7


def test_log_data_only_includes_data_from_shared_axes(clean_figures):
    _, axes = plt.subplots(1, 2, sharey=True)
    axes[0].scatter([0, 1], [1e8, 2e8])

    scp.NDDataset([1e-8, 2e-8]).plot_scatter(
        ax=axes[1], yscale="log", data_only=True, show=False
    )

    lower, upper = axes[1].get_ylim()
    assert 0 < lower < 1e-8
    assert upper > 2e8


def test_log_data_only_preserves_existing_manual_zoom(clean_figures):
    _, ax = plt.subplots()
    ax.set_yscale("log")
    ax.set_ylim(1.0, 10.0)

    ax = scp.NDDataset([1000.0, 2000.0]).plot_scatter(
        ax=ax, yscale="log", data_only=True, show=False
    )

    assert ax.get_ylim() == pytest.approx((1.0, 10.0))


def test_log_overlay_on_external_float64_extreme_axis_has_no_warning(clean_figures):
    _, ax = plt.subplots()
    ax.plot([0.0, 1.0], [10.0, np.finfo(float).max])

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ax = scp.NDDataset([100.0, 200.0]).plot_scatter(ax=ax, yscale="log", show=False)
        ax.figure.canvas.draw()

    lower, upper = ax.get_ylim()
    assert 0 < lower < 100.0
    assert np.isfinite(upper)
    assert upper >= np.finfo(float).max / 2


def test_log_plot_preserves_positive_limits_from_existing_axis(clean_figures):
    ax = scp.NDDataset([1.0, 2.0]).plot_scatter(ylim=(0.1, 100.0), show=False)
    ax = scp.NDDataset([3.0, 4.0]).plot_scatter(ax=ax, yscale="log", show=False)

    assert ax.get_ylim() == pytest.approx((0.1, 100.0))


def test_log_plot_with_no_positive_values_ignores_old_negative_limits(clean_figures):
    ax = scp.NDDataset([-100.0, -1.0]).plot_scatter(show=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ax = scp.NDDataset([-10.0, -2.0]).plot_scatter(ax=ax, yscale="log", show=False)

    assert not _nonpositive_ylim_warnings(caught)
    lower, upper = ax.get_ylim()
    assert 0 < lower < upper


def test_log_plot_preserves_autoscale_for_invalid_explicit_ylim(clean_figures):
    values = np.asarray([1e-5, 10.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ax = scp.NDDataset(values).plot_scatter(
            yscale="log", ylim=(0.0, 100.0), show=False
        )

    assert _nonpositive_ylim_warnings(caught)
    lower, upper = ax.get_ylim()
    assert 0 < lower < values.min()
    assert upper == pytest.approx(100.0)


def test_log_scatter_ignores_nonpositive_values_for_automatic_limits(clean_figures):
    values = np.array([-1.0, 0.0, 1e-5, 10.0])
    dataset = scp.NDDataset(values)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ax = dataset.plot_scatter(yscale="log", show=False)

    assert not _nonpositive_ylim_warnings(caught)
    lower, upper = ax.get_ylim()
    assert 0 < lower < 1e-5
    assert upper > 10.0


def test_log_scatter_preserves_explicit_ylim(clean_figures):
    dataset = scp.NDDataset([100.0, 1.0, 0.01, 1e-4, 1e-6])

    ax = dataset.plot_scatter(yscale="log", ylim=(1e-5, 1e2), show=False)

    assert ax.get_ylim() == pytest.approx((1e-5, 1e2))


@pytest.mark.parametrize(
    ("limit_kwargs", "expected_limits"),
    [
        ({}, None),
        ({"ylim": (0.1, 100.0)}, (0.1, 100.0)),
        ({"zlim": (0.1, 100.0)}, (0.1, 100.0)),
    ],
)
def test_log_plot_multiple_handles_nonpositive_overlay(
    limit_kwargs, expected_limits, clean_figures
):
    datasets = [scp.NDDataset([1.0, 10.0]), scp.NDDataset([-2.0, 0.0])]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ax = scp.plot_multiple(
            datasets, method="scatter", yscale="log", show=False, **limit_kwargs
        )

    assert not _nonpositive_ylim_warnings(caught)
    lower, upper = ax.get_ylim()
    assert lower > 0 and upper > lower
    if expected_limits is not None:
        assert (lower, upper) == pytest.approx(expected_limits)


def test_explicit_log_ylim_skips_automatic_padding_for_float64_max(clean_figures):
    dataset = scp.NDDataset([1e-3, 1e308])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ax = dataset.plot_scatter(yscale="log", ylim=(1e-4, 1e308), show=False)

    assert not any(
        "overflow encountered in power" in str(warning.message) for warning in caught
    )
    assert ax.get_ylim() == pytest.approx((1e-4, 1e308))


def test_linear_scatter_keeps_linear_padding(clean_figures):
    dataset = scp.NDDataset([1.0, 2.0, 3.0])

    ax = dataset.plot_scatter(show=False)

    assert ax.get_ylim() == pytest.approx((0.96, 3.04))


def test_log_scatter_without_positive_values_keeps_default_limits(clean_figures):
    dataset = scp.NDDataset([-2.0, 0.0, -1.0])

    ax = dataset.plot_scatter(yscale="log", show=False)

    lower, upper = ax.get_ylim()
    assert lower > 0
    assert upper > lower
