"""Tests for automatic ordinate limits on logarithmic 1D plots."""

import warnings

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
