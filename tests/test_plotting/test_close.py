"""Explicit public figure closure without implicit pyplot targets."""

import subprocess
import sys

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

import spectrochempy as scp


@pytest.mark.parametrize("use_axes", [True, False])
def test_close_only_target_figure(use_axes):
    fig, axes = scp.subplots(1, 2)
    other, other_ax = scp.subplots()
    line = other_ax.plot([1, 2])[0]
    try:
        target = axes[0] if use_axes else fig
        assert scp.close(target) is None
        assert not plt.fignum_exists(fig.number)
        assert plt.gcf() is other
        assert other_ax.lines[0] is line
        assert len(fig.axes) == 2
        assert scp.close(target) is None
        assert plt.fignum_exists(other.number)
    finally:
        plt.close(fig)
        plt.close(other)


@pytest.mark.parametrize("target", [None, "all", "figure", 1, True, [], (), object()])
def test_invalid_target_preserves_figures(target):
    fig, ax = scp.subplots()
    try:
        with pytest.raises(TypeError, match="Axes or Figure"):
            scp.close(target)
        assert plt.fignum_exists(fig.number)
        assert plt.gcf() is fig
        assert fig.axes == [ax]
    finally:
        plt.close(fig)


def test_target_is_required():
    fig, _ = scp.subplots()
    try:
        with pytest.raises(TypeError):
            scp.close()
        assert plt.fignum_exists(fig.number)
    finally:
        plt.close(fig)


def test_axes_in_subfigure_close_whole_figure():
    fig, _ = scp.subplots()
    try:
        ax = fig.subfigures().subplots()
        scp.close(ax)
        assert not plt.fignum_exists(fig.number)
    finally:
        plt.close(fig)


def test_unmanaged_figure_does_not_close_current_figure():
    current, _ = scp.subplots()
    try:
        scp.close(Figure())
        assert plt.gcf() is current
    finally:
        plt.close(current)


def test_dataset_plot_return_can_be_closed():
    ax = scp.NDDataset([1.0, 3.0, 2.0]).plot(show=False)
    fig = ax.figure
    try:
        scp.close(ax)
        assert not plt.fignum_exists(fig.number)
    finally:
        plt.close(fig)


def test_public_lookup_keeps_matplotlib_lazy():
    code = """
import sys
import spectrochempy as scp
assert callable(scp.close)
assert 'matplotlib' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
