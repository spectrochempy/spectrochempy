# ======================================================================================
# Copyright (c) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Tests for plot_scree composite function."""

import matplotlib
import numpy as np
import pytest

import spectrochempy as scp

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class TestPlotScree:
    """Tests for plot_scree composite function."""

    def test_plot_scree_basic(self):
        """Test basic plot_scree functionality."""
        from spectrochempy.plotting.composite.plotscree import plot_scree

        explained = np.array([40.0, 25.0, 15.0, 10.0, 5.0, 3.0, 2.0])

        ax = plot_scree(explained, show=False)

        assert ax is not None
        assert len(ax.figure.axes) == 2
        assert len(ax.containers) == 1
        assert len(ax.containers[0]) == len(explained)

        plt.close()

    def test_plot_scree_with_cumulative(self):
        """Test plot_scree with pre-computed cumulative."""
        from spectrochempy.plotting.composite.plotscree import plot_scree

        explained = np.array([40.0, 25.0, 15.0, 10.0, 5.0])
        cumulative = np.cumsum(explained)

        ax = plot_scree(explained, cumulative=cumulative, show=False)

        twin_axes = [child for child in ax.figure.axes if child != ax]
        assert len(twin_axes) == 1

        plt.close()

    def test_pca_plot_scree_wrapper(self):
        """Test PCA.plot_scree() wrapper."""
        import spectrochempy as scp
        from spectrochempy import NDDataset

        rng = np.random.RandomState(42)
        X = NDDataset(rng.randn(20, 8))
        pca = scp.PCA(n_components=5)
        pca.fit(X)

        ax = pca.plot_scree(show=False)

        assert ax is not None

        plt.close()

    def test_plot_scree_deterministic_limits(self):
        """Test that axis limits are deterministic."""
        from spectrochempy.plotting.composite.plotscree import plot_scree

        explained = np.array([30.0, 20.0, 15.0, 10.0])
        n = len(explained)

        ax = plot_scree(explained, show=False)

        xlim = ax.get_xlim()
        assert xlim[0] == pytest.approx(0.5)
        assert xlim[1] == pytest.approx(n + 0.5)

        ylim = ax.get_ylim()
        assert ylim[0] == pytest.approx(0.0)
        assert ylim[1] == pytest.approx(max(explained) * 1.05)

        right_ax = ax.figure.axes[1]
        right_ylim = right_ax.get_ylim()
        assert right_ylim[1] == 100
        assert right_ylim[0] < explained[0]
        assert right_ylim[0] >= 0

        plt.close()

    def test_plot_scree_custom_colors(self):
        """Test plot_scree with custom colors."""
        from spectrochempy.plotting.composite.plotscree import plot_scree

        explained = np.array([40.0, 25.0, 15.0])

        ax = plot_scree(explained, show=False, bar_color="red", line_color="green")

        bars = ax.containers[0]
        assert bars[0].get_facecolor()[:3] == pytest.approx((1.0, 0.0, 0.0))

        plt.close()

    def test_plot_scree_with_ax(self):
        """Test plot_scree with provided axes."""
        from spectrochempy.plotting.composite.plotscree import plot_scree

        explained = np.array([40.0, 25.0, 15.0])

        fig, ax = plt.subplots()
        result = plot_scree(explained, ax=ax, show=False)

        assert result is ax

        plt.close()

    def test_repeated_clear_reuses_cumulative_axis(self):
        ax = scp.plot_scree([60, 25, 15], show=False)
        cumulative = ax.figure.axes[1]

        for _ in range(3):
            result = scp.plot_scree([40, 35, 25], ax=ax, clear=True, show=False)
            assert result is ax
            assert ax.figure.axes == [ax, cumulative]
            assert len(cumulative.lines) == 1
            assert cumulative.yaxis.get_label_position() == "right"
            assert cumulative.yaxis.get_ticks_position() == "right"
            assert list(cumulative.lines[0].get_ydata()) == [40, 75, 100]
            assert len(ax.patches) == 3

    @pytest.mark.parametrize(
        "first,second",
        [
            ([60, 25, 15], [40, 35, 25]),
            ([40, 35, 25], [60, 25, 15]),
            ([50, 20, 10, 10, 5, 5], [70, 20, 10]),
            ([70, 20, 10], [50, 20, 10, 10, 5, 5]),
        ],
    )
    def test_overlay_preserves_both_cumulative_curves(self, first, second):
        ax = scp.plot_scree(first, show=False)
        cumulative = ax.figure.axes[1]
        original = cumulative.lines[0]

        _ = scp.plot_scree(second, ax=ax, clear=False, show=False)

        assert ax.figure.axes == [ax, cumulative]
        assert len(cumulative.lines) == 2
        assert cumulative.lines[0] is original
        assert list(cumulative.lines[0].get_ydata()) == list(np.cumsum(first))
        assert list(cumulative.lines[1].get_ydata()) == list(np.cumsum(second))
        assert cumulative.get_ylim()[0] < min(first[0], second[0])
        assert ax.get_ylim()[1] > max(first + second)
        assert ax.get_xlim()[1] > max(len(first), len(second))
        assert len(ax.patches) == len(first) + len(second)

    def test_removed_cumulative_axis_is_recreated(self):
        ax = scp.plot_scree([60, 25, 15], show=False)
        previous = ax.figure.axes[1]
        previous.remove()

        _ = scp.plot_scree([40, 35, 25], ax=ax, show=False)

        assert len(ax.figure.axes) == 2
        assert ax.figure.axes[1] is not previous
        assert list(ax.figure.axes[1].lines[0].get_ydata()) == [40, 75, 100]

    def test_neighboring_panel_and_foreign_twin_are_preserved(self):
        fig, (left, right) = plt.subplots(1, 2)
        neighbor = right.plot([1, 2], [3, 4])[0]
        foreign = left.twinx()
        unrelated = foreign.plot([1, 2], [8, 9])[0]
        _ = scp.plot_scree([60, 25, 15], ax=left, show=False)

        _ = scp.plot_scree([40, 35, 25], ax=left, clear=True, show=False)

        assert len(fig.axes) == 4
        assert right.lines[0] is neighbor
        assert foreign.lines[0] is unrelated
        assert list(unrelated.get_ydata()) == [8, 9]

    def test_plot_scree_no_title(self):
        """Test plot_scree with title=None."""
        from spectrochempy.plotting.composite.plotscree import plot_scree

        explained = np.array([40.0, 25.0, 15.0])

        ax = plot_scree(explained, title=None, show=False)

        assert ax.get_title() == ""

        plt.close()
