# ======================================================================================
# Copyright (c) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""
Scree plot composite function.

This module provides a standalone plot_scree function for visualizing
explained variance in principal component analysis.
"""

__all__ = ["plot_scree"]

import numpy as np

from spectrochempy.utils.mplutils import _finalize_plot
from spectrochempy.utils.mplutils import _setup_axes


def plot_scree(
    explained,
    cumulative=None,
    *,
    ax=None,
    clear=True,
    title="Scree plot",
    bar_color="tab:blue",
    line_color="tab:orange",
    show=True,
    output=None,
):
    """
    Plot a scree plot with explained variance bars and cumulative curve.

    Creates a scree plot showing individual explained variance as bars
    on the left y-axis and cumulative explained variance as a line on
    the right y-axis (twinx).

    Parameters
    ----------
    explained : array-like
        Explained variance values (as percentages) for each component.
    cumulative : array-like, optional
        Cumulative explained variance values (as percentages).
        If None, computed from ``np.cumsum(explained)``.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure is created.
    clear : bool, optional
        Whether to clear the axes before plotting. Default: True.
        Only used when ``ax`` is provided.
    title : str or None, optional
        Plot title. Default: "Scree plot".
        If None, no title is set.
    bar_color : color, optional
        Color for the bar plot. Default: "tab:blue".
    line_color : color, optional
        Color for the cumulative line. Default: "tab:orange".
    show : bool, optional
        Whether to display the figure. Default: True.
    output : str or `pathlib.Path`, optional
        File name where the completed scree plot is saved. Saving happens
        after the bars, the cumulative curve, and the secondary axis are drawn.

    Returns
    -------
    matplotlib.axes.Axes
        The primary axes (left y-axis with bars).

    Examples
    --------
    >>> import numpy as np
    >>> from spectrochempy import plot_scree
    >>> explained = np.array([40.0, 25.0, 15.0, 10.0, 5.0, 3.0, 2.0])
    >>> ax = plot_scree(explained, show=False)
    """
    explained = np.asarray(explained)
    cumulative = np.cumsum(explained) if cumulative is None else np.asarray(cumulative)

    n = len(explained)
    x = np.arange(1, n + 1)

    ax = _setup_axes(ax, clear=clear)

    ymax = max(explained) * 1.05
    xmax = n + 0.5
    if not clear and ax.has_data():
        ymax = max(ymax, ax.get_ylim()[1])
        xmax = max(xmax, ax.get_xlim()[1])
    ax.bar(x, explained, color=bar_color, align="center")
    ax.set_xlim(0.5, xmax)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("components")
    ax.set_ylabel("explained variance / %")

    ax2 = getattr(ax, "_scp_scree_cumulative_axes", None)
    if ax2 is None or ax2 not in ax.figure.axes:
        ax2 = ax.twinx()
        ax._scp_scree_cumulative_axes = ax2
    elif clear:
        ax2.clear()
        ax2.yaxis.set_label_position("right")
        ax2.yaxis.tick_right()
    ax2.plot(x, cumulative, color=line_color, marker="o", markersize=4)

    first_explained = explained[0]
    raw_min = first_explained - 2.0
    raw_min = max(0, raw_min)

    nice_min = 5 * int(raw_min / 5) if raw_min >= 10 else float(int(raw_min))

    if nice_min >= first_explained:
        if first_explained >= 10:
            nice_min -= 5
        else:
            nice_min -= 1

    if first_explained <= 5:
        nice_min = 0.0

    if not clear and len(ax2.lines) > 1:
        nice_min = min(nice_min, ax2.get_ylim()[0])

    ax2.set_ylim(nice_min, 100)
    ax2.set_ylabel("cumulative explained variance / %")

    if title is not None:
        ax.set_title(title)

    _finalize_plot(ax, show=show, output=output)

    return ax
