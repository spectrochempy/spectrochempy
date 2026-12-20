## ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""
Module containing 1D plotting functions.

This module consumes normalized plotting methods/kwargs and focuses on artist
creation plus 1D axis policy. Backend dispatch and final display ownership live
above this layer.
"""

__all__ = [
    "plot_1D",
    "plot_pen",
    "plot_scatter",
    "plot_bar",
    "plot_multiple",
    "plot_scatter_pen",
]

__dataset_methods__ = __all__

import numpy as np

from spectrochempy.application.preferences import preferences
from spectrochempy.core.dataset.coord import Coord
from spectrochempy.plotting._kwargs import normalize_plot_kwargs
from spectrochempy.plotting._kwargs import normalize_style_argument
from spectrochempy.plotting._methods import validate_method_for_target_dimension
from spectrochempy.plotting._style import resolve_line_style
from spectrochempy.plotting.dispatcher import plot_dataset as _plot_dataset
from spectrochempy.utils._plot_warnings import _suppress_plot_warning_context
from spectrochempy.utils.mplutils import _add_secondary_x
from spectrochempy.utils.mplutils import make_label
from spectrochempy.utils.typeutils import is_sequence


def _plot_histogram(
    dataset,
    *,
    bins=10,
    density=False,
    range=None,
    histtype="bar",
    orientation="vertical",
    ax=None,
    clear=True,
    figsize=None,
    dpi=None,
    xlabel=None,
    ylabel=None,
    title=None,
    xlim=None,
    ylim=None,
    **kwargs,
):
    values = np.asarray([] if dataset.data is None else dataset.data)
    if np.iscomplexobj(values):
        raise ValueError(
            "Histograms require real values. Select dataset.real or dataset.imag."
        )

    valid = np.isfinite(values) & ~np.asarray(dataset.mask, dtype=bool)
    weights = kwargs.pop("weights", None)
    if weights is not None:
        weights = np.asarray(weights)
        if weights.shape != values.shape:
            raise ValueError(
                "Histogram weights must have the same shape as the dataset."
            )
        weights = weights[valid]
    values = values[valid]
    edges = np.histogram_bin_edges(values, bins=bins, range=range, weights=weights)
    if edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("Histogram bin edges must be strictly increasing.")
    if density:
        in_range = (values >= edges[0]) & (values <= edges[-1])
        total = in_range.sum() if weights is None else weights[in_range].sum()
        if not np.isfinite(total) or total == 0:
            raise ValueError(
                "A histogram density requires nonzero finite mass in the bins."
            )

    _, figure, axes = dataset._figure_setup(
        ax=ax, clear=clear, figsize=figsize, dpi=dpi
    )
    ax = axes.get("main")
    if ax is None:
        ax = figure.gca()
    ax.hist(
        values,
        bins=edges,
        density=density,
        histtype=histtype,
        orientation=orientation,
        weights=weights,
        **kwargs,
    )

    values_label = make_label(dataset, "Values")
    frequency_label = "Count"
    if density:
        units = dataset.units
        density_units = units**-1 if units is not None else None
        frequency_label = make_label(
            Coord(title="Probability density", units=density_units)
        )
    if orientation == "horizontal":
        values_label, frequency_label = frequency_label, values_label
    ax.set(
        xlabel=values_label if xlabel is None else xlabel,
        ylabel=frequency_label if ylabel is None else ylabel,
    )
    if title is not None:
        ax.set_title(title)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    return ax


def _use_finite_log_locators(ax):
    """Avoid passing non-finite log ticks to Matplotlib formatters."""
    from spectrochempy.plotting._log_locator import FiniteLogLocator
    from spectrochempy.plotting._log_locator import FiniteMinorLogLocator

    ax.yaxis.set_major_locator(FiniteLogLocator())
    ax.yaxis.set_minor_locator(FiniteMinorLogLocator(subs=np.arange(2.0, 10.0)))


def _automatic_log_limits(data):
    values = np.ma.asarray(data).compressed()
    values = values[np.isfinite(values) & (values > 0)]
    if not values.size:
        return None

    float_limits = np.finfo(float)
    smallest_positive = float_limits.smallest_subnormal
    log_limits = np.log10([values.min(), values.max()])
    padding = min(np.ptp(log_limits) / 50.0, 0.02)
    if padding == 0:
        padding = 0.02
    log_limits[0] = max(log_limits[0] - padding, np.log10(smallest_positive))
    log_limits[1] = min(log_limits[1] + padding, np.log10(float_limits.max))
    with np.errstate(over="ignore", under="ignore"):
        limits = np.power(10.0, log_limits)
    limits = np.clip(limits, smallest_positive, float_limits.max)
    limits[0] = min(limits[0], values.min())
    limits[1] = max(limits[1], values.max())
    if limits[0] == limits[1]:
        if limits[1] < float_limits.max:
            limits[1] = limits[1] * 2.0
        else:
            limits[0] = limits[0] / 2.0
    return limits


def _positive_log_plot_data(ax, data=None):
    values = []
    if data is not None:
        values.append(np.ma.asarray(data).compressed())
    for shared_ax in ax.get_shared_y_axes().get_siblings(ax):
        data_min = shared_ax.dataLim.minposy
        data_max = shared_ax.dataLim.ymax
        if np.isfinite(data_min) and data_min > 0:
            values.append(np.asarray([data_min]))
        if np.isfinite(data_max) and data_max > 0:
            values.append(np.asarray([data_max]))
    return np.concatenate(values) if values else np.asarray([])


def _positive_finite_limits(limits):
    try:
        values = np.asarray(limits, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return False
    return values.size == 2 and np.all(np.isfinite(values)) and np.all(values > 0)


def _merge_log_limits(limits, previous_limits, ax):
    if limits is None:
        limits = list(previous_limits or ax.get_ylim())
        if not _positive_finite_limits(limits):
            return [1.0, 10.0]
        return limits

    if previous_limits is not None:
        previous = np.asarray(previous_limits, dtype=float)
        if previous.size == 2:
            if np.isfinite(previous[0]) and previous[0] > 0:
                limits[0] = min(limits[0], previous[0])
            if np.isfinite(previous[1]) and previous[1] > 0:
                limits[1] = max(limits[1], previous[1])
    return limits


# --------------------------------------------------------------------------------------
# plot_1D
# --------------------------------------------------------------------------------------


def plot_1D(dataset, method=None, **kwargs):
    """
    Plot of one-dimensional data.

    Parameters
    ----------
    dataset : :class:`~spectrochempy.core.dataset.nddataset.NDDataset`
        Source of data to plot.
    method : str, optional, default: auto-detected from data dimensionality
        Name of plotting method to use. If None, method is chosen based on data
        dimensionality.

        Available 1D plotting methods include:

        - ``hist``: histogram of all unmasked finite dataset values.
        - ``pen``: solid line plot
        - ``bar``: bar graph
        - ``scatter``: scatter plot
        - ``scatter+pen``: scatter plot with solid line


    kwargs : keyword arguments, optional
        Additional matplotlib / plotting keyword arguments.

    Other Parameters
    ----------------
    ax : Axe, optional
        Axe where to plot. If not specified, create a new one.
    clear : bool, optional, default: True
        If false, hold the current figure and ax until a new plot is performed.
    color or c : color, optional, default: auto
        color of the line.
    commands : str,
        matplotlib commands to be executed.
    data_only : bool, optional, default: False
        Only the plot is done. No addition of axes or label specifications.
    dpi : int, optional
        the number of pixel per inches.
    figsize : tuple, optional, default is (3.4, 1.7)
        figure size.
    fontsize : int, optional
        The font size in pixels, default is 10 (or read from preferences).
    imag : bool, optional, default: False
        Show imaginary component for complex data. By default the real component is
        displayed.
    linestyle or ls : str, optional, default: auto
        line style definition.
    linewidth or lw : float, optional, default: auto
        line width.
    marker, m: str, optional, default: auto
        marker type for scatter plot. If marker != "" then the scatter type of plot is chosen automatically.
    markeredgecolor or mec: color, optional
    markeredgewidth or mew: float, optional
    markerfacecolor or mfc: color, optional
    markersize or ms: float, optional
    markevery: None or int
    modellinestyle or modls : str
        line style of the model.
    offset : float
        offset of the model individual lines.
    output : str or `pathlib.Path`, optional
        Not handled by this low-level renderer, which only draws. Use
        ``dataset.plot(output=...)`` to write the completed figure, or
        ``plot_multiple()`` and ``multiplot()`` for overlays and grids.
    plot_model : Bool,
        plot model data if available.
    plottitle: bool, optional, default: False
        Use the name of the dataset as title. Works only if title is not defined
    reverse : bool or None [optional, default=None/False
        In principle, coordinates run from left to right,
        except for wavenumbers
        (e.g., FTIR spectra) or ppm (e.g., NMR), that spectrochempy
        will try to guess. But if reverse is set, then this is the
        setting which will be taken into account.
    show_complex : bool, optional, default: False
        Show both real and imaginary component for complex data.
        By default only the real component is displayed.
    show : bool, optional, default: True
        Whether SpectroChemPy should perform its explicit display step after
        plotting. In notebook environments, figures may still render inline
        without this explicit call.
    show_mask: bool, optional
        Should we display the mask using colored area.
    show_z : bool, optional, default: True
        should we show the vertical axis.
    show_zero : bool, optional
        show the zero basis.
    style : str, optional, default: scp.preferences.style (scpy)
        Matplotlib stylesheet (use available_style to get a list of available
        styles for plotting.
    title : str
        Title of the plot (or subplot) axe.
    twinx : :class:`~matplotlib.axes.Axes`, optional, default: None
        If this is not None, then a twin axes will be created with a
        common x dimension.
    uselabel_x: bool, optional
        use x coordinate label as x tick labels
    vshift : float, optional
        vertically shift the line from its baseline.
    xlim : tuple, optional
        limit on the horizontal axis.
    xlabel : str, optional
        label on the horizontal axis.
    x_reverse : bool, optional, default: False
        reverse the x axis. Equivalent to reverse.
    ylabel or zlabel : str, optional
        label on the vertical axis.
    ylim or zlim : tuple, optional
        limit on the vertical axis.

    Returns
    -------
    Matplolib Axes or None
        The matplotlib axes containing the plot if successful, None otherwise.

    See Also
    --------
    plot
    plot_1D
    plot_pen
    plot_scatter
    plot_bar
    plot_scatter_pen
    plot_multiple
    multiplot

    """
    from spectrochempy.plotting.plot_setup import lazy_ensure_mpl_config

    lazy_ensure_mpl_config()

    import matplotlib.backend_bases  # noqa: F401
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.ticker import ScalarFormatter

    # Get preferences
    # ----------------------------------------------------------------------------------
    prefs = preferences
    kwargs = normalize_plot_kwargs(kwargs)

    # Resolve plotting style(s) locally (no global rcParams / no prefs.style mutation)
    style = normalize_style_argument(
        kwargs.pop("style", None),
        default=getattr(prefs, "style", None) or ["scpy"],
    )

    # Build font rc overrides from prefs (L1 helper - no mutation)
    from spectrochempy.plotting._style import build_font_rc_overrides

    font_overrides = build_font_rc_overrides(prefs)

    # Build LaTeX font overrides (for mathtext rendering)
    latex_overrides = prefs.set_latex_font(prefs.font.family)

    # Merge overrides: latex_overrides first, then font_overrides (font wins)
    merged_overrides = {}
    merged_overrides.update(latex_overrides)
    merged_overrides.update(font_overrides)

    # Apply styles and font overrides within context for entire plotting operation
    with plt.style.context(style), matplotlib.rc_context(merged_overrides):
        if method == "hist":
            kwargs.pop("pen", None)
            secondary_x = kwargs.pop("secondary_x", None)
            ax = _plot_histogram(dataset, **kwargs)
            return _add_secondary_x(ax, secondary_x)

        # Redirections ?
        # ------------------------------------------------------------------------
        # should we redirect the plotting to another method
        if dataset._squeeze_ndim > 1:
            if method is None:
                return dataset.plot_2D(**kwargs)
            method = validate_method_for_target_dimension(
                method,
                target="2d+",
                source="plot_1D() with non-1D data",
            )
            return dataset.plot_2D(method=method, **kwargs)

        # often we do need to plot only data
        # when plotting on top of a previous plot
        # data_only = kwargs.get("data_only", False)

        # Get the data to plot
        # ---------------------------------------------------------------
        new = dataset  # .copy()
        if new.size > 1:
            # don't apply to array of size one to preserve the x coordinate!!!!
            new = new.squeeze()

        # is that a plot with twin axis
        is_twinx = kwargs.get("twinx") is not None

        # if dataset is complex it is possible to overlap
        # with the imaginary component
        show_complex = kwargs.pop("show_complex", False)

        if kwargs.pop("scatter", False) and "scatter" not in (method or ""):
            method = "scatter"

        # Resolve line/marker styles using centralized L1 function
        style_kwargs = resolve_line_style(
            dataset=new,
            geometry="line",
            kwargs=kwargs,
            prefs=prefs,
            method=method,
        )

        color = style_kwargs["color"]
        lw = style_kwargs["linewidth"]
        ls = style_kwargs["linestyle"]
        marker = style_kwargs["marker"]
        markersize = style_kwargs["markersize"]
        markerfacecolor = style_kwargs["markerfacecolor"]
        markeredgecolor = style_kwargs["markeredgecolor"]
        alpha = style_kwargs["alpha"]
        markeredgewidth = kwargs.get("markeredgewidth", 1.0)

        markevery = kwargs.get("markevery", kwargs.get("me", 1))

        # Figure setup
        # ------------------------------------------------------------------------
        method, fig, ndaxes = new._figure_setup(
            ndim=1,
            method=method,
            style=style,
            **kwargs,
        )

        pen = "pen" in (method or "") or kwargs.pop("pen", False)
        scatter = "scatter" in method or marker != "auto"
        bar = "bar" in method

        # Use the axes mapping from _figure_setup(). The fallback only covers
        # defensive recovery if a future change returns an incomplete mapping.
        if "main" in ndaxes:
            ax = ndaxes["main"]
        else:
            if fig.get_axes():
                ax = fig.get_axes()[0]
                ax.name = "main"
            else:
                ax = fig.add_subplot(1, 1, 1)
                ax.name = "main"

        previous_zlim = list(ax.get_ylim()) if not ax.get_autoscaley_on() else None

        # Other ax properties that can be passed as arguments
        # ------------------------------------------------------------------------
        number_x_labels = kwargs.get("n_x_labels", prefs.number_of_x_labels)
        number_y_labels = kwargs.get("n_y_labels", prefs.number_of_y_labels)
        ax.xaxis.set_major_locator(MaxNLocator(number_x_labels))
        ax.yaxis.set_major_locator(MaxNLocator(number_y_labels))
        ax.xaxis.set_ticks_position("bottom")
        if not is_twinx:
            # do not move these label for twin axes!
            ax.yaxis.set_ticks_position("left")

        # the next lines are to avoid multipliers in axis scale
        formatter = ScalarFormatter(useOffset=False)
        ax.xaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_formatter(formatter)

        xscale = kwargs.get("xscale", "linear")
        yscale = kwargs.get("yscale", "linear")

        ax.set_xscale(xscale)

        grid = kwargs.get("grid", prefs.axes_grid)
        ax.grid(grid)

        # ----------------------------------------------------------------------------------
        # plot the dataset
        # ----------------------------------------------------------------------------------
        # abscissa axis
        # the actual dimension name is the first in the new.dims list
        dimx = new.dims[-1]
        x = getattr(new, dimx)
        if x is not None and x._implements("CoordSet"):
            # if several coords, take the default ones:
            x = x.default
        xsize = new.size
        show_x_points = False
        if x is not None and hasattr(x, "show_datapoints"):
            show_x_points = x.show_datapoints
        if show_x_points:
            # remove data and units for display
            x = Coord.arange(xsize)

        if x is not None and (not x.is_empty or x.is_labeled):
            xdata = x.data
            # discrete_data = False
            if not np.any(xdata) and x.is_labeled:
                # discrete_data = True
                # take into account the fact that sometimes axis
                # have just labels
                xdata = range(1, len(x.labels) + 1)
        else:
            xdata = range(xsize)

        # take into account the fact that sometimes axis have just labels
        if xdata is None:
            xdata = range(xsize)

        # ordinates (by default we plot real component of the data)
        if not kwargs.pop("imag", False) or kwargs.get("show_complex", False):
            z = new.real
            zdata = z.masked_data
        else:
            z = new.imag
            zdata = z.masked_data

        # plot_lines
        # ------------------------------------------------------------------------
        label = kwargs.get("label")

        # Determine effective linestyle
        if scatter and not pen:
            effective_linestyle = "None"
        elif pen:
            effective_linestyle = (
                "-" if isinstance(ls, str) and ls.upper() == "AUTO" else ls
            )
        else:
            effective_linestyle = "None"

        # Determine effective marker
        effective_marker = (
            None if isinstance(marker, str) and marker.upper() == "AUTO" else marker
        )

        if bar:
            # bar only
            line = ax.bar(
                xdata,
                zdata.squeeze(),
                edgecolor="k",
                color=None
                if isinstance(color, str) and color.upper() == "AUTO"
                else color,
                align="center",
                label=label,
                width=kwargs.get("width", 0.1),
                alpha=alpha,
            )
        else:
            # Unified Line2D path for pen, scatter, and scatter_pen
            (line,) = ax.plot(
                xdata,
                zdata.T,
                linestyle=effective_linestyle,
                marker=effective_marker,
                markersize=markersize,
                markeredgewidth=markeredgewidth,
                markerfacecolor=markerfacecolor,
                markeredgecolor=markeredgecolor,
                markevery=markevery,
                label=label,
                alpha=alpha,
            )

            # Set color and linewidth if not auto
            if not (isinstance(color, str) and color.upper() == "AUTO"):
                line.set_color(color)
            if not (isinstance(lw, str) and lw.upper() == "AUTO"):
                line.set_linewidth(lw)

        if show_complex and pen:
            # add the imaginary component for pen only plot
            zimagdata = new.imag.masked_data
            ax.plot(xdata, zimagdata.T, ls="--")

        if kwargs.get("plot_model", False):
            import warnings

            warnings.warn(
                "NDDataset.modeldata has been removed. "
                "Fit/model results should be represented as explicit NDDataset objects.",
                FutureWarning,
                stacklevel=4,
            )

        data_only = kwargs.get("data_only", False)
        explicit_zlim = kwargs.get("zlim")
        if explicit_zlim is None:
            explicit_zlim = kwargs.get("ylim")
        if explicit_zlim is not None:
            explicit_zlim = list(explicit_zlim)

        # Defer autoscaling for log plots with computable limits. The limits
        # below use the plotted data and prevent Matplotlib's locator from
        # expanding float64 extrema to an infinite decade.
        if yscale == "log" and (
            explicit_zlim is None or _positive_finite_limits(explicit_zlim)
        ):
            ax.set_autoscaley_on(False)

        # Set the ordinate scale after adding data so positive points can
        # establish a valid logarithmic domain on axes that held negatives.
        ax.set_yscale(yscale)
        if yscale == "log":
            _use_finite_log_locators(ax)

        # ----------------------------------------------------------------------------------
        # axis
        # ----------------------------------------------------------------------------------
        # axis
        # ----------------------------------------------------------------------------------
        if len(xdata) > 1:
            # abscissa limits?
            xl = [xdata[0], xdata[-1]]
            xl.sort()

            if bar or len(xdata) < number_x_labels + 1:
                # extend the axis so that the labels are not too close to limits
                inc = (xdata[1] - xdata[0]) * 0.5
                xl = [xl[0] - inc, xl[1] + inc]

            # ordinates limits?
            if explicit_zlim is not None:
                zl = list(explicit_zlim)
            elif yscale == "log":
                if data_only and _positive_finite_limits(previous_zlim):
                    zl = list(previous_zlim)
                else:
                    zl = _merge_log_limits(
                        _automatic_log_limits(
                            _positive_log_plot_data(ax, z.masked_data)
                        ),
                        previous_zlim,
                        ax,
                    )
            else:
                amp = np.ma.ptp(z.masked_data) / 50.0
                zl = [
                    np.ma.min(z.masked_data) - amp,
                    np.ma.max(z.masked_data) + amp,
                ]

            # check if some data are not already present on the graph
            # and take care of their limits
            multiplelines = 2 if kwargs.get("show_zero", False) else 1
            if len(ax.lines) > multiplelines and not show_complex:
                # get the previous xlim and zlim
                xlim = list(ax.get_xlim())
                xl[-1] = max(xlim[-1], xl[-1])
                xl[0] = min(xlim[0], xl[0])

                zlim = list(ax.get_ylim())
                if yscale != "log":
                    zl[-1] = max(zlim[-1], zl[-1])
                    zl[0] = min(zlim[0], zl[0])

        if len(xdata) == 1:
            if explicit_zlim is not None:
                zl = list(explicit_zlim)
            elif yscale == "log":
                if data_only and _positive_finite_limits(previous_zlim):
                    zl = list(previous_zlim)
                else:
                    zl = _merge_log_limits(
                        _automatic_log_limits(
                            _positive_log_plot_data(ax, z.masked_data)
                        ),
                        previous_zlim,
                        ax,
                    )
            else:
                zl = list(ax.get_ylim())

            multiplelines = 2 if kwargs.get("show_zero", False) else 1
            if len(ax.lines) > multiplelines and not show_complex and yscale != "log":
                existing_zlim = ax.get_ylim()
                zl[0] = min(existing_zlim[0], zl[0])
                zl[1] = max(existing_zlim[1], zl[1])

        if data_only or len(xdata) == 1:
            xl = ax.get_xlim()

        xlim = list(kwargs.get("xlim", xl))  # we read the argument xlim
        # that should have the priority
        xlim.sort()

        # reversed axis?
        if kwargs.get("x_reverse", kwargs.get("reverse", x.reversed if x else False)):
            xlim.reverse()

        if data_only and yscale != "log":
            zl = ax.get_ylim()

        zlim = list(explicit_zlim if explicit_zlim is not None else zl)
        # we read the argument zlim or ylim
        # which have the priority
        zlim.sort()

        # Set X first: callbacks triggered by a changed X extent may adjust Y.
        # Applying the requested Y extent afterward preserves its priority.
        if not is_twinx:
            # when twin axes, we keep the setting of the first ax plotted
            ax.set_xlim(xlim)
        else:
            ax.tick_params("y", colors=color)

        # set the limits
        ax.set_ylim(zlim)

        if data_only:
            # if data only (we will not set axes and labels
            # it was probably done already in a previous plot
            return _add_secondary_x(ax, kwargs.get("secondary_x"))

        # ------------------------------------------------------------------------
        # labels
        # ------------------------------------------------------------------------
        # x label

        xlabel = kwargs.get("xlabel")
        if show_x_points:
            xlabel = "data points"
        if not xlabel:
            xlabel = make_label(x, new.dims[-1])
        ax.set_xlabel(xlabel)

        # x tick labels

        uselabel = kwargs.get("uselabel", False)
        if x and x.is_labeled and (uselabel or not np.any(x.data)):
            if x.data is not None:
                xt = ax.get_xticks()
                ticklabels = x.labels[x._loc2index(xt), 0]
                ax.set_xticks(ax.get_xticks(), labels=ticklabels, rotation=90.0)
            else:
                ax.set_xticks(xdata)
                ax.set_xticklabels(x.labels)

        # z label

        zlabel = kwargs.get("zlabel", kwargs.get("ylabel"))
        if not zlabel:
            zlabel = make_label(new, "z")

        # ax.set_ylabel(zlabel)

        # do we display the ordinate axis?
        if kwargs.get("show_z", True) and not is_twinx:
            ax.set_ylabel(zlabel)
        elif kwargs.get("show_z", True) and is_twinx:
            ax.set_ylabel(zlabel, color=color)
        else:
            ax.set_yticks([])

        # do we display the zero line
        if kwargs.get("show_zero", False):
            ax.haxlines(label="zero_line")

        # display a title
        # ------------------------------------------------------------------------
        title = kwargs.get("title")
        if title:
            ax.set_title(title)
        elif kwargs.get("plottitle", False):
            ax.set_title(new.name)

        # masks
        if kwargs.get("show_mask", False):
            from matplotlib.collections import PolyCollection

            mask = np.asarray(new.mask, dtype=bool)
            if mask.ndim == 1:
                xvalues = np.asarray(ax.convert_xunits(xdata))
                indices = np.flatnonzero(mask & np.isfinite(xvalues))
                runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
                polygons = []
                for run in runs:
                    # fill_between only fills intervals whose two endpoints
                    # are masked; isolated masked points have no area.
                    if run.size < 2:
                        continue
                    xrun = xvalues[run]
                    polygons.append(
                        np.column_stack(
                            (
                                np.concatenate((xrun, xrun[::-1])),
                                np.concatenate((np.zeros(run.size), np.ones(run.size))),
                            )
                        )
                    )
                if polygons:
                    shading = PolyCollection(
                        polygons,
                        facecolor="#FFEEEE",
                        edgecolor="none",
                        alpha=0.3,
                        transform=ax.get_xaxis_transform(),
                    )
                    ax.add_collection(shading, autolim=False)

        return _add_secondary_x(ax, kwargs.get("secondary_x"))


def plot_scatter(dataset, **kwargs):
    """
    Plot a 1D dataset with marker-based scatter rendering.

    This is equivalent to ``dataset.plot(method="scatter", ...)``. Use it when
    the visual intent should be explicit in the code. The compatibility flag
    ``scatter=True`` is still accepted by ``plot()`` for existing user code.

    Parameters
    ----------
    dataset : :class:~spectrochempy.ddataset.nddataset.NDDataset
        Source of data to plot.

    **kwargs
        Additional matplotlib / plotting keyword arguments.

    Other Parameters
    ----------------
    ax : Axe, optional
        Axe where to plot. If not specified, create a new one.
    clear : bool, optional, default: True
        If false, hold the current figure and ax until a new plot is performed.
    color or c : color, optional, default: auto
        color of the line.
    commands : str,
        matplotlib commands to be executed.
    data_only : bool, optional, default: False
        Only the plot is done. No addition of axes or label specifications.
    dpi : int, optional
        the number of pixel per inches.
    figsize : tuple, optional, default is (3.4, 1.7)
        figure size.
    fontsize : int, optional
        The font size in pixels, default is 10 (or read from preferences).
    imag : bool, optional, default: False
        Show imaginary component for complex data. By default the real component is
        displayed.
    linestyle or ls : str, optional, default: auto
        line style definition.
    linewidth or lw : float, optional, default: auto
        line width.
    marker, m: str, optional, default: auto
        marker type for scatter plot. If marker != "" then the scatter type of plot is chosen automatically.
    markeredgecolor or mec: color, optional
    markeredgewidth or mew: float, optional
    markerfacecolor or mfc: color, optional
    markersize or ms: float, optional
    markevery: None or int
    modellinestyle or modls : str
        line style of the model.
    offset : float
        offset of the model individual lines.
    output : str or `pathlib.Path`, optional
        Destination file for the completed figure. Saving and display use the
        same lifecycle as ``dataset.plot(method=...)``.
    plot_model : Bool,
        plot model data if available.
    plottitle: bool, optional, default: False
        Use the name of the dataset as title. Works only if title is not defined
    reverse : bool or None [optional, default=None/False
        In principle, coordinates run from left to right,
        except for wavenumbers
        (e.g., FTIR spectra) or ppm (e.g., NMR), that spectrochempy
        will try to guess. But if reverse is set, then this is the
        setting which will be taken into account.
    show_complex : bool, optional, default: False
        Show both real and imaginary component for complex data.
        By default only the real component is displayed.
    show_mask: bool, optional
        Should we display the mask using colored area.
    show_z : bool, optional, default: True
        should we show the vertical axis.
    show_zero : bool, optional
        show the zero basis.
    style : str, optional, default: scp.preferences.style (scpy)
        Matplotlib stylesheet (use available_style to get a list of available
        styles for plotting.
    title : str
        Title of the plot (or subplot) axe.
    twinx : :class:`~matplotlib.axes.Axes`, optional, default: None
        If this is not None, then a twin axes will be created with a
        common x dimension.
    uselabel_x: bool, optional
        use x coordinate label as x tick labels
    vshift : float, optional
        vertically shift the line from its baseline.
    xlim : tuple, optional
        limit on the horizontal axis.
    xlabel : str, optional
        label on the horizontal axis.
    x_reverse : bool, optional, default: False
        reverse the x axis. Equivalent to reverse.
    ylabel or zlabel : str, optional
        label on the vertical axis.
    ylim or zlim : tuple, optional
        limit on the vertical axis.

    Returns
    -------
    matplotlib.axes.Axes
        The matplotlib axes containing the scatter plot.

    See Also
    --------
    plot
    plot_1D
    plot_pen
    plot_bar
    plot_scatter_pen
    plot_multiple
    multiplot
    """
    return _plot_dataset(dataset, method="scatter", **kwargs)


def plot_pen(dataset, **kwargs):
    """
    Plot a 1D dataset with line rendering.

    This is equivalent to ``dataset.plot(method="pen", ...)`` and is the
    default geometry for ordinary 1D dataset plotting.

    Parameters
    ----------
    dataset : :class:~spectrochempy.ddataset.nddataset.NDDataset
        Source of data to plot.

    **kwargs
        Additional matplotlib / plotting keyword arguments.

    Other Parameters
    ----------------
    ax : Axe, optional
        Axe where to plot. If not specified, create a new one.
    clear : bool, optional, default: True
        If false, hold the current figure and ax until a new plot is performed.
    color or c : color, optional, default: auto
        color of the line.
    commands : str,
        matplotlib commands to be executed.
    data_only : bool, optional, default: False
        Only the plot is done. No addition of axes or label specifications.
    dpi : int, optional
        the number of pixel per inches.
    figsize : tuple, optional, default is (3.4, 1.7)
        figure size.
    fontsize : int, optional
        The font size in pixels, default is 10 (or read from preferences).
    imag : bool, optional, default: False
        Show imaginary component for complex data. By default the real component is
        displayed.
    linestyle or ls : str, optional, default: auto
        line style definition.
    linewidth or lw : float, optional, default: auto
        line width.
    marker, m: str, optional, default: auto
        marker type for scatter plot. If marker != "" then the scatter type of plot is chosen automatically.
    markeredgecolor or mec: color, optional
    markeredgewidth or mew: float, optional
    markerfacecolor or mfc: color, optional
    markersize or ms: float, optional
    markevery: None or int
    modellinestyle or modls : str
        line style of the model.
    offset : float
        offset of the model individual lines.
    output : str or `pathlib.Path`, optional
        Destination file for the completed figure. Saving and display use the
        same lifecycle as ``dataset.plot(method=...)``.
    plot_model : Bool,
        plot model data if available.
    plottitle: bool, optional, default: False
        Use the name of the dataset as title. Works only if title is not defined
    reverse : bool or None [optional, default=None/False
        In principle, coordinates run from left to right,
        except for wavenumbers
        (e.g., FTIR spectra) or ppm (e.g., NMR), that spectrochempy
        will try to guess. But if reverse is set, then this is the
        setting which will be taken into account.
    show_complex : bool, optional, default: False
        Show both real and imaginary component for complex data.
        By default only the real component is displayed.
    show_mask: bool, optional
        Should we display the mask using colored area.
    show_z : bool, optional, default: True
        should we show the vertical axis.
    show_zero : bool, optional
        show the zero basis.
    style : str, optional, default: scp.preferences.style (scpy)
        Matplotlib stylesheet (use available_style to get a list of available
        styles for plotting.
    title : str
        Title of the plot (or subplot) axe.
    twinx : :class:`~matplotlib.axes.Axes`, optional, default: None
        If this is not None, then a twin axes will be created with a
        common x dimension.
    uselabel_x: bool, optional
        use x coordinate label as x tick labels
    vshift : float, optional
        vertically shift the line from its baseline.
    xlim : tuple, optional
        limit on the horizontal axis.
    xlabel : str, optional
        label on the horizontal axis.
    x_reverse : bool, optional, default: False
        reverse the x axis. Equivalent to reverse.
    ylabel or zlabel : str, optional
        label on the vertical axis.
    ylim or zlim : tuple, optional
        limit on the vertical axis.

    Returns
    -------
    matplotlib.axes.Axes
        The matplotlib axes containing the line plot.

    See Also
    --------
    plot
    plot_1D
    plot_scatter
    plot_bar
    plot_scatter_pen
    plot_multiple
    multiplot
    """
    return _plot_dataset(dataset, method="pen", **kwargs)


def plot_scatter_pen(dataset, **kwargs):
    """
    Plot a 1D dataset with solid pen by default.

    Alias of plot (with `method` argument set to `scatter_pen` .

    Parameters
    ----------
    dataset : :class:~spectrochempy.ddataset.nddataset.NDDataset
        Source of data to plot.

    **kwargs
        Additional matplotlib / plotting keyword arguments.

    Other Parameters
    ----------------
    ax : Axe, optional
        Axe where to plot. If not specified, create a new one.
    clear : bool, optional, default: True
        If false, hold the current figure and ax until a new plot is performed.
    color or c : color, optional, default: auto
        color of the line.
    commands : str,
        matplotlib commands to be executed.
    data_only : bool, optional, default: False
        Only the plot is done. No addition of axes or label specifications.
    dpi : int, optional
        the number of pixel per inches.
    figsize : tuple, optional, default is (3.4, 1.7)
        figure size.
    fontsize : int, optional
        The font size in pixels, default is 10 (or read from preferences).
    imag : bool, optional, default: False
        Show imaginary component for complex data. By default the real component is
        displayed.
    linestyle or ls : str, optional, default: auto
        line style definition.
    linewidth or lw : float, optional, default: auto
        line width.
    marker, m: str, optional, default: auto
        marker type for scatter plot. If marker != "" then the scatter type of plot is chosen automatically.
    markeredgecolor or mec: color, optional
    markeredgewidth or mew: float, optional
    markerfacecolor or mfc: color, optional
    markersize or ms: float, optional
    markevery: None or int
    modellinestyle or modls : str
        line style of the model.
    offset : float
        offset of the model individual lines.
    output : str or `pathlib.Path`, optional
        Destination file for the completed figure. Saving and display use the
        same lifecycle as ``dataset.plot(method=...)``.
    plot_model : Bool,
        plot model data if available.
    plottitle: bool, optional, default: False
        Use the name of the dataset as title. Works only if title is not defined
    reverse : bool or None [optional, default=None/False
        In principle, coordinates run from left to right,
        except for wavenumbers
        (e.g., FTIR spectra) or ppm (e.g., NMR), that spectrochempy
        will try to guess. But if reverse is set, then this is the
        setting which will be taken into account.
    show_complex : bool, optional, default: False
        Show both real and imaginary component for complex data.
        By default only the real component is displayed.
    show_mask: bool, optional
        Should we display the mask using colored area.
    show_z : bool, optional, default: True
        should we show the vertical axis.
    show_zero : bool, optional
        show the zero basis.
    style : str, optional, default: scp.preferences.style (scpy)
        Matplotlib stylesheet (use available_style to get a list of available
        styles for plotting.
    title : str
        Title of the plot (or subplot) axe.
    twinx : :class:`~matplotlib.axes.Axes`, optional, default: None
        If this is not None, then a twin axes will be created with a
        common x dimension.
    uselabel_x: bool, optional
        use x coordinate label as x tick labels
    vshift : float, optional
        vertically shift the line from its baseline.
    xlim : tuple, optional
        limit on the horizontal axis.
    xlabel : str, optional
        label on the horizontal axis.
    x_reverse : bool, optional, default: False
        reverse the x axis. Equivalent to reverse.
    ylabel or zlabel : str, optional
        label on the vertical axis.
    ylim or zlim : tuple, optional
        limit on the vertical axis.

    Returns
    -------
    Matplolib Axes or None
        The matplotlib axes containing the plot if successful, None otherwise.

    See Also
    --------
    plot
    plot_1D
    plot_pen
    plot_scatter
    plot_bar
    plot_multiple
    multiplot
    """
    return _plot_dataset(dataset, method="scatter_pen", **kwargs)


def plot_bar(dataset, **kwargs):
    """
    Plot a 1D dataset as a bar chart.

    This is equivalent to ``dataset.plot(method="bar", ...)``.

    Parameters
    ----------
    dataset : :class:~spectrochempy.ddataset.nddataset.NDDataset
        Source of data to plot.

    **kwargs
        Additional matplotlib / plotting keyword arguments.

    Other Parameters
    ----------------
    ax : Axe, optional
        Axe where to plot. If not specified, create a new one.
    clear : bool, optional, default: True
        If false, hold the current figure and ax until a new plot is performed.
    color or c : color, optional, default: auto
        color of the line.
    commands : str,
        matplotlib commands to be executed.
    data_only : bool, optional, default: False
        Only the plot is done. No addition of axes or label specifications.
    dpi : int, optional
        the number of pixel per inches.
    figsize : tuple, optional, default is (3.4, 1.7)
        figure size.
    fontsize : int, optional
        The font size in pixels, default is 10 (or read from preferences).
    imag : bool, optional, default: False
        Show imaginary component for complex data. By default the real component is
        displayed.
    linestyle or ls : str, optional, default: auto
        line style definition.
    linewidth or lw : float, optional, default: auto
        line width.
    marker, m: str, optional, default: auto
        marker type for scatter plot. If marker != "" then the scatter type of plot is chosen automatically.
    markeredgecolor or mec: color, optional
    markeredgewidth or mew: float, optional
    markerfacecolor or mfc: color, optional
    markersize or ms: float, optional
    markevery: None or int
    modellinestyle or modls : str
        line style of the model.
    offset : float
        offset of the model individual lines.
    output : str or `pathlib.Path`, optional
        Destination file for the completed figure. Saving and display use the
        same lifecycle as ``dataset.plot(method=...)``.
    plot_model : Bool,
        plot model data if available.
    plottitle: bool, optional, default: False
        Use the name of the dataset as title. Works only if title is not defined
    reverse : bool or None [optional, default=None/False
        In principle, coordinates run from left to right,
        except for wavenumbers
        (e.g., FTIR spectra) or ppm (e.g., NMR), that spectrochempy
        will try to guess. But if reverse is set, then this is the
        setting which will be taken into account.
    show_complex : bool, optional, default: False
        Show both real and imaginary component for complex data.
        By default only the real component is displayed.
    show_mask: bool, optional
        Should we display the mask using colored area.
    show_z : bool, optional, default: True
        should we show the vertical axis.
    show_zero : bool, optional
        show the zero basis.
    style : str, optional, default: scp.preferences.style (scpy)
        Matplotlib stylesheet (use available_style to get a list of available
        styles for plotting.
    title : str
        Title of the plot (or subplot) axe.
    twinx : :class:`~matplotlib.axes.Axes`, optional, default: None
        If this is not None, then a twin axes will be created with a
        common x dimension.
    uselabel_x: bool, optional
        use x coordinate label as x tick labels
    vshift : float, optional
        vertically shift the line from its baseline.
    xlim : tuple, optional
        limit on the horizontal axis.
    xlabel : str, optional
        label on the horizontal axis.
    x_reverse : bool, optional, default: False
        reverse the x axis. Equivalent to reverse.
    ylabel or zlabel : str, optional
        label on the vertical axis.
    ylim or zlim : tuple, optional
        limit on the vertical axis.

    Returns
    -------
    matplotlib.axes.Axes
        The matplotlib axes containing the bar plot.

    See Also
    --------
    plot
    plot_1D
    plot_scatter
    plot_pen
    plot_scatter_pen
    plot_multiple
    multiplot
    """
    return _plot_dataset(dataset, method="bar", **kwargs)


@_suppress_plot_warning_context()
def plot_multiple(
    datasets,
    method="scatter",
    pen=True,
    labels=None,
    marker="AUTO",
    color="AUTO",
    ls="AUTO",
    lw=1,
    shift=0,
    *,
    alpha=None,
    figsize=None,
    ax=None,
    clear=True,
    show=True,
    **kwargs,
):
    """
    Overlay several 1D datasets on a single Matplotlib axes.

    Parameters
    ----------
    datasets : `list` of 1D `NDDataset`
        Datasets to plot. If a single dataset is passed, ``plot_multiple()``
        falls back to the regular ``dataset.plot()`` path and preserves the
        requested method.
    method : `str` among [scatter, pen]
        Geometry to use for each overlaid dataset. ``"scatter"`` produces
        marker-based rendering; ``"pen"`` produces line rendering.
    pen : bool, optional, default: True
        If ``method="scatter"``, also draw connecting lines between markers.
    labels : a `list` of `str`, optional
        Labels used for the legend. The length of the list must match the number
        of datasets to plot.
    marker : `str`, list` os `str` or `AUTO`, optional, default: 'AUTO'
        Marker type for scatter plot. If marker is not provided then the scatter type
        of plot is chosen automatically.
    color : `str`, list` os `str` or `AUTO`, optional, default: 'AUTO'
        Color of the lines. If color is not provided then the color of the lines is
        chosen automatically.
    ls: `str`, `list` os `str` or `AUTO`, optional, default: 'AUTO'
        Line style definition. If ls is not provided then the line style is chosen
        automatically.
    lw: `float`, `list`of  `floats`, optional, default: 1.0
        Line width. If lw is not provided then the line width is chosen automatically.
    shift: `float`, `list`of  `floats`, optional, default: 0.0
        Vertical shift of the lines.
    alpha : float or sequence of float or None, optional
        Opacity from 0 (transparent) to 1 (opaque). A scalar applies to all
        traces. A sequence supplies one value per dataset. Use None for the
        default opacity of a trace.
    figsize : tuple of float, optional
        Width and height in inches when creating a figure. An explicit
        ``ax`` retains its figure size.
    ax : `~matplotlib.axes.Axes`, optional
        Axes to plot on. If None, a new figure is created.
    clear : `bool`, optional
        Whether to start from a clean figure. Default: True. An explicit
        ``ax`` owns its figure and ignores this flag; without ``ax``,
        ``clear=False`` reuses the current figure, as in ``dataset.plot()``.
    show : `bool`, optional
        Whether to display the figure. Default: True.
    output : `str` or `pathlib.Path`, optional
        File name where the completed overlay is saved, legend included.
        Saving happens after every dataset has been drawn.
    **kwargs
        Other parameters passed to the underlying 1D plotting calls. Common
        aliases such as ``lw``, ``ls``, ``ms``, ``mew``, and ``c`` are
        normalized internally before rendering.

    Returns
    -------
    matplotlib.axes.Axes
        The shared axes containing the overlaid datasets.

    See Also
    --------
    plot_pen
    plot_scatter
    multiplot

    """
    kwargs = normalize_plot_kwargs(kwargs)
    alpha_alias = kwargs.pop("alpha", None)
    if alpha is None:
        alpha = alpha_alias

    output = kwargs.pop("output", None)

    # A single dataset is not a list of datasets: NDDataset is iterable, so the
    # is_sequence() test alone would iterate its values instead of delegating.
    # This mirrors the guard used by multiplot().
    from spectrochempy import NDDataset

    if isinstance(datasets, NDDataset) or not is_sequence(datasets):
        return datasets.plot(
            method=method,
            pen=pen,
            marker=marker,
            color=color,
            ls=ls,
            lw=lw,
            alpha=alpha,
            figsize=figsize,
            ax=ax,
            clear=clear,
            show=show,
            output=output,
            **kwargs,
        )

    def _valid(x, desc):
        if is_sequence(x) and len(x) != len(datasets):
            raise ValueError(
                f"list of {desc} must be of same length as the datasets list",
            )
        if not is_sequence(x) and x != "AUTO":
            return [x] * len(datasets)

        return x

    labels = _valid(labels, "labels")

    for dataset in datasets:
        if dataset._squeeze_ndim > 1:
            raise NotImplementedError(
                "plot multiple is designed to work on "
                "1D dataset only. you may achieved "
                "several plots with "
                "the `clear=False` parameter as a work "
                "around "
                "solution",
            )

    # do not save during this plots, nor apply any commands
    # we will make this when all plots will be done

    kwargs["output"] = None
    kwargs["commands"] = []
    legend = kwargs.pop(
        "legend",
        None,
    )

    marker = _valid(marker, "marker")
    color = _valid(color, "color")
    ls = _valid(ls, "ls")
    lw = _valid(lw, "lw")
    shift = _valid(shift, "shift")
    alphas = (
        _valid(alpha, "alpha values") if is_sequence(alpha) else [alpha] * len(datasets)
    )

    from spectrochempy.utils.mplutils import _setup_axes

    ax = _setup_axes(ax=ax, clear=clear, figsize=figsize)
    ax.name = "main"

    kwargs["show"] = False

    secondary_x = kwargs.pop("secondary_x", None)
    sh = 0
    with _suppress_plot_warning_context():
        for i, s in enumerate(datasets):
            if i == len(datasets) - 1 and secondary_x is not None:
                kwargs["secondary_x"] = secondary_x
            ax = (s + shift[i] + sh).plot(
                method=method,
                pen=pen,
                marker=(marker[i] if marker != "AUTO" else marker),
                color=color[i] if color != "AUTO" else color,
                ls=ls[i] if ls != "AUTO" else ls,
                lw=lw[i] if lw != "AUTO" else lw,
                alpha=alphas[i],
                ax=ax,
                **kwargs,
            )
            sh += shift[i]

        if legend is not None:
            _ = ax.legend(
                ax.lines,
                labels,
                shadow=True,
                loc=legend,
                frameon=True,
                fontsize="small",
            )

        from spectrochempy.utils.mplutils import _finalize_plot

        _finalize_plot(ax, show=show, output=output)

    return ax
