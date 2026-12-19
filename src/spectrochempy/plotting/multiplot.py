# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Module containing multiplot function(s)."""

__all__ = [
    "multiplot",
    "multiplot_contour",
    "multiplot_contourf",
    "multiplot_lines",
    "multiplot_scatter",
    "multiplot_with_transposed",
    "plot_with_transposed",
]

__dataset_methods__ = []


import math
import numbers

import numpy as np

from spectrochempy.plotting._kwargs import normalize_plot_kwargs
from spectrochempy.plotting._kwargs import normalize_style_argument
from spectrochempy.plotting._methods import normalize_multiplot_method
from spectrochempy.utils._plot_warnings import _suppress_plot_warning_context
from spectrochempy.utils.mplutils import _Axes
from spectrochempy.utils.typeutils import is_sequence

# from spectrochempy.application.preferences import preferences, project_preferences


def multiplot_scatter(datasets, **kwargs):
    """
    Plot a multiplot with 1D scatter type plots.

    Alias of multiplot (with `method` argument set to `scatter` .
    """
    kwargs["method"] = "scatter"
    return multiplot(datasets, **kwargs)


def multiplot_lines(datasets, **kwargs):
    """
    Plot a multiplot with 1D linetype plots.

    Alias of multiplot (with `method` argument set to `lines` .
    """
    kwargs["method"] = "lines"
    return multiplot(datasets, **kwargs)


def multiplot_contour(datasets, **kwargs):
    """
    Plot a multiplot with 2D contour type plots.

    This is the canonical geometry-based name for multiplot_map (deprecated).

    Parameters
    ----------
    datasets : list of NDDataset
        Source of data to plot.
    **kwargs
        Additional keyword arguments passed to multiplot.

    Returns
    -------
    Any
        The matplotlib figure.
    """
    kwargs["method"] = "contour"
    return multiplot(datasets, **kwargs)


def multiplot_contourf(datasets, **kwargs):
    """
    Plot a multiplot with 2D filled contour (image-like) type plots.

    This is the canonical geometry-based name for multiplot_image (deprecated).

    Parameters
    ----------
    datasets : list of NDDataset
        Source of data to plot.
    **kwargs
        Additional keyword arguments passed to multiplot.

    Returns
    -------
    Any
        The matplotlib figure.
    """
    kwargs["method"] = "contourf"
    return multiplot(datasets, **kwargs)


# with transpose plot  -----------------------------------------------------------------


def plot_with_transposed(dataset, **kwargs):
    """
    Plot a 2D dataset as a stacked plot with its transposition in a second axe.

    Alias of plot_2D (with `method` argument set to `with_transposed` ).
    """
    kwargs["method"] = "with_transposed"
    return multiplot(dataset, **kwargs)


multiplot_with_transposed = plot_with_transposed


@_suppress_plot_warning_context()
def multiplot(
    datasets=None,
    labels=None,
    nrow=None,
    ncol=None,
    method="lines",
    sharex=False,
    sharey=False,
    sharez=False,
    colorbar=False,
    suptitle=None,
    suptitle_color="k",
    mpl_event=True,
    return_dict=False,
    panel_kwargs=None,
    **kwargs,
):
    """
    Arrange datasets on a grid of Matplotlib axes.

    Unlike ``plot_multiple()``, which overlays several datasets on one shared
    axes, ``multiplot()`` creates one panel per dataset (unless the call
    degenerates to a single 1x1 plot).

    Parameters
    ----------
    datasets : nddataset or list of nddataset
        Dataset or datasets to plot.
    labels : list of str
        The labels that will be used as title of each axes.
    method : str, default to ``"lines"``
        Plot geometry to use in every panel. Common values are ``"pen"``,
        ``"scatter"``, ``"lines"``, ``"contour"``, ``"contourf"``,
        ``"image"``, and ``"with_transposed"``. Compatibility aliases such as
        ``"stack"`` and ``"map"`` are normalized internally.
    nrow, ncol : int, optional
        Number of rows and columns in the subplot grid. ``nrow * ncol`` must
        provide enough panels for the ``n`` datasets to plot when both are
        given, otherwise a `ValueError` is raised. When only one is given, the
        other is the smallest value that holds the ``n`` datasets. When neither
        is given, a single dataset uses one axes and a list of datasets uses
        ``ceil(sqrt(n))`` columns and as many rows as needed. Panels left
        without a dataset are hidden. The plural aliases ``nrows`` and
        ``ncols`` are accepted as additional keyword arguments.
    sharex, sharey : bool or {'none', 'all', 'row', 'col'}, default=False
        Controls sharing of properties among x (`sharex` ) or y (`sharey` )
        axes::

        - True or 'all' : x- or y-axis will be shared among all subplots.
        - False or 'none' : each subplot x- or y-axis will be independent.
        - 'row' : each subplot row will share an x- or y-axis.
        - 'col' : each subplot column will share an x- or y-axis.

        When subplots have a shared x-axis along a column, only the x tick
        labels of the bottom subplot are visible.  Similarly, when
        subplots have a shared y-axis along a row, only the y tick labels
        of the first column subplot are visible.
    sharez : bool or {'none', 'all', 'row', 'col'}, default=False
        Equivalent to sharey for 1D plot.
        for 2D plot, z is the intensity axis (i.e., contour levels for maps or
        the vertical axis for stack plot), y is the third axis.
    figsize : 2-tuple of floats
        `(width, height)` tuple in inches.
    dpi : float
        Dots per inch
    facecolor : color
        The figure patch facecolor; defaults to rc `figure.facecolor` .
    edgecolor : color
        The figure patch edge color; defaults to rc `figure.edgecolor` .
    linewidth : float
        The figure patch edge linewidth; the default linewidth of the frame.
    frameon : bool
        If `False` , suppress drawing the figure frame.
    left : float in the [0-1] interval
        The left side of the subplots of the figure.
    right : float in the [0-1] interval
        The right side of the subplots of the figure.
    bottom : float in the [0-1] interval
        The bottom of the subplots of the figure.
    top : float in the [0-1] interval
        The top of the subplots of the figure.
    wspace : float in the [0-1] interval
        The amount of width reserved for blank space between subplots,
        expressed as a fraction of the average axis width.
    hspace : float in the [0-1] interval
        The amount of height reserved for white space between subplots,
        expressed as a fraction of the average axis height.
    suptitle : str
        Title of the figure to display on top.
    suptitle_color : color
        Color of the figure title.
    colorbar : bool, default=False
        Forward the colorbar request to each dataset plot.
    mpl_event : bool, default=True
        Connect the interactive Matplotlib layout callbacks. Callbacks are
        connected only when Matplotlib is in interactive mode.
    return_dict : bool, default=False
        Return fig, axes (main axes array), axes_dict and panel_axes instead of
        only the axes collection. panel_axes maps each grid name to the roles
        main and any top/right marginal axes.
    show : bool, optional, default: True
        Whether SpectroChemPy should perform its explicit display step after
        plotting. In notebook environments, figures may still render inline
        without this explicit call.
    output : str or `pathlib.Path`, optional
        File name where the whole grid is saved. Saving happens once every
        panel is drawn and the layout is finalized, so titles, shared limits,
        and the tight layout are part of the file.
    panel_kwargs : list of dict, optional
        Per-panel plot options, merged over common kwargs. Supply one dictionary
        per dataset. Use this for different reference spectra, projection styles,
        contour levels or colorbar choices. Lifecycle and method options remain
        owned by the grid and cannot be overridden here.
    height_ratios, width_ratios : sequence of float, optional
        Relative row heights and column widths.
    **kwargs
        Additional figure-layout, style, and dataset-plot options. Marginal
        projection panels are supported by contour/contourf maps, including
        their projection_data and projection_kwargs options. Mixed 1D and 2D
        datasets may use a method list; sharing axes across incompatible
        physical quantities is the caller's responsibility.

    Returns
    -------
    matplotlib.axes.Axes or numpy.ndarray or dict
        A single axes for the 1x1 case, otherwise the subplot collection, one
        axes per grid cell in row-major order (hidden cells included). Use
        ``return_dict=True`` to keep the internal axes naming.

    """

    # Ensure environment is set up BEFORE importing matplotlib.
    # In notebooks/nbsphinx, setup_environment() activates %matplotlib inline
    # which switches the backend.  If we import matplotlib first with the
    # default backend (Agg) and *then* switch, the existing figures are
    # closed by plt.switch_backend() -> plt.close('all'), and we lose the
    # plot.
    from spectrochempy.application.application import _get_environment

    _get_environment()

    from spectrochempy.plotting.plot_setup import lazy_ensure_mpl_config

    lazy_ensure_mpl_config()

    import matplotlib
    import matplotlib.backend_bases  # noqa: F401
    import matplotlib.pyplot as plt

    from spectrochempy.application.preferences import preferences as prefs
    from spectrochempy.utils.mplutils import get_figure

    kwargs = normalize_plot_kwargs(kwargs)
    user_show = kwargs.pop("show", True)
    user_output = kwargs.pop("output", None)

    # Resolve plotting style(s) locally (do not mutate global rcParams)
    style = normalize_style_argument(kwargs.pop("style", None), default=["scpy"])

    with plt.style.context(style):
        # todo:_tight_layout deprecated
        from matplotlib._tight_layout import get_subplotspec_list
        from matplotlib._tight_layout import get_tight_layout_figure

        nrows = kwargs.pop("nrows", None)
        ncols = kwargs.pop("ncols", None)
        if nrows is not None:
            if nrow not in (None, 1, nrows):
                raise ValueError(
                    "Specify either nrow or nrows, not conflicting values."
                )
            nrow = nrows
        if ncols is not None:
            if ncol not in (None, 1, ncols):
                raise ValueError(
                    "Specify either ncol or ncols, not conflicting values."
                )
            ncol = ncols
        for name, value in (("nrow", nrow), ("ncol", ncol)):
            if value is not None and not (
                isinstance(value, numbers.Integral) and value >= 1
            ):
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        grid_given = nrow is not None and ncol is not None

        # some basic checking
        # ------------------------------------------------------------------------
        if labels is None:
            labels = []
        if datasets is None:
            datasets = []
        show_transposed = False
        if method == "with_transposed":
            show_transposed = True
            method = "stack"
            nrow = 2
            ncol = 1
            datasets = [datasets, datasets]  # we need to datasets
            sharez = True

        single = False
        # Check if single dataset (not a list/tuple of datasets)
        # NDDataset has ndim but should not be treated as a list of datasets
        from spectrochempy import NDDataset

        if isinstance(datasets, NDDataset) or not is_sequence(datasets):
            single = True
            datasets = [datasets]  # make a list

        # Validate datasets
        for i, dataset in enumerate(datasets):
            if dataset is None:
                raise ValueError(f"Dataset at index {i} is None")
            if not hasattr(dataset, "plot"):
                raise ValueError(f"Dataset at index {i} has no plot method")

        if len(datasets) == 0:
            raise ValueError("No dataset to plot: give at least one dataset.")

        if nrow is None and ncol is not None:
            nrow = math.ceil(len(datasets) / ncol)
        elif ncol is None and nrow is not None:
            ncol = math.ceil(len(datasets) / nrow)
        nrow = 1 if nrow is None else nrow
        ncol = 1 if ncol is None else ncol

        # if labels and len(labels) != len(datasets):
        #     # not enough labels given in this list.
        #     raise ValueError('Not enough labels given in this list')

        if panel_kwargs is None:
            panel_kwargs = [{} for _ in datasets]
        if len(panel_kwargs) != len(datasets) or any(
            not isinstance(options, dict) for options in panel_kwargs
        ):
            raise ValueError(
                "panel_kwargs must contain one options dictionary per dataset"
            )
        reserved = {
            "ax",
            "fig",
            "show",
            "output",
            "clear",
            "autolayout",
            "method",
            "return_dict",
            "data_transposed",
        }
        if any(reserved.intersection(options) for options in panel_kwargs):
            raise ValueError(
                "panel_kwargs cannot override plot lifecycle or method options"
            )

        if nrow == ncol and nrow == 1 and not show_transposed and single:
            # obviously a single plot, return it
            current_method = normalize_multiplot_method(
                method, getattr(datasets[0], "ndim", None)
            )
            options = {**kwargs, **panel_kwargs[0]}
            ax = datasets[0].plot(
                method=current_method,
                show=user_show,
                output=user_output,
                **options,
            )
            if return_dict:
                from spectrochempy.plotting._projections import _panel_axes

                return {
                    "fig": ax.figure,
                    "axes": np.array([ax]),
                    "axes_dict": {"axe11": ax},
                    "panel_axes": {"axe11": _panel_axes(ax)},
                }
            return ax
        if nrow * ncol < len(datasets):
            if grid_given:
                raise ValueError(
                    f"The {nrow} x {ncol} grid has fewer panels than the "
                    f"{len(datasets)} datasets to plot: increase nrow or ncol, "
                    "or give only one of them."
                )
            ncol = math.ceil(math.sqrt(len(datasets)))
            nrow = math.ceil(len(datasets) / ncol)

        ndims = {dataset.ndim for dataset in datasets}
        ndim = next(iter(ndims)) if len(ndims) == 1 else None

        # create the subplots and plot the ndarrays
        # ------------------------------------------------------------------------
        # Use local rc_context instead of global rcParams mutation
        with matplotlib.rc_context({"figure.autolayout": False}):
            figsize = kwargs.pop("figsize", None)
            dpi = kwargs.pop("dpi", 150)

            fig = kwargs.pop("fig", None)
            if fig is None:
                fig = get_figure(
                    preferences=prefs,
                    figsize=figsize,
                    dpi=dpi,
                    clear=True,
                )
            else:
                fig.clf()
                fig.set_size_inches(*figsize)

            fig.rcParams = plt.rcParams.copy()  # save params used for this figure

        if suptitle is not None:
            fig.suptitle(suptitle, color=suptitle_color)

        # axes is dictionary with keys such as 'axe12', where  the fist number
        # is the row and the second the column
        axes = {}
        grid = fig.add_gridspec(
            nrow,
            ncol,
            height_ratios=kwargs.pop("height_ratios", None),
            width_ratios=kwargs.pop("width_ratios", None),
        )

        # limits
        xlims = []
        ylims = []
        plotted_axes = []
        zlims = []

        if sharex not in [None, True, False, "all", "col"]:
            raise ValueError(
                "invalid option for sharex. Should be"
                " among (None, False, True, 'all' or 'col')",
            )

        if sharex:
            sharex = "all"

        if ndim == 1:
            sharez = False

        textsharey = "sharey"
        textsharez = "sharez"
        if method in ["stack"]:
            sharez, sharey = sharey, sharez  # we echange them
            zlims, ylims = ylims, zlims
            # for our internal needs as only sharex and sharey are recognized by
            # matplotlib subplots
            textsharey = "sharez"
            textsharez = "sharey"

        if sharey not in [None, False, True, "all", "col"]:
            raise ValueError(
                f"invalid option for {textsharey}. Should be"
                " among (None, False, True, 'all' or 'row')",
            )

        if sharez not in [None, False, True, "all", "col", "row"]:
            raise ValueError(
                f"invalid option for {textsharez}. Should be"
                " among (None, False, True, "
                "'all', 'row' or 'col')",
            )

        if sharey:
            sharey = "all"
        if sharez:
            sharez = "all"

        # Handle method parameter - can be string or list
        method_is_list = is_sequence(method) and not isinstance(method, str)
        if method_is_list and len(method) != len(datasets):
            raise ValueError(
                f"method list length ({len(method)}) must match "
                f"number of datasets ({len(datasets)})"
            )

        for irow in range(nrow):
            for icol in range(ncol):
                idx = irow * ncol + icol
                if idx >= len(datasets):
                    ax = fig.add_subplot(grid[idx])
                    ax._sharez = None
                    ax.name = f"axe{irow + 1}{icol + 1}"
                    axes[ax.name] = ax
                    ax.set_visible(False)
                    continue
                dataset = datasets[idx]
                has_panel_below = idx + ncol < len(datasets)

                # Determine method for this dataset
                current_method = method[idx] if method_is_list else method
                current_method = normalize_multiplot_method(
                    current_method, getattr(dataset, "ndim", None)
                )
                try:
                    label = labels[idx]
                except Exception:
                    label = ""

                _sharex = None
                _sharey = None
                _sharez = None
                # on the type of the plot and
                if (
                    (irow == icol and irow == 0)
                    or (sharex == "col" and irow == 0)
                    or (sharey == "row" and icol == 0)
                ):
                    ax = fig.add_subplot(grid[idx])

                else:
                    if sharex == "all":
                        _sharex = axes["axe11"]
                    elif sharex == "col":
                        _sharex = axes[f"axe1{icol + 1}"]

                    if sharey == "all":
                        _sharey = axes["axe11"]
                    elif sharey == "row":
                        _sharey = axes[f"axe{irow + 1}1"]

                    # in the last dimension
                    if sharez == "all":
                        _sharez = axes["axe11"]
                    elif sharez == "row":
                        _sharez = axes[f"axe{irow + 1}1"]
                    elif sharez == "col":
                        _sharez = axes[f"axe1{icol + 1}"]

                    ax = _Axes(fig, grid[idx], sharex=_sharex, sharey=_sharey)
                    ax = fig.add_subplot(ax)

                ax._sharez = _sharez  # we add a new share info to the ax.
                # which will be useful for the interactive masks

                ax.name = f"axe{irow + 1}{icol + 1}"
                axes[ax.name] = ax
                if icol > 0 and sharey:
                    # hide the redondant ticklabels on left side of interior figures
                    plt.setp(axes[ax.name].get_yticklabels(), visible=False)
                    axes[ax.name].yaxis.set_tick_params(
                        which="both",
                        labelleft=False,
                        labelright=False,
                    )
                    axes[ax.name].yaxis.offsetText.set_visible(False)
                if has_panel_below and sharex:
                    # hide the bottom ticklabels of interior rows
                    plt.setp(axes[ax.name].get_xticklabels(), visible=False)
                    axes[ax.name].xaxis.set_tick_params(
                        which="both",
                        labelbottom=False,
                        labeltop=False,
                    )
                    axes[ax.name].xaxis.offsetText.set_visible(False)

                transposed = bool(show_transposed and irow == 1)

                options = {"colorbar": colorbar, **kwargs, **panel_kwargs[idx]}
                dataset.plot(
                    method=current_method,
                    ax=ax,
                    clear=False,
                    autolayout=False,
                    data_transposed=transposed,
                    # the grid owns the single display step performed at the end
                    show=False,
                    **options,
                )

                from spectrochempy.plotting._projections import _set_panel_title

                _set_panel_title(ax, label, fontsize=8)
                if sharex and has_panel_below:
                    ax.xaxis.label.set_visible(False)
                if sharey and icol > 0:
                    ax.yaxis.label.set_visible(False)

                xlims.append(ax.get_xlim())
                ylims.append(ax.get_ylim())
                plotted_axes.append(ax)
                xrev = (ax.get_xlim()[1] - ax.get_xlim()[0]) < 0
                # yrev = (ax.get_ylim()[1] - ax.get_ylim()[0]) < 0

        # TODO: add a common color bar (set vmin and vmax using zlims)

        if sharey:
            if plotted_axes and all(ax.get_yscale() == "log" for ax in plotted_axes):
                # Each 1D log panel already includes multiplicative padding.
                # A linear additive margin here can cross zero and invalidate
                # the shared logarithmic limits.
                limits = np.asarray(ylims, dtype=float)
                positive = limits[np.isfinite(limits) & (limits > 0.0)]
                ylim = [positive.min(), positive.max()] if positive.size else None
            else:
                amp = np.ptp(np.array(ylims))
                ylim = [
                    np.min(np.array(ylims) - amp * 0.01),
                    np.max(np.array(ylims)) + amp * 0.01,
                ]
            if ylim is not None:
                for ax in axes.values():
                    ax.set_ylim(ylim)

        if sharex and not show_transposed:
            xlim = [np.min(np.array(xlims)), np.max(np.array(xlims))]
            if xrev:
                xlim = xlim[::-1]
            for ax in axes.values():
                ax.set_xlim(xlim)

        def do_tight_layout(fig, axes, suptitle, **kwargs):
            """Handle tight layout with proper renderer initialization."""

            # Make sure we have a proper renderer
            if not hasattr(fig.canvas, "get_renderer"):
                # Force creation of renderer if it doesn't exist
                fig.canvas.draw()

            # Get renderer (now it should exist)
            try:
                renderer = fig.canvas.get_renderer()
            except Exception:
                # Fallback for newer matplotlib versions
                from matplotlib.backends.backend_agg import FigureCanvasAgg

                canvas = FigureCanvasAgg(fig)
                renderer = canvas.get_renderer()

            # Rest of tight_layout code
            from spectrochempy.plotting._projections import _panel_axes

            axeslist = [
                panel for ax in axes.values() for panel in _panel_axes(ax).values()
            ]
            subplots_list = list(get_subplotspec_list(axeslist))
            kw = get_tight_layout_figure(
                fig,
                axeslist,
                subplots_list,
                renderer,
                h_pad=0,
                w_pad=0,
                rect=None,
            )

            left = kwargs.get("left", kw["left"])
            bottom = kwargs.get("bottom", kw["bottom"])
            right = kwargs.get("right", kw["right"])
            top = kw["top"]
            if suptitle:
                top = top * 0.95
            top = kwargs.get("top", top)
            ws = kwargs.get("wspace", kw.get("wspace", 0) * 1.1)
            hs = kwargs.get("hspace", kw.get("hspace", 0) * 1.1)

            fig.subplots_adjust(
                left=left,
                bottom=bottom,
                right=right,
                top=top,
                wspace=ws,
                hspace=hs,
            )

        do_tight_layout(fig, axes, suptitle, **kwargs)

        # Only connect event handlers in interactive mode
        if mpl_event and matplotlib.is_interactive():
            # make an event that will trigger subplot adjust each time the mouse leave
            # or enter the axes or figure
            def _onenter(event):
                do_tight_layout(fig, axes, suptitle, **kwargs)
                fig.canvas.draw()

            fig.canvas.mpl_connect("axes_enter_event", _onenter)
            fig.canvas.mpl_connect("axes_leave_event", _onenter)
            fig.canvas.mpl_connect("figure_enter_event", _onenter)
            fig.canvas.mpl_connect("figure_leave_event", _onenter)

        if user_show or user_output is not None:
            from spectrochempy.utils.mplutils import _finalize_plot

            _finalize_plot(fig, show=user_show, output=user_output)

        # Return based on contract
        if return_dict:
            return {
                "fig": fig,
                "axes": np.array(list(axes.values())),
                "axes_dict": axes,
                "panel_axes": {
                    name: {"main": ax, **getattr(ax, "_scp_projection_axes", {})}
                    for name, ax in axes.items()
                },
            }
        return np.array(list(axes.values()))
