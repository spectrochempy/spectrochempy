# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""
2D plotting functions.

This module consumes normalized plotting methods/kwargs and focuses on artist
creation, colorbar policy, and 2D/3D axis policy for the dataset plotting
path. Backend dispatch and final display ownership live above this layer.
"""

__all__ = [
    "plot_2D",
    "plot_contour",
    "plot_contourf",
    "plot_image",
    "plot_lines",
    "plot_map",
    "plot_stack",
]
__dataset_methods__ = __all__


import numpy as np
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from spectrochempy.application.application import info_
from spectrochempy.application.preferences import preferences
from spectrochempy.core.dataset.coord import Coord
from spectrochempy.plotting._colorbar_utils import _apply_colorbar_tick_policy
from spectrochempy.plotting._kwargs import normalize_plot_kwargs
from spectrochempy.plotting._kwargs import normalize_style_argument
from spectrochempy.plotting._methods import validate_method_for_target_dimension
from spectrochempy.plotting._projections import _draw_projections
from spectrochempy.plotting._projections import _panel_axes
from spectrochempy.plotting._projections import _prepare_projections
from spectrochempy.plotting._render import render_lines
from spectrochempy.plotting._style import resolve_2d_colormap
from spectrochempy.plotting._style import resolve_2d_norm
from spectrochempy.plotting._style import resolve_line_style
from spectrochempy.plotting._style import resolve_stack_colors
from spectrochempy.plotting.dispatcher import plot_dataset as _plot_dataset
from spectrochempy.utils.mplutils import _add_secondary_x
from spectrochempy.utils.mplutils import make_label

# ======================================================================================
# Helper functions for aspect ratio control
# ======================================================================================


def _can_enforce_equal_aspect(dataset):
    """
    Check if equal aspect ratio can be enforced for a 2D dataset.

    Returns True if both plotted dimensions have compatible units
    (identical units or both have no units).
    """
    if dataset is None:
        return False

    dims = dataset.dims
    if len(dims) < 2:
        return False

    dimx, dimy = dims[-1], dims[-2]

    coord_x = getattr(dataset, dimx, None)
    coord_y = getattr(dataset, dimy, None)

    if coord_x is None or coord_y is None:
        return False

    units_x = getattr(coord_x, "units", None)
    units_y = getattr(coord_y, "units", None)

    if units_x is None and units_y is None:
        return True
    if units_x is None or units_y is None:
        return False
    return units_x == units_y


def _has_reasonable_equal_aspect_ratio(dataset, *, min_ratio=0.5, max_ratio=2.0):
    """
    Return True when equal aspect is unlikely to collapse the plotting area.

    Datasets can legitimately share the same units on both axes while still
    spanning very different numeric ranges, for example raw 2D NMR time-domain
    SER data. For those cases, forcing ``ax.set_aspect('equal')`` shrinks the
    axes into a thin horizontal or vertical strip. We therefore keep the strict
    equal-aspect default only when the X/Y numeric ranges are of comparable
    magnitude.
    """
    if dataset is None or len(dataset.dims) < 2:
        return False

    dimx, dimy = dataset.dims[-1], dataset.dims[-2]
    coord_x = getattr(dataset, dimx, None)
    coord_y = getattr(dataset, dimy, None)

    if coord_x is None or coord_y is None:
        return False

    try:
        xdata = coord_x.data
        ydata = coord_y.data
        x_range = float(np.nanmax(xdata) - np.nanmin(xdata))
        y_range = float(np.nanmax(ydata) - np.nanmin(ydata))
    except Exception:
        return False

    if x_range <= 0 or y_range <= 0:
        return False

    ratio = y_range / x_range
    return min_ratio <= ratio <= max_ratio


def _apply_x_axis_policy(ax, coord, default_xlim, kwargs):
    """
    Apply X axis policy (limits, reversal) for both 2D and 3D plots.

    Parameters
    ----------
    ax : matplotlib Axes
        The axes to configure.
    coord : Coord or None
        The X coordinate (used for auto-detection of reversed).
    default_xlim : list
        Default [min, max] limits.
    kwargs : dict
        Keyword arguments containing x_reverse, reverse, xlim.

    Returns
    -------
    x_reverse : bool
        Whether X axis was reversed.
    """
    xlim = list(kwargs.get("xlim", default_xlim))
    xlim.sort()

    x_reverse_explicit = kwargs.get("x_reverse")
    reverse_explicit = kwargs.get("reverse")

    # Priority: x_reverse > reverse > coord.reversed
    if x_reverse_explicit is not None:
        x_reverse = x_reverse_explicit
    elif reverse_explicit is not None:
        x_reverse = reverse_explicit
    else:
        x_reverse = coord.reversed if coord else False

    ax.set_xlim(xlim)

    if x_reverse:
        ax.invert_xaxis()

    return x_reverse


def _apply_y_axis_policy(ax, coord, default_ylim, kwargs):
    """
    Apply Y axis policy (limits, reversal) for both 2D and 3D plots.

    Parameters
    ----------
    ax : matplotlib Axes
        The axes to configure.
    coord : Coord or None
        The Y coordinate (used for auto-detection of reversed).
    default_ylim : list
        Default [min, max] limits.
    kwargs : dict
        Keyword arguments containing y_reverse, ylim.

    Returns
    -------
    y_reverse : bool
        Whether Y axis was reversed.
    """
    ylim = list(kwargs.get("ylim", default_ylim))
    ylim.sort()

    y_reverse_explicit = kwargs.get("y_reverse")

    # Priority: y_reverse > coord.reversed
    if y_reverse_explicit is not None:
        y_reverse = y_reverse_explicit
    else:
        y_reverse = coord.reversed if coord else False

    ax.set_ylim(ylim)

    if y_reverse:
        ax.invert_yaxis()

    return y_reverse


def _handle_3d_aspect(ax, dataset, **kwargs):
    """
    Handle aspect ratio for 3D surface plots.

    Parameters
    ----------
    ax : matplotlib Axes
        The 3D axes.
    dataset : NDDataset
        The dataset being plotted.
    **kwargs
        Additional keyword arguments including equal_aspect.
    """

    equal_aspect = kwargs.get("equal_aspect", "xy")

    if not equal_aspect:
        return

    try:
        x_coord = getattr(dataset, "x", None)
        y_coord = getattr(dataset, "y", None)
        z_data = dataset.masked_data

        if x_coord is None or y_coord is None or z_data is None:
            info_("equal_aspect: Cannot determine axis ranges. Using default aspect.")
            return

        x_data = x_coord.data
        y_data = y_coord.data

        x_range = float(np.nanmax(x_data) - np.nanmin(x_data))
        y_range = float(np.nanmax(y_data) - np.nanmin(y_data))
        z_range = float(np.nanmax(z_data) - np.nanmin(z_data))

        x_units = getattr(x_coord, "units", None)
        y_units = getattr(y_coord, "units", None)

        max_range = max(x_range, y_range)

        if equal_aspect == "xy":
            if x_units is not None and y_units is not None and x_units != y_units:
                info_("equal_aspect='xy' ignored: X and Y units are incompatible.")
                return

            if max_range > 0:
                ax.set_box_aspect(
                    (x_range / max_range, y_range / max_range, z_range / max_range)
                )

        elif equal_aspect == "xyz":
            if x_units is not None and y_units is not None:
                has_same_units = x_units == y_units
            else:
                has_same_units = x_units is None and y_units is None

            if not has_same_units:
                info_(
                    "equal_aspect='xyz' ignored: X, Y, Z units are not all compatible. "
                    "Falling back to 'xy'."
                )
                if max_range > 0:
                    ax.set_box_aspect(
                        (
                            x_range / max_range,
                            y_range / max_range,
                            z_range / max_range,
                        )
                    )
                return

            ax.set_box_aspect((1, 1, 1))

    except Exception as e:
        info_(f"equal_aspect: Could not set aspect ratio ({e}). Using default.")


# ======================================================================================
# nddataset plot2D functions - Canonical API
# ======================================================================================


def plot_lines(dataset, **kwargs):
    """
    Plot a 2D dataset as a stack plot with lines.

    This is the canonical geometry-based name for stack plots.

    Parameters
    ----------
    dataset : :class:~spectrochempy.ddataset.nddataset.NDDataset
        Source of data to plot.
    method : str, optional, default: auto-detected from data dimensionality
        Name of plotting method to use. If None, method is chosen based on data
        dimensionality.

        2D plotting methods:

        - `lines` : Stacked plot (canonical)
        - `contour` : Contour plot
        - `contourf` : Filled contour (image-like) plot
        - `surface` : Surface plot
        - `waterfall` : Waterfall plot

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
    colorbar : bool, optional, default: True
        Show colorbar (2D plots only).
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
    palette : {"auto", "categorical", "continuous"} or str or list, optional
        Color palette for stack plot (plot_lines only).

        - "auto" (default): detect from dataset semantics.
        - "categorical": use matplotlib color cycle.
        - "continuous": use sequential colormap.
        - colormap name: continuous mapping using that colormap.
        - list of colors: explicit categorical colors.
    plot_model : Bool,
        plot model data if available.
    plottitle: bool, optional, default: False
        Use the name of the dataset as title. Works only if title is not defined
    projections : bool, str or sequence of str, optional
        For contour/contourf plots, add marginal panels retaining the named
        dataset dimensions. True selects both dimensions, False disables them.
        A dimension on the horizontal axis produces a top panel; a dimension
        on the vertical axis produces a right panel. Dimension names retain
        their meaning after transposition. When omitted, use the
        show_projections and show_projection_x/y preferences.
    projection_reducer : {'sum', 'mean', 'max'}, default: 'sum'
        Reduce over the other dimension, excluding masked and non-finite data.
        This is a pointwise reduction, not a coordinate-weighted integral.
    projection_data : mapping, optional
        Map a retained dimension to a reference NDDataset or list of them.
        A 2D reference contributes one curve per row. References replace the
        calculated projection for that dimension. Their coordinates may have
        different sampling, but must have compatible units and overlap the
        map. Coordinates are converted without interpolation or input mutation.
        Without an explicit selection, supplied reference dimensions are enabled.
    projection_kwargs : mapping, optional
        Per-dimension dictionaries accepting color, linestyle, linewidth,
        labels, legend (bool or location), intensity_label and title. Styles
        may be scalar or one per reference curve; labels must be one per curve.
    projection_size : float, default: 0.25
        Marginal size as a fraction of the corresponding main axes size.
    projection_pad : float, default: 0.12
        Gap between the map and each marginal, in inches.
    positive_color, negative_color : color, optional
        Use a two-color, zero-centered palette for signed contours. An omitted
        counterpart defaults to red (positive) or blue (negative). The colorbar,
        if requested, uses the same sign palette and symmetric amplitude range.
        These colors take precedence over cmap/norm. Filled contours include
        a zero boundary when the specified levels span both signs.
    positive_linestyle, negative_linestyle : str, optional
        Contour line style for each sign; otherwise use linestyle.
    diagonal : bool, default: False
        Add a dotted diagonal within the shared coordinate range. Axis units
        must match.
    return_dict : bool, default: False
        Return a dictionary with fig and axes instead of the main axes. The
        axes mapping contains main and any top/right marginal axes.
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
    transposed : bool, optional, default: False
        Transpose the data before plotting (2D plots only).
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
    x_reverse : bool or None, optional, default: None
        reverse the x axis. Equivalent to reverse. If None, the
        coordinate convention described for reverse applies.
    ylabel or zlabel : str, optional
        label on the vertical axis.
    ylim or zlim : tuple, optional
        limit on the vertical axis.
    y_reverse : bool or None, optional, default: None
        reverse the y axis (2D plot only). If None, the y coordinate
        follows the same convention as reverse for the x axis.

    Returns
    -------
    Matplotlib Axes, dict or None
        The main axes, or a fig/axes dictionary when return_dict=True.

    See Also
    --------
    plot
    plot_2D
    plot_contour
    plot_contourf
    plot_surface
    plot_waterfall
    plot_stack
    """
    return _plot_dataset(dataset, method="lines", **kwargs)


def plot_contour(dataset, **kwargs):
    """
    Plot a 2D dataset as a contour plot.

    This is the canonical geometry-based name for map (contour) plots.

    Parameters
    ----------
    dataset : :class:~spectrochempy.ddataset.nddataset.NDDataset
        Source of data to plot.
    method : str, optional, default: auto-detected from data dimensionality
        Name of plotting method to use. If None, method is chosen based on data
        dimensionality.

        2D plotting methods:

        - `lines` : Stacked plot
        - `contour` : Contour plot (canonical)
        - `contourf` : Filled contour (image-like) plot
        - `surface` : Surface plot
        - `waterfall` : Waterfall plot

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
    colorbar : bool, optional, default: True
        Show colorbar (2D plots only).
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
    projections : bool, str or sequence of str, optional
        For contour/contourf plots, add marginal panels retaining the named
        dataset dimensions. True selects both dimensions, False disables them.
        A dimension on the horizontal axis produces a top panel; a dimension
        on the vertical axis produces a right panel. Dimension names retain
        their meaning after transposition. When omitted, use the
        show_projections and show_projection_x/y preferences.
    projection_reducer : {'sum', 'mean', 'max'}, default: 'sum'
        Reduce over the other dimension, excluding masked and non-finite data.
        This is a pointwise reduction, not a coordinate-weighted integral.
    projection_data : mapping, optional
        Map a retained dimension to a reference NDDataset or list of them.
        A 2D reference contributes one curve per row. References replace the
        calculated projection for that dimension. Their coordinates may have
        different sampling, but must have compatible units and overlap the
        map. Coordinates are converted without interpolation or input mutation.
        Without an explicit selection, supplied reference dimensions are enabled.
    projection_kwargs : mapping, optional
        Per-dimension dictionaries accepting color, linestyle, linewidth,
        labels, legend (bool or location), intensity_label and title. Styles
        may be scalar or one per reference curve; labels must be one per curve.
    projection_size : float, default: 0.25
        Marginal size as a fraction of the corresponding main axes size.
    projection_pad : float, default: 0.12
        Gap between the map and each marginal, in inches.
    positive_color, negative_color : color, optional
        Use a two-color, zero-centered palette for signed contours. An omitted
        counterpart defaults to red (positive) or blue (negative). The colorbar,
        if requested, uses the same sign palette and symmetric amplitude range.
        These colors take precedence over cmap/norm. Filled contours include
        a zero boundary when the specified levels span both signs.
    positive_linestyle, negative_linestyle : str, optional
        Contour line style for each sign; otherwise use linestyle.
    diagonal : bool, default: False
        Add a dotted diagonal within the shared coordinate range. Axis units
        must match.
    return_dict : bool, default: False
        Return a dictionary with fig and axes instead of the main axes. The
        axes mapping contains main and any top/right marginal axes.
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
    transposed : bool, optional, default: False
        Transpose the data before plotting (2D plots only).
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
    x_reverse : bool or None, optional, default: None
        reverse the x axis. Equivalent to reverse. If None, the
        coordinate convention described for reverse applies.
    ylabel or zlabel : str, optional
        label on the vertical axis.
    ylim or zlim : tuple, optional
        limit on the vertical axis.
    y_reverse : bool or None, optional, default: None
        reverse the y axis (2D plot only). If None, the y coordinate
        follows the same convention as reverse for the x axis.
    equal_aspect : bool, optional, default: False
        If True and X/Y units are compatible, enforce metric scaling
        (square pixels). This ensures 1 unit in X equals 1 unit in Y.

    Returns
    -------
    Matplotlib Axes, dict or None
        The main axes, or a fig/axes dictionary when return_dict=True.

    See Also
    --------
    plot
    plot_2D
    plot_lines
    plot_contourf
    plot_surface
    plot_waterfall
    plot_map
    """
    return _plot_dataset(dataset, method="contour", **kwargs)


def plot_contourf(dataset, **kwargs):
    """
    Plot a 2D dataset as a filled contour (image-like) plot.

    This is the canonical geometry-based name for image plots.
    Uses high-resolution filled contours (500 levels by default).

    Parameters
    ----------
    dataset : :class:~spectrochempy.ddataset.nddataset.NDDataset
        Source of data to plot.
    method : str, optional, default: auto-detected from data dimensionality
        Name of plotting method to use. If None, method is chosen based on data
        dimensionality.

        2D plotting methods:

        - `lines` : Stacked plot
        - `contour` : Contour plot
        - `contourf` : Filled contour (image-like) plot (canonical)
        - `surface` : Surface plot
        - `waterfall` : Waterfall plot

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
    colorbar : bool, optional, default: True
        Show colorbar (2D plots only).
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
    projections : bool, str or sequence of str, optional
        For contour/contourf plots, add marginal panels retaining the named
        dataset dimensions. True selects both dimensions, False disables them.
        A dimension on the horizontal axis produces a top panel; a dimension
        on the vertical axis produces a right panel. Dimension names retain
        their meaning after transposition. When omitted, use the
        show_projections and show_projection_x/y preferences.
    projection_reducer : {'sum', 'mean', 'max'}, default: 'sum'
        Reduce over the other dimension, excluding masked and non-finite data.
        This is a pointwise reduction, not a coordinate-weighted integral.
    projection_data : mapping, optional
        Map a retained dimension to a reference NDDataset or list of them.
        A 2D reference contributes one curve per row. References replace the
        calculated projection for that dimension. Their coordinates may have
        different sampling, but must have compatible units and overlap the
        map. Coordinates are converted without interpolation or input mutation.
        Without an explicit selection, supplied reference dimensions are enabled.
    projection_kwargs : mapping, optional
        Per-dimension dictionaries accepting color, linestyle, linewidth,
        labels, legend (bool or location), intensity_label and title. Styles
        may be scalar or one per reference curve; labels must be one per curve.
    projection_size : float, default: 0.25
        Marginal size as a fraction of the corresponding main axes size.
    projection_pad : float, default: 0.12
        Gap between the map and each marginal, in inches.
    positive_color, negative_color : color, optional
        Use a two-color, zero-centered palette for signed contours. An omitted
        counterpart defaults to red (positive) or blue (negative). The colorbar,
        if requested, uses the same sign palette and symmetric amplitude range.
        These colors take precedence over cmap/norm. Filled contours include
        a zero boundary when the specified levels span both signs.
    positive_linestyle, negative_linestyle : str, optional
        Contour line style for each sign; otherwise use linestyle.
    diagonal : bool, default: False
        Add a dotted diagonal within the shared coordinate range. Axis units
        must match.
    return_dict : bool, default: False
        Return a dictionary with fig and axes instead of the main axes. The
        axes mapping contains main and any top/right marginal axes.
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
    transposed : bool, optional, default: False
        Transpose the data before plotting (2D plots only).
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
    x_reverse : bool or None, optional, default: None
        reverse the x axis. Equivalent to reverse. If None, the
        coordinate convention described for reverse applies.
    ylabel or zlabel : str, optional
        label on the vertical axis.
    ylim or zlim : tuple, optional
        limit on the vertical axis.
    y_reverse : bool or None, optional, default: None
        reverse the y axis (2D plot only). If None, the y coordinate
        follows the same convention as reverse for the x axis.
    equal_aspect : bool, optional, default: False
        If True and X/Y units are compatible, enforce metric scaling
        (square pixels). This ensures 1 unit in X equals 1 unit in Y.

    Returns
    -------
    Matplotlib Axes, dict or None
        The main axes, or a fig/axes dictionary when return_dict=True.

    See Also
    --------
    plot
    plot_2D
    plot_lines
    plot_contour
    plot_surface
    plot_waterfall
    plot_image
    """
    return _plot_dataset(dataset, method="contourf", **kwargs)


# ======================================================================================
# nddataset plot2D functions - Legacy wrappers (deprecated)
# ======================================================================================


def plot_stack(dataset, **kwargs):
    """
    Plot a 2D dataset as a stack plot.

    Parameters
    ----------
    dataset : :class:~spectrochempy.ddataset.nddataset.NDDataset
        Source of data to plot.
    method : str, optional, default: auto-detected from data dimensionality
        Name of plotting method to use. If None, method is chosen based on data
        dimensionality.

        2D plotting methods:

        - `stack` : Stacked plot
        - `map` : Contour plot
        - `image` : Image plot
        - `surface` : Surface plot
        - `waterfall` : Waterfall plot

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
    colorbar : bool, optional, default: True
        Show colorbar (2D plots only).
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
    palette : str or list, optional, default: None
        Color palette for stack plot. If None, auto-detect based on dataset.
        If "continuous": use continuous colormap (viridis).
        If "categorical": use matplotlib default color cycle.
        If colormap name: use that colormap.
        If list/tuple of colors: use as explicit categorical colors.
        Auto-detection uses continuous colormap only when y coordinate is numeric,
        strictly monotonic, and number of spectra > 6.
    plot_model : Bool,
        plot model data if available.
    plottitle: bool, optional, default: False
        Use the name of the dataset as title. Works only if title is not defined
    projections : bool, str or sequence of str, optional
        For contour/contourf plots, add marginal panels retaining the named
        dataset dimensions. True selects both dimensions, False disables them.
        A dimension on the horizontal axis produces a top panel; a dimension
        on the vertical axis produces a right panel. Dimension names retain
        their meaning after transposition. When omitted, use the
        show_projections and show_projection_x/y preferences.
    projection_reducer : {'sum', 'mean', 'max'}, default: 'sum'
        Reduce over the other dimension, excluding masked and non-finite data.
        This is a pointwise reduction, not a coordinate-weighted integral.
    projection_data : mapping, optional
        Map a retained dimension to a reference NDDataset or list of them.
        A 2D reference contributes one curve per row. References replace the
        calculated projection for that dimension. Their coordinates may have
        different sampling, but must have compatible units and overlap the
        map. Coordinates are converted without interpolation or input mutation.
        Without an explicit selection, supplied reference dimensions are enabled.
    projection_kwargs : mapping, optional
        Per-dimension dictionaries accepting color, linestyle, linewidth,
        labels, legend (bool or location), intensity_label and title. Styles
        may be scalar or one per reference curve; labels must be one per curve.
    projection_size : float, default: 0.25
        Marginal size as a fraction of the corresponding main axes size.
    projection_pad : float, default: 0.12
        Gap between the map and each marginal, in inches.
    positive_color, negative_color : color, optional
        Use a two-color, zero-centered palette for signed contours. An omitted
        counterpart defaults to red (positive) or blue (negative). The colorbar,
        if requested, uses the same sign palette and symmetric amplitude range.
        These colors take precedence over cmap/norm. Filled contours include
        a zero boundary when the specified levels span both signs.
    positive_linestyle, negative_linestyle : str, optional
        Contour line style for each sign; otherwise use linestyle.
    diagonal : bool, default: False
        Add a dotted diagonal within the shared coordinate range. Axis units
        must match.
    return_dict : bool, default: False
        Return a dictionary with fig and axes instead of the main axes. The
        axes mapping contains main and any top/right marginal axes.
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
    transposed : bool, optional, default: False
        Transpose the data before plotting (2D plots only).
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
    x_reverse : bool or None, optional, default: None
        reverse the x axis. Equivalent to reverse. If None, the
        coordinate convention described for reverse applies.
    ylabel or zlabel : str, optional
        label on the vertical axis.
    ylim or zlim : tuple, optional
        limit on the vertical axis.
    y_reverse : bool or None, optional, default: None
        reverse the y axis (2D plot only). If None, the y coordinate
        follows the same convention as reverse for the x axis.

    Returns
    -------
    Matplotlib Axes, dict or None
        The main axes, or a fig/axes dictionary when return_dict=True.

    See Also
    --------
    plot
    plot_2D
    plot_map
    plot_image
    plot_surface
    plot_waterfall
    """
    return _plot_dataset(dataset, method="stack", **kwargs)


def plot_map(dataset, **kwargs):
    """
    Plot a 2D dataset as a contour map.

    This compatibility helper is equivalent to
    ``dataset.plot(method="map", ...)`` and currently renders through the same
    contour geometry as :func:`plot_contour`.

    Parameters
    ----------
    dataset : :class:~spectrochempy.ddataset.nddataset.NDDataset
        Source of data to plot.
    method : str, optional, default: auto-detected from data dimensionality
        Name of plotting method to use. If None, method is chosen based on data
        dimensionality.

        2D plotting methods:

        - `stack` : Stacked plot
        - `map` : Contour plot
        - `image` : Image plot
        - `surface` : Surface plot
        - `waterfall` : Waterfall plot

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
    colorbar : bool, optional, default: True
        Show colorbar (2D plots only).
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
    projections : bool, str or sequence of str, optional
        For contour/contourf plots, add marginal panels retaining the named
        dataset dimensions. True selects both dimensions, False disables them.
        A dimension on the horizontal axis produces a top panel; a dimension
        on the vertical axis produces a right panel. Dimension names retain
        their meaning after transposition. When omitted, use the
        show_projections and show_projection_x/y preferences.
    projection_reducer : {'sum', 'mean', 'max'}, default: 'sum'
        Reduce over the other dimension, excluding masked and non-finite data.
        This is a pointwise reduction, not a coordinate-weighted integral.
    projection_data : mapping, optional
        Map a retained dimension to a reference NDDataset or list of them.
        A 2D reference contributes one curve per row. References replace the
        calculated projection for that dimension. Their coordinates may have
        different sampling, but must have compatible units and overlap the
        map. Coordinates are converted without interpolation or input mutation.
        Without an explicit selection, supplied reference dimensions are enabled.
    projection_kwargs : mapping, optional
        Per-dimension dictionaries accepting color, linestyle, linewidth,
        labels, legend (bool or location), intensity_label and title. Styles
        may be scalar or one per reference curve; labels must be one per curve.
    projection_size : float, default: 0.25
        Marginal size as a fraction of the corresponding main axes size.
    projection_pad : float, default: 0.12
        Gap between the map and each marginal, in inches.
    positive_color, negative_color : color, optional
        Use a two-color, zero-centered palette for signed contours. An omitted
        counterpart defaults to red (positive) or blue (negative). The colorbar,
        if requested, uses the same sign palette and symmetric amplitude range.
        These colors take precedence over cmap/norm. Filled contours include
        a zero boundary when the specified levels span both signs.
    positive_linestyle, negative_linestyle : str, optional
        Contour line style for each sign; otherwise use linestyle.
    diagonal : bool, default: False
        Add a dotted diagonal within the shared coordinate range. Axis units
        must match.
    return_dict : bool, default: False
        Return a dictionary with fig and axes instead of the main axes. The
        axes mapping contains main and any top/right marginal axes.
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
    transposed : bool, optional, default: False
        Transpose the data before plotting (2D plots only).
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
    x_reverse : bool or None, optional, default: None
        reverse the x axis. Equivalent to reverse. If None, the
        coordinate convention described for reverse applies.
    ylabel or zlabel : str, optional
        label on the vertical axis.
    ylim or zlim : tuple, optional
        limit on the vertical axis.
    y_reverse : bool or None, optional, default: None
        reverse the y axis (2D plot only). If None, the y coordinate
        follows the same convention as reverse for the x axis.

    Returns
    -------
    Matplotlib Axes, dict or None
        The main axes, or a fig/axes dictionary when return_dict=True.

    See Also
    --------
    plot
    plot_2D
    plot_stack
    plot_image
    plot_surface
    plot_waterfall
    """
    return _plot_dataset(dataset, method="map", **kwargs)


def plot_image(dataset, **kwargs):
    """
    Plot a 2D dataset with image-like filled rendering.

    This helper is equivalent to ``dataset.plot(method="image", ...)``.  It is
    retained as a descriptive public alias for image-oriented code, while the
    canonical geometry name for the same filled rendering is
    :func:`plot_contourf`.

    Parameters
    ----------
    dataset : :class:~spectrochempy.ddataset.nddataset.NDDataset
        Source of data to plot.
    method : str, optional, default: auto-detected from data dimensionality
        Name of plotting method to use. If None, method is chosen based on data
        dimensionality.

        2D plotting methods:

        - `stack` : Stacked plot
        - `map` : Contour plot
        - `image` : Image plot
        - `surface` : Surface plot
        - `waterfall` : Waterfall plot

    **kwargs
        Additional matplotlib / plotting keyword arguments.

    Other Parameters
    ----------------
    symmetric_percentile : float, optional
        Set symmetric color limits from this percentile of absolute finite,
        unmasked intensities. Values outside the limits saturate on the plot.
        The option supplies the contour levels and normalization. If the
        absolute percentile is effectively zero, use a small positive bound.
        Rescale intensities near the floating-point limit before plotting.
    ax : Axe, optional
        Axe where to plot. If not specified, create a new one.
    clear : bool, optional, default: True
        If false, hold the current figure and ax until a new plot is performed.
    color or c : color, optional, default: auto
        color of the line.
    norm : str or matplotlib.colors.Normalize, optional
        Color normalization: 'linear', 'log', 'symlog', 'power' or 'centered',
        or a Matplotlib Normalize instance. Named norms retain automatic
        sequential/diverging colormap selection. Normalize instances retain
        their existing behavior. Log normalization masks nonpositive data.
        Also accepted by contour and surface plots.
    gamma, linthresh, vcenter, halfrange : float, optional
        Parameters for named norms: 'power' uses gamma (default 1), 'symlog'
        uses linthresh (default 1), and 'centered' uses vcenter (default 0)
        and halfrange (default inferred from data). Other names reject these
        parameters. Use vmin/vmax for 'linear', 'log', 'symlog' and 'power';
        'centered' requires halfrange instead of vmin/vmax.
    colorbar : bool, optional, default: True
        Show colorbar (2D plots only).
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
    projections : bool, str or sequence of str, optional
        For contour/contourf plots, add marginal panels retaining the named
        dataset dimensions. True selects both dimensions, False disables them.
        A dimension on the horizontal axis produces a top panel; a dimension
        on the vertical axis produces a right panel. Dimension names retain
        their meaning after transposition. When omitted, use the
        show_projections and show_projection_x/y preferences.
    projection_reducer : {'sum', 'mean', 'max'}, default: 'sum'
        Reduce over the other dimension, excluding masked and non-finite data.
        This is a pointwise reduction, not a coordinate-weighted integral.
    projection_data : mapping, optional
        Map a retained dimension to a reference NDDataset or list of them.
        A 2D reference contributes one curve per row. References replace the
        calculated projection for that dimension. Their coordinates may have
        different sampling, but must have compatible units and overlap the
        map. Coordinates are converted without interpolation or input mutation.
        Without an explicit selection, supplied reference dimensions are enabled.
    projection_kwargs : mapping, optional
        Per-dimension dictionaries accepting color, linestyle, linewidth,
        labels, legend (bool or location), intensity_label and title. Styles
        may be scalar or one per reference curve; labels must be one per curve.
    projection_size : float, default: 0.25
        Marginal size as a fraction of the corresponding main axes size.
    projection_pad : float, default: 0.12
        Gap between the map and each marginal, in inches.
    positive_color, negative_color : color, optional
        Use a two-color, zero-centered palette for signed contours. An omitted
        counterpart defaults to red (positive) or blue (negative). The colorbar,
        if requested, uses the same sign palette and symmetric amplitude range.
        These colors take precedence over cmap/norm. Filled contours include
        a zero boundary when the specified levels span both signs.
    positive_linestyle, negative_linestyle : str, optional
        Contour line style for each sign; otherwise use linestyle.
    diagonal : bool, default: False
        Add a dotted diagonal within the shared coordinate range. Axis units
        must match.
    return_dict : bool, default: False
        Return a dictionary with fig and axes instead of the main axes. The
        axes mapping contains main and any top/right marginal axes.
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
    transposed : bool, optional, default: False
        Transpose the data before plotting (2D plots only).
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
    x_reverse : bool or None, optional, default: None
        reverse the x axis. Equivalent to reverse. If None, the
        coordinate convention described for reverse applies.
    ylabel or zlabel : str, optional
        label on the vertical axis.
    ylim or zlim : tuple, optional
        limit on the vertical axis.
    y_reverse : bool or None, optional, default: None
        reverse the y axis (2D plot only). If None, the y coordinate
        follows the same convention as reverse for the x axis.

    Returns
    -------
    Matplotlib Axes, dict or None
        The main axes, or a fig/axes dictionary when return_dict=True.

    See Also
    --------
    plot
    plot_2D
    plot_stack
    plot_map
    plot_surface
    plot_waterfall
    """
    return _plot_dataset(dataset, method="image", **kwargs)


def plot_2D(dataset, method=None, **kwargs):
    """
    Plot of 2D array.

    Parameters
    ----------
    dataset : :class:~spectrochempy.ddataset.nddataset.NDDataset
        Source of data to plot.
    method : str, optional, default: auto-detected from data dimensionality
        Name of plotting method to use. If None, method is chosen based on data
        dimensionality.

        1D plotting methods:

        - `pen` : Solid line plot
        - `bar` : Bar graph
        - `scatter` : Scatter plot
        - `scatter+pen` : Scatter plot with solid line

        2D plotting methods:

        - `stack` : Stacked plot
        - `map` : Contour plot
        - `image` : Image plot
        - `surface` : Surface plot
        - `waterfall` : Waterfall plot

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
    colorbar : bool, optional, default: True
        Show colorbar (2D plots only).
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
    projections : bool, str or sequence of str, optional
        For contour/contourf plots, add marginal panels retaining the named
        dataset dimensions. True selects both dimensions, False disables them.
        A dimension on the horizontal axis produces a top panel; a dimension
        on the vertical axis produces a right panel. Dimension names retain
        their meaning after transposition. When omitted, use the
        show_projections and show_projection_x/y preferences.
    projection_reducer : {'sum', 'mean', 'max'}, default: 'sum'
        Reduce over the other dimension, excluding masked and non-finite data.
        This is a pointwise reduction, not a coordinate-weighted integral.
    projection_data : mapping, optional
        Map a retained dimension to a reference NDDataset or list of them.
        A 2D reference contributes one curve per row. References replace the
        calculated projection for that dimension. Their coordinates may have
        different sampling, but must have compatible units and overlap the
        map. Coordinates are converted without interpolation or input mutation.
        Without an explicit selection, supplied reference dimensions are enabled.
    projection_kwargs : mapping, optional
        Per-dimension dictionaries accepting color, linestyle, linewidth,
        labels, legend (bool or location), intensity_label and title. Styles
        may be scalar or one per reference curve; labels must be one per curve.
    projection_size : float, default: 0.25
        Marginal size as a fraction of the corresponding main axes size.
    projection_pad : float, default: 0.12
        Gap between the map and each marginal, in inches.
    positive_color, negative_color : color, optional
        Use a two-color, zero-centered palette for signed contours. An omitted
        counterpart defaults to red (positive) or blue (negative). The colorbar,
        if requested, uses the same sign palette and symmetric amplitude range.
        These colors take precedence over cmap/norm. Filled contours include
        a zero boundary when the specified levels span both signs.
    positive_linestyle, negative_linestyle : str, optional
        Contour line style for each sign; otherwise use linestyle.
    diagonal : bool, default: False
        Add a dotted diagonal within the shared coordinate range. Axis units
        must match.
    return_dict : bool, default: False
        Return a dictionary with fig and axes instead of the main axes. The
        axes mapping contains main and any top/right marginal axes.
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
    transposed : bool, optional, default: False
        Transpose the data before plotting (2D plots only).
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
    x_reverse : bool or None, optional, default: None
        reverse the x axis. Equivalent to reverse. If None, the
        coordinate convention described for reverse applies.
    ylabel or zlabel : str, optional
        label on the vertical axis.
    ylim or zlim : tuple, optional
        limit on the vertical axis.
    y_reverse : bool or None, optional, default: None
        reverse the y axis (2D plot only). If None, the y coordinate
        follows the same convention as reverse for the x axis.

    Returns
    -------
    Matplotlib Axes, dict or None
        The main axes, or a fig/axes dictionary when return_dict=True.

    See Also
    --------
    plot
    plot_stack
    plot_map
    plot_image
    plot_surface
    plot_waterfall

    """

    from spectrochempy.plotting.plot_setup import lazy_ensure_mpl_config

    lazy_ensure_mpl_config()

    import matplotlib as mpl
    import matplotlib.backend_bases  # noqa: F401
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap
    from matplotlib.colors import Normalize
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.ticker import ScalarFormatter

    # Get preferences
    # ----------------------------------------------------------------------------------
    prefs = preferences
    kwargs = normalize_plot_kwargs(kwargs)
    requested_alpha = kwargs.get("alpha")
    requested_levels = kwargs.get("levels")

    # Resolve plotting style(s) locally (no global rcParams / no prefs.style mutation)
    style = normalize_style_argument(
        kwargs.pop("style", None),
        default=getattr(prefs, "style", None) or ["scpy"],
    )

    # Resolve rc_overrides for font settings (will be applied in the style context)
    rc_overrides = prefs.set_latex_font(prefs.font.family)
    if rc_overrides is None:
        rc_overrides = {}

    # Inject font.family as a list (Matplotlib requires list format)
    # This ensures prefs.font.family actually changes the rendered font
    if prefs.font.family is not None:
        rc_overrides["font.family"] = [prefs.font.family]

    # Filter rc_overrides to only include valid Matplotlib rcParams
    # and handle mathtext.fontset safely
    import warnings

    valid_mathtext_fontsets = {
        "dejavusans",
        "dejavuserif",
        "cm",
        "stix",
        "stixsans",
        "custom",
    }

    safe_rc = {}
    for key, value in rc_overrides.items():
        if key in mpl.rcParams:
            # Special handling for mathtext.fontset
            if key == "mathtext.fontset":
                if value in valid_mathtext_fontsets:
                    safe_rc[key] = value
                else:
                    warnings.warn(
                        f"Ignoring invalid mathtext.fontset: {value}", stacklevel=2
                    )
            else:
                safe_rc[key] = value
        else:
            warnings.warn(f"Ignoring unknown rcParam: {key}", stacklevel=2)

    # Apply unified style context for entire plotting operation
    # This includes: figure creation, colormap resolution, line style resolution, and rendering
    # Style context must wrap everything for matplotlib prop_cycle and image.cmap to work correctly
    # IMPORTANT: rc_context must be OUTSIDE style context so user preferences override style
    with plt.style.context(style), mpl.rc_context(safe_rc):
        # Redirections ?
        # ----------------------------------------------------------------------------------
        # should we redirect the plotting to another method
        if dataset._squeeze_ndim < 2:
            if method is None:
                return dataset.plot_1D(**kwargs)
            method = validate_method_for_target_dimension(
                method,
                target="1d",
                source="plot_2D() with 1D data",
            )
            return dataset.plot_1D(method=method, **kwargs)

        # do not display colorbar if it's not a surface plot
        # except if we have asked to d so

        # often we do need to plot only data when plotting on top of a previous plot
        data_only = kwargs.get("data_only", False)

        # Extract colorbar kwarg - default to False
        # "auto" triggers auto-detection based on method and data type
        colorbar = kwargs.pop("colorbar", False)

        # For waterfall method, we need to pass colorbar to _plot_waterfall_3d
        # but colorbar was already popped, so we add it back for waterfall
        if method == "waterfall":
            kwargs["colorbar"] = colorbar

        # Extract legend kwarg - only used for lines/stack methods
        legend = kwargs.pop("legend", None)

        # Get the data to plot
        # ---------------------------------------------------------------
        # if we want to plot the transposed dataset
        transposed = kwargs.get("transposed", False)
        if transposed:
            new = dataset.copy().T  # transpose dataset
            nameadd = ".T"
        else:
            new = dataset  # .copy()
            nameadd = ""
        new = new.squeeze()

        if kwargs.get("y_reverse", False):
            new = new[::-1]
        projection_panels = _prepare_projections(new, method, kwargs, prefs)

        # EARLY RETURN FOR WATERFALL - before any figure creation
        # Waterfall uses its own 3D rendering and must not go through _figure_setup
        if method == "waterfall":
            # Call the 3D waterfall function directly
            if kwargs.get("secondary_x") is not None:
                raise ValueError("secondary_x requires a 2D Cartesian plot.")
            return _plot_waterfall_3d(new, prefs=prefs, **kwargs)

        # Figure setup
        # ------------------------------------------------------------------------
        method, fig, ndaxes = new._figure_setup(
            ndim=2,
            method=method,
            style=style,
            **kwargs,
        )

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

        ax.name += nameadd

        # Resolve line/marker styles using centralized L1 function
        style_kwargs = resolve_line_style(
            dataset=new,
            geometry="line",
            kwargs=kwargs,
            prefs=prefs,
        )

        lw = style_kwargs["linewidth"]
        if lw == "auto":
            lw = prefs.lines_linewidth
        ls = style_kwargs["linestyle"]
        if ls == "auto":
            ls = prefs.lines_linestyle
        marker = style_kwargs["marker"]
        if marker == "auto":
            marker = None
        markersize = style_kwargs["markersize"]

        alpha = requested_alpha if requested_alpha is not None else prefs.contour_alpha

        number_x_labels = kwargs.get("n_x_labels", prefs.number_of_x_labels)
        number_y_labels = kwargs.get("n_y_labels", prefs.number_of_y_labels)
        number_z_labels = kwargs.get("n_z_labels", prefs.number_of_z_labels)

        if method in ["stack", "lines"]:
            nxl = number_x_labels
            nyl = number_z_labels
        else:
            nxl = number_x_labels
            nyl = number_y_labels

        ax.xaxis.set_major_locator(MaxNLocator(nbins=nxl))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=nyl))
        if method not in ["surface"]:
            ax.xaxis.set_ticks_position("bottom")
            ax.yaxis.set_ticks_position("left")

        # the next lines are to avoid multipliers in axis scale
        formatter = ScalarFormatter(useOffset=False)
        ax.xaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_formatter(formatter)

        # ------------------------------------------------------------------------
        # Set axis
        # ------------------------------------------------------------------------
        # set the abscissa axis
        # the actual dimension name is the last in the new.dims list
        dimx = new.dims[-1]
        x = getattr(new, dimx)
        if x is not None and x._implements("CoordSet"):
            # if several coords, take the default ones:
            x = x.default
        xsize = new.shape[-1]
        show_x_points = False
        if x is not None and hasattr(x, "show_datapoints"):
            show_x_points = x.show_datapoints
        if show_x_points:
            # remove data and units for display
            x = Coord.arange(xsize)

        discrete_data = False

        if x is not None and (not x.is_empty or x.is_labeled):
            xdata = x.data
            if not np.any(xdata) and x.is_labeled:
                discrete_data = True
                # take into account the fact that sometimes axis have just labels
                xdata = range(1, len(x.labels) + 1)
        else:
            xdata = range(xsize)

        xl = [xdata[0], xdata[-1]]
        xl.sort()

        if xsize < number_x_labels + 1:
            # extend the axis so that the labels are not too close to the limits
            inc = abs(xdata[1] - xdata[0]) * 0.5
            xl = [xl[0] - inc, xl[1] + inc]

        if data_only:
            xl = ax.get_xlim()
        elif (
            method != "surface"
            and "xlim" not in kwargs
            and np.isfinite(ax.dataLim.intervalx).all()
        ):
            # The axes may already contain curves or contour collections.
            left, right = sorted(ax.get_xlim())
            xl = [min(left, xl[0]), max(right, xl[1])]

        xlim = list(kwargs.get("xlim", xl))
        xlim.sort()
        xlim[-1] = min(xlim[-1], xl[-1])
        xlim[0] = max(xlim[0], xl[0])

        # Apply X axis policy using shared helper
        _apply_x_axis_policy(ax, x, xlim, kwargs)

        xscale = kwargs.get("xscale", "linear")
        ax.set_xscale(xscale)  # , nonpositive='mask')

        # set the ordinates axis
        # ------------------------------------------------------------------------
        # the actual dimension name is the second in the new.dims list
        dimy = new.dims[-2]
        y = getattr(new, dimy)
        if y is not None and y._implements("CoordSet"):
            # if several coords, take the default ones:
            y = y.default
        ysize = new.shape[-2]

        show_y_points = False
        if y is not None and hasattr(y, "show_datapoints"):
            show_y_points = y.show_datapoints
        if show_y_points:
            # remove data and units for display
            y = Coord.arange(ysize)

        if y is not None and (not y.is_empty or y.is_labeled):
            ydata = y.data

            if not np.any(ydata) and y.is_labeled:
                ydata = range(1, len(y.labels) + 1)
        else:
            ydata = range(ysize)

        yl = [ydata[0], ydata[-1]]
        yl.sort()

        if ysize < number_y_labels + 1:
            # extend the axis so that the labels are not too close to the limits
            inc = abs(ydata[1] - ydata[0]) * 0.5
            yl = [yl[0] - inc, yl[1] + inc]

        if data_only:
            yl = ax.get_ylim()

        ylim = list(kwargs.get("ylim", yl))
        ylim.sort()
        ylim[-1] = min(ylim[-1], yl[-1])
        ylim[0] = max(ylim[0], yl[0])

        yscale = kwargs.get("yscale", "linear")
        ax.set_yscale(yscale)

        # z intensity (by default we plot real component of the data)
        # ------------------------------------------------------------------------
        if not kwargs.get("imag", False):
            zdata = new.real.masked_data
        else:
            zdata = new.imag.masked_data

        levels = requested_levels
        percentile = kwargs.get("symmetric_percentile")
        if percentile is not None:
            if method not in {"image", "contourf"}:
                raise ValueError("symmetric_percentile requires a filled contour plot.")
            if not 0 < percentile <= 100:
                raise ValueError("symmetric_percentile must be in (0, 100].")
            scale_options = (
                "levels",
                "norm",
                "vmin",
                "vmax",
                "positive_color",
                "negative_color",
            )
            if any(kwargs.get(key) is not None for key in scale_options):
                raise ValueError(
                    "symmetric_percentile defines levels and normalization."
                )
            zdata = np.ma.masked_invalid(zdata)
            valid = abs(zdata.compressed())
            if not valid.size:
                raise ValueError(
                    "symmetric_percentile requires finite, unmasked values."
                )
            if discrete_data:
                raise ValueError("symmetric_percentile requires numeric coordinates.")
            if valid.max() >= 1e250:
                raise ValueError(
                    "Rescale intensities before plotting symmetric contours."
                )
            bound = np.percentile(valid, percentile)
            if bound < 1e-12:
                bound = 1e-12
            levels = np.linspace(-bound, bound, kwargs.get("nlevels", 61))

        zlim = kwargs.get("zlim", (np.ma.min(zdata), np.ma.max(zdata)))

        if method in ["stack", "lines"]:
            # the z axis info
            # ---------------
            # zl = (np.min(np.ma.min(ys)), np.max(np.ma.max(ys)))
            amp = 0  # np.ma.ptp(zdata) / 50.
            zl = (np.min(np.ma.min(zdata) - amp), np.max(np.ma.max(zdata)) + amp)
            zlim = list(kwargs.get("zlim", zl))
            zlim.sort()
            current = None
            if "zlim" not in kwargs and not kwargs.get("clear", True) and ax.lines:
                current = sorted(ax.get_ylim())
                zlim = [min(zlim[0], current[0]), max(zlim[1], current[1])]
            z_reverse = kwargs.get("z_reverse", False)
            if z_reverse:
                zlim.reverse()

            # set the limits
            # ---------------
            if yscale == "log" and min(zlim) <= 0:
                # set the limits wrt smallest and largest strictly positive values
                mi = np.amin(np.abs(zdata))
                ma = np.amax(np.abs(zdata))
                log_lim = [
                    10 ** (int(np.log10(mi + (ma - mi) * 0.001)) - 1),
                    10 ** (int(np.log10(ma)) + 1),
                ]
                if current is not None:
                    # keep the limits of the curves already drawn (clear=False)
                    if current[0] > 0:
                        log_lim[0] = min(log_lim[0], current[0])
                    log_lim[1] = max(log_lim[1], current[1])
                ax.set_ylim(log_lim)
            else:
                ax.set_ylim(zlim)

        else:
            # the y axis info
            # ----------------
            if data_only:
                ylim = ax.get_ylim()

            ylim = list(kwargs.get("ylim", ylim))
            ylim.sort()

            # Apply Y axis policy using shared helper
            _apply_y_axis_policy(ax, y, ylim, kwargs)

        # ------------------------------------------------------------------------
        # plot the dataset
        # ------------------------------------------------------------------------
        grid = kwargs.get("grid", prefs.axes_grid)
        ax.grid(grid)

        # Resolve colormap and normalization using unified helper
        # Priority: norm > cmap > cmap_mode > auto-detection > contrast_safe
        cmap = kwargs.get("cmap")
        cmap_mode = kwargs.get("cmap_mode", "auto")
        center = kwargs.get("center")
        norm = kwargs.get("norm")
        vmin = kwargs.get("vmin")
        vmax = kwargs.get("vmax")
        if percentile is not None:
            vmin, vmax = -bound, bound
        contrast_safe = kwargs.get("contrast_safe", True)
        min_contrast = kwargs.get("min_contrast", 1.5)
        diverging_margin = kwargs.get("diverging_margin", 0.05)

        # Get background color from axes
        try:
            facecolor = ax.get_facecolor()
            if facecolor and len(facecolor) > 0:
                bg_rgba = facecolor[0]
                background_rgb = (bg_rgba[0], bg_rgba[1], bg_rgba[2])
            else:
                background_rgb = (1.0, 1.0, 1.0)
        except Exception:
            background_rgb = (1.0, 1.0, 1.0)

        # For image, map, surface methods, use the unified colormap resolution
        if method in ["map", "image", "contour", "contourf", "surface"]:
            geometry = (
                method  # "map" -> "contour", "image" -> "image", "surface" -> "surface"
            )
            # Style context is already active from the outer wrapper - no need for nested context
            named_norm = isinstance(norm, str)
            normalization = resolve_2d_norm(
                norm,
                vmin=vmin,
                vmax=vmax,
                **{
                    key: kwargs[key]
                    for key in ("gamma", "linthresh", "vcenter", "halfrange")
                    if key in kwargs
                },
            )
            cmap, norm = resolve_2d_colormap(
                zdata,
                cmap=cmap,
                cmap_mode=cmap_mode,
                center=center,
                norm=None if named_norm else normalization,
                vmin=vmin,
                vmax=vmax,
                contrast_safe=contrast_safe,
                min_contrast=min_contrast,
                background_rgb=background_rgb,
                geometry=geometry,
                diverging_margin=diverging_margin,
                prefs=prefs,
            )
            if named_norm:
                normalization.autoscale_None(np.ma.masked_invalid(zdata))
                norm = normalization
            if percentile is not None:
                norm = Normalize(vmin=vmin, vmax=vmax)
        else:
            # For non-image methods, use simple normalization
            if norm is None:
                zmin, zmax = zlim
                norm = Normalize(vmin=zmin, vmax=zmax)
            if cmap is None:
                cmap = prefs.colormap
            elif isinstance(cmap, str):
                cmap = plt.get_cmap(cmap)

        if method in ("contour", "contourf", "map", "image") and (
            kwargs.get("positive_color") is not None
            or kwargs.get("negative_color") is not None
        ):
            cmap = ListedColormap(
                [
                    kwargs["negative_color"]
                    if kwargs.get("negative_color") is not None
                    else "#2166ac",
                    kwargs["positive_color"]
                    if kwargs.get("positive_color") is not None
                    else "#b2182b",
                ]
            )
            zdata = np.ma.masked_invalid(zdata)
            bound = float(np.ma.max(np.ma.abs(zdata))) if zdata.count() else 0.0
            bound = bound or 1.0
            norm = TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound)

        # Initialize mappable tracker for colorbar
        mappable = None

        if method in ["surface"]:
            # Ensure 3D axes
            if not hasattr(ax, "plot_surface"):
                fig = ax.figure
                fig.delaxes(ax)
                ax = fig.add_subplot(111, projection="3d")
                ndaxes["main"] = ax

                # Re-apply axis inversions after recreating 3D axes using shared helpers
                _apply_x_axis_policy(ax, x, [np.min(xdata), np.max(xdata)], kwargs)
                _apply_y_axis_policy(ax, y, [np.min(ydata), np.max(ydata)], kwargs)

            X, Y = np.meshgrid(xdata, ydata)
            Z = zdata.copy()

            # masker data not taken into account in surface plot
            Z[dataset.mask] = np.nan

            # Plot the surface.  #TODO : improve this (or remove it)

            antialiased = kwargs.get("antialiased", prefs.antialiased)
            rcount = kwargs.get("rcount", prefs.rcount)
            ccount = kwargs.get("ccount", prefs.ccount)
            ax.set_facecolor("w")
            mappable = ax.plot_surface(
                X,
                Y,
                Z,
                cmap=cmap,
                linewidth=lw,
                antialiased=antialiased,
                rcount=rcount,
                ccount=ccount,
                edgecolor="k",
                norm=norm,
            )

        elif method in ["image", "contourf"]:
            if discrete_data:
                method = "map"

            else:
                contour_levels = levels
                if contour_levels is None:
                    kwargs["nlevels"] = 500
                    if not hasattr(new, "clevels") or new.clevels is None:
                        new.clevels = _get_clevels(zdata, prefs, **kwargs)
                    contour_levels = new.clevels
                if (
                    (
                        kwargs.get("positive_color") is not None
                        or kwargs.get("negative_color") is not None
                    )
                    and not np.isscalar(contour_levels)
                    and min(contour_levels) < 0 < max(contour_levels)
                ):
                    contour_levels = np.unique([*contour_levels, 0.0])
                mappable = ax.contourf(
                    xdata,
                    ydata,
                    zdata,
                    contour_levels,
                    alpha=alpha,
                    extend="both" if percentile is not None else "neither",
                )
                mappable.set_cmap(cmap)
                mappable.set_norm(norm)

                # For colorbar, create a ScalarMappable with the resolved norm
                colorbar_mappable = ScalarMappable(norm=norm, cmap=cmap)
                colorbar_mappable.set_array(zdata)

        elif method in ["map", "contour"]:
            if discrete_data:
                _colormap = plt.get_cmap(cmap)
                scalarMap = ScalarMappable(norm=norm, cmap=_colormap)
                mappable = scalarMap

                # marker = kwargs.get('marker', kwargs.get('m', None))
                markersize = kwargs.get("markersize", 5.0)
                # markevery = kwargs.get('markevery', kwargs.get('me', 1))

                for i in ydata:
                    for j in xdata:
                        (li,) = ax.plot(j, i, lw=lw, marker="o", markersize=markersize)
                        li.set_color(scalarMap.to_rgba(zdata[i - 1, j - 1]))

            else:
                # contour plot
                # -------------
                contour_levels = levels
                if contour_levels is None:
                    if not hasattr(new, "clevels") or new.clevels is None:
                        new.clevels = _get_clevels(zdata, prefs, **kwargs)
                    contour_levels = new.clevels

                mappable = ax.contour(
                    xdata,
                    ydata,
                    zdata,
                    contour_levels,
                    linewidths=lw,
                    alpha=alpha,
                    linestyles=ls,
                )
                mappable.set_cmap(cmap)
                mappable.set_norm(norm)
                if "positive_linestyle" in kwargs or "negative_linestyle" in kwargs:
                    mappable.set_linestyles(
                        [
                            kwargs.get(
                                "negative_linestyle"
                                if level < 0
                                else "positive_linestyle",
                                ls,
                            )
                            for level in mappable.levels
                        ]
                    )

                # For continuous colorbar, create a ScalarMappable with the resolved norm
                colorbar_mappable = ScalarMappable(norm=norm, cmap=cmap)
                colorbar_mappable.set_array(zdata)

        elif method in ["stack", "lines"]:
            # stack plot
            # ----------
            # now plot the collection of lines
            # map colors - always use y-coordinate range (not data intensity)
            # Compute normalization from y-coordinate data, not axis limits
            # Ensure vmin <= vmax regardless of ylim order or axis reversal
            y_coord_data = y.data if y is not None else np.arange(ysize)

            # Guard against non-numeric y-coordinates (e.g., PCA component labels)
            y_coord_array = np.asarray(y_coord_data)
            use_index_fallback = False

            if (
                y_coord_data is None
                or y_coord_array.dtype == object
                or not np.issubdtype(y_coord_array.dtype, np.number)
            ):
                use_index_fallback = True

            if use_index_fallback:
                y_coord_array = np.arange(ysize)

            y_coord_min = np.nanmin(y_coord_array)
            y_coord_max = np.nanmax(y_coord_array)
            vmin = min(y_coord_min, y_coord_max)
            vmax = max(y_coord_min, y_coord_max)
            norm = Normalize(vmin=vmin, vmax=vmax)

            # Initialize is_categorical (default True - no colorbar unless proven continuous)
            is_categorical = True

            # Get palette parameter for auto-detection
            palette = kwargs.pop("palette", None)

            # Check if user explicitly provided color or cmap (backward compatibility)
            explicit_color = kwargs.get("color")
            explicit_cmap = kwargs.get("cmap")

            if explicit_color is not None:
                # User explicitly passed color - could be a single color or a list
                if isinstance(explicit_color, (list)):
                    # Check if it's a list of colors or a single color wrapped in a list
                    # A list of colors would have color-like elements (strings, tuples)
                    if len(explicit_color) > 0:
                        first_elem = explicit_color[0]
                        if isinstance(first_elem, (list, tuple)) and len(
                            first_elem
                        ) in (
                            3,
                            4,
                        ):
                            # It's a list of color tuples - use as-is
                            colors = list(explicit_color)
                        elif len(explicit_color) == 1:
                            # Single color wrapped in list - treat as single color
                            colors = [explicit_color[0]]
                        else:
                            # Multiple color strings - use as-is for cycling
                            colors = list(explicit_color)
                    else:
                        colors = [explicit_color]
                elif isinstance(explicit_color, tuple):
                    # Tuple - could be RGB/RGBA or just a single item - treat as single color
                    colors = [explicit_color]
                else:
                    # Single color value (string, number, etc.)
                    colors = [explicit_color]
                scalarMap = None
                is_categorical = True  # Explicit colors are categorical
            elif explicit_cmap is not None:
                # User explicitly passed colormap - use continuous mapping
                _colormap = plt.get_cmap(
                    explicit_cmap if explicit_cmap != "Undefined" else "viridis"
                )
                scalarMap = ScalarMappable(norm=norm, cmap=_colormap)
                colors = None
                mappable = scalarMap
                is_categorical = False
            else:
                # Use auto-detection helper (L1)
                contrast_safe = kwargs.get("contrast_safe", True)
                min_contrast = kwargs.get("min_contrast", 1.5)
                colors, is_categorical, mappable = resolve_stack_colors(
                    new,
                    palette=palette,
                    n=ysize,
                    geometry="line",
                    contrast_safe=contrast_safe,
                    min_contrast=min_contrast,
                    prefs=prefs,
                )
                if is_categorical:
                    # Categorical: use colors directly, no mappable
                    scalarMap = None
                else:
                    # Continuous: use the mappable from L1, build ScalarMappable with colors
                    from matplotlib.colors import LinearSegmentedColormap

                    _colormap = LinearSegmentedColormap.from_list(
                        "stack_cmap", colors, N=256
                    )
                    scalarMap = ScalarMappable(norm=norm, cmap=_colormap)
                    # Update mappable with the new colormap
                    mappable = ScalarMappable(norm=norm, cmap=_colormap)
                    mappable.set_array(np.arange(ysize))
                    colors = None

            # we display the line in the reverse order, so that the last
            # are behind the first.

            clear = kwargs.get("clear", True)
            existing_lines = []
            if not clear and not transposed:
                existing_lines.extend(ax.lines)  # keep the old lines

            # Pre-compute zorders (policy: later lines have lower zorder)
            n_lines = zdata.shape[0]
            zorders = [n_lines + 1 - i for i in range(n_lines)]

            # Pre-compute colors for each line
            fmt = kwargs.get("label_fmt", "{:.5f}")
            line_colors = []
            line_labels = []
            has_colors = colors is not None and len(colors) > 0
            for i in range(n_lines):
                if scalarMap is not None:
                    line_colors.append(scalarMap.to_rgba(ydata[i]))
                elif has_colors:
                    line_colors.append(colors[i % len(colors)])
                else:
                    line_colors.append(None)
                if y is not None and y.is_labeled and i < len(y.labels):
                    line_labels.append(str(y.labels[i]))
                else:
                    line_labels.append(fmt.format(ydata[i]))

            # Use render_lines for drawing
            new_lines = render_lines(
                ax,
                xdata,
                zdata,
                colors=line_colors,
                linestyles=[ls] * n_lines,
                linewidths=[lw] * n_lines,
                markers=[marker] * n_lines,
                markersizes=[markersize] * n_lines,
                zorders=zorders,
                labels=line_labels,
                reverse=True,
                picker=True,
            )

            # render_lines adds lines to ax.lines in reverse z-order (last line first),
            # so legend entries appear reversed. Re-order ax.lines to natural order
            # without affecting per-line zorder (set explicitly above).
            for line in new_lines:
                line.remove()
            for line in reversed(new_lines):
                ax.add_line(line)

            # store the full set of lines (render_lines already added them to ax)
            new._ax_lines = existing_lines + new_lines

        if data_only:
            # if data only (we will not set axes and labels
            # it was probably done already in a previous plot
            upper_parent = _panel_axes(ax).get("top", ax)
            _add_secondary_x(ax, kwargs.get("secondary_x"), parent=upper_parent)
            return ax

        # display a title
        # ------------------------------------------------------------------------
        title = kwargs.get("title")
        if title:
            ax.set_title(title)
        elif kwargs.get("plottitle", False):
            ax.set_title(new.name)

        # ----------------------------------------------------------------------------------
        # labels
        # ----------------------------------------------------------------------------------
        # x label
        xlabel = kwargs.get("xlabel")
        if show_x_points:
            xlabel = "data points"
        if not xlabel:
            xlabel = make_label(x, new.dims[-1])
        ax.set_xlabel(xlabel)

        uselabelx = kwargs.get("uselabel_x", False)
        if (
            x
            and x.is_labeled
            and (uselabelx or not np.any(x.data))
            and len(x.labels) < number_x_labels + 1
        ):
            # TODO refine this to use different orders of labels
            ax.set_xticks(xdata)
            ax.set_xticklabels(x.labels)

        # y label
        # ------------------------------------------------------------------------
        ylabel = kwargs.get("ylabel")
        if show_y_points:
            ylabel = "data points"
        if not ylabel:
            if method in ["stack", "lines"]:
                ylabel = make_label(new, "values")

            else:
                ylabel = make_label(y, new.dims[-2])
                # y tick labels
                uselabely = kwargs.get("uselabel_y", False)
                if (
                    y
                    and y.is_labeled
                    and (uselabely or not np.any(y.data))
                    and len(y.labels) < number_y_labels
                ):
                    # TODO refine this to use different orders of labels
                    ax.set_yticks(ydata)
                    ax.set_yticklabels(y.labels)

        # z label
        # ------------------------------------------------------------------------
        zlabel = kwargs.get("zlabel")
        if not zlabel:
            if method in ["stack", "lines"]:
                zlabel = make_label(y, new.dims[-2])
            elif method in ["surface"]:
                zlabel = make_label(new, "values")
                ax.set_zlabel(zlabel)
            else:
                zlabel = make_label(new, "z")

        # do we display the ordinate axis?
        if kwargs.get("show_y", True):
            ax.set_ylabel(ylabel)
        else:
            ax.set_yticks([])

        # Create colorbar if requested (L3 responsibility)
        # Colorbar policy:
        # - True: always show
        # - False: never show
        # - "auto": show for continuous, not for categorical
        _show_colorbar = False
        if (
            colorbar is True
            or colorbar == "auto"
            and method
            in [
                "map",
                "image",
                "contour",
                "contourf",
                "surface",
            ]
            or colorbar == "auto"
            and method in ["stack", "lines"]
            and not is_categorical
        ):
            _show_colorbar = True

        if _show_colorbar and mappable is not None:
            fig = ax.figure
            if method in ["stack", "lines"] and not hasattr(ax, "_scp_colorbar"):
                # Semantic label: color represents y coordinate
                y_coord_label = make_label(y, new.dims[-2])
                cb = fig.colorbar(
                    mappable,
                    ax=ax,
                    location="right",
                    pad=0.02,
                    fraction=0.05,
                    aspect=30,
                )
                cb.set_label(y_coord_label)
                _apply_colorbar_tick_policy(cb, norm, vmin=vmin, vmax=vmax)
                ax._scp_colorbar = cb
            elif method in [
                "map",
                "image",
                "contour",
                "contourf",
                "surface",
            ] and not hasattr(ax, "_scp_colorbar"):
                # Use continuous colorbar mappable if available (for contour plots)
                cb_mappable = locals().get("colorbar_mappable", mappable)
                cb = fig.colorbar(
                    cb_mappable,
                    extend="both" if percentile is not None else None,
                    ax=ax,
                    location="right",
                    pad=0.02,
                    fraction=0.05,
                    aspect=30,
                )
                cb.set_label(zlabel)
                _apply_colorbar_tick_policy(cb, norm, vmin=vmin, vmax=vmax)
                ax._scp_colorbar = cb

        # do we display the zero line
        if kwargs.get("show_zero", False):
            ax.axhline(y=0, color="k", linestyle="--", alpha=0.5)

        # Handle equal_aspect for 2D plots (contour, contourf, image, map)
        # Hierarchy: explicit kwarg > preference > default (False)
        equal_aspect_explicit = "equal_aspect" in kwargs
        equal_aspect = kwargs.get("equal_aspect", prefs.image_equal_aspect)

        if equal_aspect and method in ["contour", "contourf", "image", "map"]:
            if _can_enforce_equal_aspect(new):
                if equal_aspect_explicit or _has_reasonable_equal_aspect_ratio(new):
                    ax.set_aspect("equal", adjustable="box")
                else:
                    info_(
                        "equal_aspect preference ignored: X/Y ranges are too "
                        "different for a readable default layout."
                    )
            else:
                info_(
                    "equal_aspect=True ignored: X and Y units are incompatible or missing."
                )

        # Handle equal_aspect for 3D surface plots
        if method == "surface":
            _handle_3d_aspect(ax, new, **kwargs)

        # Apply final axis limits (user overrides)
        # This must be after all rendering and colorbar creation
        user_xlim = kwargs.get("xlim")
        user_ylim = kwargs.get("ylim")
        if user_xlim is not None:
            ax.set_xlim(user_xlim)
        if user_ylim is not None:
            ax.set_ylim(user_ylim)

        # Display legend for lines/stack methods when requested
        # legend can be:
        #   - True: show with auto-populated labels
        #   - str: show at given location
        #   - list/ndarray: use as explicit labels
        #   - False / None: no legend
        if method in ("lines", "stack") and legend is not None:
            if isinstance(legend, str):
                _ = ax.legend(loc=legend)
            elif legend is True:
                _ = ax.legend()
            elif isinstance(legend, bool):
                pass  # legend=False — do nothing
            else:
                _ = ax.legend(labels=list(legend))

        if kwargs.get("diagonal", False):
            if method not in ("contour", "contourf", "map", "image"):
                raise ValueError("A diagonal requires a contour or contourf plot")
            if not _can_enforce_equal_aspect(new):
                raise ValueError("A diagonal requires matching coordinate units")
            lo = max(min(ax.get_xlim()), min(ax.get_ylim()))
            hi = min(max(ax.get_xlim()), max(ax.get_ylim()))
            if lo < hi:
                ax.plot([lo, hi], [lo, hi], color="0.6", linestyle=":", linewidth=0.7)
        _draw_projections(
            ax,
            projection_panels,
            clear=kwargs.get("clear", True),
            preserve_title=not kwargs.get("clear", True) and "title" not in kwargs,
        )
        upper_parent = _panel_axes(ax).get("top", ax)
        _add_secondary_x(ax, kwargs.get("secondary_x"), parent=upper_parent)
        if kwargs.get("return_dict", False):
            return {"fig": fig, "axes": _panel_axes(ax)}
        return ax


def _plot_waterfall_3d(new, prefs, **kwargs):
    """
    Plot a 2D dataset as a true 3D waterfall plot.

    Parameters
    ----------
    new : NDDataset
        The 2D dataset to plot.
    prefs : Preferences
        Plot preferences.
    **kwargs
        Additional keyword arguments:
        - ax: Axes object (optional)
        - fill_mode: None | "white" | "match" | "alpha" | "uniform"
          Default: None (lines only, recommended scientific default)
        - fill_alpha: float (default 0.6)
        - azim: float (default 25.0)
        - elev: float (default -60.0)
        - palette: color palette
        - linewidth: float
        - alpha: float
        - x_reverse: bool
        - y_reverse: bool
        - zlim: tuple
        - title: str
        - xlabel: str
        - ylabel: str
        - zlabel: str

    Returns
    -------
    ax : Axes3D
        The 3D axes containing the plot.
    """
    from spectrochempy.plotting.plot_setup import lazy_ensure_mpl_config

    lazy_ensure_mpl_config()

    # Handle colorbar kwarg - not supported for waterfall
    colorbar = kwargs.get("colorbar")
    if colorbar is not None and colorbar is not False:
        import warnings

        warnings.warn("colorbar ignored for waterfall", stacklevel=2)

    # Extract data
    dimx = new.dims[-1]
    x = getattr(new, dimx)
    if x is not None and x._implements("CoordSet"):
        x = x.default
    xdata = x.data if x is not None and not x.is_empty else np.arange(new.shape[-1])

    dimy = new.dims[-2]
    y = getattr(new, dimy)
    if y is not None and y._implements("CoordSet"):
        y = y.default
    ydata = y.data if y is not None and not y.is_empty else np.arange(new.shape[-2])

    zdata = new.real.masked_data
    n_spectra = zdata.shape[0]

    # Get kwargs
    fill_mode = kwargs.get("fill_mode", None)
    fill_alpha = kwargs.get("fill_alpha", 0.6)

    # Waterfall-specific camera defaults (independent of other 3D plots)
    DEFAULT_WATERFALL_ELEV = 25
    DEFAULT_WATERFALL_AZIM = -60

    azim = kwargs.get("azim", DEFAULT_WATERFALL_AZIM)
    elev = kwargs.get("elev", DEFAULT_WATERFALL_ELEV)

    linewidth = kwargs.get("linewidth", prefs.lines_linewidth)
    alpha = kwargs.get("alpha", None)

    # Create figure and axes using unified get_figure infrastructure
    from spectrochempy.utils.mplutils import get_figure

    user_ax = kwargs.get("ax")
    if user_ax is not None:
        if hasattr(user_ax, "plot3D") or user_ax.name == "3d":
            fig = user_ax.figure
            ax = user_ax
        else:
            fig = user_ax.figure
            fig.delaxes(user_ax)
            ax = fig.add_subplot(111, projection="3d")
    else:
        # Filter out waterfall-specific kwargs that get_figure doesn't understand
        fig_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k in ("figsize", "dpi", "facecolor", "edgecolor", "frameon")
        }
        fig = get_figure(**fig_kwargs)
        ax = fig.add_subplot(111, projection="3d")

    # Resolve colors using stack semantics
    palette = kwargs.get("palette", None)
    colors, is_categorical, mappable = resolve_stack_colors(
        new,
        palette=palette,
        n=n_spectra,
        geometry="line",
        prefs=prefs,
    )

    # Get z limit - handle masked arrays properly
    zlim = kwargs.get("zlim")
    if zlim is None:
        zmin = np.nanmin(zdata)
        zmax = np.nanmax(zdata)
        # Handle case where all values are masked (all NaN)
        zlim = (0.0, 1.0) if np.isnan(zmin) or np.isnan(zmax) else (zmin, zmax)

    baseline = np.nanmin(zdata)
    if np.isnan(baseline):
        baseline = 0.0

    # Plot each spectrum
    for i in range(n_spectra):
        # Get color for this spectrum - use proper color resolution
        if is_categorical:
            if not colors:
                raise ValueError("Categorical palette resolved to empty color list.")
            line_color = colors[i % len(colors)]
        else:
            line_color = mappable.to_rgba(i) if mappable is not None else "k"

        # Enforce strict RGBA normalization to prevent silent fallback to prop_cycle
        from matplotlib.colors import is_color_like
        from matplotlib.colors import to_rgba

        if not is_color_like(line_color):
            raise ValueError(
                f"Invalid color resolved for waterfall line {i}: {line_color}"
            )

        line_color = to_rgba(line_color)

        y_val = ydata[i]
        z_vals = zdata[i, :]

        # Handle masked arrays - convert to nan
        if np.ma.isMaskedArray(z_vals):
            z_vals = z_vals.filled(np.nan)
        else:
            z_vals = np.asarray(z_vals)

        # Detect contiguous finite segments
        finite = np.isfinite(z_vals)
        segments = []
        start = None
        for j, ok in enumerate(finite):
            if ok and start is None:
                start = j
            elif not ok and start is not None:
                segments.append((start, j))
                start = None
        if start is not None:
            segments.append((start, len(z_vals)))

        # If no valid segments, skip this spectrum
        if not segments:
            continue

        line_alpha = alpha if alpha is not None else 1.0

        # Process each segment
        for seg_start, seg_end in segments:
            x_seg = xdata[seg_start:seg_end]
            z_seg = z_vals[seg_start:seg_end]
            y_seg = np.full_like(x_seg, y_val)

            # Create vertices for fill-under polygon
            if fill_mode is not None:
                verts = [(x_seg[0], y_val, baseline)]
                for j in range(len(x_seg)):
                    verts.append((x_seg[j], y_val, z_seg[j]))
                verts.append((x_seg[-1], y_val, baseline))

                poly = Poly3DCollection([verts])
                poly._depthshade = False
                poly.set_zsort("average")

                if fill_mode == "white":
                    poly.set_facecolor("white")
                    poly.set_alpha(fill_alpha)
                    poly.set_edgecolor("none")
                elif fill_mode == "match":
                    poly.set_facecolor(line_color)
                    poly.set_alpha(fill_alpha)
                    poly.set_edgecolor("none")
                elif fill_mode == "alpha":
                    from matplotlib.colors import to_rgba

                    fc = to_rgba(line_color, fill_alpha)
                    poly.set_facecolor(fc)
                    poly.set_edgecolor("none")
                elif fill_mode == "uniform":
                    poly.set_facecolor("0.9")
                    poly.set_alpha(fill_alpha)
                    poly.set_edgecolor("none")

                ax.add_collection3d(poly)

            # Plot line for this segment
            lines = ax.plot(
                x_seg,
                y_seg,
                z_seg,
                color=line_color,
                linewidth=linewidth,
                alpha=line_alpha,
            )
            for line in lines:
                line._depthshade = False

    # Set axis limits
    ax.set_xlim(np.min(xdata), np.max(xdata))
    ax.set_ylim(np.min(ydata), np.max(ydata))
    ax.set_zlim(zlim)

    # Set view
    ax.view_init(elev=elev, azim=azim)

    # Apply axis reversal policies using shared helpers
    default_xlim = [np.min(xdata), np.max(xdata)]
    _apply_x_axis_policy(ax, x, default_xlim, kwargs)

    default_ylim = [np.min(ydata), np.max(ydata)]
    _apply_y_axis_policy(ax, y, default_ylim, kwargs)

    # Set labels
    xlabel = kwargs.get("xlabel")
    if not xlabel:
        xlabel = make_label(x, "x")
    ax.set_xlabel(xlabel)

    ylabel = kwargs.get("ylabel")
    if not ylabel:
        ylabel = make_label(y, "y")
    ax.set_ylabel(ylabel)

    zlabel = kwargs.get("zlabel")
    if not zlabel:
        zlabel = make_label(new, "value")
    ax.set_zlabel(zlabel)

    # Set title
    title = kwargs.get("title")
    if title:
        ax.set_title(title)

    # Grid
    ax.grid(False)

    return ax


# ======================================================================================
# get clevels
# ======================================================================================
def _get_clevels(data, prefs, **kwargs):
    # Utility function to determine contours levels
    kwargs = normalize_plot_kwargs(kwargs)

    # contours
    maximum = data.max()
    minimum = data.min()

    nlevels = kwargs.get("nlevels", prefs.number_of_contours)
    start = kwargs.get("start", prefs.contour_start) * maximum
    negative = kwargs.get("negative", True)
    if negative < 0:
        negative = True

    c = np.arange(nlevels)
    cl = np.log(c + 1.0)
    clevel = cl * (maximum - start) / cl.max() + start

    # Only create negative levels if data actually contains negative values
    if negative and minimum < 0:
        # With start=0, both halves contain the same zero contour.
        clevelc = np.unique(np.concatenate((-clevel, clevel))).tolist()
    else:
        clevelc = clevel

    return clevelc
