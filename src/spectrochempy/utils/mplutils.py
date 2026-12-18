# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

"""
Matplotlib utilities used across SpectroChemPy.

Responsibilities:
- Custom Axes classes supporting pint quantities
- Figure factory (headless-safe)
- Explicit, non-invasive figure display helper
- Shared figure saving, driven by the ``savefig`` preferences
"""

from contextlib import suppress
from contextvars import ContextVar
from os import PathLike

__all__ = [
    "show",
    "close",
    "subplots",
    "get_figure",
    "figure",  # backward compatibility
    "make_label",
]

_preserve_save_warnings = ContextVar(
    "spectrochempy_preserve_save_warnings", default=False
)


# ----------------------------------------------------------------------
# Lazy loading: matplotlib is only imported when plotting functions are called
# ----------------------------------------------------------------------


def __getattr__(name):
    """Lazily import matplotlib classes when first accessed."""
    if name == "_Axes":
        import matplotlib.axes as maxes

        @maxes.subplot_class_factory
        class _Axes(maxes.Axes):  # pragma: no cover
            """Subclass of matplotlib Axes class supporting pint quantities."""

            from spectrochempy.core.units import remove_args_units

            def _implements(self, type=None):
                if type is None:
                    return "_Axes"
                return type == "_Axes"

            def __repr__(self):
                return "<Matplotlib Axes object>"

            def __str__(self):
                return self.__repr__()

            def _repr_html_(self):
                return ""

            @remove_args_units
            def plot(self, *args, **kwargs):
                return super().plot(*args, **kwargs)

            @remove_args_units
            def errorbar(self, *args, **kwargs):
                return super().errorbar(*args, **kwargs)

            @remove_args_units
            def scatter(self, *args, **kwargs):
                return super().scatter(*args, **kwargs)

            @remove_args_units
            def plot_date(self, *args, **kwargs):
                return super().plot_date(*args, **kwargs)

            @remove_args_units
            def step(self, *args, **kwargs):
                return super().step(*args, **kwargs)

            @remove_args_units
            def loglog(self, *args, **kwargs):
                return super().loglog(*args, **kwargs)

            @remove_args_units
            def semilogx(self, *args, **kwargs):
                return super().semilogx(*args, **kwargs)

            @remove_args_units
            def semilogy(self, *args, **kwargs):
                return super().semilogy(*args, **kwargs)

            @remove_args_units
            def fill_between(self, *args, **kwargs):
                return super().fill_between(*args, **kwargs)

            @remove_args_units
            def fill_betweenx(self, *args, **kwargs):
                return super().fill_betweenx(*args, **kwargs)

            @remove_args_units
            def bar(self, *args, **kwargs):
                return super().bar(*args, **kwargs)

            @remove_args_units
            def barh(self, *args, **kwargs):
                return super().barh(*args, **kwargs)

            @remove_args_units
            def bar_label(self, *args, **kwargs):
                return super().bar_label(*args, **kwargs)

            @remove_args_units
            def contour(self, *args, **kwargs):
                return super().contour(*args, **kwargs)

            @remove_args_units
            def contourf(self, *args, **kwargs):
                return super().contourf(*args, **kwargs)

            @remove_args_units
            def imshow(self, *args, **kwargs):
                return super().imshow(*args, **kwargs)

            @remove_args_units
            def set_xlim(self, *args, **kwargs):
                return super().set_xlim(*args, **kwargs)

            @remove_args_units
            def set_ylim(self, *args, **kwargs):
                return super().set_ylim(*args, **kwargs)

        return _Axes

    if name == "_Axes3D":
        import mpl_toolkits.mplot3d.axes3d as maxes3d

        class _Axes3D(maxes3d.Axes3D):  # pragma: no cover
            """Subclass of matplotlib Axes3D supporting pint quantities."""

            from spectrochempy.core.units import remove_args_units

            @remove_args_units
            def plot_surface(self, *args, **kwargs):
                return super().plot_surface(*args, **kwargs)

        return _Axes3D

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# -----------------------------------------------------------------------------
# Figure handling
# -----------------------------------------------------------------------------


def get_figure(**kwargs):
    """
    Return a Matplotlib figure.

    - Uses pyplot in all modes (figures are tracked by pyplot.gcf())
    - Agg backend is set by matplotlib.use() in test environments
    - Does NOT trigger application initialization
    """
    from spectrochempy.application.preferences import preferences as _global_prefs

    prefs = kwargs.pop("preferences", None) or _global_prefs

    figsize = kwargs.get("figsize") or getattr(prefs, "figure_figsize", None)
    dpi = kwargs.get("dpi") or getattr(prefs, "figure_dpi", 100)

    try:
        dpi = int(dpi)
    except Exception:
        dpi = 100

    facecolor = kwargs.get("facecolor", getattr(prefs, "figure_facecolor", "white"))
    edgecolor = kwargs.get("edgecolor", getattr(prefs, "figure_edgecolor", "white"))
    frameon = kwargs.get("frameon", getattr(prefs, "figure_frameon", True))
    tight_layout = kwargs.get("autolayout", getattr(prefs, "figure_autolayout", False))

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=figsize, dpi=dpi, frameon=frameon)

    with suppress(Exception):
        fig.set_facecolor(facecolor)

    with suppress(Exception):
        fig.set_edgecolor(edgecolor)

    with suppress(Exception):
        fig.set_tight_layout(tight_layout)

    _apply_window_position(fig, prefs)

    return fig


def close(target):
    """
    Close the figure explicitly identified by an axes or figure.

    Parameters
    ----------
    target : matplotlib.axes.Axes or matplotlib.figure.Figure
        Figure to close, or an axes belonging to it. An axes closes its whole
        figure, including all panels. Axes in a subfigure close the root figure.

    Returns
    -------
    None

    Raises
    ------
    TypeError
        If target is not an axes or figure. A target is required: figure
        numbers, names, ``None``, ``"all"`` and collections are not accepted.

    See Also
    --------
    subplots : Create an empty figure and axes grid.
    show : Display figures.

    Notes
    -----
    Closing unregisters the figure from Matplotlib and closes its window when
    present. It does not erase the figure's artists or invalidate references
    held by Python code. Closing an already closed figure does nothing.
    Unrelated figures are preserved, regardless of which figure is current.

    Examples
    --------
    >>> import spectrochempy as scp
    >>> fig, ax = scp.subplots()
    >>> scp.close(ax)
    >>> scp.close(fig)
    """
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    if isinstance(target, Axes):
        target = target.figure
        while target is not None and not isinstance(target, Figure):
            target = target.figure
    if not isinstance(target, Figure):
        raise TypeError("target must be a matplotlib Axes or Figure")
    plt.close(target)


def subplots(
    nrows=1,
    ncols=1,
    *,
    sharex=False,
    sharey=False,
    squeeze=True,
    figsize=None,
    width_ratios=None,
    height_ratios=None,
    layout=None,
):
    """
    Create an empty figure and axes grid for SpectroChemPy plots.

    Use the returned axes with ``ax=`` on dataset or analysis plot methods.
    Figure defaults follow SpectroChemPy preferences. Creating the grid does
    not draw data, save a file or explicitly display the figure.

    Parameters
    ----------
    nrows, ncols : int, default=1
        Positive numbers of rows and columns.
    sharex, sharey : bool or {'none', 'all', 'row', 'col'}, default=False
        Share the corresponding axis across the grid, rows or columns.
    squeeze : bool, default=True
        Return one Axes for a 1 by 1 grid, a one-dimensional array for a
        single row or column, and a two-dimensional array otherwise.
        If False, always return a two-dimensional array.
    figsize : tuple of float, optional
        Figure width and height in inches. Defaults to the figure preferences.
    width_ratios, height_ratios : sequence of float, optional
        Relative column widths and row heights.
    layout : {'constrained', 'compressed', 'tight', 'none'}, optional
        Matplotlib layout engine. If omitted, use the figure preferences.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The new figure.
    axes : matplotlib.axes.Axes or numpy.ndarray
        The empty axes, with shape controlled by the grid and ``squeeze``.

    Notes
    -----
    Set ``show=False`` on intermediate plot calls. The last call can display
    the figure and save all its panels with ``output=``. In notebooks the
    backend may also display figures automatically at the end of a cell.

    The returned objects are native Matplotlib objects. Plot methods may
    reset shared-axis label visibility; call ``ax.label_outer()`` after
    drawing when only outer labels should remain. Composites that create
    their own multi-panel figure, such as ``plot_baseline``, cannot use a
    single supplied axes.

    Examples
    --------
    >>> import spectrochempy as scp
    >>> fig, (left, right) = scp.subplots(1, 2)
    >>> _ = scp.NDDataset([1., 2., 4.]).plot(ax=left, show=False)
    >>> _ = scp.NDDataset([3., 1., 2.]).plot(ax=right, show=False)
    >>> scp.show()  # doctest: +SKIP
    """
    from spectrochempy.application.application import _get_environment

    _get_environment()

    from spectrochempy.plotting.plot_setup import lazy_ensure_mpl_config

    lazy_ensure_mpl_config()

    import matplotlib.pyplot as plt

    from spectrochempy.plotting._stylesheets import _resolve_style

    with plt.style.context(_resolve_style("scpy")):
        fig = get_figure(figsize=figsize)
        try:
            if layout is not None:
                fig.set_layout_engine(layout)
            axes = fig.subplots(
                nrows,
                ncols,
                sharex=sharex,
                sharey=sharey,
                squeeze=squeeze,
                width_ratios=width_ratios,
                height_ratios=height_ratios,
            )
        except Exception:
            plt.close(fig)
            raise
    return fig, axes


def _setup_axes(ax=None, *, clear=True, projection=None, figsize=None):
    """
    Create or prepare a Matplotlib Axes for plotting.

    This helper centralises the common figure/axes lifecycle used by
    composite plot functions.  It avoids duplicating the *ax=None* /
    *clear* pattern across ``plot_score``, ``plot_scree``,
    ``plot_compare``, ``plot_merit``, and ``plot_baseline``.

    Parameters
    ----------
    ax : Axes or None
        If *None*, a new figure and subplot are created.
        If provided, the axes may be cleared depending on *clear*.
    clear : bool
        Only meaningful when *ax* is provided.
        If *True* (default), clear the axes (``ax.clear()``).
        If *False*, leave existing artists untouched.
    projection : str or None
        Matplotlib projection type passed to ``add_subplot`` when
        creating new axes (e.g. ``"3d"``).
    figsize : tuple of float, optional
        Width and height in inches when creating a figure.

    Returns
    -------
    Axes
    """
    if ax is None:
        fig = get_figure(figsize=figsize)
        ax = fig.add_subplot(111, projection=projection)
    elif clear:
        ax.clear()
    return ax


def _maybe_show(do_show=True):
    """Display the current figure if *do_show* is *True*."""
    if do_show:
        show()


def _resolve_save_figure(target):
    """
    Return the Matplotlib figure carrying a complete plot.

    Plotting functions return an axes, a figure, or - for composite two-panel
    layouts - a tuple of axes belonging to a single figure. With return_dict,
    they return a mapping containing fig. This helper maps any
    of those results to the figure that must be written to disk, so that saving
    never depends on which figure happens to be globally active.

    Parameters
    ----------
    target : Figure, Axes, sequence of Axes, or dict containing fig
        Result of a plotting call.

    Returns
    -------
    `~matplotlib.figure.Figure`
        Figure that holds the whole plot.

    Raises
    ------
    TypeError
        If *target* cannot be resolved to a figure or axes.
    ValueError
        If a sequence of axes is given whose members belong to different figures.
    """
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    if isinstance(target, dict) and "fig" in target:
        return _resolve_save_figure(target["fig"])

    if isinstance(target, Figure):
        return target

    if isinstance(target, Axes):
        return target.figure

    if isinstance(target, (tuple, list)):
        figures = []
        for item in target:
            figure = _resolve_save_figure(item)
            if not any(figure is known for known in figures):
                figures.append(figure)
        if len(figures) > 1:
            raise ValueError(
                "A single output file cannot hold panels belonging to different "
                "figures. Use one `output` per figure.",
            )
        if not figures:
            raise ValueError("No figure to save.")
        return figures[0]

    raise TypeError(
        f"Cannot determine the figure to save from a {type(target).__name__} object.",
    )


def _save_figure(fig, output):
    """
    Save *fig* to *output* using the SpectroChemPy ``savefig`` preferences.

    This is the single place where SpectroChemPy writes figure files. It only
    forwards the ``savefig`` preferences to :meth:`~matplotlib.figure.Figure.savefig`
    so that formats, extensions, and overwrite behaviour stay those of
    Matplotlib: the file is written exactly at *output*, an existing file is
    overwritten, and missing parent directories are reported rather than
    created.

    Parameters
    ----------
    fig : `~matplotlib.figure.Figure`
        Figure to write.
    output : str or `pathlib.Path`
        Destination file. ``str`` and :class:`pathlib.Path` are both accepted,
        following the SpectroChemPy path conventions.

    Raises
    ------
    TypeError
        If *output* is neither a string nor a path-like object.
    OSError
        If the file cannot be written. The original error is chained.
    """
    from spectrochempy.application.preferences import preferences as prefs
    from spectrochempy.utils.file import pathclean

    if not isinstance(output, (str, PathLike)):
        raise TypeError(
            f"`output` must be a str or a pathlib.Path, not {type(output).__name__}.",
        )

    path = pathclean(str(output))

    # The `savefig` preferences are declared as text traits, while Matplotlib
    # expects a number for `dpi` and `None`, "tight", or a Bbox for
    # `bbox_inches`. Translate the legacy values once, here.
    dpi = prefs.savefig_dpi
    if isinstance(dpi, str) and dpi != "figure":
        dpi = float(dpi)

    bbox_inches = prefs.savefig_bbox
    if bbox_inches == "standard":
        # "standard" means the full figure, which is the Matplotlib default.
        bbox_inches = None

    transparent = prefs.savefig_transparent

    savefig_options = {
        "dpi": dpi,
        "bbox_inches": bbox_inches,
        "pad_inches": prefs.savefig_pad_inches,
        "transparent": transparent,
    }
    if not transparent:
        # Matplotlib already makes the whole figure transparent when
        # `transparent=True`; an explicit background color would defeat it.
        savefig_options["facecolor"] = prefs.savefig_facecolor
        savefig_options["edgecolor"] = prefs.savefig_edgecolor

    # Without a suffix Matplotlib cannot infer a format: fall back on the
    # configured default format rather than renaming the requested file.
    if not path.suffix:
        savefig_options["format"] = prefs.savefig_format

    try:
        fig.savefig(path, **savefig_options)
    except Warning as exc:
        if _preserve_save_warnings.get():
            raise
        message = f"Could not save the figure to '{path}': {exc}"
        raise OSError(message) from exc
    except Exception as exc:
        message = f"Could not save the figure to '{path}': {exc}"
        error_type = type(exc) if isinstance(exc, OSError) else OSError
        raise error_type(message) from exc


def _add_secondary_x(ax, secondary_x, *, parent=None):
    """Attach or move the managed upper axis to the topmost panel."""
    parent = ax if parent is None else parent
    upper = getattr(ax, "_scp_secondary_x", None)
    if (
        secondary_x is None
        and upper is not None
        and upper.axes is not None
        and upper in upper.axes.child_axes
    ):
        secondary_x = ax._scp_secondary_x_spec

    if secondary_x is not None:
        if ax.name == "3d" or hasattr(ax, "zaxis"):
            raise ValueError("secondary_x requires a 2D Cartesian plot.")
        label, forward, inverse = secondary_x
        if upper is not None and upper not in parent.child_axes:
            if upper.axes is not None and upper in upper.axes.child_axes:
                upper.remove()
            upper = None
        if upper is None:
            upper = parent.secondary_xaxis("top", functions=(forward, inverse))
            ax._scp_secondary_x = upper
        else:
            upper.set_functions((forward, inverse))
        upper.set_xlabel(label)
        ax._scp_secondary_x_spec = secondary_x
    return ax


def _finalize_plot(target, *, show=True, output=None, preserve_warning_errors=False):
    """
    Shared final step of a plotting call: optional saving, then optional display.

    Both the dataset plotting backend and the composite plotters close their
    plot with this helper, so ``show`` and ``output`` behave identically
    everywhere. Saving happens before any blocking display so that the file is
    on disk even when ``show=True`` keeps a window open.

    Parameters
    ----------
    target : `~matplotlib.figure.Figure`, `~matplotlib.axes.Axes`, or sequence of Axes
        Completed plot, as returned by the plotting function.
    show : bool, optional, default: True
        Whether SpectroChemPy should perform its explicit display step.
    output : str or `pathlib.Path`, optional
        Destination file for the whole figure. When given, the figure is saved
        once the plot is complete - after all panels, legends, and colorbars.
    """
    if output is not None:
        token = _preserve_save_warnings.set(preserve_warning_errors)
        try:
            _save_figure(_resolve_save_figure(target), output)
        finally:
            _preserve_save_warnings.reset(token)

    _maybe_show(show)


def _apply_window_position(fig, prefs):
    """Apply window position preference for TkAgg backend."""
    import matplotlib

    backend = matplotlib.get_backend().lower()
    if "tkagg" not in backend:
        return

    window_position = getattr(prefs, "figure_window_position", None)
    if window_position is None:
        return

    with suppress(Exception):
        import matplotlib.pyplot as plt

        manager = plt.get_current_fig_manager()
        x, y = window_position
        manager.window.wm_geometry(f"+{x}+{y}")


# -----------------------------------------------------------------------------
# Backward compatibility
# -----------------------------------------------------------------------------

figure = get_figure

# -----------------------------------------------------------------------------
# Backward compatibility
# -----------------------------------------------------------------------------


def show():
    """
    Force display of existing Matplotlib figures.

    - Never creates figures
    - Safe in scripts, IDEs, and notebooks
    - Respects non-interactive backends (Agg, template)
    - In interactive mode, figures display automatically - no show() needed
    """
    import matplotlib

    from spectrochempy import NO_DISPLAY

    if NO_DISPLAY:
        return

    if matplotlib.is_interactive():
        # In interactive mode, figures display automatically
        # Calling plt.show(block=True) would clear figure tracking
        return

    import matplotlib.pyplot as plt

    if plt.get_fignums():
        plt.show(block=True)


# -----------------------------------------------------------------------------
# Misc helpers
# -----------------------------------------------------------------------------


def make_label(ss, lab="<no_axe_label>", use_mpl=True):
    """Make a label from title and units."""
    from pint import __version__

    pint_version = int(__version__.split(".")[1])

    if ss is None:
        return lab

    label = ss.title if ss.title else lab

    if "<untitled>" in label:
        label = "values"

    has_display_units = ss.units is not None and str(ss.units) not in [
        "dimensionless",
        "absolute_transmittance",
    ]

    if use_mpl:
        if has_display_units:
            units = rf"/\ {ss.units:~L}"
            if pint_version < 24:
                units = units.replace("%", r"\%")
            label = rf"{label} $\mathrm{{{units}}}$"
    else:
        if has_display_units:
            units = rf"{ss.units:~H}"
            label = rf"{label} / {units}"

    return label
