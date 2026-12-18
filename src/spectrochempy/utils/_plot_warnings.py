# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Context for displaying backend warnings raised during dataset plotting."""

import sys
from contextlib import contextmanager
from contextvars import ContextVar

_plot_method = ContextVar("spectrochempy_plot_method", default=None)
_plot_figure = ContextVar("spectrochempy_plot_figure", default=None)
_plot_warning_context_suppressed = ContextVar(
    "spectrochempy_plot_warning_context_suppressed", default=False
)
_warning_modules = ("warnings", "_py_warnings")


@contextmanager
def _plot_warning_context(method):
    """Keep the effective plotting method through synchronous finalization."""
    if _plot_warning_context_suppressed.get():
        yield
        return
    token = _plot_method.set(method)
    figure_token = _plot_figure.set(None)
    try:
        yield
    finally:
        _plot_figure.reset(figure_token)
        _plot_method.reset(token)


@contextmanager
def _suppress_plot_warning_context():
    """Suppress dataset warning attribution while rendering a composite plot."""
    token = _plot_warning_context_suppressed.set(True)
    method_token = _plot_method.set(None)
    figure_token = _plot_figure.set(None)
    try:
        yield
    finally:
        _plot_figure.reset(figure_token)
        _plot_method.reset(method_token)
        _plot_warning_context_suppressed.reset(token)


def _plot_warning_context_is_suppressed():
    """Return whether the current public plotting call is a composite."""
    return _plot_warning_context_suppressed.get()


def _set_plot_warning_figure(figure):
    """Associate finalization warnings with the figure hierarchy being rendered."""
    figures = []
    candidates = figure if isinstance(figure, (list, tuple, set)) else (figure,)
    for candidate in candidates:
        if isinstance(candidate, dict):
            candidate = candidate.get("fig")
        elif hasattr(candidate, "figure"):
            candidate = candidate.figure
        while candidate is not None and not any(
            parent is candidate for parent in figures
        ):
            figures.append(candidate)
            candidate = getattr(candidate, "_parent", None)
    _plot_figure.set(tuple(figures))


def _is_matplotlib_module(module):
    return module == "matplotlib" or module.startswith(
        (
            "matplotlib.",
            "mpl_toolkits.mplot3d.",
            "mpl_toolkits.axes_grid1.",
            "mpl_toolkits.axisartist.",
        )
    )


def _matplotlib_warning_method():
    """
    Return the active method if Matplotlib emitted the current warning.

    Called by the application warning hook. The attributed filename may point
    to the caller of Matplotlib. Use the actual emitting frame and require a
    continuous path through Matplotlib and SCP back to the dataset renderer.
    """
    method = _plot_method.get()
    if method is None:
        return None
    plot_figure = _plot_figure.get()
    inline_figure_verified = False

    frame = sys._getframe(2)
    while frame is not None:
        module = frame.f_globals.get("__name__")
        is_context_wrapper = (
            module == "spectrochempy.application.application"
            and frame.f_code.co_name == "show_warning_message"
        )
        if module not in _warning_modules and not is_context_wrapper:
            break
        frame = frame.f_back
    if frame is None:
        return None
    module = frame.f_globals.get("__name__")
    if not isinstance(module, str) or not _is_matplotlib_module(module):
        return None

    while frame is not None:
        module = frame.f_globals.get("__name__")
        if not isinstance(module, str):
            break
        if (
            plot_figure is not None
            and module == "matplotlib.figure"
            and frame.f_code.co_name == "draw"
        ):
            if not any(frame.f_locals.get("self") is figure for figure in plot_figure):
                return None
            inline_figure_verified = True
        if plot_figure is not None and module == "matplotlib.backend_bases":
            manager = frame.f_locals.get("manager")
            figure = getattr(getattr(manager, "canvas", None), "figure", None)
            if manager is not None:
                if not any(figure is parent for parent in plot_figure):
                    return None
                inline_figure_verified = True
        if (
            plot_figure is not None
            and module == "IPython.core.pylabtools"
            and frame.f_code.co_name == "print_figure"
        ):
            if not any(frame.f_locals.get("fig") is figure for figure in plot_figure):
                return None
            inline_figure_verified = True
        is_inline_module = module == "matplotlib_inline" or module.startswith(
            ("matplotlib_inline.", "IPython.")
        )
        if not (
            module.startswith("spectrochempy.")
            or _is_matplotlib_module(module)
            or (is_inline_module and inline_figure_verified)
        ):
            break
        if (
            module == "spectrochempy.plotting.backends.matplotlib_backend"
            and frame.f_code.co_name == "plot_dataset_impl"
        ):
            return method
        frame = frame.f_back
    return None
