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
_warning_modules = ("warnings", "_py_warnings")


@contextmanager
def _plot_warning_context(method):
    """Keep the effective plotting method for the synchronous renderer."""
    # A previous catch_warnings context may have restored Python's default
    # hook after lazy application startup. Reinstall only outside capture.
    from spectrochempy.application.application import app

    app._ensure_warning_hook()
    token = _plot_method.set(method)
    try:
        yield
    finally:
        _plot_method.reset(token)


def _is_matplotlib_module(module):
    return module == "matplotlib" or module.startswith(
        ("matplotlib.", "mpl_toolkits.mplot3d.", "mpl_toolkits.axes_grid1.")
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
        if not (module.startswith("spectrochempy.") or _is_matplotlib_module(module)):
            break
        if (
            module == "spectrochempy.plotting.backends.matplotlib_backend"
            and frame.f_code.co_name == "plot_dataset_impl"
        ):
            return method
        frame = frame.f_back
    return None
