"""Private evaluation of Python model functions, independent of the script DSL."""

from contextlib import contextmanager
from contextlib import nullcontext
from contextvars import ContextVar

import numpy as np


class _UnrepresentableTrialError(ValueError):
    """A model trial cannot be represented in the numerical backend."""


_CALLBACK_NUMPY_ERRORS = ContextVar("_CALLBACK_NUMPY_ERRORS", default=None)


def _is_native_restart_trial():
    return _CALLBACK_NUMPY_ERRORS.get() is not None


@contextmanager
def _preserve_model_numpy_errors():
    """Retain the caller's NumPy policy at the model callback boundary."""
    errors = np.geterr()
    token = _CALLBACK_NUMPY_ERRORS.set(errors)
    try:
        yield
    finally:
        _CALLBACK_NUMPY_ERRORS.reset(token)


@contextmanager
def _use_model_numpy_errors():
    """Run a user callback with its own policy and without the outer trial."""
    errors = _CALLBACK_NUMPY_ERRORS.get()
    if errors is None:
        yield
        return
    token = _CALLBACK_NUMPY_ERRORS.set(None)
    try:
        with np.errstate(**errors):
            yield
    finally:
        _CALLBACK_NUMPY_ERRORS.reset(token)


def _use_expression_domain_errors():
    """Keep the caller's policy for genuine domain errors in linked expressions."""
    errors = _CALLBACK_NUMPY_ERRORS.get()
    if errors is None:
        return nullcontext()
    return np.errstate(divide=errors["divide"], invalid=errors["invalid"])


def _evaluate_callable(
    function, x, parameters, /, *, y=None, amplitude_mode="area", **kwargs
):
    """Evaluate a function with physical parameters and optional height scaling."""
    x = np.array(x, dtype=np.float64)
    if y is not None:
        y = np.array(y, dtype=np.float64)

    with _use_model_numpy_errors():
        val = (
            function(x, *parameters, **kwargs)
            if y is None
            else function(x, y, *parameters, **kwargs)
        )

    if amplitude_mode.lower() == "height":
        ampl = parameters[0]
        val = ampl * val / val.max()
    return val
