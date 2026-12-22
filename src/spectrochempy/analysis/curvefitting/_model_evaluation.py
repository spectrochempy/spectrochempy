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


def _call_model_function(function, /, *args, **kwargs):
    """Keep failures in user code distinct from validation of its return value."""
    if not _is_native_restart_trial():
        return function(*args, **kwargs)
    with _use_model_numpy_errors():
        try:
            return function(*args, **kwargs)
        except _UnrepresentableTrialError as error:
            raise ValueError(*error.args) from error


def _evaluate_callable(
    function,
    x,
    parameters,
    /,
    *,
    y=None,
    amplitude_mode="area",
    _handles_model_callback=False,
    **kwargs,
):
    """Evaluate a function with physical parameters and optional height scaling."""
    x = np.array(x, dtype=np.float64)
    if y is not None:
        y = np.array(y, dtype=np.float64)

    args = (x, *parameters) if y is None else (x, y, *parameters)
    val = (
        function(*args, **kwargs)
        if _handles_model_callback
        else _call_model_function(function, *args, **kwargs)
    )

    if amplitude_mode.lower() == "height":
        ampl = parameters[0]
        val = ampl * val / val.max()
    return val
