# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Integration methods."""

__all__ = ["simpson", "trapezoid"]

__dataset_methods__ = ["simpson", "trapezoid"]

import functools

import numpy as np
import scipy.integrate

from spectrochempy.utils.constants import NOMASK
from spectrochempy.utils.decorators import _processing_requested_dimension


def _reduced_slice_mask(mask, axis):
    """
    Reduce a source mask along the integrated axis.

    A masked point is a scientific exclusion, so an output slice is considered
    valid only if it was built without any masked point. The canonical unmasked
    sentinel is returned unchanged and whenever no slice is affected, so an
    unmasked input keeps the canonical unmasked representation.
    """
    if not isinstance(mask, np.ndarray):
        # NOMASK, and any other scalar sentinel, means nothing is excluded.
        return NOMASK
    reduced = np.any(mask, axis=axis)
    return reduced if np.any(reduced) else NOMASK


def _exclude_incomplete_slices(data, slice_mask, axis):
    """
    Blank the incomplete slices before the numerical integration.

    The values hidden under a mask are excluded from the calculation, so they
    must neither reach the quadrature nor overflow it. They are replaced by
    zeros, which only affects the incomplete slices whose result is discarded
    afterwards. Complete slices keep their exact values.
    """
    if not np.any(slice_mask):
        return data
    if np.ndim(slice_mask) > 0:
        slice_mask = np.expand_dims(slice_mask, axis)
    return np.where(slice_mask, 0.0, data)


def _integrate_method(method):
    @functools.wraps(method)
    def wrapper(dataset, *args, **kwargs):
        # "even" was deprecated in SciPy 1.11.0 and removed in SciPy 1.14.0.
        # Reject it before resolving the axis, reading any coordinate or copying
        # the dataset, so that no silent fallback is possible.
        if "even" in kwargs:
            even = kwargs.pop("even")
            if method.__name__ == "simpson":
                raise TypeError(
                    f"The 'even' keyword is not supported by "
                    f"NDDataset.simpson() (received even={even!r}). It was "
                    f"removed from scipy.integrate.simpson in SciPy 1.14.0, "
                    f"after being deprecated in SciPy 1.11.0. Omit the keyword to "
                    f"use the current SciPy strategy. With N samples there are "
                    f"N-1 intervals, and the Simpson 1/3 rule needs an even number "
                    f"of intervals: for an even number of samples the current "
                    f"strategy follows the former even='simpson' behaviour, while "
                    f"for an odd number of samples the keyword had no effect at "
                    f"all. This migration may change the result compared with the "
                    f"former even='avg', even='first' and even='last' strategies."
                )
            # trapezoid() never had this parameter, in SciPy or here, so there is
            # no deprecation to explain and no strategy to offer.
            raise TypeError(
                f"The 'even' keyword is not supported by "
                f"NDDataset.{method.__name__}() (received even={even!r}). "
                f"trapezoid() has no such parameter and never did, so there is no "
                f"strategy for it to select. Call it without the keyword, or use "
                f"NDDataset.simpson() if the Simpson 1/3 rule is what you need."
            )

        # handle the various syntax to pass the axis
        if args:
            kwargs["dim"] = args[0]
            args = []

        requested_dim = _processing_requested_dimension(kwargs)
        axis, dim = dataset.get_axis(**kwargs)
        resolved_axis = axis % dataset.ndim

        # get_axis() reads the dimension selector from its own copy of the
        # keywords, so every accepted synonym must be dropped here before the
        # remaining keywords are forwarded to SciPy. A truthiness test would
        # leave the integer 0 in place, and the "axis" synonym is not dropped
        # at all, which collides with the axis argument passed below.
        for selector in ("dim", "dims", "axis"):
            kwargs.pop(selector, None)

        # SciPy integration routines expect a plain ndarray-like coordinate.
        # Some NumPy/SciPy combinations are stricter with ndarray subclasses or
        # view semantics, so normalize the integration axis coordinate here.
        x = np.asarray(dataset.coord(dim).data)
        if x.size and x.dtype.kind in "iu":
            # Use floats only when they retain every interval. A translation
            # can help at a large offset, but can also erase a small interval.
            integers = x.astype(object)
            intervals = np.diff(integers).astype(float)
            floating = x.astype(float)
            if not np.array_equal(np.diff(floating), intervals):
                floating = (integers - integers[0]).astype(float)
            if np.array_equal(np.diff(floating), intervals):
                x = floating
            elif method.__name__ == "trapezoid":
                x = integers
        y = np.asarray(dataset.data)

        # A masked point is a scientific exclusion. Reduce the source mask along
        # the integrated axis first, so that the validity of each output slice
        # is known before anything is computed.
        slice_mask = _reduced_slice_mask(dataset.mask, axis)
        y = _exclude_incomplete_slices(y, slice_mask, axis)

        try:
            data = method(y, x=x, axis=axis, **kwargs)
        except NotImplementedError as exc:
            if "multi-dimensional sub-views are not implemented" not in str(exc):
                raise
            data = method(
                np.ascontiguousarray(y),
                x=np.ascontiguousarray(x),
                axis=axis,
                **kwargs,
            )

        if x.dtype.kind == "O" and np.asarray(data).dtype.kind == "O":
            data = np.asarray(data, dtype=np.result_type(y.dtype, float))

        if dataset.coord(dim).reversed:
            data *= -1

        if np.any(slice_mask):
            # A slice whose contribution is incomplete has no published area.
            # Publish it as unavailable instead of a number derived from
            # excluded points.
            data = np.where(slice_mask, np.nan, data)

        new = dataset.copy()
        new._data = data
        new._mask = slice_mask

        del new._dims[axis]
        if (
            new._implements("NDDataset")
            and new._coordset
            and (dim in new._coordset.names)
        ):
            idx = new._coordset.names.index(dim)
            del new._coordset.coords[idx]

        new.title = "area"
        new.description = (
            f"Integration of NDDataset '{dataset.name}' along dim: '{dim}'."
        )

        if dataset.units is not None and dataset.coord(dim).units is not None:
            new._units = dataset.units * dataset.coord(dim).units
        elif dataset.units is not None:
            new._units = dataset.units
        elif dataset.coord(dim).units is not None:
            new._units = dataset.coord(dim).units
        # The wrapper always supplies the coordinate through ``x``, so SciPy
        # ignores ``dx``. Do not record it as a determining scientific parameter.
        message = f"Dataset resulting from application of `{method.__name__}` method"
        new._append_history_entry(
            operation=method.__name__,
            parameters={
                "requested_dim": requested_dim,
                "resolved_dim": dim,
                "resolved_axis": resolved_axis,
            },
            message=message,
        )

        return new

    return wrapper


@_integrate_method
def trapezoid(dataset, **kwargs):
    r"""
    Integrate using the composite trapezoidal rule.

    Wrapper of ``scipy.integrate.trapezoid``.

    Performs the integration along the last or given dimension.

    Parameters
    ----------
    dataset : `NDDataset`
        Dataset to be integrated.
    **kwargs
        Additional keywords parameters. See Other Parameters.

    Returns
    -------
    `~spectrochempy.core.dataset.ndataset.NDDataset`
        Definite integral as approximated by trapezoidal rule.

    Notes
    -----
    SpectroChemPy does not publish an integral for a slice whose contribution is
    incomplete. A masked point is a scientific exclusion: an output slice is
    integrated normally, and is not masked, when it was built without any masked
    point. A slice that used at least one masked point, including a fully masked
    slice, is instead published as a masked value with a raw `numpy.nan`.

    No estimate of the missing area is made, so masked points are not replaced,
    removed or interpolated. The values hidden under the mask never reach the
    quadrature, so they cannot influence a result nor overflow it.

    The result mask is always compatible with the result shape: a 1D input
    yields a zero-dimensional result with a scalar mask, and an unmasked input
    yields the canonical unmasked `numpy.False_` mask.

    Other Parameters
    ----------------
    dim : `int` or `str`, optional, default: ``"x"``
        Dimension along which to integrate.
        If an integer is provided, it is equivalent to the numpy axis
        parameter for ``numpy.ndarray``. The ``dims`` and ``axis`` keywords are
        accepted as equivalent synonyms of ``dim``.

    See Also
    --------
    simpson : Integrate using the composite simpson rule.

    Example
    -------
    >>> dataset = scp.read('irdata/nh4y-activation.spg')
    >>> dataset[:,1250.:1800.].trapezoid()
    NDDataset: [float64] a.u..cm^-1 (size: 55)

    """
    return scipy.integrate.trapezoid(np.asarray(dataset), **kwargs)


@_integrate_method
def simpson(dataset, *args, **kwargs):
    r"""
    Integrate using the composite Simpson's rule.

    Wrapper of ``scipy.integrate.simpson``.

    Performs the integration along the last or given dimension.

    If there are an even number of samples, ``N``, then there are an odd
    number of intervals (``N-1``), but Simpson's rule requires an even number
    of intervals. The former ``even`` keyword that selected how this was handled
    was deprecated in SciPy 1.11.0 and removed in SciPy 1.14.0, and is rejected
    here. Omitting it selects the current SciPy strategy, which for an even
    number of samples follows the former ``even='simpson'`` behaviour, so the
    result may differ from the former ``even='avg'``, ``even='first'`` and
    ``even='last'`` strategies.

    Parameters
    ----------
    dataset : `NDDataset`
        Dataset to be integrated.
    **kwargs
        Additional keywords parameters. See Other Parameters.

    Returns
    -------
    `~spectrochempy.core.dataset.ndataset.NDDataset`
        Definite integral as approximated using the composite Simpson's rule.

    Notes
    -----
    SpectroChemPy does not publish an integral for a slice whose contribution is
    incomplete. A masked point is a scientific exclusion: an output slice is
    integrated normally, and is not masked, when it was built without any masked
    point. A slice that used at least one masked point, including a fully masked
    slice, is instead published as a masked value with a raw `numpy.nan`.

    No estimate of the missing area is made, so masked points are not replaced,
    removed or interpolated. The values hidden under the mask never reach the
    quadrature, so they cannot influence a result nor overflow it.

    The result mask is always compatible with the result shape: a 1D input
    yields a zero-dimensional result with a scalar mask, and an unmasked input
    yields the canonical unmasked `numpy.False_` mask.

    Other Parameters
    ----------------
    dim : `int` or `str`, optional, default: ``"x"``
        Dimension along which to integrate.
        If an integer is provided, it is equivalent to the ``numpy.axis``
        parameter for ``numpy.ndarray``. The ``dims`` and ``axis`` keywords are
        accepted as equivalent synonyms of ``dim``.


    See Also
    --------
    trapezoid : Integrate using the composite simpson rule.

    Example
    --------

    >>> dataset = scp.read('irdata/nh4y-activation.spg')
    >>> dataset[:,1250.:1800.].simpson()
    NDDataset: [float64] a.u..cm^-1 (size: 55)

    """
    return scipy.integrate.simpson(np.asarray(dataset), **kwargs)
