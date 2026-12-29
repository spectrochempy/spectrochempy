# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
__all__ = ["zf_auto", "zf_double", "zf_size", "zf"]

__dataset_methods__ = __all__

import functools

import numpy as np

from spectrochempy.application.application import error_
from spectrochempy.utils.decorators import _processing_history_parameters
from spectrochempy.utils.decorators import _processing_requested_dimension
from spectrochempy.utils.decorators import _processing_scientific_parameters
from spectrochempy.utils.numutils import largest_power_of_2


# ======================================================================================
# Decorators
# ======================================================================================
def _validate_target_size(size, length, dim, operation):
    if size is not None and size < length:
        raise ValueError(
            f"Requested {operation} size ({size}) is smaller than the input "
            f"length ({length} points) on dimension {dim!r}. "
            f"Use size >= {length} or explicitly slice the input first."
        )


def _zf_method(method):
    @functools.wraps(method)
    def wrapper(dataset, **kwargs):
        requested_dim = _processing_requested_dimension(kwargs)
        axis, dim = dataset.get_axis(**kwargs, negative_axis=True)
        resolved_axis = axis % dataset.ndim
        source_size = dataset.shape[resolved_axis]
        if method.__name__ == "zf_size":
            _validate_target_size(kwargs.get("size"), source_size, dim, "zero-fill")
        source_coord = dataset.coordset[dim]
        validation_coord = source_coord.copy()
        if hasattr(validation_coord, "_use_time_axis"):
            validation_coord._use_time_axis = True

        # Refused calls return the original dataset. Validate a coordinate copy
        # before copying or temporarily permuting an in-place caller.
        if not validation_coord.linear:
            error_(
                "zero-filling apply only to linear coordinates\n"
                "The processing was thus cancelled",
            )
            return dataset
        if not (
            validation_coord.unitless
            or validation_coord.dimensionless
            or validation_coord.units.dimensionality == "[time]"
        ):
            error_(
                "zero-filling apply only to dimensions with [time] dimensionality or dimensionless coords\n"
                "The processing was thus cancelled",
            )
            return dataset

        inplace = kwargs.pop("inplace", False)
        requested_parameters = _processing_scientific_parameters(method, kwargs)
        data = method(np.swapaxes(dataset.data, axis, -1), **kwargs)
        result_size = data.shape[-1]
        values = _extended_coord_values(validation_coord, result_size)

        new = dataset.copy() if not inplace else dataset
        swapped = axis != -1
        if swapped:
            new._swapdims_without_history(axis, -1, inplace=True)

        x = new.coordset[dim]
        if hasattr(x, "_use_time_axis"):
            x._use_time_axis = True

        new._data = data
        if values is not None:
            integer_float_grid = validation_coord._has_integer_float_grid()
            x._data = values
            x._linear = True
            x._keep_integer_storage = values.dtype.kind in "iu"
            x._integer_float_grid = None
            if integer_float_grid and values.dtype.kind == "f":
                x._remember_integer_float_grid()
            x._uniform_grid = None
            if not x._rounding:
                x._remember_uniform_grid()
        if new.meta.td is not None:
            new.meta.td[-1] = result_size

        if swapped:
            new._swapdims_without_history(axis, -1, inplace=True)

        scientific_parameters = dict(requested_parameters)
        if method.__name__ == "zf_size":
            scientific_parameters["size"] = result_size
        parameters = _processing_history_parameters(
            method,
            kwargs,
            requested_dim=requested_dim,
            resolved_dim=dim,
            resolved_axis=resolved_axis,
            inplace=inplace,
            scientific_parameters=scientific_parameters,
        )
        parameters.update(
            {
                "source_size": source_size,
                "result_size": result_size,
            }
        )
        if requested_parameters != scientific_parameters:
            parameters["requested_parameters"] = requested_parameters

        new._append_history_entry(
            operation=method.__name__,
            parameters=parameters,
            message=(
                f"Applied {method.__name__} zero filling on dimension {dim} "
                f"with parameters: {kwargs}"
            ),
        )
        return new

    return wrapper


# ======================================================================================
# Private methods
# ======================================================================================
def _extended_coord_values(coord, size):
    """Extend a uniform coordinate, checking the precision of new samples."""
    if size <= coord.size:
        return None

    values = coord._data
    if coord.size < 2:
        raise ValueError("Zero filling requires at least two coordinate samples.")
    if values.dtype.kind in "iu" or coord._has_integer_float_grid():
        return _extend_integer_grid(values, size)

    step = (values[-1].item() - values[0].item()) / (coord.size - 1)
    count = size - coord.size
    with np.errstate(over="ignore", invalid="ignore"):
        extension = values[-1] + np.arange(1, count + 1) * step
    result = np.concatenate((values, extension))
    tail = result[coord.size - 1 :]
    ordered = np.greater if step > 0 else np.less
    if not np.all(np.isfinite(tail)) or (
        step != 0 and not np.all(ordered(tail[1:], tail[:-1]))
    ):
        raise ValueError("Cannot represent the coordinate spacing after zero filling.")
    return result


def _extend_integer_grid(values, size):
    """Use exact signed differences even when samples are stored as floats."""
    native_integers = values.dtype.kind in "iu"
    integers = values.astype(object) if native_integers else values.astype(np.int64)
    intervals = np.diff(integers)
    if not np.all(intervals == intervals[0]):
        raise ValueError("Cannot represent the coordinate spacing after zero filling.")

    step = int(intervals[0])
    last = int(integers[-1])
    end = last + (size - values.size) * step
    lo = min(int(integers[0]), end)
    hi = max(int(integers[0]), end)
    dtype = values.dtype
    if not native_integers:
        if lo >= -(2**53) and hi <= 2**53:
            limit = 2 ** (np.finfo(dtype).nmant + 1)
            if lo < -limit or hi > limit:
                dtype = np.dtype(np.float64)
            # The final coordinates are representable even when the accumulated
            # displacement is not. Form them as integers before converting.
            indices = np.arange(values.size, size, dtype=np.int64)
            extension = (int(integers[0]) + indices * step).astype(dtype)
            return np.concatenate((values, extension))
        dtype = np.dtype(
            np.uint64 if lo >= 0 and hi > np.iinfo(np.int64).max else np.int64
        )

    limits = np.iinfo(dtype)
    if not limits.min <= lo <= hi <= limits.max:
        raise ValueError("Cannot represent the coordinate spacing after zero filling.")
    extension = [last + index * step for index in range(1, size - values.size + 1)]
    return np.concatenate((integers.astype(dtype), np.asarray(extension, dtype=dtype)))


def _zf_pad(data, pad=0, mid=False, **kwargs):
    """
    Zero fill by padding with zeros.

    Parameters
    ----------
    dataset : ndarray
        Array of NMR data.
    pad : int
        Number of zeros to pad data with.
    mid : bool
        True to zero fill in middle of data.

    Returns
    -------
    ndata : ndarray
        Array of NMR data to which `pad` zeros have been appended to the end or
        middle of the data.

    """
    size = list(data.shape)
    size[-1] = int(pad)
    z = np.zeros(size, dtype=data.dtype)

    if mid:
        h = int(data.shape[-1] / 2.0)
        return np.concatenate((data[..., :h], z, data[..., h:]), axis=-1)
    return np.concatenate((data, z), axis=-1)


# ======================================================================================
# Public methods
# ======================================================================================
@_zf_method
def zf_double(dataset, n, mid=False, **kwargs):
    """
    Zero fill by doubling original data size once or multiple times.

    Parameters
    ----------
    dataset : ndataset
        Array of NMR data.
    n : int
        Number of times to double the size of the data.
    mid : bool
        True to zero fill in the middle of data.

    Returns
    -------
    ndata : ndarray
        Zero filled array of NMR data.

    """
    return _zf_pad(dataset, int((dataset.shape[-1] * 2**n) - dataset.shape[-1]), mid)


@_zf_method
def zf_size(dataset, size=None, mid=False, **kwargs):
    """
    Zero fill to given size.

    Parameters
    ----------
    dataset : `NDDataset`
        Input dataset.
    size : int
        Target length, at least the input length on the selected dimension.
    mid : bool
        True to zero fill in the middle of data.

    Returns
    -------
    `NDDataset`
        Modified dataset.

    """
    if size is None:
        size = dataset.shape[-1]
    return _zf_pad(dataset, pad=int(size - dataset.shape[-1]), mid=mid)


def zf_auto(dataset, mid=False):
    """
    Zero fill to next largest power of two.

    Parameters
    ----------
    dataset : ndarray
        Array of NMR data.
    mid : bool
        True to zero fill in the middle of data.

    Returns
    -------
    ndata : ndarray
        Zero filled array of NMR data.

    """
    return zf_size(dataset, size=largest_power_of_2(dataset.shape[-1]), mid=mid)


zf = zf_size
