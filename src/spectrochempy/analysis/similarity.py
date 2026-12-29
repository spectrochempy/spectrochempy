# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Cosine similarity and angle between vectors taken from NDDatasets."""

import warnings

import numpy as np

from spectrochempy.analysis._base._analysisbase import AnalysisConfigurable
from spectrochempy.core.dataset.arraymixins.ndmath import NDMath
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.core.units import Quantity
from spectrochempy.utils.exceptions import CoordinatesMismatchError

__all__ = ["cosine_similarity", "vector_angle"]

_PAIRS = ("all", "paired", "consecutive")
_REDUCTIONS = ("mean", "median", "max", "min", "global")
_ANGLE_UNITS = {"deg": "degree", "rad": "radian"}

# Largest number of values of a ``pairs="all"`` matrix: 80 MB of float64 output;
# the masked and centered path temporarily needs about 8 times this memory
# (twice that in extended precision).
_MAX_ALL_PAIRS = 10_000_000

_EPS = np.finfo(float).eps
# Centered energy, relative to the raw energy of the same (scaled) vector,
# below which the vector is constant within rounding (energies are squares).
_CONSTANT_TOLERANCE = (64.0 * _EPS) ** 2
# Pairwise centering in the masked "all" path loses accuracy when the centered
# energy of a pair is much smaller than the energy around each vector's own
# mean; such pairs are recomputed with exact per-pair centering.
_ILL_CONDITIONED = 1.0e-6
# Approximate number of float64 values per chunk of exact recomputation.
_CHUNK_VALUES = 2**22

_MISMATCH = (
    "The coordinates of compared dimensions must be compatible as in dataset "
    "arithmetic, in both operand orders; they are not interpolated, and grouped "
    "coordinates are not converted to other units."
)


def _check_dataset(dataset, label):
    if not isinstance(dataset, NDDataset):
        raise TypeError(f"{label} must be an NDDataset")
    if dataset.ndim == 0 or dataset.size == 0:
        raise ValueError(f"{label} must be a non-empty NDDataset")
    kind = np.asarray(dataset.data).dtype.kind
    if kind == "c":
        raise TypeError(f"{label} values must be real; complex data are not supported")
    if kind not in "iuf":
        raise TypeError(f"{label} values must be real numeric data")


def _vector_dims(dataset, selector, label):
    try:
        names = dataset._get_dims_from_args(dim=selector, allow_multiple=True)
    except IndexError as exc:
        raise ValueError(
            f"Dimension {selector!r} is out of range for {label} with dimensions "
            f"{tuple(dataset.dims)}"
        ) from exc
    names = [names] if isinstance(names, str) else list(names)
    for name in names:
        if name not in dataset.dims:
            raise ValueError(
                f"Dimension {name!r} is not a dimension of {label} "
                f"{tuple(dataset.dims)}"
            )
    return names


def _vectors(dataset, names):
    """Return values and validity reshaped to (*items, channels)."""
    axes = [dataset.dims.index(name) for name in names]
    item_axes = [index for index in range(dataset.ndim) if index not in axes]
    order = item_axes + axes
    item_shape = tuple(dataset.shape[index] for index in item_axes)
    data = np.asarray(dataset.data)
    mask = np.broadcast_to(np.asarray(dataset.mask, dtype=bool), dataset.shape)
    dtype = np.result_type(data.dtype, np.float64) if data.dtype.kind == "f" else float
    if dtype != np.float64:
        # Keep the range of extended precision (``longdouble``): converting
        # it to float64 would turn finite values into infinities or zeros
        # before the scaling. When every compared value fits in float64, the
        # data are converted and computed in float64; otherwise the whole
        # computation runs in extended precision, without BLAS. Tolerances
        # stay at the float64 level in both cases.
        data = np.where(mask, 0, data)  # masked values are never compared
        if _fits_float64(data, ~mask):
            dtype = np.float64
    values = np.transpose(data.astype(dtype, copy=False), order)
    valid = ~np.transpose(mask, order)
    return (
        values.reshape((*item_shape, -1)),
        valid.reshape((*item_shape, -1)),
        [dataset.dims[index] for index in item_axes],
    )


def _fits_float64(data, valid):
    """Whether every finite valid value is a normal float64 or zero."""
    values = np.abs(data[valid & np.isfinite(data)])
    info = np.finfo(np.float64)
    nonzero = values[values > 0]
    return nonzero.size == 0 or (
        nonzero.max() <= info.max and nonzero.min() >= info.smallest_normal
    )


def _axis_coordinate(dataset, dim):
    coordset = dataset.coordset
    coord = None if coordset is None else coordset._resolved_axis_coord(dim)
    if coord is None or coord.is_empty:
        return None
    return coord


def _axis_proxy(dataset, dim, rows=None):
    """
    Return a dataset carrying only the coordinate of ``dim``, or None.

    With ``rows``, the proxy has a leading dimension of that size, so that a
    compared dimension of size one is not treated as a broadcast singleton.
    A group of coordinates is kept as a group, so that the arithmetic rules
    for groups apply.
    """
    coord = _axis_coordinate(dataset, dim)
    if coord is None:
        return None
    size = dataset.shape[dataset.dims.index(dim)]
    if rows is None:
        proxy = NDDataset(np.zeros(size), dims=[dim])
    else:
        leading = "u" if dim != "u" else "v"
        proxy = NDDataset(np.zeros((rows, size)), dims=[leading, dim])
    proxy.set_coordset(**{dim: coord.copy(keepname=True)})
    return proxy


def _check_vector_coordinates(X, Y, x_names, y_names):
    """
    Check each compared dimension as dataset arithmetic checks the last one.

    The coordinates are accepted only if ``X - Y`` and ``Y - X`` would both
    accept them on two-dimensional stand-ins whose last dimension carries
    them, so that the result does not depend on the order of the datasets.
    """
    for x_name, y_name in zip(x_names, y_names, strict=True):
        x_size = X.shape[X.dims.index(x_name)]
        y_size = Y.shape[Y.dims.index(y_name)]
        if x_size != y_size:
            raise ValueError(
                f"Compared dimension {x_name!r} of X (size {x_size}) and "
                f"{y_name!r} of Y (size {y_size}) must have the same size"
            )
        x_proxy = _axis_proxy(X, x_name, rows=2)
        y_proxy = _axis_proxy(Y, y_name, rows=2)
        if x_proxy is None or y_proxy is None:
            continue
        for left, right in ((x_proxy, y_proxy), (y_proxy, x_proxy)):
            try:
                NDMath._check_coordinate_compatibility(
                    left, right, True, "NDDataset", "NDDataset"
                )
            except CoordinatesMismatchError as exc:
                reason = exc.message.split(" mismatch. ", 1)[-1].strip()
                raise CoordinatesMismatchError(
                    f"{x_name!r} of X",
                    f"{y_name!r} of Y",
                    f"{_MISMATCH} {reason}".rstrip(),
                ) from exc
            except AttributeError as exc:
                # Core arithmetic raises a raw AttributeError when it compares
                # a group of coordinates with a different coordinate or group,
                # in one or both operand orders; such a comparison is rejected.
                raise CoordinatesMismatchError(
                    f"{x_name!r} of X",
                    f"{y_name!r} of Y",
                    f"{_MISMATCH} A group of coordinates is compared only with "
                    "an identical group.",
                ) from exc


def _scaled(values, usable):
    """
    Zero unusable channels and scale each vector by a power of two.

    The power of two brings the largest magnitude into [0.5, 1) without any
    rounding, which protects the sums of squares against overflow and
    underflow while keeping centering as accurate as on the input values.
    """
    values = np.where(usable, values, 0.0)
    _, exponent = np.frexp(np.max(np.abs(values), axis=-1, keepdims=True))
    return np.ldexp(values, -exponent)


def _centered(values, usable):
    count = usable.sum(axis=-1, keepdims=True)
    mean = np.divide(
        values.sum(axis=-1, keepdims=True),
        count,
        out=np.zeros(count.shape, dtype=values.dtype),
        where=count > 0,
    )
    return np.where(usable, values - mean, 0.0)


def _is_zero(energy, raw, centered):
    if centered:
        return energy <= _CONSTANT_TOLERANCE * raw
    return energy == 0


def _paired_cosine(a, b, valid, centered):
    """
    Cosine of a[..., :] and b[..., :] over the channels valid in both.

    Return the values, the zero-norm pairs and the pairs with non-finite values.
    """
    dtype = np.result_type(a, b, np.float64)
    a, b = a.astype(dtype, copy=False), b.astype(dtype, copy=False)
    finite = np.isfinite(a) & np.isfinite(b)
    nonfinite = np.any(valid & ~finite, axis=-1)
    usable = valid & finite
    a = _scaled(a, usable)
    b = _scaled(b, usable)
    a_raw = np.sum(a * a, axis=-1)
    b_raw = np.sum(b * b, axis=-1)
    if centered:
        a = _centered(a, usable)
        b = _centered(b, usable)
    a_energy = np.sum(a * a, axis=-1)
    b_energy = np.sum(b * b, axis=-1)
    product = np.sum(a * b, axis=-1)
    zero = _is_zero(a_energy, a_raw, centered) | _is_zero(b_energy, b_raw, centered)
    with np.errstate(divide="ignore", invalid="ignore"):
        values = product / (np.sqrt(a_energy) * np.sqrt(b_energy))
    return _finish(values, zero & ~nonfinite, nonfinite)


def _finish(values, zero, nonfinite):
    values = np.atleast_1d(np.asarray(values, dtype=float))
    np.clip(values, -1.0, 1.0, out=values)
    zero = np.atleast_1d(zero)
    nonfinite = np.atleast_1d(nonfinite)
    values[zero | nonfinite] = np.nan
    return values, zero, nonfinite


def _constant_on_any_subset(values, usable, centered):
    """
    Flag rows that are zero, or constant within rounding, on any channels.

    Without centering, a row whose usable values are all zero. With centering,
    a row whose spread is so small, relative to its smallest magnitude, that
    every subset of its channels passes the constancy test of
    :func:`_is_zero` (with a margin for the rounding of the mean). All the
    pairs of such a row have a vector of zero norm; other rows are decided
    pair by pair.
    """
    if not centered:
        return ~np.any(usable & (values != 0), axis=-1)
    high = np.max(np.where(usable, values, -np.inf), axis=-1)
    low = np.min(np.where(usable, values, np.inf), axis=-1)
    magnitude = np.abs(np.where(usable, values, 0.0))
    smallest = np.min(np.where(usable, magnitude, np.inf), axis=-1)
    largest = np.max(magnitude, axis=-1)
    with np.errstate(over="ignore", invalid="ignore"):
        # an infinite spread (opposite signs near the largest value) is not
        # constant; rows without usable value are flagged by ``empty``
        spread = high - low
        limit = 16.0 * _EPS * smallest - 4.0 * _EPS * largest
    empty = ~np.any(usable, axis=-1)
    return empty | (spread <= 0) | (spread <= limit)


def _zero_on_common_channels(a, a_usable, a_weight, b, b_usable, b_weight):
    """Flag pairs in which a vector is exactly zero on the common channels."""
    exact = ((a_usable & (a != 0)).astype(float) @ b_weight.T) == 0
    exact |= (a_weight @ (b_usable & (b != 0)).astype(float).T) == 0
    return exact


def _underflow_limit(*arrays):
    """
    Pairwise energy below which rounding may have lost the relative accuracy.

    Rows are scaled on all their usable channels, so the energy of a pair on
    its common channels can fall into the subnormal range; such pairs are
    recomputed with a scaling on their common channels.
    """
    info = np.finfo(np.result_type(*arrays))
    return info.tiny / info.eps


def _pairwise_matrix(a_mask, b_mask):
    """Flag pairs (i, j) sharing a channel flagged in ``a_mask[i]`` and ``b_mask[j]``."""
    return (a_mask.astype(float) @ b_mask.T.astype(float)) > 0


def _all_cosine(a, a_valid, b, b_valid, centered, symmetric=False):
    """
    Cosine of every row of ``a`` against every row of ``b``.

    ``symmetric`` tells that ``b`` is ``a``, so that pairs recomputed exactly
    are computed once and mirrored.
    """
    dtype = np.result_type(a, b, np.float64)
    a, b = a.astype(dtype, copy=False), b.astype(dtype, copy=False)
    a_source, b_source = a, b
    a_bad = a_valid & ~np.isfinite(a)
    b_bad = b_valid & ~np.isfinite(b)
    a_usable = a_valid & ~a_bad
    b_usable = b_valid & ~b_bad
    a = _scaled(a, a_usable)
    b = _scaled(b, b_usable)
    a_raw = np.sum(a * a, axis=-1)
    b_raw = np.sum(b * b, axis=-1)
    if centered:
        a = _centered(a, a_usable)
        b = _centered(b, b_usable)
    with np.errstate(divide="ignore", invalid="ignore"):
        if a_usable.all() and b_usable.all():
            a_energy = np.sum(a * a, axis=-1)
            b_energy = np.sum(b * b, axis=-1)
            values = a @ b.T
            values /= np.sqrt(a_energy)[:, np.newaxis]
            values /= np.sqrt(b_energy)[np.newaxis, :]
            zero = (
                _is_zero(a_energy, a_raw, centered)[:, np.newaxis]
                | _is_zero(b_energy, b_raw, centered)[np.newaxis, :]
            )
            return _finish(values, zero, np.zeros(values.shape, dtype=bool))

        if a_bad.any() or b_bad.any():
            nonfinite = _pairwise_matrix(a_bad, b_valid) | _pairwise_matrix(
                a_valid, b_bad
            )
        else:
            nonfinite = np.zeros((a.shape[0], b.shape[0]), dtype=bool)
        a_weight = a_usable.astype(float)
        b_weight = b_usable.astype(float)
        values = a @ b.T
        limit = _underflow_limit(a, b)
        if not centered:
            a_energy = (a * a) @ b_weight.T
            zero = a_energy == 0
            ill = a_energy < limit
            np.sqrt(a_energy, out=a_energy)
            values /= a_energy
            del a_energy
            b_energy = a_weight @ (b * b).T
            zero |= b_energy == 0
            ill |= b_energy < limit
            np.sqrt(b_energy, out=b_energy)
            values /= b_energy
            del b_energy
            # rows exactly zero are zero on any common channels
            zero_row = _constant_on_any_subset(a_source, a_usable, centered)
            exact = zero_row[:, np.newaxis]
            zero_row = _constant_on_any_subset(b_source, b_usable, centered)
            exact = exact | zero_row[np.newaxis, :]
            zero |= exact
            ill &= ~exact
            del exact
            if ill.any():
                # pairs where a vector is exactly zero on the common channels
                # (or that have none) are zero, not ill; tested on the source
                # values, which the scaling may flush to zero
                exact = _zero_on_common_channels(
                    a_source, a_usable, a_weight, b_source, b_usable, b_weight
                )
                zero |= ill & exact
                ill &= ~exact
                zero &= ~ill
                del exact
        else:
            # Pairwise centering on the channels common to each pair, from sums
            # around each vector's own mean. Whether a vector is constant is
            # decided on the common channels only (pairs flagged ``ill`` are
            # recomputed exactly), never on all the channels of its row.
            count = a_weight @ b_weight.T
            zero = count == 0
            a_sum = a @ b_weight.T
            a_energy, ill = _pairwise_energy(
                (a * a) @ b_weight.T, a_sum, count, a_raw[:, np.newaxis], limit
            )
            a_sum /= count
            b_sum = a_weight @ b.T
            b_energy, b_ill = _pairwise_energy(
                a_weight @ (b * b).T, b_sum, count, b_raw[np.newaxis, :], limit
            )
            ill |= b_ill
            del b_ill
            # rows exactly constant are constant on any common channels, so
            # they are decided here and not recomputed pair by pair
            zero |= _constant_on_any_subset(a_source, a_usable, centered)[:, np.newaxis]
            zero |= _constant_on_any_subset(b_source, b_usable, centered)[np.newaxis, :]
            ill &= ~zero
            if ill.any():
                zero |= ill & _zero_on_common_channels(
                    a_source, a_usable, a_weight, b_source, b_usable, b_weight
                )
                ill &= ~zero
            del count
            a_sum *= b_sum
            del b_sum
            values -= a_sum
            del a_sum
            np.sqrt(a_energy, out=a_energy)
            values /= a_energy
            del a_energy
            np.sqrt(b_energy, out=b_energy)
            values /= b_energy
            del b_energy
    values, zero, nonfinite = _finish(values, zero & ~nonfinite, nonfinite)
    if symmetric:
        ill |= ill.T
        ill = np.triu(ill)
    ill &= ~(zero | nonfinite)
    if ill.any():
        # Slow path, rarely needed: exact computation on the channels common to
        # a pair (values far larger than their variation there, a vector
        # constant there within rounding, or energies near the underflow range).
        rows, columns = _recompute(
            values, zero, ill, a_source, a_valid, b_source, b_valid, centered
        )
        if symmetric:
            values[columns, rows] = values[rows, columns]
            zero[columns, rows] = zero[rows, columns]
    return values, zero, nonfinite


def _pairwise_energy(energy, total, count, raw, limit):
    """
    Centered energy over common channels, and pairs needing exact centering.

    Exact centering is needed when the pairwise correction cancels most of the
    energy, when the remaining energy is at the rounding level of the raw
    energy of the vector (a vector possibly constant on the common channels),
    or when the energy on the common channels is near the underflow range.
    """
    underflow = energy < limit
    correction = total * total
    correction /= count
    energy -= correction
    # energy (after) <= tolerance * energy (before), without another temporary
    correction *= _ILL_CONDITIONED / (1.0 - _ILL_CONDITIONED)
    ill = energy <= correction
    del correction
    ill |= energy <= _CONSTANT_TOLERANCE * raw
    ill |= underflow
    np.maximum(energy, 0.0, out=energy)
    return energy, ill


def _recompute(values, zero, pairs, a, a_valid, b, b_valid, centered):
    """Recompute selected pairs on their common channels only."""
    rows, columns = np.nonzero(pairs)
    step = max(1, _CHUNK_VALUES // a.shape[-1])
    for start in range(0, rows.size, step):
        i = rows[start : start + step]
        j = columns[start : start + step]
        exact, exact_zero, _ = _paired_cosine(
            a[i], b[j], a_valid[i] & b_valid[j], centered=centered
        )
        values[i, j] = exact
        zero[i, j] = exact_zero
    return rows, columns


def _warn_invalid(zero, nonfinite, func):
    zero = int(np.count_nonzero(zero))
    nonfinite = int(np.count_nonzero(nonfinite))
    if zero:
        warnings.warn(
            f"{func}: {zero} compared pair(s) involve a vector of zero norm, or "
            "constant within rounding with centered=True, once masked channels "
            "are excluded; their value is NaN.",
            RuntimeWarning,
            stacklevel=4,
        )
    if nonfinite:
        warnings.warn(
            f"{func}: {nonfinite} compared pair(s) contain NaN or infinite values "
            "in unmasked channels; their value is NaN.",
            RuntimeWarning,
            stacklevel=4,
        )


def _item_coord(dataset, dim, consecutive):
    proxy = _axis_proxy(dataset, dim)
    if proxy is None:
        return None
    if consecutive:
        proxy = proxy[1:]
    return _axis_coordinate(proxy, dim)


def _source_label(dataset):
    return "<unnamed>" if dataset.name in (None, "") else dataset.name


def _scalar(value, func, unit):
    value = np.float64(value)
    if func == "vector_angle":
        return Quantity(value, _ANGLE_UNITS[unit])
    return value


def _title(func, absolute, centered):
    if func == "vector_angle":
        return "angle"
    measure = "correlation coefficient" if centered else "cosine"
    return f"absolute {measure}" if absolute else measure


def _compare(
    func,
    X,
    Y,
    dim,
    axis,
    pairs,
    absolute,
    centered,
    reduce,
    unit=None,
):
    _check_dataset(X, "X")
    if Y is not None:
        _check_dataset(Y, "Y")
    if dim is not None and axis is not None:
        raise TypeError("Specify only one of dim and axis")
    selector = dim if dim is not None else axis
    if selector is None:
        selector = -1

    if pairs is None:
        pairs = "all" if Y is None else "paired"
    if pairs not in _PAIRS:
        raise ValueError(f"pairs must be one of {_PAIRS}, got {pairs!r}")
    if reduce is not None and reduce not in _REDUCTIONS:
        raise ValueError(f"reduce must be None or one of {_REDUCTIONS}, got {reduce!r}")
    if pairs == "paired" and Y is None:
        raise ValueError("pairs='paired' requires Y")
    if pairs == "consecutive" and Y is not None:
        raise ValueError("pairs='consecutive' compares items of X; Y must be None")
    if pairs == "all" and reduce == "global":
        raise ValueError(
            "reduce='global' compares whole arrays and requires pairs='paired' "
            "or pairs='consecutive'"
        )

    x_names = _vector_dims(X, selector, "X")
    x_values, x_valid, x_items = _vectors(X, x_names)
    if Y is not None:
        y_names = _vector_dims(Y, selector, "Y")
        if len(y_names) != len(x_names):
            raise ValueError("X and Y must have the same number of compared dimensions")
        _check_vector_coordinates(X, Y, x_names, y_names)
        y_values, y_valid, y_items = _vectors(Y, y_names)

    if pairs == "all":
        if len(x_items) != 1 or (Y is not None and len(y_items) != 1):
            raise ValueError(
                "pairs='all' requires exactly one item dimension (the dimensions "
                "not compared) in X and in Y; use pairs='paired' or "
                "pairs='consecutive', or select a single item dimension (to "
                "compare every item of X with a single reference vector Y, use "
                "pairs='paired', the default when Y is given)"
            )
        rows = x_values.shape[0]
        columns = rows if Y is None else y_values.shape[0]
        if rows * columns > _MAX_ALL_PAIRS:
            raise ValueError(
                f"pairs='all' would create a {rows} x {columns} matrix, more than "
                f"the {_MAX_ALL_PAIRS} values allowed; compare a subset of items, "
                "or use pairs='paired' or pairs='consecutive'"
            )
        if Y is None:
            values, zero, nonfinite = _all_cosine(
                x_values, x_valid, x_values, x_valid, centered, symmetric=True
            )
        else:
            values, zero, nonfinite = _all_cosine(
                x_values, x_valid, y_values, y_valid, centered
            )
    elif pairs == "paired":
        if x_items and not y_items:
            # Y is a single reference vector, compared with every item of X.
            a = x_values
            b = np.broadcast_to(y_values, x_values.shape)
            valid = x_valid & np.broadcast_to(y_valid, x_values.shape)
        elif x_values.shape != y_values.shape:
            hint = (
                "; pass the single reference vector as Y"
                if y_items and not x_items
                else (
                    "; to use a single item of Y as a reference, remove its "
                    "item dimension (for example with squeeze)"
                    if y_values.size == x_values.shape[-1]
                    else ""
                )
            )
            raise ValueError(
                "pairs='paired' requires X and Y items of the same shape, or a "
                "Y without item dimension (a single reference vector), got "
                f"{x_values.shape[:-1]} and {y_values.shape[:-1]}{hint}"
            )
        else:
            a, b, valid = x_values, y_values, x_valid & y_valid
    else:
        if not x_items or x_values.shape[0] < 2:
            raise ValueError(
                "pairs='consecutive' requires an item dimension with at least two items"
            )
        a, b = x_values[:-1], x_values[1:]
        valid = x_valid[:-1] & x_valid[1:]

    if pairs != "all":
        if reduce == "global":
            a, b, valid = (array.reshape(1, -1) for array in (a, b, valid))
        values, zero, nonfinite = _paired_cosine(a, b, valid, centered)
    _warn_invalid(zero, nonfinite, func)

    if absolute:
        values = np.abs(values)
    if func == "vector_angle":
        values = np.arccos(values)
        if unit == "deg":
            values = np.degrees(values)

    if reduce is not None:
        if reduce == "global":
            return _scalar(values[0], func, unit)
        if pairs == "all" and Y is None:
            if values.shape[0] < 2:
                raise ValueError("at least two items are required to reduce pairs")
            values = values[np.triu_indices(values.shape[0], k=1)]
        reducer = {"mean": np.mean, "median": np.median, "max": np.max, "min": np.min}
        return _scalar(reducer[reduce](values), func, unit)

    if pairs == "all":
        dims = ["y", "x"]
        coords = {
            "y": _item_coord(X, x_items[0], False),
            "x": _item_coord(
                X if Y is None else Y, (x_items if Y is None else y_items)[0], False
            ),
        }
    else:
        if not x_items:
            return _scalar(values.reshape(()), func, unit)
        dims = list(x_items)
        coords = {
            name: _item_coord(X, name, pairs == "consecutive" and index == 0)
            for index, name in enumerate(x_items)
        }

    sources = [X] if Y is None or Y is X else [X, Y]
    source_list = " + ".join(_source_label(source) for source in sources)
    title = _title(func, absolute, centered)
    options = [f"pairs={pairs!r}"]
    if absolute:
        options.append("absolute=True")
    if centered:
        options.append("centered=True")
    vector_dims = ", ".join(repr(name) for name in x_names)
    token = None if len(sources) > 1 or X.name in (None, "") else X.name

    result = NDDataset(
        values,
        dims=dims,
        units=_ANGLE_UNITS[unit] if func == "vector_angle" else None,
        title=title,
    )
    present = {
        name: coord.copy() for name, coord in coords.items() if coord is not None
    }
    if present:
        result.set_coordset(**present)
    result.name = func if token is None else f"{token}_{func}"
    result.description = (
        f"{title.capitalize()} between vectors along {vector_dims} of {source_list}."
    )
    result.author = AnalysisConfigurable._analysis_ordered_unique_text(
        [source.author for source in sources]
    )
    origin = AnalysisConfigurable._analysis_ordered_unique_text(
        [source.origin for source in sources]
    )
    result.origin = "" if origin is None else origin
    result.acquisition_date = AnalysisConfigurable._analysis_acquisition_date_consensus(
        sources
    )
    result._meta = AnalysisConfigurable._analysis_output_meta_copy(
        X.meta if len(sources) == 1 else None
    )
    result.filename = None
    result._history = []
    result.history = (
        f"Created {func} from {source_list} along {vector_dims} "
        f"({', '.join(options)})."
    )
    return result


def cosine_similarity(
    X,
    Y=None,
    *,
    dim=None,
    axis=None,
    pairs=None,
    absolute=False,
    centered=False,
    reduce=None,
):
    r"""
    Cosine similarity between vectors (spectra, profiles, cycles) of datasets.

    Each compared vector is made of the values of a dataset along `dim`; the
    other dimensions index the compared items. For two vectors :math:`x` and
    :math:`y`,

    .. math::

       \cos(x, y) = \frac{\sum_i x_i y_i}{\sqrt{\sum_i x_i^2}\,\sqrt{\sum_i y_i^2}}

    The value lies in :math:`[-1, 1]`, does not depend on the intensity scale of
    either vector, and equals 1 (within rounding) for proportional vectors. It
    is known as Tucker's congruence coefficient in factor analysis and
    chemometrics, and the corresponding angle (:func:`vector_angle`) as the
    spectral angle mapper in imaging spectroscopy.

    This is not the element-wise trigonometric function (`numpy.cos`), nor the
    cosine distance :math:`1 - \cos(x, y)` of `scipy.spatial.distance.cosine`.
    For the Pearson correlation coefficient (as in `numpy.corrcoef`), use
    ``centered=True``.

    Parameters
    ----------
    X : NDDataset
        Dataset whose vectors are compared.
    Y : NDDataset, optional
        Second dataset. If omitted, the vectors of `X` are compared with each
        other. A `Y` without item dimension (a single reference vector) is
        compared with every item of `X`.
    dim, axis : str, int or tuple, optional
        Dimension(s) forming each compared vector, by name or position. `dim`
        and `axis` are equivalent; give at most one. A tuple flattens several
        dimensions into one vector, in the given order: ``dim=("y", "x")``
        compares whole cycles of a ``(z, y, x)`` dataset. Positions are
        resolved in `X` and `Y` separately: with a reference `Y` of fewer
        dimensions, give the dimensions by name or by negative position.
        Default: the last dimension.
    pairs : {"all", "paired", "consecutive"}, optional
        Which items are compared:

        * ``"all"`` (default when `Y` is omitted): every item against every
          item, as a matrix whose rows are the items of `X` and columns the
          items of `Y` (or of `X`). Both axes carry the item coordinates.
          Requires exactly one item dimension, and at most 10 000 000 matrix
          values (80 MB; with masks and ``centered=True`` the calculation
          temporarily needs about 8 times the memory of the result).
        * ``"paired"`` (default when `Y` is given): item k of `X` against item
          k of `Y`; `X` and `Y` must have the same shape, and the result has
          the item dimensions and coordinates of `X`. A `Y` made only of the
          compared dimension(s), such as a single reference spectrum, is
          compared with every item of `X`.
        * ``"consecutive"``: item k of `X` against item k + 1 along the first
          item dimension, for example a cycle-to-cycle drift. The result has
          one item less along that dimension and carries the coordinates of
          the items k + 1; the other item dimensions are kept.
    absolute : bool, default: False
        If True, return :math:`|\cos|`, ignoring the sign of the vectors, for
        example for SVD, PCA or MCR components whose sign is arbitrary.
    centered : bool, default: False
        If True, subtract from each vector its mean before comparing them. The
        result is then the Pearson correlation coefficient, which is another
        measure: it ignores a constant offset of either vector, whereas the
        cosine does not. With masked channels, the means and the correlation
        are taken over the channels common to the two vectors of each pair.
    reduce : {None, "mean", "median", "max", "min", "global"}, optional
        Summarize the comparison as a single value:

        * None: the value for each compared pair;
        * ``"mean"``, ``"median"``, ``"max"``, ``"min"``: statistic of the
          per-pair values, each pair weighing the same. With
          ``pairs="all"`` and `Y` omitted, only the distinct pairs of
          different items are used (the upper triangle of the matrix); an
          explicit `Y`, even `X` itself, is a second dataset and its full
          matrix, diagonal included, is used. A NaN pair value (see Warns)
          makes the statistic NaN;
        * ``"global"``: cosine of the whole arrays, all items concatenated into
          one vector (``pairs="paired"`` or ``"consecutive"`` only; a reference
          `Y` without item dimension is repeated for each item). Items of
          high norm then weigh more than items of low norm. It is NaN under
          the same conditions as a single pair.

    Returns
    -------
    NDDataset or float
        Unitless values. A float is returned when `reduce` is given or when
        no item dimension remains (two single vectors), as for the
        reductions of NDDataset.

    Raises
    ------
    TypeError
        If `X` or `Y` is not an NDDataset with real numeric values, or if both
        `dim` and `axis` are given.
    ValueError
        If an argument value is invalid, the compared dimensions do not have
        the same sizes, the item shapes do not suit `pairs`, or a
        ``pairs="all"`` matrix would exceed the size limit.
    CoordinatesMismatchError
        If the coordinates of a compared dimension in `X` and `Y` are not
        compatible (see Notes).

    Warns
    -----
    RuntimeWarning
        If, once masked channels are excluded, a compared vector has zero norm,
        or with ``centered=True`` is constant within rounding (a relative
        variation below about :math:`10^{-14}`); the value of the pair is NaN.
    RuntimeWarning
        If a pair contains NaN or infinite values in channels left unmasked in
        both vectors; the value of the pair is NaN.

    See Also
    --------
    vector_angle : Angle between the same vectors.
    numpy.cos : Element-wise cosine.
    scipy.spatial.distance.cosine : Cosine distance between two 1-D arrays.
    numpy.corrcoef : Pearson correlation coefficients of the rows of an array.

    Notes
    -----
    A channel masked in either vector of a pair is left out of that pair, so
    two pairs sharing a vector may use different channels. With masks and
    ``centered=True``, ``pairs="all"`` recomputes exactly, and more slowly,
    the rare pairs whose centering is ill-conditioned (values far larger
    than the variation on the channels common to the pair). A NaN or infinite
    value in a channel left unmasked in both vectors makes the value of that
    pair NaN; mask such channels to exclude them.

    Each compared dimension is checked as dataset arithmetic checks the last
    dimension, in both operand orders: its coordinates in `X` and `Y` are
    accepted only if ``X - Y`` and ``Y - X`` would both accept them. They are
    not interpolated. Simple numeric coordinates in different supported units,
    such as ``cm^-1`` and ``nm``, are compared after an exact conversion. A
    group of coordinates is accepted only against an identical group, or
    against a dataset without coordinate on that dimension; it is never
    converted to other units. Where arithmetic accepts only one order (a
    simple coordinate minus a group whose members share its units), the
    coordinates are rejected. A coordinate that refers to the coordinate of
    another dimension is compared as that coordinate. The units of `X` and `Y`
    are not used: the cosine does not depend on a positive scale factor.

    The per-pair reductions and ``"global"`` answer different questions. The
    mean of the per-item cosines describes a typical item. The global cosine
    is dominated by the most intense items: it may stay close to 1 when weak
    items differ completely. Likewise, the mean of angles (:func:`vector_angle`
    with ``reduce="mean"``) is not the angle of the mean cosine.

    References
    ----------
    :cite:t:`lorenzoseva:2006` discuss Tucker's congruence coefficient as an
    index of factor similarity. :cite:t:`kruse:1993` introduced the spectral
    angle mapper.

    Examples
    --------
    >>> X = scp.NDDataset(
    ...     [[1.0, 0.0], [1.0, 1.0], [0.0, 2.0]],
    ...     coordset=[scp.Coord([10.0, 20.0, 30.0], title="time", units="s"),
    ...               scp.Coord([1000.0, 2000.0], title="wavenumber", units="cm^-1")],
    ... )
    >>> C = scp.cosine_similarity(X)
    >>> C.data.round(4).tolist()
    [[1.0, 0.7071, 0.0], [0.7071, 1.0, 0.7071], [0.0, 0.7071, 1.0]]
    >>> C.coordset["y"].data.tolist()
    [10.0, 20.0, 30.0]
    >>> scp.cosine_similarity(X, pairs="consecutive").data.round(4).tolist()
    [0.7071, 0.7071]
    >>> print(round(scp.cosine_similarity(X, -2 * X, absolute=True, reduce="min"), 6))
    1.0
    """
    return _compare(
        "cosine_similarity", X, Y, dim, axis, pairs, absolute, centered, reduce
    )


def vector_angle(
    X,
    Y=None,
    *,
    dim=None,
    axis=None,
    pairs=None,
    absolute=False,
    centered=False,
    reduce=None,
    unit="deg",
):
    r"""
    Angle between vectors (spectra, profiles, cycles) taken from datasets.

    The angle is :math:`\arccos` of the value returned by
    :func:`cosine_similarity` with the same arguments: 0 for proportional
    vectors (within rounding, see Notes), 90 degrees for orthogonal vectors. In
    imaging spectroscopy it is known as the spectral angle mapper. This is not
    the phase of complex numbers (`numpy.angle`).

    Parameters
    ----------
    X : NDDataset
        Dataset whose vectors are compared.
    Y : NDDataset, optional
        Second dataset. If omitted, the vectors of `X` are compared with each
        other. A `Y` without item dimension (a single reference vector) is
        compared with every item of `X`.
    dim, axis : str, int or tuple, optional
        Dimension(s) forming each compared vector; see
        :func:`cosine_similarity`. Default: the last dimension.
    pairs : {"all", "paired", "consecutive"}, optional
        Which items are compared; see :func:`cosine_similarity`. Default:
        ``"all"`` without `Y`, ``"paired"`` with `Y`.
    absolute : bool, default: False
        If True, ignore the sign of the vectors: the angle is then between 0
        and 90 degrees.
    centered : bool, default: False
        If True, subtract from each vector its mean first: the result is then
        the angle between the centered vectors, i.e. the arccosine of the
        Pearson correlation coefficient, another measure. With masked channels,
        the means are taken over the channels common to the two vectors of each
        pair.
    reduce : {None, "mean", "median", "max", "min", "global"}, optional
        Summarize the comparison as a single value; see
        :func:`cosine_similarity`. The statistics apply to the per-pair angles:
        the mean angle is not the angle of the mean cosine. ``"global"``
        returns the angle of the global cosine.
    unit : {"deg", "rad"}, default: "deg"
        Unit of the angles.

    Returns
    -------
    NDDataset or Quantity
        Angles in degrees or radians. A Quantity is returned when `reduce` is
        given or when no item dimension remains.

    Raises
    ------
    TypeError
        If `X` or `Y` is not an NDDataset with real numeric values, or if both
        `dim` and `axis` are given.
    ValueError
        If an argument value is invalid; see :func:`cosine_similarity`.
    CoordinatesMismatchError
        If the coordinates of a compared dimension in `X` and `Y` are not
        compatible (see Notes of :func:`cosine_similarity`).

    Warns
    -----
    RuntimeWarning
        Under the same conditions as :func:`cosine_similarity` (zero norm or
        constant vector, NaN or infinite values); the angle of the pair is NaN.

    See Also
    --------
    cosine_similarity : Cosine between the same vectors, with details on the
        arguments.
    numpy.angle : Phase of complex numbers.

    Notes
    -----
    The angle is computed as :math:`\arccos` of the cosine, which resolves
    angles near 0 and near 180 degrees only to about :math:`2 \times 10^{-6}`
    degrees (:math:`3 \times 10^{-8}` rad): proportional vectors may give up
    to about :math:`2 \times 10^{-6}` degrees instead of 0, and opposite
    vectors slightly less than 180 degrees. A NaN angle in the per-pair values makes
    the `reduce` statistics NaN.

    References
    ----------
    :cite:t:`kruse:1993` introduced the spectral angle mapper.

    Examples
    --------
    >>> X = scp.NDDataset([[1.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
    >>> scp.vector_angle(X, pairs="consecutive").data.round(6).tolist()
    [45.0, 45.0]
    >>> print(scp.vector_angle(X, pairs="consecutive", unit="rad").units)
    rad
    >>> print(scp.vector_angle(X, reduce="max"))
    90.0 deg

    Each item of `X` compared with a single reference spectrum:

    >>> reference = scp.NDDataset([1.0, 1.0])
    >>> scp.vector_angle(X, reference).data.round(4).tolist()
    [45.0, 0.0, 45.0]
    """
    if unit not in _ANGLE_UNITS:
        raise ValueError(f"unit must be 'deg' or 'rad', got {unit!r}")
    return _compare(
        "vector_angle", X, Y, dim, axis, pairs, absolute, centered, reduce, unit
    )
