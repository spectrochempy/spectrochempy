# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Cosine and angle between vectors taken from NDDatasets."""

import warnings

import numpy as np

from spectrochempy.analysis._base._analysisbase import AnalysisConfigurable
from spectrochempy.core.dataset.arraymixins.ndmath import NDMath
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.core.units import Quantity
from spectrochempy.utils.exceptions import CoordinatesMismatchError

__all__ = ["cosine", "angle"]

_PAIRS = ("all", "paired", "consecutive")
_REDUCTIONS = ("mean", "median", "max", "min", "global")
_ANGLE_UNITS = {"deg": "degree", "rad": "radian"}

# Largest number of values of a ``pairs="all"`` matrix (about 80 MB in float64).
_MAX_ALL_PAIRS = 10_000_000

# Relative energy below which a (centered) vector is treated as numerically zero.
_ZERO_TOLERANCE = 1.0e3 * np.finfo(float).eps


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
    values = np.transpose(np.asarray(dataset.data, dtype=float), order)
    mask = np.broadcast_to(np.asarray(dataset.mask, dtype=bool), dataset.shape)
    valid = ~np.transpose(mask, order)
    return (
        values.reshape((*item_shape, -1)),
        valid.reshape((*item_shape, -1)),
        [dataset.dims[index] for index in item_axes],
    )


def _axis_proxy(dataset, dim):
    """Return a 1-D dataset carrying the coordinate of ``dim``, or None."""
    coordset = dataset.coordset
    coord = None if coordset is None else coordset._resolved_axis_coord(dim)
    if coord is None:
        return None
    proxy = NDDataset(np.zeros(dataset.shape[dataset.dims.index(dim)]), dims=[dim])
    proxy.set_coordset(**{dim: coord.copy(keepname=True)})
    return proxy


def _check_vector_coordinates(X, Y, x_names, y_names):
    for x_name, y_name in zip(x_names, y_names, strict=True):
        x_size = X.shape[X.dims.index(x_name)]
        y_size = Y.shape[Y.dims.index(y_name)]
        if x_size != y_size:
            raise ValueError(
                f"Compared dimension {x_name!r} of X (size {x_size}) and "
                f"{y_name!r} of Y (size {y_size}) must have the same size"
            )
        x_proxy = _axis_proxy(X, x_name)
        y_proxy = _axis_proxy(Y, y_name)
        if x_proxy is None or y_proxy is None:
            continue
        try:
            NDMath._check_coordinate_compatibility(
                x_proxy, y_proxy, True, "NDDataset", "NDDataset"
            )
        except CoordinatesMismatchError as exc:
            raise CoordinatesMismatchError(
                f"X:{x_name}",
                f"Y:{y_name}",
                f"{exc} The compared coordinates must match as in dataset "
                "arithmetic; interpolate or align the datasets first.",
            ) from exc


def _scaled(values, valid):
    """Zero invalid channels and scale each vector by its largest magnitude."""
    values = np.where(valid, values, 0.0)
    scale = np.max(np.abs(values), axis=-1, keepdims=True)
    return np.divide(values, scale, out=np.zeros_like(values), where=scale > 0)


def _centered(values, valid):
    count = valid.sum(axis=-1, keepdims=True)
    mean = np.divide(
        values.sum(axis=-1, keepdims=True),
        count,
        out=np.zeros(count.shape),
        where=count > 0,
    )
    return np.where(valid, values - mean, 0.0)


def _paired_cosine(a, b, valid, centered):
    """Cosine of a[..., :] and b[..., :] over the channels valid in both."""
    a = _scaled(a, valid)
    b = _scaled(b, valid)
    a_raw = np.sum(a * a, axis=-1)
    b_raw = np.sum(b * b, axis=-1)
    if centered:
        a = _centered(a, valid)
        b = _centered(b, valid)
    a_energy = np.sum(a * a, axis=-1)
    b_energy = np.sum(b * b, axis=-1)
    product = np.sum(a * b, axis=-1)
    degenerate = (a_energy <= _ZERO_TOLERANCE * a_raw) | (
        b_energy <= _ZERO_TOLERANCE * b_raw
    )
    return _finish(product, a_energy, b_energy, degenerate)


def _all_cosine(a, a_valid, b, b_valid, centered):
    """Cosine of every row of ``a`` against every row of ``b``."""
    a = _scaled(a, a_valid)
    b = _scaled(b, b_valid)
    if a_valid.all() and b_valid.all():
        a_raw = np.sum(a * a, axis=-1)[:, np.newaxis]
        b_raw = np.sum(b * b, axis=-1)[np.newaxis, :]
        if centered:
            a = _centered(a, a_valid)
            b = _centered(b, b_valid)
        a_energy = np.sum(a * a, axis=-1)[:, np.newaxis]
        b_energy = np.sum(b * b, axis=-1)[np.newaxis, :]
        product = a @ b.T
    else:
        a_weight = a_valid.astype(float)
        b_weight = b_valid.astype(float)
        a_raw = (a * a) @ b_weight.T
        b_raw = a_weight @ (b * b).T
        if centered:
            # Pre-centering on each vector's own mean limits cancellation; the
            # pairwise sums below then centre on the channels common to a pair.
            a = _centered(a, a_valid)
            b = _centered(b, b_valid)
        product = a @ b.T
        a_energy = (a * a) @ b_weight.T
        b_energy = a_weight @ (b * b).T
        if centered:
            count = a_weight @ b_weight.T
            a_sum = a @ b_weight.T
            b_sum = a_weight @ b.T
            with np.errstate(divide="ignore", invalid="ignore"):
                product = product - a_sum * b_sum / count
                a_energy = a_energy - a_sum * a_sum / count
                b_energy = b_energy - b_sum * b_sum / count
            empty = count == 0
            product[empty] = 0.0
            a_energy[empty] = 0.0
            b_energy[empty] = 0.0
    degenerate = (a_energy <= _ZERO_TOLERANCE * a_raw) | (
        b_energy <= _ZERO_TOLERANCE * b_raw
    )
    return _finish(product, a_energy, b_energy, degenerate)


def _finish(product, a_energy, b_energy, degenerate):
    with np.errstate(divide="ignore", invalid="ignore"):
        values = product / (np.sqrt(np.maximum(a_energy, 0.0)) * np.sqrt(b_energy))
    values = np.clip(np.atleast_1d(np.asarray(values, dtype=float)), -1.0, 1.0)
    values[np.atleast_1d(degenerate)] = np.nan
    return values, int(np.count_nonzero(degenerate))


def _warn_degenerate(count, func):
    if count:
        warnings.warn(
            f"{func}: {count} compared pair(s) involve a vector with zero norm "
            "(after excluding masked channels and centering, if requested); "
            "their value is NaN.",
            RuntimeWarning,
            stacklevel=3,
        )


def _item_coord(dataset, dim, consecutive):
    proxy = _axis_proxy(dataset, dim)
    if proxy is None:
        return None
    if consecutive:
        proxy = proxy[1:]
    return proxy.coordset._resolved_axis_coord(dim)


def _source_label(dataset):
    return "<unnamed>" if dataset.name in (None, "") else dataset.name


def _scalar(value, func, unit):
    value = np.float64(value)
    if func == "angle":
        return Quantity(value, _ANGLE_UNITS[unit])
    return value


def _title(func, absolute, centered):
    if func == "angle":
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
                "pairs='consecutive', or select a single item dimension"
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
            values, degenerate = _all_cosine(
                x_values, x_valid, x_values, x_valid, centered
            )
        else:
            values, degenerate = _all_cosine(
                x_values, x_valid, y_values, y_valid, centered
            )
    elif pairs == "paired":
        if x_values.shape != y_values.shape:
            raise ValueError(
                "pairs='paired' requires X and Y items of the same shape, got "
                f"{x_values.shape[:-1]} and {y_values.shape[:-1]}"
            )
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
        values, degenerate = _paired_cosine(a, b, valid, centered)
    _warn_degenerate(degenerate, func)

    if absolute:
        values = np.abs(values)
    if func == "angle":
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
        units=_ANGLE_UNITS[unit] if func == "angle" else None,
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


def cosine(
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
    Cosine between vectors (spectra, profiles, cycles) taken from datasets.

    Each compared vector is made of the values of a dataset along `dim`; the
    other dimensions index the compared items. For two vectors :math:`x` and
    :math:`y`,

    .. math::

       \cos(x, y) = \frac{\sum_i x_i y_i}{\sqrt{\sum_i x_i^2}\,\sqrt{\sum_i y_i^2}}

    The value lies in :math:`[-1, 1]`, does not depend on the intensity scale of
    either vector, and equals 1 for proportional vectors. It is known as
    Tucker's congruence coefficient in factor analysis and chemometrics, and
    the corresponding angle (:func:`angle`) as the spectral angle mapper in
    imaging spectroscopy.

    This is not the element-wise trigonometric function :func:`cos`.

    Parameters
    ----------
    X : NDDataset
        Dataset whose vectors are compared.
    Y : NDDataset, optional
        Second dataset. If omitted, the vectors of `X` are compared with each
        other.
    dim, axis : str, int or tuple, optional
        Dimension(s) forming each compared vector, by name or position. `dim`
        and `axis` are equivalent; give at most one. A tuple flattens several
        dimensions into one vector, in the given order: ``dim=("y", "x")``
        compares whole cycles of a ``(z, y, x)`` dataset. Default: the last
        dimension.
    pairs : {"all", "paired", "consecutive"}, optional
        Which items are compared:

        * ``"all"`` (default when `Y` is omitted): every item against every
          item, as a matrix whose rows are the items of `X` and columns the
          items of `Y` (or of `X`). Both axes carry the item coordinates.
          Requires exactly one item dimension, and at most 10 000 000 matrix
          values.
        * ``"paired"`` (default when `Y` is given): item k of `X` against item
          k of `Y`; `X` and `Y` must have the same shape, and the result has
          the item dimensions and coordinates of `X`.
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
        cosine does not.
    reduce : {None, "mean", "median", "max", "min", "global"}, optional
        Summarize the comparison as a single value:

        * None: the value for each compared pair;
        * ``"mean"``, ``"median"``, ``"max"``, ``"min"``: statistic of the
          per-pair values, each pair weighing the same. With
          ``pairs="all"`` and no `Y`, only the distinct pairs of different
          items are used (the upper triangle of the matrix);
        * ``"global"``: cosine of the whole arrays, all items concatenated into
          one vector (``pairs="paired"`` or ``"consecutive"`` only). Items of
          high norm then weigh more than items of low norm.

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
        If the coordinates of a compared dimension differ between `X` and `Y`.

    Warns
    -----
    RuntimeWarning
        If a compared vector has zero norm (or is constant with
        ``centered=True``) once masked channels are excluded; its value is NaN.

    See Also
    --------
    angle : Angle between the same vectors.
    cos : Element-wise cosine of the values of a dataset.

    Notes
    -----
    A channel masked in either vector of a pair is left out of that pair, so
    two pairs sharing a vector may use different channels. Values that are
    NaN without being masked give a NaN result.

    The coordinates of the compared dimensions of `X` and `Y` must match
    under the rule of dataset arithmetic for the last dimension; they are not
    interpolated. The units of `X` and `Y` are not used: the cosine does not
    depend on a positive scale factor.

    The per-pair reductions and ``"global"`` answer different questions. The
    mean of the per-item cosines describes a typical item. The global cosine
    is dominated by the most intense items: it may stay close to 1 when weak
    items differ completely. Likewise, the mean of angles (:func:`angle` with
    ``reduce="mean"``) is not the angle of the mean cosine.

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
    >>> C = scp.cosine(X)
    >>> C.data.round(4).tolist()
    [[1.0, 0.7071, 0.0], [0.7071, 1.0, 0.7071], [0.0, 0.7071, 1.0]]
    >>> C.coordset["y"].data.tolist()
    [10.0, 20.0, 30.0]
    >>> scp.cosine(X, pairs="consecutive").data.round(4).tolist()
    [0.7071, 0.7071]
    >>> print(round(scp.cosine(X, -2 * X, absolute=True, reduce="min"), 6))
    1.0
    """
    return _compare("cosine", X, Y, dim, axis, pairs, absolute, centered, reduce)


def angle(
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

    The angle is :math:`\arccos` of the value returned by :func:`cosine` with
    the same arguments: 0 for proportional vectors, 90 degrees for orthogonal
    vectors. In imaging spectroscopy it is known as the spectral angle mapper.

    Parameters
    ----------
    X : NDDataset
        Dataset whose vectors are compared.
    Y : NDDataset, optional
        Second dataset. If omitted, the vectors of `X` are compared with each
        other.
    dim, axis : str, int or tuple, optional
        Dimension(s) forming each compared vector; see :func:`cosine`.
        Default: the last dimension.
    pairs : {"all", "paired", "consecutive"}, optional
        Which items are compared; see :func:`cosine`. Default: ``"all"``
        without `Y`, ``"paired"`` with `Y`.
    absolute : bool, default: False
        If True, ignore the sign of the vectors: the angle is then between 0
        and 90 degrees.
    centered : bool, default: False
        If True, subtract from each vector its mean first: the result is then
        the arccosine of the Pearson correlation coefficient, another measure.
    reduce : {None, "mean", "median", "max", "min", "global"}, optional
        Summarize the comparison as a single value; see :func:`cosine`. The
        statistics apply to the per-pair angles: the mean angle is not the
        angle of the mean cosine. ``"global"`` returns the angle of the global
        cosine.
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
        If an argument value is invalid; see :func:`cosine`.
    CoordinatesMismatchError
        If the coordinates of a compared dimension differ between `X` and `Y`.

    Warns
    -----
    RuntimeWarning
        If a compared vector has zero norm once masked channels are excluded;
        its angle is NaN.

    See Also
    --------
    cosine : Cosine between the same vectors, with details on the arguments.
    cos : Element-wise cosine of the values of a dataset.

    Notes
    -----
    The angle is computed as :math:`\arccos` of the cosine. Angles smaller
    than about :math:`10^{-5}` degrees cannot be resolved this way.

    References
    ----------
    :cite:t:`kruse:1993` introduced the spectral angle mapper.

    Examples
    --------
    >>> X = scp.NDDataset([[1.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
    >>> scp.angle(X, pairs="consecutive").data.round(6).tolist()
    [45.0, 45.0]
    >>> print(scp.angle(X, pairs="consecutive", unit="rad").units)
    rad
    >>> print(scp.angle(X, reduce="max"))
    90.0 deg
    """
    if unit not in _ANGLE_UNITS:
        raise ValueError(f"unit must be 'deg' or 'rad', got {unit!r}")
    return _compare("angle", X, Y, dim, axis, pairs, absolute, centered, reduce, unit)
