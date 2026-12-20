# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Exact integration along selected dimensions."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from dataclasses import field
from math import prod

import numpy as np

from spectrochempy.analysis.integration.region import _METHOD
from spectrochempy.analysis.integration.region import _background_indices
from spectrochempy.analysis.integration.region import _background_std
from spectrochempy.analysis.integration.region import _check_linear_unit
from spectrochempy.analysis.integration.region import _contract
from spectrochempy.analysis.integration.region import _integration_axis
from spectrochempy.analysis.integration.region import _magnitude
from spectrochempy.analysis.integration.region import _quadrature
from spectrochempy.analysis.integration.region import _record_number
from spectrochempy.analysis.integration.region import _resolve_bounds
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.core.dataset.nddataset import _history_entry

__all__ = ["IntegrationResult", "integrate"]
__dataset_methods__ = ["integrate"]


@dataclass(frozen=True, eq=False)
class IntegrationResult:
    """
    Exact integrals and uncertainty over the retained dimensions.

    Attributes
    ----------
    value : NDDataset
        Integrated profile, or a zero-dimensional dataset if all dimensions
        were integrated. Unavailable integrals are masked NaNs.
    uncertainty : NDDataset or None
        Standard uncertainty with the same dimensions, coordinates and units
        as `value`. Unavailable estimates are masked NaNs. When neither noise
        option was supplied, this attribute is None.
    valid : ndarray of bool
        Available integrals, with the same shape as `value`.
    reason : ndarray of object
        None for available integrals. Otherwise, ``"incomplete_support"`` for a
        masked or non-finite contribution, or ``"numeric_range"`` for an
        unrepresentable result or quadrature weight.
    uncertainty_status : ndarray of str
        ``"not_requested"``, ``"available"``, ``"insufficient_background"``,
        ``"numeric_range"``, or ``"incomplete_support"`` at each output position.
    method : str
        Numerical rule used, ``"tensor_trapezoid"``.
    """

    value: NDDataset
    uncertainty: NDDataset | None
    valid: np.ndarray
    reason: np.ndarray
    uncertainty_status: np.ndarray
    method: str = _METHOD
    _history: tuple = field(default=(), repr=False)

    @property
    def history_entries(self):
        """Return detached structured history entries."""
        return deepcopy(list(self._history))

    def __repr__(self):
        available = np.count_nonzero(self.valid)
        return (
            f"IntegrationResult ({available}/{self.valid.size} valid)\n"
            f"Value: {self.value!r}\nUncertainty: {self.uncertainty!r}"
        )

    def _repr_html_(self):
        available = np.count_nonzero(self.valid)
        html = (
            f'<div class="scp-output"><p>IntegrationResult '
            f"({available}/{self.valid.size} valid)</p>"
            f"{self.value._repr_html_()}"
        )
        if self.uncertainty is not None:
            html += self.uncertainty._repr_html_()
        return html + "</div>"


def _selected_dims(dataset, bounds, dim, axis):
    if dim is not None and axis is not None:
        raise ValueError("Specify only one of dim and axis")
    selector = dim if dim is not None else axis
    if isinstance(bounds, Mapping):
        if selector is not None:
            raise ValueError("Specify dimensions with bounds keys or dim/axis")
        if not bounds or not set(bounds) <= set(dataset.dims):
            raise ValueError("bounds must name one or more dataset dimensions")
        return [name for name in dataset.dims if name in bounds]
    if selector is None:
        raise ValueError("Provide a bounds mapping or select a dimension with dim/axis")
    if isinstance(selector, bool | np.bool_ | np.timedelta64) or not isinstance(
        selector, str | int | np.integer
    ):
        raise TypeError("dim and axis must be a dimension name or integer index")
    try:
        selected = dataset._get_dims_from_args(dim=selector)
    except IndexError as exc:
        raise ValueError(f"Integration axis {selector!r} is out of range") from exc
    if selected not in dataset.dims:
        raise ValueError(f"Unknown integration dimension {selected!r}")
    return [selected]


def _bounds_mapping(bounds, axes):
    if isinstance(bounds, Mapping) or len(axes) != 1:
        return bounds
    return {next(iter(axes)): bounds}


def _background_noise(samples, mask, result_shape):
    nprofiles = prod(result_shape)
    samples = samples.reshape(-1, nprofiles)
    usable = ~mask.reshape(samples.shape) & np.isfinite(samples)
    counts = np.count_nonzero(usable, axis=0)
    sigma = np.full(nprofiles, np.nan, dtype=np.longdouble)
    for index in np.flatnonzero(counts >= 2):
        sigma[index] = _background_std(samples[usable[:, index], index])
    return sigma.reshape(result_shape), counts.reshape(result_shape)


def _reduced_dataset(dataset, data, mask, dims, units, title, history):
    result = NDDataset(
        data,
        dims=dims,
        mask=mask,
        units=units,
        title=title,
        author=dataset.author,
        origin=dataset.origin,
        history=history,
    )
    result._meta = deepcopy(dataset.meta)
    result._acquisition_date = dataset._acquisition_date
    if dims:
        source_coords = dataset.coordset
        coords = {}
        for dim in dims:
            target = source_coords.references.get(dim)
            if target in dims:
                coords[dim] = target
            else:
                coord = source_coords._resolved_axis_coord(dim)
                if coord is not None:
                    coords[dim] = coord.copy(keepname=True)
        if coords:
            result.set_coordset(**coords)
    return result


def integrate(
    dataset,
    bounds=None,
    *,
    dim=None,
    axis=None,
    method="trapezoid",
    edges="exact",
    noise_std=None,
    noise_bounds=None,
):
    """
    Integrate over physical bounds while retaining the other dimensions.

    Parameters
    ----------
    dataset : NDDataset
        Nonempty real dataset. Integrated dimensions require finite, strictly
        monotone numerical coordinates. Units of the signal and integrated
        coordinates must be multiplicative.
    bounds : mapping or pair, optional
        Map each dimension to integrate to its two physical endpoints. For a
        single dimension selected by `dim` or `axis`, pass a pair or omit the
        bounds to use the whole coordinate extent. Endpoints may be in either
        order and must be distinct and inside the domain. Numbers are in the
        coordinate's units and compatible scalar Pint quantities are converted.
    dim, axis : str or int, optional
        Equivalent selectors for a single dimension, accepting a name or
        positional index, including negative indices. Use at most one
        selector. A bounds mapping selects dimensions by its keys.
    method : str, optional
        Quadrature rule. This operation supports ``"trapezoid"``.
    edges : str, optional
        Endpoint treatment. This operation supports ``"exact"``, using
        interpolation on the native grid. Simpson with exact edges has no
        defined rule here and raises an error.
    noise_std : float or Quantity, optional
        Common nonnegative sample standard deviation in the signal units.
        Mutually exclusive with `noise_bounds`.
    noise_bounds : mapping or pair, optional
        Physical background box over the integrated dimensions. Its native
        samples must be disjoint from the signal's quadrature support. Use a
        mapping, or a pair when integrating a single dimension. For each
        output position the noise is the sample standard deviation (ddof=1)
        of at least two unmasked finite background samples.

    Returns
    -------
    IntegrationResult
        Integrals, optional standard uncertainty, and per-output validity.
        The unit is the signal unit multiplied by the integrated coordinate
        units. Retained dimensions and their coordinates stay in input order.

    Notes
    -----
    The integral uses the piecewise multilinear interpolant on the active
    native coordinates, with each axis oriented in the increasing physical
    direction. A sample just outside the bounds can contribute when it is
    needed to interpolate a boundary. A masked or non-finite sample in this
    support invalidates only the corresponding output position.

    Uncertainty assumes additive, uncorrelated samples with constant variance
    within each integration. It uses the weights on the original samples,
    including the contributions to interpolated boundaries. Insufficient
    background can leave a valid integral with unavailable uncertainty.

    For integrations over selected measured points, slice the dataset and
    use `trapezoid` or `simpson`. Use `integrate_regions` for several
    full-dimensional boxes.

    See Also
    --------
    integrate_region : Integrate a full-dimensional box as a scalar result.
    integrate_regions : Integrate several full-dimensional boxes.

    Examples
    --------
    >>> import spectrochempy as scp
    >>> spectra = scp.NDDataset(
    ...     [[0, 1, 3], [0, 2, 6]],
    ...     coordset=[scp.Coord([0.004, 0.004], units="torr"), scp.Coord([0, 1, 3])],
    ... )
    >>> areas = spectra.integrate(bounds={"x": (0.5, 2)})
    >>> areas.value.data.tolist()
    [1.875, 3.75]
    """
    if method == "simpson" and edges == "exact":
        raise ValueError("Simpson integration with exact edges is undefined")
    if method != "trapezoid" or edges != "exact":
        raise ValueError("integrate supports method='trapezoid' with edges='exact'")
    if noise_std is not None and noise_bounds is not None:
        raise ValueError("Specify at most one of noise_std and noise_bounds")

    data = np.asarray(dataset.data)
    if not dataset.ndim or not data.size or data.dtype.kind not in "iuf":
        raise ValueError("Integration requires a nonempty real dataset")
    selected = _selected_dims(dataset, bounds, dim, axis)
    retained = [name for name in dataset.dims if name not in selected]
    unit = dataset.units
    _check_linear_unit(unit)
    axes = {}
    for name in sorted(selected):
        axes[name] = _integration_axis(
            dataset, name, data.shape[dataset.dims.index(name)]
        )
        coord_unit = axes[name][2].units
        if coord_unit is not None:
            unit = coord_unit if unit is None else unit * coord_unit
    if bounds is None:
        coord = next(iter(axes.values()))[2]
        bounds = (coord._data[0], coord._data[-1])
    limits, bounds_record = _resolve_bounds(
        _bounds_mapping(bounds, axes), axes, "bounds", allow_reversed=True
    )

    permutation = [dataset.dims.index(name) for name in (*axes, *retained)]
    mask = np.broadcast_to(dataset.mask, data.shape).transpose(permutation)
    data = data.transpose(permutation)
    reduced_axes = tuple(range(len(axes)))
    shape = data.shape[len(axes) :]

    sigma, noise_record = None, {}
    status = np.full(shape, "not_requested", dtype="<U23")
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        support, vectors, numeric_support = _quadrature(axes, limits)
        selection = np.ix_(*support)
        signal = data[selection]
        invalid = np.count_nonzero(
            mask[selection] | ~np.isfinite(signal), axis=reduced_axes
        )
        values = np.full(shape, np.nan)
        reason = np.full(shape, None, dtype=object)
        if numeric_support:
            values = _contract(np.where(invalid == 0, signal, 0), vectors).astype(float)
        reason[~np.isfinite(values)] = "numeric_range"
        reason[invalid > 0] = "incomplete_support"
        valid = np.isfinite(values) & (invalid == 0)
        values = np.where(valid, values, np.nan)

        if noise_std is not None:
            scalar, requested = _magnitude(noise_std, dataset.units, "noise_std")
            if scalar < 0:
                raise ValueError("noise_std must be nonnegative")
            sigma = np.full(shape, scalar, dtype=np.longdouble)
            noise_record = {"requested": requested, "sigma": _record_number(scalar)}
        elif noise_bounds is not None:
            background_limits, record = _resolve_bounds(
                _bounds_mapping(noise_bounds, axes),
                axes,
                "noise_bounds",
                allow_reversed=True,
            )
            background = np.ix_(*_background_indices(axes, background_limits, support))
            sigma, counts = _background_noise(data[background], mask[background], shape)
            noise_record = {
                "bounds": record,
                "valid_samples_range": [int(counts.min()), int(counts.max())],
                "ddof": 1,
            }

        errors = None
        if sigma is not None:
            propagated = sigma
            for vector in vectors:
                propagated = propagated * np.hypot.reduce(vector)
            errors = propagated.astype(float)
            status[...] = np.where(np.isfinite(errors), "available", "numeric_range")
            if noise_bounds is not None:
                status[counts < 2] = "insufficient_background"
            status[~valid] = reason[~valid]
            errors = np.where(status == "available", errors, np.nan)
            noise_record.update(
                model="uncorrelated",
                unit=str(dataset.units) if dataset.units is not None else None,
            )

    history = (
        *dataset.history_entries,
        _history_entry(
            operation="integrate",
            parameters={
                "method": _METHOD,
                "edges": edges,
                "grid": "native",
                "orientation": "increasing",
                "dims": selected,
                "retained_dims": retained,
                "coordinates": {
                    name: coord.name for name, (_, _, coord) in axes.items()
                },
                "bounds": bounds_record,
                "contributing_samples_per_integral": prod(map(len, support)),
                "invalid_samples": int(invalid.sum()),
                "invalid_integrals": int(np.count_nonzero(~valid)),
                "unit": str(unit) if unit is not None else None,
                "noise": noise_record,
                "uncertainty_status_counts": {
                    str(key): int(count)
                    for key, count in zip(
                        *np.unique(status, return_counts=True), strict=True
                    )
                },
            },
            message="Integrated selected physical dimensions",
        ),
    )
    value = _reduced_dataset(
        dataset, values, ~valid, retained, unit, "area", list(history)
    )
    uncertainty = (
        None
        if errors is None
        else _reduced_dataset(
            dataset,
            errors,
            status != "available",
            retained,
            unit,
            "standard uncertainty of area",
            list(history),
        )
    )
    return IntegrationResult(
        value, uncertainty, valid, reason, status, _history=history
    )
