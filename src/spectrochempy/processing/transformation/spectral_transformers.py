# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Clonable, spectrum-local preprocessing steps for predictive pipelines."""

from numbers import Integral
from numbers import Real

import numpy as np
import scipy.signal
from traitlets import TraitError

from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.processing.filter.filter import Filter
from spectrochempy.processing.filter.filter import _detect_uniform_spacing
from spectrochempy.processing.filter.filter import savgol
from spectrochempy.processing.transformation.preprocessing_transformers import (
    BasePreprocessor,
)
from spectrochempy.utils.exceptions import SpectroChemPyError

__all__ = ["SpectralWindowTransformer", "SavGolTransformer"]


class _SpectralPreprocessor(BasePreprocessor):
    """Share feature-grid checks without learning population statistics."""

    _learned_attributes = ("_spectral_grid_",)

    def _spectral_input(self, dataset):
        if not isinstance(dataset, NDDataset):
            raise TypeError("Spectral transformers require an NDDataset.")
        if not isinstance(self.dim, str) or self.dim == "y":
            raise ValueError("dim must name a spectral dimension other than 'y'.")
        if self.dim not in dataset.dims:
            raise ValueError(f"Spectral dimension '{self.dim}' is missing.")
        axis = dataset.dims.index(self.dim)
        coord = dataset.coord(self.dim)
        # Coord.data rounds for display; grid validation needs stored precision.
        values = None if coord is None else coord._data
        if (
            values is None
            or np.ndim(values) != 1
            or len(values) != dataset.shape[axis]
            or not np.issubdtype(np.asarray(values).dtype, np.number)
            or not np.isfinite(values).all()
            or len(values) == 0
        ):
            raise ValueError("A finite real spectral coordinate is required.")
        differences = np.diff(values)
        if len(values) > 1 and not (np.all(differences > 0) or np.all(differences < 0)):
            raise ValueError("The spectral coordinate must be strictly monotonic.")
        return axis, coord

    def _record_grid(self, coord):
        self._spectral_grid_ = (np.array(coord._data, copy=True), coord.units)

    def _check_grid(self, dataset):
        axis, coord = self._spectral_input(dataset)
        values, units = self._spectral_grid_
        if coord.units != units or not np.array_equal(coord._data, values):
            raise SpectroChemPyError(
                "Spectral coordinates and units must match the fitted grid."
            )
        return axis

    def _inverse_transform(self, dataset):
        raise NotImplementedError("Spectral preprocessing has no inverse transform.")

    def _learns_from_data(self, dataset, sample_dim):
        return self.dim == str(sample_dim)

    def _fit_array(self, data, axis):
        pass


class SpectralWindowTransformer(_SpectralPreprocessor):
    """
    Select a contiguous spectral region using coordinate bounds.

    Parameters
    ----------
    start, stop : float or None, optional
        Bounds in the spectral coordinate's current units. Both bounds are
        inclusive and use the dataset's nearest-coordinate slicing convention.
        Integers are also interpreted as coordinate values, never positions.
        None leaves the corresponding end open. Ascending and descending
        coordinates follow the same slicing rules as ``NDDataset``.
        Windows wholly outside the coordinate range are rejected.
    dim : str, optional, default: "x"
        Named spectral dimension. The observation dimension ``"y"`` is rejected.

    Notes
    -----
    Fit records the input feature grid, without learning population statistics.
    Transform requires the same coordinate values and units, while observation
    counts and coordinates may change. The input is never modified. Selection
    preserves units, masks, metadata and the dataset's normal slicing history.

    Examples
    --------
    >>> region = scp.SpectralWindowTransformer(1500.0, 2000.0)
    >>> region.fit(X_cal)  # doctest: +SKIP
    >>> X_test_region = region.transform(X_test)  # doctest: +SKIP
    """

    def __init__(self, start=None, stop=None, dim="x"):
        super().__init__(dim=dim)
        self.start = start
        self.stop = stop

    def _select(self, dataset, axis):
        bounds = [
            None if bound is None else float(bound) for bound in (self.start, self.stop)
        ]
        selector = [slice(None)] * dataset.ndim
        selector[axis] = slice(*bounds)
        selected = dataset[tuple(selector)]
        if selected is None or selected.shape[axis] == 0:
            raise ValueError("The spectral window is empty.")
        return selected

    def _fit(self, dataset):
        for bound in (self.start, self.stop):
            if bound is not None and (
                isinstance(bound, (bool, np.bool_))
                or not isinstance(bound, Real)
                or not np.isfinite(bound)
            ):
                raise ValueError("Window bounds must be finite real numbers or None.")
        axis, coord = self._spectral_input(dataset)
        # Reject a wholly out-of-range request instead of snapping it to an edge.
        first, last = coord._data[0], coord._data[-1]
        low, high = sorted((first, last))
        ascending = first <= last
        if self.start is None:
            outside = self.stop is not None and (
                self.stop < low if ascending else self.stop > high
            )
        elif self.stop is None:
            outside = self.start > high if ascending else self.start < low
        else:
            outside = (
                min(self.start, self.stop) > high or max(self.start, self.stop) < low
            )
        if outside:
            raise ValueError("The spectral window does not overlap the coordinate.")
        self._select(dataset, axis)
        self._record_grid(coord)

    def _transform(self, dataset):
        return self._select(dataset, self._check_grid(dataset))

    def _prepare_array(self, dataset, axis):
        if axis != 1:
            return None
        try:
            self._fit(dataset)
            dataset_axis = dataset.dims.index(self.dim)
            selected = self._select(dataset, dataset_axis)
        except Exception:
            return None
        size = dataset.shape[dataset_axis]
        other = "x" if self.dim == "y" else "y"
        positions = NDDataset(
            np.arange(size, dtype=float)[np.newaxis], dims=[other, self.dim]
        )
        positions.set_coordset(
            {other: Coord([0.0]), self.dim: dataset.coord(self.dim).copy()}
        )
        kept = self._select(positions, 1).data[0].astype(int)
        if not np.array_equal(kept, np.arange(kept[0], kept[0] + kept.size)):
            return None
        self._array_window_ = slice(int(kept[0]), int(kept[0]) + kept.size)
        return selected

    def _transform_array(self, data, axis):
        return data[:, self._array_window_]


class SavGolTransformer(_SpectralPreprocessor):
    """
    Apply Savitzky–Golay smoothing or derivatives independently per spectrum.

    Parameters
    ----------
    size : int, optional, default: 5
        Positive odd window length, no greater than the spectral axis length.
    order : int, optional, default: 2
        Nonnegative polynomial order, strictly less than size.
    deriv : int, optional, default: 0
        Derivative order between zero and order. Zero smooths the signal.
    dim : str, optional, default: "x"
        Named spectral dimension, excluding the observation dimension ``"y"``.
    delta : float or None, optional
        Signed sample spacing. None uses the existing ``savgol`` coordinate
        spacing detection and warning/fallback policy.
    mode : str, optional, default: "interp"
        Edge handling: interp, mirror, constant, nearest or wrap.
    cval : float, optional, default: 0.0
        Padding value for constant mode.
    mask_policy : str, optional, default: "default"
        Existing ``savgol`` mask policy: default removes masked rows/columns
        before processing; split processes contiguous unmasked segments.
    polynomial_order : int or None, optional, default: None
        Polynomial order, strictly less than size. Overrides ``order`` when
        non-None.
    derivative_order : int or None, optional, default: None
        Derivative order. Overrides ``deriv`` when non-None. Zero smooths
        the signal.

    Notes
    -----
    The historical ``order`` and ``deriv`` arguments still undergo integer
    validation when overridden. Window and derivative constraints apply to
    the effective orders.

    Fit validates configuration and records the feature grid. It learns no
    population statistics. Transform applies the public ``savgol`` operation
    to the incoming spectra, retaining its numerical, signed-spacing, units,
    mask and history behavior. Coordinates and units must match the fitted
    feature grid exactly. Mask-dependent window lengths are checked by the
    underlying operation at transform time. There is no inverse transform.
    With the default mask policy, unmasked spectra must share the same feature
    mask; use split for masks that vary between spectra.

    Examples
    --------
    >>> derivative = scp.SavGolTransformer(
    ...     size=11, polynomial_order=2, derivative_order=1
    ... )
    >>> derivative.fit(X_cal)  # doctest: +SKIP
    >>> X_test_derivative = derivative.transform(X_test)  # doctest: +SKIP
    """

    def __init__(
        self,
        size=5,
        order=2,
        deriv=0,
        dim="x",
        delta=None,
        mode="interp",
        cval=0.0,
        mask_policy="default",
        *,
        polynomial_order=None,
        derivative_order=None,
    ):
        super().__init__(dim=dim)
        self.size = size
        self.order = order
        self.deriv = deriv
        self.delta = delta
        self.mode = mode
        self.cval = cval
        self.mask_policy = mask_policy
        self.polynomial_order = polynomial_order
        self.derivative_order = derivative_order

    # Older serialized transformers fall back to the legacy parameters.
    polynomial_order = None
    derivative_order = None

    @property
    def _savgol_order(self):
        return self.order if self.polynomial_order is None else self.polynomial_order

    @property
    def _savgol_deriv(self):
        return self.deriv if self.derivative_order is None else self.derivative_order

    def _fit(self, dataset):
        order_name = "order" if self.polynomial_order is None else "polynomial_order"
        deriv_name = "deriv" if self.derivative_order is None else "derivative_order"
        # Keep the same integer validation as Filter for overridden arguments.
        for alias, trait, value in (
            (self.polynomial_order, Filter.order, self.order),
            (self.derivative_order, Filter.deriv, self.deriv),
        ):
            if alias is not None:
                try:
                    trait.validate(None, value)
                except TraitError as exc:
                    raise ValueError(f"{trait.name} must be an integer.") from exc

        order, deriv = self._savgol_order, self._savgol_deriv
        for name, value in (
            ("size", self.size),
            (order_name, order),
            (deriv_name, deriv),
        ):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer.")
        if self.size <= 0 or self.size % 2 == 0:
            raise ValueError("size must be a positive odd integer.")
        if not 0 <= order < self.size:
            raise ValueError(f"{order_name} must be nonnegative and less than size.")
        if not 0 <= deriv <= order:
            raise ValueError(f"{deriv_name} must lie between zero and {order_name}.")
        for name, value in (("delta", self.delta), ("cval", self.cval)):
            if name == "delta" and value is None:
                continue
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or (name == "delta" and value == 0)
            ):
                suffix = " other than zero." if name == "delta" else "."
                raise ValueError(f"{name} must be a finite real number{suffix}")
        if self.mode not in ("interp", "mirror", "constant", "nearest", "wrap"):
            raise ValueError("Unsupported Savitzky–Golay edge mode.")
        if self.mask_policy not in ("default", "split"):
            raise ValueError("mask_policy must be 'default' or 'split'.")
        axis, coord = self._spectral_input(dataset)
        if dataset.shape[axis] < self.size:
            raise ValueError("The spectral dimension is shorter than size.")
        self._record_grid(coord)

    def _transform(self, dataset):
        axis = self._check_grid(dataset)
        if self.mask_policy == "default" and np.any(dataset.mask):
            masks = np.moveaxis(dataset.mask, axis, -1).reshape(-1, dataset.shape[axis])
            masks = masks[~masks.all(axis=1)]
            if len(masks) and not np.all(masks == masks[0]):
                raise ValueError(
                    "Observation-varying masks require mask_policy='split'."
                )
        return savgol(
            dataset,
            size=self.size,
            order=self._savgol_order,
            deriv=self._savgol_deriv,
            dim=self.dim,
            delta=self.delta,
            mode=self.mode,
            cval=self.cval,
            mask_policy=self.mask_policy,
        )

    def _learns_from_data(self, dataset, sample_dim):
        # Interpolated edges are fitted jointly for all spectra by one
        # least-squares solve, whose rounding depends on the other spectra.
        return self.mode == "interp" or super()._learns_from_data(dataset, sample_dim)

    def _prepare_array(self, dataset, axis):
        if axis != 1 or (self.mode == "interp" and self.mask_policy == "split"):
            return None
        try:
            self._fit(dataset)
            Filter(
                method="savgol",
                size=self.size,
                order=self._savgol_order,
                deriv=self._savgol_deriv,
                delta=self.delta,
                mode=self.mode,
                cval=self.cval,
                mask_policy=self.mask_policy,
            )
        except Exception:
            return None
        if self.delta is not None:
            self._array_delta_ = self.delta
        elif not self._savgol_deriv:
            self._array_delta_ = 1.0
        else:
            delta, _ = _detect_uniform_spacing(dataset, dataset.dims.index(self.dim))
            if delta is None:
                return None
            self._array_delta_ = delta
        self._array_dimension_ = dataset.get_axis(self.dim, negative_axis=True)[1]
        return dataset

    def _transform_array(self, data, axis):
        if self.mask_policy == "split":
            return self._transform_rows(data)
        return scipy.signal.savgol_filter(
            data,
            self.size,
            self._savgol_order,
            axis=axis,
            deriv=self._savgol_deriv,
            delta=self._array_delta_,
            mode=self.mode,
            cval=self.cval,
        )

    def _transform_rows(self, data):
        output = np.empty_like(data)
        size = data.shape[1]
        for row in range(data.shape[0]):
            try:
                if not np.isfinite(data[row]).all():
                    raise ValueError("requires finite data")
                output[row] = scipy.signal.savgol_filter(
                    data[row],
                    self.size,
                    self._savgol_order,
                    axis=-1,
                    deriv=self._savgol_deriv,
                    delta=self._array_delta_,
                    mode=self.mode,
                    cval=self.cval,
                )
            except ValueError as exc:
                raise ValueError(
                    f"savgol filter on dimension {self._array_dimension_!r}, "
                    f"spectrum {(row,)}, segment [0:{size}): {exc}"
                ) from exc
        return output
