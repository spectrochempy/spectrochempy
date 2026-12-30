# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
__all__ = ["fft", "ifft", "rfft", "irfft", "mc", "ps", "ht"]

__dataset_methods__ = __all__

FFT_PREVALIDATION_API = 1

from operator import index

import numpy as np
from scipy.signal import hilbert

from spectrochempy.application.application import error_
from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.coordset import CoordSet
from spectrochempy.core.units import ur
from spectrochempy.processing.fft.zero_filling import _extended_coord_values
from spectrochempy.processing.fft.zero_filling import _validate_target_size
from spectrochempy.processing.fft.zero_filling import zf_size
from spectrochempy.utils.decorators import _units_agnostic_method
from spectrochempy.utils.exceptions import SpectroChemPyError


# ======================================================================================
# Private methods
# ======================================================================================
def _fft(data):
    return np.fft.fftshift(np.fft.fft(data), -1)


def _ifft(data, size=None):
    return np.fft.ifft(np.fft.ifftshift(data, -1), n=size)


def _qf_fft(data):
    # FFT transform according to QF encoding
    return np.fft.fftshift(np.fft.fft(np.conjugate(data)), -1)


def _single_interferogram_fft(data):
    """Apply the historical Mertz transform to one interferogram."""

    def _get_zpd(data, mode="max"):
        if mode == "max":
            return np.argmax(data, -1).item()
        if mode == "abs":
            return int(np.argmax(np.abs(data), -1).item())
        return None

    zpd = _get_zpd(data, mode="abs")
    size = data.shape[-1]

    # Compute Mertz phase correction
    w = np.arange(0, zpd) / zpd
    ma = np.concatenate((w, w[::-1]))
    dma = np.zeros_like(data)
    dma[..., 0 : 2 * zpd] = data[..., 0 : 2 * zpd] * ma[0 : 2 * zpd]
    dma = np.roll(dma, -zpd)
    dma[0] = dma[0] / 2.0
    dma[-1] = dma[-1] / 2.0
    dma = np.fft.rfft(dma)[..., 0 : size // 2]
    phase = np.arctan(dma.imag / dma.real)

    # Make final phase corrected spectrum
    w = np.arange(0, 2 * zpd) / (2 * zpd)

    mapod = np.ones_like(data)
    mapod[..., 0 : 2 * zpd] = w
    data = np.roll(data * mapod, int(-zpd))
    data = np.fft.rfft(data)[..., 0 : size // 2] * np.exp(-1j * phase)

    # The imaginary part can be now discarder
    return data.real[..., ::-1] / 2.0


def _interferogram_fft(data):
    """Apply the Mertz transform independently to each interferogram."""
    data = np.asarray(data)
    trace_count = int(np.prod(data.shape[:-1])) if data.ndim > 1 else 1

    # Preserve the exact historical numerical path for strict 1D inputs and
    # singleton leading geometry.
    if trace_count == 1:
        return _single_interferogram_fft(data)

    size = data.shape[-1]
    traces = data.reshape(trace_count, size)
    transformed = np.stack(
        [_single_interferogram_fft(trace[np.newaxis, :])[0] for trace in traces]
    )
    return transformed.reshape(*data.shape[:-1], transformed.shape[-1])


def _has_calibrated_interferogram_axis(coord):
    """Return whether *coord* can define an interferogram spectral scale."""
    if coord.units is None:
        return False
    if coord.units.dimensionality == "[time]":
        return True
    return coord.units.dimensionality == "[length]" and "laser_frequency" in coord.meta


def _reciprocal_grid_step(size, spacing, units):
    # Apply the unit scale before taking the reciprocal of the magnitude.
    # The result can be finite even when an intermediate in either unit overflows.
    scale = ur.Quantity(1.0, spacing.units**-1).to(units).magnitude
    return np.divide(scale / size, spacing.magnitude)


def _fft_grid_step(coordinate):
    """Get the unrounded step of a linear axis from its stored endpoints."""
    first = coordinate._data[0].item()
    last = coordinate._data[-1].item()
    span = last - first
    intervals = coordinate.size - 1
    if coordinate.dtype.kind in "iu":
        return span // intervals
    if np.isfinite(span):
        return span / intervals
    # A finite step can span more than float64 can represent.
    return last / intervals - first / intervals


def _fft_time_sampling(coordinate, size):
    """Get the source time step and origin before extending the axis."""
    step = _fft_grid_step(coordinate)
    source = {
        "origin": coordinate._data[0].item(),
        "end": coordinate._data[-1].item(),
        "size": coordinate.size,
        "fft_size": size,
        "step": step,
        "units": str(coordinate.units),
        "title": coordinate.title,
    }
    if isinstance(step, np.longdouble):
        # Native files cannot encode extended-precision NumPy scalars in
        # metadata. Decimal strings preserve their precision on reload.
        for key in ("origin", "end", "step"):
            source[key] = str(source[key])
    return step * coordinate.units, source


def _ifft_time_coordinate(frequency, size):
    """Reconstruct a time grid from a physical frequency coordinate."""
    source = frequency.meta.get("fft_source")
    if source is None:
        units, origin, title = "us", 0.0, "time"
    else:
        if isinstance(source["step"], str):
            source = dict(source)
            for key in ("origin", "end", "step"):
                source[key] = np.longdouble(source[key])
        units, origin, title = source["units"], source["origin"], source["title"]
    if size == 1:
        return Coord([origin], units=units, title=title, rounding=False, sigdigits=15)

    if source is not None and frequency.size > 1:
        spacing = _fft_grid_step(frequency) * frequency.units
    else:
        spacing = abs(frequency.spacing) if source is None else frequency.spacing

    tolerance = 8 * np.finfo(float).eps
    end = None
    if source is not None and size == source["size"]:
        original_spacing = source["step"] * ur.Unit(units)
        expected = _reciprocal_grid_step(size, original_spacing, frequency.units)
        if np.isfinite(expected) and np.isclose(
            spacing.magnitude, expected, rtol=tolerance, atol=0
        ):
            # Reuse the endpoint when the inverse has the original sampling.
            # Another reciprocal and multiplication could round it past a limit.
            end = source["end"]

    # Use the requested inverse size with the current frequency-bin spacing.
    with np.errstate(over="ignore"):
        step = (
            source["step"]
            if end is not None
            else _reciprocal_grid_step(size, spacing, units)
        )
    if source is not None and isinstance(source["step"], int) and np.isfinite(step):
        recorded_step, remainder = divmod(source["step"] * source["fft_size"], size)
        # An integer time grid can have an origin too large for adjacent
        # samples to be represented in float64. Prefer the exact recorded
        # step when compatible, including after resizing the inverse.
        integer_step = round(float(step))
        if remainder == 0 and np.isclose(
            float(step), float(recorded_step), rtol=tolerance, atol=0
        ):
            integer_step = recorded_step
        if integer_step and np.isclose(
            float(step), float(integer_step), rtol=tolerance, atol=0
        ):
            end = origin + (size - 1) * integer_step
            lo, hi = sorted((origin, end))
            dtype = np.uint64 if lo >= 0 and hi > np.iinfo(np.int64).max else np.int64
            limits = np.iinfo(dtype)
            if limits.min <= lo <= hi <= limits.max:
                values = np.fromiter(
                    (origin + i * integer_step for i in range(size)),
                    dtype=dtype,
                    count=size,
                )
                return Coord(
                    values, units=units, title=title, rounding=False, dtype=dtype
                )

    with np.errstate(over="ignore"):
        span = (size - 1) * step if end is None else end - origin
    # The endpoints may be representable even when their difference overflows.
    # In that case build the grid at half scale before rescaling.
    scale = 1.0 if np.isfinite(span) else 2.0
    start = origin / scale
    if end is not None:
        stop = end / scale
    elif scale == 1.0:
        stop = start + span
    else:
        # The step itself can overflow before scaling on a short output axis.
        stop = start + (size - 1) * _reciprocal_grid_step(2 * size, spacing, units)
    time = Coord.linspace(
        start,
        stop,
        size,
        units=units,
        title=title,
        rounding=False,
        sigdigits=15,
    )
    if scale != 1.0:
        time *= scale
    if source is not None:
        values = time.data
        if (
            values[0].item() != origin
            or not np.all(np.isfinite(values))
            or np.any(values[1:] == values[:-1])
        ):
            raise ValueError(
                "The inverse FFT time grid cannot be represented in the original units."
            )
    return time


# ======================================================================================
# Public methods
# ======================================================================================
def _real_fft_axis(dataset, dim):
    if dataset.ndim == 0 or dataset.is_masked or not np.isfinite(dataset.data).all():
        raise ValueError("Real FFT requires finite, unmasked data.")
    axis, dim = dataset.get_axis(dim, allow_multiple=False)
    if dataset.shape[axis] < 2:
        raise ValueError("Real FFT requires at least two points on the selected axis.")
    coords = dataset.coordset
    coordinate = coords._resolved_axis_coord(dim) if coords is not None else None
    if coordinate is None or coordinate.default is None or coordinate.default.is_empty:
        coordinate = Coord(np.arange(dataset.shape[axis]), title="sample")
    else:
        coordinate = coordinate.default

    values = coordinate._data
    if (
        values is None
        or values.dtype.kind not in "fiu"
        or not np.isfinite(values).all()
    ):
        raise ValueError("Real FFT requires a finite numeric coordinate.")
    if coordinate.meta.get("split_irregular_sampling", False):
        raise ValueError(
            "Within-block samples are not uniformly spaced. Supply an explicit regular coordinate to use a uniform approximation."
        )
    with np.errstate(over="ignore"):
        samples = values.astype(object if values.dtype.kind in "iu" else float)
        steps = np.diff(samples).astype(float, copy=False)
    if (
        not np.isfinite(steps).all()
        or steps[0] <= 0
        or not np.allclose(steps, steps[0], rtol=1e-6, atol=0.0)
    ):
        raise ValueError("Real FFT requires a uniformly spaced increasing coordinate.")
    return axis, dim, coordinate, float(steps[0])


def _real_fft_result(dataset, dim, data, coordinate, operation, **parameters):
    result = dataset.copy()
    result._data = data
    coords = dataset.coordset
    result_coords = {dim: coordinate}
    for other in dataset.dims:
        if other == dim:
            continue
        target = coords.references.get(other) if coords is not None else None
        if target in dataset.dims and target != dim:
            result_coords[other] = target
        else:
            original = (
                coords._resolved_axis_coord(other) if coords is not None else None
            )
            result_coords[other] = original.copy() if original is not None else Coord()
    references = {
        key: value for key, value in result_coords.items() if isinstance(value, str)
    }
    dims = [key for key in result_coords if key not in references]
    result._coordset = CoordSet(
        *(result_coords[key] for key in dims), dims=dims, **references
    )
    result._append_history_entry(
        operation=operation,
        parameters={"dim": dim, **parameters},
        message=f"Applied {operation.upper()} on dimension {dim}",
    )
    return result


def rfft(dataset, *, dim=None, norm="backward"):
    """
    Compute the one-sided discrete Fourier transform along a dataset dimension.

    The selected axis must have at least two uniformly spaced, increasing
    samples. An axis without coordinates uses unit sample spacing. The
    first sample defines the phase origin. The output coordinate uses the
    inverse of the sample coordinate unit. The other axes are preserved.
    After a split reshape, the original within-block sampling is checked
    even if the mean coordinate is regular. To use a uniform approximation,
    assign a regular coordinate explicitly before transforming.

    Parameters
    ----------
    dataset : NDDataset
        Real, finite, unmasked samples.
    dim : str or int, optional
        Axis to transform. Defaults to the last dimension.
    norm : {"backward", "forward", "ortho"}, optional
        NumPy FFT normalization. With "forward", divide by the sample count.

    Returns
    -------
    NDDataset
        Complex coefficients from DC up to the highest nonnegative frequency.
    """
    if dataset.is_empty or dataset.data.dtype.kind not in "fiub":
        raise ValueError("rfft requires nonempty real input.")
    axis, dim, source, step = _real_fft_axis(dataset, dim)
    size = dataset.shape[axis]
    with np.errstate(over="ignore", invalid="ignore"):
        data = np.fft.rfft(dataset.data, axis=axis, norm=norm)
        frequencies = np.fft.rfftfreq(size) / step
    if not np.isfinite(data).all():
        raise ValueError("The Fourier coefficients cannot be represented.")
    if not np.isfinite(frequencies).all() or not np.all(np.diff(frequencies) > 0):
        raise ValueError(
            "The frequency grid cannot be represented in the coordinate units."
        )
    frequency = Coord(
        frequencies,
        title=f"frequency of {source.title}",
        units=None if source.units is None else source.units**-1,
        rounding=False,
        sigdigits=15,
    )
    frequency.meta["rfft_source"] = {
        "size": int(size),
        "origin": float(source._data[0]),
        "units": None if source.units is None else str(source.units),
        "title": source.title,
        "norm": norm,
    }
    return _real_fft_result(dataset, dim, data, frequency, "rfft", norm=norm)


def irfft(dataset, *, dim=None, n=None, norm=None):
    """
    Invert a one-sided real Fourier transform along a dataset dimension.

    Parameters
    ----------
    dataset : NDDataset
        Finite, unmasked coefficients on an increasing frequency grid from DC.
    dim : str or int, optional
        Axis to invert. Defaults to the last dimension.
    n : int, optional
        Output length. Uses the original length recorded by rfft when
        available, otherwise assumes an even length. For externally supplied
        coefficients from an odd-length signal, give the original length.
    norm : {"backward", "forward", "ortho"}, optional
        Uses the normalization recorded by rfft, or "backward" if absent.

    Returns
    -------
    NDDataset
        Reconstructed real samples with coordinates derived from the frequency
        spacing and the original origin, if recorded.
    """
    if dataset.is_empty or dataset.data.dtype.kind not in "cfiub":
        raise ValueError(
            "irfft requires nonempty real or complex Fourier coefficients."
        )
    axis, dim, frequency, step = _real_fft_axis(dataset, dim)
    if frequency._data[0] != 0:
        raise ValueError("irfft requires a frequency coordinate starting at zero.")
    source = frequency.meta.get("rfft_source", {})
    bins = dataset.shape[axis]
    if n is None:
        n = source.get("size", 2 * (bins - 1))
    if not isinstance(n, (int, np.integer)) or n < 2 or n // 2 + 1 != bins:
        raise ValueError(
            "n must be an original sample count compatible with the spectrum."
        )
    if norm is None:
        norm = source.get("norm", "backward")
    with np.errstate(over="ignore", invalid="ignore"):
        data = np.fft.irfft(dataset.data, n=n, axis=axis, norm=norm)
    if not np.isfinite(data).all():
        raise ValueError("The reconstructed samples cannot be represented.")
    units = None if frequency.units is None else frequency.units**-1
    origin = source.get("origin", 0.0)
    if source.get("units") is not None and units is not None:
        origin = ur.Quantity(origin, source["units"]).to(units).magnitude
    with np.errstate(over="ignore"):
        values = origin + (np.arange(n) / n) / step
    if not np.isfinite(values).all() or not np.all(np.diff(values) > 0):
        raise ValueError(
            "The sample grid cannot be represented in the coordinate units."
        )
    coordinate = Coord(
        values,
        title=source.get("title", "sample"),
        units=units,
        rounding=False,
        sigdigits=15,
    )
    return _real_fft_result(
        dataset, dim, data, coordinate, "irfft", n=int(n), norm=norm
    )


def ifft(dataset, size=None, **kwargs):
    """
    Apply a inverse fast fourier transform.

    For a multidimensional dataset, transform the last dimension by default.

    The data in the last dimension MUST be in frequency (or without dimension)
    or an error is raised.

    For a time axis transformed by the standard `fft`, the result uses the
    original time unit, origin and title. For a frequency axis without that
    information, the time coordinate starts at zero in microseconds.
    A requested size that cannot represent distinct samples at the recorded
    origin raises a `ValueError`.

    To make direct Fourier transform, i.e., from frequency to time domain, use the `fft` transform.

    Parameters
    ----------
    dataset : `NDDataset`
        The dataset on which to apply the fft transformation.
    size : int, optional
        Size of the transformed dataset dimension; the shorter alias is `si`.
        By default, the input size is used. If `size` is larger or smaller than
        the input, the unshifted frequency data are padded with zeros or
        truncated, respectively, before the inverse transform.
    **kwargs
        Optional keyword parameters (see Other Parameters).

    Returns
    -------
    out
        Transformed `NDDataset` .

    Other Parameters
    ----------------
    dim : str or int, optional, default='x'.
        Specify on which dimension to apply this method. If `dim` is specified as an integer it is equivalent
        to the usual `axis` numpy parameter.
    inplace : bool, optional, default=False.
        True if we make the transform inplace.  If False, the function return a new object

    See Also
    --------
    fft : Direct Fourier transform.

    """
    return fft(dataset, size=size, inv=True, **kwargs)


def fft(dataset, size=None, sizeff=None, inv=False, **kwargs):
    """
    Apply a complex fast Fourier transform.

    Apply apodization before this operation and phase correction with
    ``pk()`` afterwards when needed.

    For a multidimensional dataset, transform the last dimension by default.

    The data in the last dimension MUST be in time-domain (or without dimension)
    or an error is raised.

    To make reverse Fourier transform, i.e., from frequency to time domain, use the `ifft` transform
    (or equivalently, the `inv=True` parameters.

    Parameters
    ----------
    dataset : `NDDataset`
        The dataset on which to apply the fft transformation.
    size : int, optional
        Target length (alias `si`). A forward FFT requires at least the
        input length, which is the default. Slice the input explicitly for
        a shorter transform. Using `sizeff` or `tdeff` zeros the tail without
        shortening the input.
    sizeff : int, optional
        The number of effective data point to take into account for the transformation. By default it is equal to the
        data size, but may be smaller.
    inv : bool, optional, default=False
        If True, an inverse Fourier transform is performed. The `size`
        parameter controls its output size as described for `ifft`.
    **kwargs
        Optional keyword parameters (see Other Parameters).

    Returns
    -------
    out
        Transformed `NDDataset` .

    Other Parameters
    ----------------
    dim : str or int, optional, default='x'.
        Specify on which dimension to apply this method. If `dim` is specified as an integer it is equivalent
        to the usual `axis` numpy parameter.
    inplace : bool, optional, default=False.
        True if we make the transform inplace.  If False, the function return a new object
    tdeff : int, optional
        Alias of sizeff. If both sizeff and tdeff are passed, sizeff has the priority.

    See Also
    --------
    ifft : Inverse Fourier transform.

    """
    is_ir = dataset.meta.interferogram

    # On which axis do we want to apply transform (get axis from arguments)
    dim = kwargs.pop("dim", kwargs.pop("axis", -1))
    axis, dim = dataset.get_axis(dim, negative_axis=True)
    dim = str(dim)

    domain_state = getattr(dataset.meta, "isfreq", None)
    if domain_state is not None:
        meta_axis = dataset.dims.index(dim)
        if meta_axis < len(domain_state):
            is_frequency = domain_state[meta_axis]
            if is_frequency is not None and not inv and bool(is_frequency):
                raise SpectroChemPyError(
                    f"Cannot apply FFT on dimension {dim!r} because metadata "
                    "marks it as already in the frequency domain. Use ifft() "
                    "for a frequency-to-time transform, or choose a time-domain "
                    "dimension."
                )
            if is_frequency is not None and inv and not bool(is_frequency):
                raise SpectroChemPyError(
                    f"Cannot apply IFFT on dimension {dim!r} because metadata "
                    "marks it as still in the time domain. Use fft() for a "
                    "time-to-frequency transform, or choose a frequency-domain "
                    "dimension."
                )

    from spectrochempy.plugins import manager as manager_module  # noqa: PLC0415

    validate = manager_module.plugin_manager.registry.get_handler("fft.validate_input")
    if validate is not None:
        validate(dataset, dim=dim, inv=inv, size=size, sizeff=sizeff, **kwargs)

    if not inv:
        _validate_target_size(
            size if size is not None else kwargs.get("si"),
            dataset.shape[axis],
            dim,
            "FFT",
        )

    # Validate the original target coordinate before an in-place swap can
    # mutate the caller. Interferogram FFTs build a physical wavenumber axis,
    # so indices and dimensionless coordinates are insufficient; calibrated
    # time and optical path difference coordinates are both valid.
    target_coord = dataset.coordset[dim]
    if is_ir and not inv and not _has_calibrated_interferogram_axis(target_coord):
        raise SpectroChemPyError(
            "Fourier transforming an interferogram requires a calibrated "
            "time or optical path difference axis, from which a wavenumber "
            f"axis can be built. The interferogram axis here is "
            f"{target_coord.title!r} with units {target_coord.units}. Call "
            "Coord.set_laser_frequency() with the value of your instrument "
            "first, or convert the axis yourself. The dataset was left "
            "untouched."
        )

    # output dataset inplace or not
    inplace = kwargs.pop("inplace", False)
    if inplace and not inv:
        # Reject unrepresentable padding before swapping axes or clearing samples.
        pad_size = size if size is not None else kwargs.get("si")
        if (
            pad_size is not None
            and pad_size > target_coord.size
            and target_coord.linear
        ):
            time_coord = target_coord.copy()
            time_coord._use_time_axis = True
            _extended_coord_values(time_coord, int(pad_size))

    new = dataset.copy() if not inplace else dataset

    encoding = "undefined"
    if not inv and "encoding" in new.meta:
        encoding = new.meta.encoding[axis]

    # The last dimension is always the dimension on which we apply the fourier transform.
    # If needed, we swap the dimensions to be sure to be in this situation
    swapped = False
    if axis != -1:
        new._swapdims_without_history(axis, -1, inplace=True)
        swapped = True

    # Select the last coordinates
    x = new.coordset[dim]

    # Performs some dimensionality checking
    error = False
    if (
        not inv
        and not x.unitless
        and not x.dimensionless
        and x.units.dimensionality != "[time]"
        and not (is_ir and x.units.dimensionality == "[length]")
    ):
        error_(
            Exception,
            "fft apply only to dimensions with [time] dimensionality or dimensionless coords\n"
            "fft processing was thus cancelled",
        )
        error = True

    elif (
        inv
        and not x.unitless
        and x.units.dimensionality != "1/[time]"
        and not x.dimensionless
    ):
        error_(
            Exception,
            "ifft apply only to dimensions with [frequency] dimensionality or with ppm units "
            "or dimensionless coords.\n ifft processing was thus cancelled",
        )
        error = True

    # Should not be masked
    elif new.is_masked:
        error_(
            Exception,
            "current fft or ifft processing does not support masked data as input.\n processing was thus cancelled",
        )
        error = True

    # Coordinates should be uniformly spaced (linear coordinate)
    if not x.linear:
        error_(
            "fft or ifft processing only support linear coordinates.\n"
            "Processing was thus cancelled",
        )

        error = True

    is_ir_opd = (
        is_ir
        and not inv
        and x.units is not None
        and x.units.dimensionality == "[length]"
    )
    previous_use_time = getattr(x, "_use_time_axis", None)
    if previous_use_time is not None and not is_ir_opd:
        x._use_time_axis = True  # we need to have dimensionless or time units

    if not error:
        # OK we can proceed

        # if no size (or si) parameter then use the size of the data
        if size is None:
            size = kwargs.get("si", x.size)
        coord_size = index(size)

        if not inv:
            # do we have an effective td to apply
            tdeff = sizeff
            if tdeff is None:
                tdeff = kwargs.get("tdeff", x.size)

            if tdeff is None or tdeff < 5 or tdeff > size:
                tdeff = size

            # Eventually apply the effective size
            new[..., tdeff:] = 0.0

        # Determine whether the data are complex (or plugin-specific interleaved)
        # interleaved is in case of >2D data  ( # TODO: >D not yet implemented in ndcomplex.py
        iscomplex = new.is_complex
        if new.is_interleaved:
            iscomplex = True

        source = None
        if not inv:
            if (
                not is_ir
                and encoding == "undefined"
                and not x.unitless
                and not x.dimensionless
                and x.size > 1
            ):
                dw, source = _fft_time_sampling(x, coord_size)
            zf_size(new, size=size, inplace=True)
            if is_ir_opd:
                # zf_size currently normalizes interferogram coordinates to
                # time. Restore the explicitly calibrated OPD grid so the
                # reciprocal-length FFT scale uses its physical spacing.
                x._use_time_axis = False

        # Perform the fft
        if encoding != "undefined":
            try:
                from spectrochempy.plugins import (  # noqa: PLC0415
                    manager as manager_module,
                )

                handler = manager_module.plugin_manager.registry.get_handler(
                    "fft.encoding"
                )
            except Exception:  # noqa: BLE001
                handler = None
            if handler is None:
                raise NotImplementedError(
                    f"FFT encoding {encoding!r} requires a plugin. "
                    "Install the relevant plugin (e.g. spectrochempy-nmr)."
                )
            data = handler(new.data, encoding, original_axis=axis, **kwargs)

        elif iscomplex and inv:
            # We assume no special encoding for inverse complex fft transform
            data = _ifft(new.data, size=size)

        elif not iscomplex and not inv and is_ir:
            # transform interferogram
            data = _interferogram_fft(new.data)

        elif not iscomplex and inv:
            raise NotImplementedError("Inverse FFT for real dimension")

        else:
            data = _fft(new.data)

        # Determine the coordinate size for the output
        if not inv and is_ir:
            # interferogram FFT yields half the number of points
            coord_size //= 2

        # create new coordinates for the transformed data
        if not inv:
            # time to frequency
            if is_ir:
                kept_frequencies = np.fft.rfftfreq(size)[:coord_size][::-1]
                spectral_scale = (1.0 / abs(x.spacing)).to("cm^-1")
                newcoord = Coord(kept_frequencies * spectral_scale)
            else:
                physical_time = not x.unitless and not x.dimensionless
                if source is None:
                    dw = x.spacing
                with np.errstate(divide="ignore", over="ignore"):
                    if physical_time:
                        bin_width = _reciprocal_grid_step(coord_size, dw, "Hz") * ur.Hz
                    else:
                        bin_width = np.float64(1.0 / coord_size) / dw
                if np.isfinite(bin_width):
                    # Scaling integer indices keeps the DC bin exactly zero.
                    bins = Coord.arange(
                        -(coord_size // 2),
                        (coord_size + 1) // 2,
                        rounding=False,
                        sigdigits=15,
                    )
                    newcoord = bins * bin_width
                else:
                    # Keep the historical DC and warnings when the bin width
                    # cannot be scaled, for example on a zero or subnormal step.
                    frequencies = np.fft.fftshift(np.fft.fftfreq(coord_size)) / dw
                    if physical_time:
                        frequencies = frequencies.to("Hz")
                    newcoord = Coord(frequencies, rounding=False, sigdigits=15)
                if not physical_time:
                    newcoord.ito("Hz")
                if source is not None:
                    newcoord.meta["fft_source"] = source

            newcoord.show_datapoints = False
            newcoord.name = x.name
            new.title = "intensity"
            if is_ir:
                new._units = None
                newcoord.title = "wavenumbers"
            else:
                newcoord.title = "frequency"

        else:
            # frequency to time
            if x.units is not None and x.units.dimensionality == "1/[time]":
                try:
                    newcoord = _ifft_time_coordinate(x, coord_size)
                except ValueError:
                    if previous_use_time is not None:
                        x._use_time_axis = previous_use_time
                    if swapped:
                        new._swapdims_without_history(axis, -1, inplace=True)
                    raise
            else:
                # For ppm or dimensionless coordinates we cannot determine the
                # correct time step without extra context.  Use a placeholder
                # so that plugins (e.g. NMR) can replace the coordinate.
                values = x.data
                if values.dtype.kind in "iu":
                    sw = np.float64(abs(int(values[-1]) - int(values[0])))
                else:
                    sw = abs(values[-1] - values[0])
                deltat = (1.0 / sw) * ur.us
                newcoord = Coord.arange(coord_size) * deltat
                newcoord.title = "time"

            newcoord.name = x.name

        new._data = data
        new.mask = False
        new.coordset[dim] = newcoord

        # Allow plugins to post-process the result (e.g. NMR axis labels, ppm conversion)
        try:
            from spectrochempy.plugins import manager as manager_module  # noqa: PLC0415

            post_handler = manager_module.plugin_manager.registry.get_handler(
                "fft.postprocess_result"
            )
        except Exception:  # noqa: BLE001
            post_handler = None
        if post_handler is not None:
            new = post_handler(new, dim=dim, inv=inv, **kwargs)

        if getattr(new.meta, "isfreq", None) is not None:
            meta_dim_index = new.dims.index(dim) if isinstance(dim, str) else axis
            new.meta.isfreq[meta_dim_index] = not inv

        # update history
        s = "ifft" if inv else "fft"
        new.history = f"Applied {s.upper()} on dimension {dim}"

        if (new.is_complex or new.is_interleaved) and not inv:
            # Start explicit phasing from zero on the transformed axis.
            new.meta.readonly = False
            for name, value in (
                ("phased", True),
                ("phc0", 0 * ur.degree),
                ("phc1", 0 * ur.degree),
                ("exptc", 0),
                ("pivot", 0),
                ("physical_pivots", False),
            ):
                values = list(new.meta.get(name) or [0] * new.ndim)
                values[-1] = value
                new.meta[name] = values

            new.meta.readonly = True

    # restore original data order if it was swapped
    if swapped:
        new._swapdims_without_history(axis, -1, inplace=True)

    return new


ft = fft
ift = ifft


def _normalize_ht_parameters(kwargs, *, axis_size):
    """Resolve and validate Hilbert-transform parameters before data mutation."""
    parameters = dict(kwargs)
    n = parameters.get("N")
    if n is None:
        n = axis_size
    elif isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise TypeError("N must be None or a Python/NumPy integer, excluding booleans.")
    else:
        n = int(n)

    if n <= 0:
        raise ValueError("N must be a positive integer.")
    if n < axis_size:
        raise ValueError(
            "N must be greater than or equal to the selected dimension length "
            f"({axis_size})."
        )

    parameters["N"] = n
    return parameters


def _power_spectrum(data):
    if data.dtype.kind in "biufc":
        dtype = np.result_type(data.real.dtype, np.float64)
        return np.square(data.real, dtype=dtype) + np.square(data.imag, dtype=dtype)
    return data.real**2 + data.imag**2


# Modulus Calculation
@_units_agnostic_method(
    structured_history=True,
    history_description="modulus calculated",
)
def mc(dataset):
    """
    Modulus calculation.

    Calculates sqrt(real^2 + imag^2)
    """
    return np.sqrt(_power_spectrum(dataset))


@_units_agnostic_method(
    structured_history=True,
    history_description="power spectrum calculated",
)
def ps(dataset):
    """
    Power spectrum. Squared version.

    Calculated real^2+imag^2
    """
    return _power_spectrum(dataset)


@_units_agnostic_method(
    structured_history=True,
    history_description="Hilbert transform performed",
    parameter_preprocessor=_normalize_ht_parameters,
)
def ht(dataset, N=None):
    """
    Hilbert transform.

    Reconstruct imaginary data via hilbert transform.
    Copied from NMRGlue (BSD3 licence).

    Parameters
    ----------
    dataset : array-like
        Real or complex NMR data. The Hilbert transform is applied along the
        selected dimension, which is the last dimension by default.
    N : int or None, optional
        Number of Fourier components passed to the Hilbert transform. ``None``
        uses the selected dimension length. Values smaller than that length are
        not supported.

    Returns
    -------
    ndarray
        Complex NMR data reconstructed by the Hilbert transform.

    """
    source_size = dataset.shape[-1]
    fac = N / source_size
    transformed = hilbert(dataset.real, N, axis=-1)[..., :source_size] * fac
    sample = dataset.flat[0]
    output_dtype = (sample + sample * 1.0j).dtype
    z = np.asarray(transformed, dtype=output_dtype)

    # correct the real data as sometimes it changes
    z.real = dataset.real
    return z
