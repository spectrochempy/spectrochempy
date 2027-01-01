# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Module implementing the class `Coord`."""

__all__ = ["Coord"]

import textwrap

import numpy as np
import traitlets as tr

from spectrochempy.core.dataset.arraymixins.ndmath import NDMath
from spectrochempy.core.dataset.arraymixins.ndmath import _set_operators
from spectrochempy.core.dataset.basearrays.ndarray import NDArray
from spectrochempy.core.units import Quantity
from spectrochempy.core.units import ur
from spectrochempy.utils._logging import error_
from spectrochempy.utils.constants import INPLACE
from spectrochempy.utils.constants import NOMASK
from spectrochempy.utils.numutils import get_n_decimals
from spectrochempy.utils.numutils import spacings
from spectrochempy.utils.print import DisplayItem
from spectrochempy.utils.print import DisplaySection
from spectrochempy.utils.print import _format_array_values
from spectrochempy.utils.print import _html_heading
from spectrochempy.utils.print import _local_numpyprintoptions
from spectrochempy.utils.print import _render_sections
from spectrochempy.utils.print import colored_output
from spectrochempy.utils.typeutils import is_iterable
from spectrochempy.utils.typeutils import is_number


def _require_real_values(value):
    """Check before NumPy can cast a complex value into a real buffer."""
    if isinstance(value, Quantity):
        value = value.magnitude
    elif isinstance(value, NDArray):
        value = value._data
    if isinstance(value, (tuple, list)):
        for item in value:
            _require_real_values(item)
    elif isinstance(value, np.ndarray) and value.dtype.kind == "O":
        for item in np.asarray(value).flat:
            _require_real_values(item)
    elif np.iscomplexobj(value):
        raise TypeError(
            "Coordinates must be real: got complex values. "
            "Use their real or imaginary part."
        )


def _round_linear_data_for_display(data, sigdigits):
    maxval = np.max(np.abs(data))
    decimals = max(3, get_n_decimals(maxval, sigdigits)) if maxval > 0 else 3
    return np.around(data, decimals)


def _has_logarithmic_units(*units):
    return any(
        unit._REGISTRY._units[name].converter.is_logarithmic
        for unit in units
        for name in unit._units
    )


# ======================================================================================
# Coord
# ======================================================================================
@tr.signature_has_traits
class Coord(NDMath, NDArray):
    r"""
    Explicit coordinates for a dataset along a given axis.

    The coordinates of a `NDDataset` can be created using the  `Coord`
    object.
    This is a single dimension array with either numerical (float)
    values or labels (str, `Datetime` objects, or any other kind of objects) to
    represent the coordinates. Only a one numerical axis can be defined,
    but labels can be multiple.

    Parameters
    ----------
    data : ndarray, tuple or list
        The actual data array contained in the  `Coord` object.
        The given array (with a single dimension) can be a list,
        a tuple, a `~numpy.ndarray` , or a :term:`array-like` object.
        If an object is passed that contains labels, or units,
        these elements will be used to accordingly set those of the
        created object.
        If possible, the provided data will not be copied for `data` input,
        but will be passed by reference, so you should make a copy the
        `data` before passing it in the object constructor if that's the
        desired behavior or set the `copy` argument to True.
    **kwargs
        Optional keywords parameters. See other parameters.

    Other Parameters
    ----------------
    dtype : str or dtype, optional, default=np.float64
        If specified, the data will be cast to this dtype, else the
        type of the data will be used.
    dims : list of chars, optional.
        if specified the list must have a length equal to the number od
        data dimensions (ndim) and the chars must be
        taken among x,y,z,u,v,w or t. If not specified,
        the dimension names are automatically attributed in
        this order.
    name : str, optional
        A user-friendly name for this object. If not given,
        the automatic `id` given at the object creation will be
        used as a name.
    labels : array of objects, optional
        Labels for the `data` . labels can be used only for 1D-datasets.
        The labels array may have an additional dimension, meaning
        several series of labels for the same data.
        The given array can be a list, a tuple, a `~numpy.ndarray` ,
        a ndarray-like, a  `NDArray` or any subclass of `NDArray` .
    units : `Unit` instance or str, optional
        Units of the data. If data is a `Quantity` then `units` is set
        to the unit of the `data`; if a unit is also
        explicitly provided an error is raised. Handling of units use
        the `pint <https://pint.readthedocs.org/>`_
        package.
    title : str, optional
        The title of the dimension. It will later be used for instance
        for labelling plots of the data.
        It is optional but recommended to give a title to each ndarray.
    dlabel :  str, optional
        Alias of `title` .
    linearize_below : float, optional, default=0.1
        Variation of spacing in percent below which the coordinate is linearized.
    rounding : bool, optional, default=True
        If True, the data will be rounded to the number of significant
        digits given by `sigdigits`.
    sigdigits : int, optional, default=4
        Number of significant digits to be used for rounding and linearizing
        the data.
    offset : `float` instance, optional
        The offset of the axis. This is used to generate an evenly values spaced axis
        together with `ìncrement` and `size`.
    increment : `float` instance, optional
        The increment between two consecutive values of the axis. This is used to
        generate an evenly values spaced axis together with `offset` and `size`.
    size : `int` instance, optional
        The size of the axis. This is used to generate an evenly values spaced axis
        together with `offset` and `increment`.

    Raises
    ------
    TypeError
        If numeric coordinate values are provided and either the values or the
        requested `dtype` are complex.

    See Also
    --------
    NDDataset : Main SpectroChemPy object: an array with masks, units and coordinates.

    Notes
    -----
    With the default ``rounding=True``, the values returned by `data`, which are
    also those used by methods such as `interpolate`, are rounded to `sigdigits`
    significant digits, with at least three decimals. Evenly spaced values are
    moreover linearized when they are set, and stored rounded to the
    `sigdigits`-th significant digit of their spacing (e.g., to 1e-3 for a
    spacing of 1 with the default ``sigdigits=4``). A shift is thus rounded to
    the coarser of these two precisions (a shift below half of it is lost). To
    preserve the endpoints of a uniform grid, pass ``rounding=False`` to
    ``Coord`` or ``Coord.linspace``. Near-uniform data can still be linearized
    between those endpoints. When constructing from an existing coordinate,
    the rounding setting is inherited unless explicitly overridden. Only the
    values still stored on the source coordinate are available.

    Integer axes are never rewritten through a floating-point grid that cannot
    represent them exactly: their values are preserved, and they remain linear
    only when they are exactly uniformly spaced.

    Examples
    --------
    We first import the object from the api :

    >>> from spectrochempy import Coord

    We then create a numpy `~numpy.ndarray` and use it as the numerical `data`
    axis of our new  `Coord` object :

    >>> c0 = Coord.arange(1., 12., 2., title='frequency', units='Hz')
    >>> c0
    Coord: [float64] Hz (size: 6)

    We can take a series of str to create a non-numerical but labelled
    axis :

    >>> tarr = list('abcdef')
    >>> tarr
    ['a', 'b', 'c', 'd', 'e', 'f']

    >>> c1 = Coord(labels=tarr, title='mylabels')
    >>> c1
    Coord: [labels] [  a   b   c   d   e   f] (size: 6)

    """

    _copy = tr.Bool()

    _html_output = tr.Bool(False)
    _parent_dim = tr.Unicode(allow_none=True)
    _parent = tr.Instance(
        "spectrochempy.core.dataset.nddataset.NDDataset",
        allow_none=True,
    )
    _use_time = tr.Bool(False)
    _show_datapoints = tr.Bool(True)
    _zpd = tr.Integer()

    _linearize_below = tr.Float(0.1)
    _linear = tr.Bool(False)
    _sigdigits = tr.Int(4)
    _rounding = tr.Bool(True)
    _uniform_grid = None
    _keep_integer_storage = False
    _integer_float_grid = None

    # ----------------------------------------------------------------------------------
    # initialization
    # ----------------------------------------------------------------------------------
    def __init__(self, data=None, **kwargs):
        # check if data is iterable
        if data is not None and not is_iterable(data):
            raise ValueError("Data for coordinates must be an iterable or None")

        # handle parameters possible from deprecated LinearCoord
        _offset = kwargs.pop("offset", 0)
        _increment = kwargs.pop("increment", None)
        _size = kwargs.pop("size", None)

        if data is None and _size is not None and _increment is not None:
            data = np.arange(_size) * _increment + _offset

        self._linearize_below = kwargs.pop("linearize_below", 0.1)

        # extract parameters for linearization and data rounding
        self._sigdigits = kwargs.pop("sigdigits", 4)

        # if data is a Coord, rounding may have been set already
        if isinstance(data, Coord):
            self._rounding = kwargs.pop("rounding", data._rounding)
            self._zpd = data._zpd
            self._use_time = data._use_time
        else:
            self._rounding = kwargs.pop("rounding", True)  # rounding of data by default

        # initialize the object
        super().__init__(data=data, **kwargs)

    # ----------------------------------------------------------------------------------
    # readonly property
    # ----------------------------------------------------------------------------------
    @property
    def reversed(self):
        """Whether the axis is reversed."""
        # Give plugins a chance to override via handler registry.
        from spectrochempy.plugins import manager as manager_module  # noqa: PLC0415

        handler = manager_module.plugin_manager.registry.get_handler("coord.reversed")
        if handler is not None:
            result = handler(self)
            if result is not None:
                return result

        # Decreasing-x convention for common spectroscopic units.
        # Plugins may override via a "coord.reversed" handler.
        return bool(
            self.units == "ppm"
            or self.units == "1 / centimeter"
            and "raman" not in self.title.lower(),
        )

        # Return a correct result only if the data are sorted  # return  # bool(self.data[0] > self.data[-1])

    @property
    def data(self):
        """
        Data array (`~numpy.ndarray`).

        If there is no data but labels, then the labels are returned instead of data.

        Notes
        -----
        With rounding enabled, the returned 1D array is rounded to the number
        of significant digits given by the `sigdigits` parameter. Nonlinear
        coordinates with at least three points are rounded independently per
        value, preserving small values on axes spanning several decades. The
        precision remains at least three decimal places. Linear coordinates and
        one-/two-point coordinates retain a common decimal precision.
        If the spacing between the data is constant with the accuracy given by the
        significant digits, the data are thus linearized
        and the `linear` attribute is set to True.

        Values stored as integers are returned exactly. Regular axes use
        floating storage when the integer grid and its adjacent samples are
        exactly representable throughout the consecutive range of float64.
        An explicitly supplied integer dtype is honored.

        """
        data = super().data
        # now eventually round the data to the number of significant digits
        # for displaying (internally _data as its full precision)
        if data is not None and len(data) > 0 and self._rounding:
            if self._has_integral_float_samples():
                # Rounded floating coordinates historically expose a copy.
                return data.copy()
            if data.dtype.kind in "iu":
                return data.copy() if self.linear or data.size < 3 else data
            samples = data
            if self.linear or data.size < 3:
                data = _round_linear_data_for_display(data, self.sigdigits)
            elif data.dtype.kind == "f":
                data = np.array(
                    [
                        np.format_float_positional(
                            value,
                            precision=max(3, get_n_decimals(value, self.sigdigits)),
                            unique=False,
                            fractional=True,
                        )
                        for value in data.flat
                    ],
                    dtype=data.dtype,
                ).reshape(data.shape)
            if self._integer_float_grid is not None and samples.dtype.kind == "f":
                integral = (np.abs(samples) <= 2**53) & (samples == np.trunc(samples))
                data[integral] = samples[integral]
        return data

    def _set_data(self, data):
        _require_real_values(data)
        if (
            isinstance(data, (tuple, list, range))
            and data
            and (
                isinstance(data, range)
                or all(
                    isinstance(value, (int, np.integer))
                    and not isinstance(value, np.timedelta64)
                    for value in data
                )
            )
        ):
            inferred = np.asarray(data)
            if inferred.dtype.kind not in ("f", "O"):
                data = inferred
            else:
                dtype = self._dtype
                if dtype is None:
                    low, high = min(map(int, data)), max(map(int, data))
                    signed = np.iinfo(np.int64)
                    if signed.min <= low <= high <= signed.max:
                        dtype = np.dtype(np.int64)
                    elif 0 <= low <= high <= np.iinfo(np.uint64).max:
                        dtype = np.dtype(np.uint64)
                    else:
                        raise ValueError(
                            "Integer coordinates do not fit in a native dtype."
                        )
                if dtype.kind in "iu":
                    data = np.asarray(data, dtype=dtype)
        super()._set_data(data)

    @data.setter
    def data(self, data):
        retained_integer_grid = (
            (
                self._has_integer_float_grid()
                or (self._keep_integer_storage and self.dtype.kind in "iu")
            )
            and isinstance(data, np.ndarray)
            and data.dtype == self.dtype
            and np.array_equal(data, self._data)
        )
        self._set_data(data)
        if retained_integer_grid:
            # Reassigning the exact stored samples keeps their integer origin.
            return
        self._uniform_grid = None
        self._keep_integer_storage = False
        self._integer_float_grid = None
        if (
            isinstance(data, Coord)
            and data._has_integral_float_samples()
            and self.dtype == data.dtype
            and self._dtype is None
        ):
            # Reconstruct the stored samples rather than fitting a new grid.
            # An edited coordinate retains its reference, but only matching
            # values qualify for exact integer padding.
            self._integer_float_grid = data._integer_float_grid
            self._uniform_grid = data._uniform_grid
            self._linear = data._linear
            return
        if (
            isinstance(data, Coord)
            and data.has_data
            and data.dtype.kind in "iu"
            and self.dtype == data.dtype
        ):
            self._uniform_grid = data._uniform_grid
            self._keep_integer_storage = True
            self._linear = data.linear
            return
        if (
            isinstance(data, Coord)
            and not self._rounding
            and data._uniform_grid is not None
        ):
            self._uniform_grid = data._uniform_grid
            self._linear = data._linear
            return

        # check if data is 1D
        if self.has_data and self._data.ndim > 1:
            squeezed = np.squeeze(self._data)
            if squeezed.ndim == 1:
                self._data = squeezed
            else:
                raise ValueError("Only one 1D arrays can be used to define coordinates")

        # linearize the data if possible or at least round it
        # to the number of significant digits

        if self.has_data and self.dtype.kind not in "M":
            # First try to linearize the data if it is not a datetime
            self._linear = False
            self.linearize(self._sigdigits)
            if self._linear:
                return

    @tr.validate("_data")
    def _data_validate(self, proposal):
        _require_real_values(proposal["value"])
        data = super()._data_validate(proposal)
        _require_real_values(data)
        return data

    def __setitem__(self, items, value):
        _require_real_values(value)
        return super().__setitem__(items, value)

    @property
    def default(self):
        # this is in case default is called on a coord, while it is a coordset property
        return self

    # ----------------------------------------------------------------------------------
    # hidden properties (for the documentation, only - we remove the docstring)
    # some of the property of NDArray has to be hidden because they
    # are not useful for this Coord class
    # ----------------------------------------------------------------------------------
    # NDarray methods

    @property
    def ndim(self):
        if self.linear:
            return 1
        ndim = super().ndim
        if ndim > 1:  # pragma: no cover
            raise ValueError("Coordinate's array should be 1-dimensional!")
        return ndim

    @property
    def T(self):  # no transpose
        return self

    # @property
    # def values(self):
    #    return super().values

    def to(self, other, inplace=False, force=False):
        """
        Return the object with data rescaled to different units.

        Parameters
        ----------
        other : `Quantity` or str
            Destination units.
        inplace : bool, optional, default=`False`
            Flag to say that the method return a new object (default)
            or not (inplace=True).
        force : bool, optional, default=False
            If True the change of units is forced, even for incompatible units.

        Returns
        -------
        rescaled

        See Also
        --------
        ito : Inplace rescaling of the current object data to different units.
        to_base_units : Rescaling of the current object data to different units.
        ito_base_units : Inplace rescaling of the current object data to different units.
        to_reduced_units : Rescaling to reduced_units.
        ito_reduced_units : Inplace rescaling to reduced units.

        """
        new = super().to(other, force=force)

        stored_uniform = self._has_uniform_grid()
        source_uniform = stored_uniform
        integer_provenance = (
            self._keep_integer_storage or self._integer_float_grid is not None
        )
        integral_samples = self.has_data and (
            self.dtype.kind in "iu" or self._has_integral_float_samples()
        )
        if (
            not source_uniform
            and self.has_data
            and self.size >= 3
            and integer_provenance
            and (integral_samples or not self._rounding)
        ):
            samples = self._data
            if integral_samples:
                samples = samples.astype(
                    object if self.dtype.kind in "iu" else np.int64
                )
            intervals = np.diff(samples)
            source_uniform = bool(np.all(intervals == intervals[0]))
        if integral_samples and self.dtype != new.dtype:
            same_values = np.array_equal(
                self._data.astype(object), new._data.astype(object)
            )
        else:
            same_values = np.array_equal(self._data, new._data)
        same_dimension = (
            self.has_units
            and new.has_units
            and self.units.dimensionality == new.units.dimensionality
        )
        photometric = same_dimension and (
            (f"{self.units:P}" == "absorbance") != (f"{new.units:P}" == "absorbance")
        )
        affine_conversion = (
            same_dimension
            and not photometric
            and not _has_logarithmic_units(self.units, new.units)
        )
        collapsed_samples = (
            integral_samples
            and affine_conversion
            and not same_values
            and np.any(
                (self._data[1:] != self._data[:-1]) & (new._data[1:] == new._data[:-1])
            )
        )
        uniform = source_uniform and same_values
        if (
            source_uniform
            and not uniform
            and affine_conversion
            and (stored_uniform or not self._rounding)
        ):
            offset, one = Quantity([0.0, 1.0], self.units).to(new.units).magnitude
            values = new._data
            # Temperature scales are affine, including conversions routed via
            # kelvin whose intermediate rounding differs from this expression.
            affine = self.units.dimensionality == "[temperature]" or np.array_equal(
                values, self._data * (one - offset) + offset
            )
            uniform = affine and (
                np.all(values[1:] > values[:-1]) or np.all(values[1:] < values[:-1])
            )

        converted_integer_samples = (
            integer_provenance
            and new.has_data
            and new.dtype.kind == "f"
            and np.all(np.abs(new._data) <= 2**53)
            and np.all(new._data == np.trunc(new._data))
        )
        if uniform:
            new._remember_uniform_grid()
            new._linear = True
            if not same_values:
                new._keep_integer_storage = new.dtype.kind in "iu"
                new._integer_float_grid = None
                if converted_integer_samples and (
                    self._integer_float_grid is None or self._has_integer_float_grid()
                ):
                    intervals = np.diff(new._data.astype(np.int64))
                    if intervals.size and np.all(intervals == intervals[0]):
                        new._remember_integer_float_grid()
        elif (
            integer_provenance
            and (not source_uniform or collapsed_samples)
            and (integral_samples or not self._rounding)
            and (same_values or affine_conversion)
        ):
            new._uniform_grid = self._uniform_grid if same_values else None
            new._linear = False
            new._keep_integer_storage = new.dtype.kind in "iu"
            new._integer_float_grid = None
            if (
                same_values
                and new.dtype.kind == "f"
                and self._integer_float_grid is not None
            ):
                new._integer_float_grid = self._integer_float_grid
            elif converted_integer_samples and (
                self._integer_float_grid is None or self._has_integer_float_grid()
            ):
                new._remember_integer_float_grid()
            elif converted_integer_samples:
                reference = (
                    Quantity(self._integer_float_grid, self.units)
                    .to(new.units)
                    .magnitude
                )
                if (
                    np.all(np.abs(reference) <= 2**53)
                    and np.all(reference == np.trunc(reference))
                    and not np.array_equal(new._data, reference)
                ):
                    reference.flags.writeable = False
                    new._integer_float_grid = reference
        else:
            new.data = new._data  # Reclassify nonlinear conversions.
        if inplace:
            self._data = new._data
            self._linear = new._linear
            self._uniform_grid = new._uniform_grid
            self._keep_integer_storage = new._keep_integer_storage
            self._integer_float_grid = new._integer_float_grid
            self._units = new._units
            self._title = new._title
            return None
        return new

    @property
    def masked_data(self):
        return super().masked_data

    @property
    def is_masked(self):
        return False

    @property
    def linear(self):
        """Whether the coordinates axis is linear (i.e. regularly spaced)."""
        if self.has_data and self.dtype.kind not in "M":
            if self.dtype.kind in "iu" and self.size >= 3:
                if self._has_uniform_grid():
                    return True
                intervals = np.diff(self._data.astype(object))
                return bool(np.all(intervals == intervals[0]))
            has_uniform_grid = self._has_uniform_grid()
            if not has_uniform_grid and (
                self._uniform_grid is not None
                or (
                    self._integer_float_grid is not None
                    and not self._has_integer_float_grid()
                )
            ):
                if (
                    self._rounding
                    and self._integer_float_grid is not None
                    and not self._has_integral_float_samples()
                ):
                    return self._linear
                intervals = np.diff(self._data)
                return bool(intervals.size and np.all(intervals == intervals[0]))
            return self._linear
        return False

    @property
    def mask(self):
        return NOMASK

    @mask.setter
    def mask(self, val):
        # Coordinates cannot be masked. Set mask always to NOMASK
        self._mask = NOMASK

    # NDmath methods

    def cumsum(self, **kwargs):
        raise NotImplementedError

    def mean(self, **kwargs):
        raise NotImplementedError

    def pipe(self, func=None, *args, **kwargs):
        raise NotImplementedError

    def remove_masks(self, **kwargs):
        raise NotImplementedError

    def std(self, *args, **kwargs):
        raise NotImplementedError

    def sum(self, *args, **kwargs):
        raise NotImplementedError

    def swapdims(self, *args, **kwargs):
        raise NotImplementedError

    def swapaxes(self, *args, **kwargs):
        raise NotImplementedError

    def squeeze(self, *args, **kwargs):
        raise NotImplementedError

    def random(self, *args, **kwargs):
        raise NotImplementedError

    def empty(self, *args, **kwargs):
        raise NotImplementedError

    def empty_like(self, *args, **kwargs):
        raise NotImplementedError

    def var(self, *args, **kwargs):
        raise NotImplementedError

    def ones(self, *args, **kwargs):
        raise NotImplementedError

    def ones_like(self, *args, **kwargs):
        raise NotImplementedError

    def full(self, *args, **kwargs):
        raise NotImplementedError

    def diag(self, *args, **kwargs):
        raise NotImplementedError

    def diagonal(self, *args, **kwargs):
        raise NotImplementedError

    def full_like(self, *args, **kwargs):
        raise NotImplementedError

    def identity(self, *args, **kwargs):
        raise NotImplementedError

    def eye(self, *args, **kwargs):
        raise NotImplementedError

    def zeros(self, *args, **kwargs):
        raise NotImplementedError

    def zeros_like(self, *args, **kwargs):
        raise NotImplementedError

    def coordmin(self, *args, **kwargs):
        raise NotImplementedError

    def coordmax(self, *args, **kwargs):
        raise NotImplementedError

    def conjugate(self, *args, **kwargs):
        raise NotImplementedError

    def conj(self, *args, **kwargs):
        raise NotImplementedError

    def abs(self, *args, **kwargs):
        raise NotImplementedError

    def absolute(self, *args, **kwargs):
        raise NotImplementedError

    def all(self, *args, **kwargs):
        raise NotImplementedError

    def any(self, *args, **kwargs):
        raise NotImplementedError

    def argmax(self, *args, **kwargs):
        raise NotImplementedError

    def argmin(self, *args, **kwargs):
        raise NotImplementedError

    def asfortranarray(self, *args, **kwargs):
        raise NotImplementedError

    # TODO: make it work
    # def astype(self, dtype=None, **kwargs):
    #     """
    #     Cast the data to a specified type.
    #
    #     Parameters
    #     ----------
    #     dtype : str or dtype
    #         Typecode or data-type to which the array is cast.
    #     """
    #     if dtype is None:
    #         return self # no copy
    #
    #     if isinstance(dtype, str):
    #         dtype = np.dtype(dtype) # convert to dtype
    #
    #     if kwargs.pop("copy", False) or not kwargs.pop("inplace", False):
    #         new = self.copy()
    #     else:
    #         new = self  # no copy
    #         kwargs["copy"] = False
    #
    #     data = self._data.astype(dtype, **kwargs)
    #     new._data = data
    #
    #     return new

    def average(self, *args, **kwargs):
        raise NotImplementedError

    def clip(self, *args, **kwargs):
        raise NotImplementedError

    def get_axis(self, *args, **kwargs):
        raise NotImplementedError

    @property
    def is_complex(self):
        return False  # always real

    @property
    def is_descendant(self):
        return self._data[-1] < self._data[0]

    @property
    def dims(self):
        return ["x"]

    @property
    def is_1d(self):
        return True

    # ----------------------------------------------------------------------------------
    # public methods
    # ----------------------------------------------------------------------------------
    def loc2index(self, loc, return_error=False):
        """
        Return the index corresponding to a given location.

        Parameters
        ----------
        loc : float
            Value corresponding to a given location on the coordinates axis.
        return_error : bool, optional, default=False
            If True and `loc` lies outside the coordinate limits, return the
            closest index together with the ``"out_of_limits"`` status.

        Returns
        -------
        int or tuple of (int, str)
            Corresponding index. When `return_error=True` and `loc` is outside
            the coordinate limits, also return the status string.

        Examples
        --------
        >>> dataset = scp.read("irdata/nh4y-activation.spg")
        >>> dataset.x.loc2index(1644.0)
        4517

        """
        res = self._loc2index(loc)
        if isinstance(res, tuple):
            if return_error:
                return res
            return res[0]
        return res

    # TODO: new method to replace the old loc2index
    # def loc2index(self, *loc):
    #     """
    #     Return the index(es) corresponding to given location(s).
    #
    #     Parameters
    #     ----------
    #     *loc : int, float, label or str
    #         Value(s) corresponding to given location(s) on the coordinate's axis.
    #
    #     Returns
    #     -------
    #     int
    #         The corresponding index.
    #     """
    #     if self.is_empty:
    #         raise IndexError("Can not search location on an empty array")
    #
    #     # in case several location has been passed
    #     if len(loc) > 1:
    #         return [self.loc2index(loc_) for loc_ in loc]
    #
    #     res = self._interpret_key(*loc)
    #     return res if not isinstance(res, tuple) else res[0]

    def transpose(self, **kwargs):
        return self

    # ----------------------------------------------------------------------------------
    # special methods
    # ----------------------------------------------------------------------------------
    def copy(self, deep=True, keepname=False, **kwargs):
        """Copy this coordinate, including calibration and display rounding policy."""
        result = super().copy(deep=deep, keepname=keepname, **kwargs)
        result._uniform_grid = self._uniform_grid
        result._keep_integer_storage = self._keep_integer_storage
        result._integer_float_grid = self._integer_float_grid
        result._rounding = self._rounding
        result._zpd = self._zpd
        result._use_time = self._use_time
        return result

    def __copy__(self):
        res = self.copy(deep=False)  # we keep name of the coordinate by default
        res.name = self.name
        return res

    def __deepcopy__(self, memo=None):
        res = self.copy(deep=True, memo=memo)
        res.name = self.name
        return res

    def _attributes_(self):
        # remove some methods with respect to the full NDArray
        # as they are not useful for Coord.
        return [
            "data",
            "labels",
            "units",
            "meta",
            "title",
            "name",
            "linear",
            "sigdigits",
        ]

    def __getattr__(self, attr):
        if attr.startswith("_"):
            # raise an error so that traits, ipython operation and more ...
            # will be handled correctly
            raise AttributeError
        if attr in ("default", "coords"):
            # this is in case these attributes are called while it is not a coordset.
            return self
        raise AttributeError

    def __getitem__(self, items, **kwargs):
        if isinstance(items, list):
            # Special case of fancy indexing
            items = (items,)

        # choose, if we keep the same or create new object
        inplace = False
        if isinstance(items, tuple) and items[-1] == INPLACE:
            items = items[:-1]
            inplace = True

        # Eventually get a better representation of the indexes
        keys = self._make_index(items)

        # init returned object
        new = self if inplace else self.copy()

        # slicing by index of all internal array
        if new.data is not None:
            if new._uniform_grid is not None and new._uniform_grid.shape != new.shape:
                new._uniform_grid = None
            reference = new._integer_float_grid
            if reference is not None and reference.shape != new.shape:
                reference = None
            new._data = new.data[keys]
            if new._uniform_grid is not None:
                if isinstance(keys, tuple) and isinstance(keys[0], slice):
                    new._uniform_grid = new._uniform_grid[keys]
                else:
                    indices = np.arange(new._uniform_grid.size)[keys]
                    strides = np.diff(indices)
                    if strides.size and np.all(strides == strides[0]):
                        new._uniform_grid = new._uniform_grid[keys]
                    else:
                        new._uniform_grid = None
                        new._linear = False
            if reference is not None:
                new._integer_float_grid = reference[keys]
                new._integer_float_grid.flags.writeable = False
                intervals = np.diff(new._integer_float_grid.astype(np.int64))
                if intervals.size:
                    new._linear = bool(np.all(intervals == intervals[0]))
                if not new._linear:
                    new._uniform_grid = None

        if self.is_labeled:
            # case only of 1D dataset such as Coord
            new._labels = np.array(self._labels[keys])

        if new.is_empty:
            error_(
                IndexError,
                f"Empty array of shape {new._data.shape} resulted from slicing.\n"
                f"Check the indexes and make sure to use floats for location slicing",
            )
            return None

        new._mask = NOMASK

        # we need to keep the names when copying coordinates to avoid later
        # problems
        new.name = self.name
        return new

    def __str__(self):
        return repr(self)

    # ----------------------------------------------------------------------------------
    # private methods and properties
    # ----------------------------------------------------------------------------------
    # @property
    # def _axis_reversed(self):
    #     # Whether the axis is usually _axis_reversed for plotting.
    #     # This is usually the case of ppm and IR wavenumber.
    #
    #     if self.units == "ppm":
    #         return True
    #     if self.units == "1 / centimeter" and "raman" not in self.title.lower():
    #         return True
    #     return False

    def _cstr(self, header="  coordinates: ... \n", print_size=True, **kwargs):
        indent = kwargs.get("indent", 0)

        out = ""
        if not self.is_empty and print_size:
            out += f"{self._str_shape().rstrip()}\n"
        out += f"        title: {self.title}\n" if self.title else ""
        if self.has_data:
            out += f"{self._str_value(header=header)}\n"
        elif self.is_empty and not self.is_labeled:
            out += header.replace("...", "\0Undefined\0")

        if self.is_labeled:
            header = "       labels: ... \n"
            with _local_numpyprintoptions():
                text = str(self.labels.T).strip()
            if "\n" not in text:  # single line!
                out += header.replace("...", f"\0\0{text}\0\0")
            else:
                out += header
                out += "\0\0{}\0\0".format(textwrap.indent(text.strip(), " " * 9))

        if out[-1] == "\n":
            out = out[:-1]

        if indent:
            out = "{}".format(textwrap.indent(out, " " * indent))

        first_indent = kwargs.get("first_indent", 0)
        if first_indent < indent:
            out = out[indent - first_indent :]

        if not self._html_output:
            return colored_output(out)
        return out

    def _repr_sections(self):
        """
        Build semantic display sections from Coord attributes.

        Returns
        -------
        list of DisplaySection
            Semantic representation of this Coord's display content,
            equivalent to what ``_cstr()`` produces but built from
            structured attributes instead of formatted text.

        Notes
        -----
        - Does NOT call ``_cstr()``.
        - Not used for HTML rendering yet (Phase A — model validation).
        - Rendering from this representation will be added separately.
        """
        items: list[DisplayItem] = []

        if not self.is_empty:
            items.append(DisplayItem("field", str(self.size), "size"))

        if self.title:
            items.append(DisplayItem("field", str(self.title), "title"))

        if self.has_data:
            data = self.umasked_data
            if isinstance(data, Quantity):
                data = data.magnitude
            units = f" {self.units:~P}" if self.has_units else ""
            formatted = _format_array_values(
                data,
                is_masked=self.is_masked,
                dtype=self.dtype,
                sep="\n",
                prefix="",
                units=units,
            )
            items.append(DisplayItem("data", formatted, "coordinates"))
        elif self.is_empty and not self.is_labeled:
            items.append(DisplayItem("data", "Undefined", "coordinates"))

        if self.is_labeled:
            with _local_numpyprintoptions():
                text = str(self.labels.T).strip()
            items.append(DisplayItem("label", text, "labels"))

        return [DisplaySection("summary", "Summary", items)]

    def _repr_html_(self):
        sections = self._repr_sections()
        body = _render_sections(sections)
        heading = _html_heading(self)
        return (
            '<div class="scp-output">'
            f"<details><summary>{heading}</summary>\n{body}\n"
            "</details></div>"
        )

    def __repr__(self):
        return self._repr_value().rstrip()

    @staticmethod
    def _unittransform(new, units):
        oldunits = new.units
        samples = new.data
        if (
            samples.dtype.kind in "iu"
            and units is not None
            and oldunits.dimensionality == units.dimensionality
            and oldunits.dimensionality != "[temperature]"
            and not _has_logarithmic_units(oldunits, units)
        ):
            udata = (samples.astype(object) * oldunits).to(units)
            magnitudes = udata.m
            limits = np.iinfo(samples.dtype)
            if all(
                isinstance(value, (int, np.integer))
                and limits.min <= value <= limits.max
                for value in magnitudes.flat
            ):
                new._data = magnitudes.astype(samples.dtype)
            else:
                new._data = magnitudes.astype(float)
        else:
            udata = (samples * oldunits).to(units)
            new._data = udata.m
        new._units = udata.units
        return new

    # ----------------------------------------------------------------------------------
    # Events
    # ----------------------------------------------------------------------------------
    @tr.observe(tr.All)
    def _anytrait_changed(self, change):
        # ex: change {
        #   'owner': object, # The HasTraits instance
        #   'new': 6, # The new value
        #   'old': 5, # The old value
        #   'name': "foo", # The name of the changed trait
        #   'type': 'change', # The event type of the notification, usually
        #   'change'
        # }
        pass

    # ----------------------------------------------------------------------------------
    # Public methods and properties
    # ----------------------------------------------------------------------------------

    def set_laser_frequency(self, frequency=None, sample_spacing=None):
        r"""
        Set the laser frequency.

        This method is used to set the laser frequency of the dataset.
        The laser frequency is used to convert the x-axis from optical path
        difference to time. The laser frequency is also used to calculate
        the wavenumber axis.

        The optical path difference step is derived from both the laser
        frequency and the (native) sample spacing factor:
        ``spacing = sample_spacing / (2 * frequency)``.

        Parameters
        ----------
        frequency : `float` or `Quantity`, optional, default=15798.26 * ur("cm^-1")
            The laser frequency in cm^-1 or Hz. If the value is in cm^-1, the
            frequency is converted to Hz using the current speed of light value.
        sample_spacing : `float`, optional, default=None
            Native sample spacing factor (e.g. ``1.0`` or ``2.0``) used to
            derive the optical path difference step. When ``None``, the value
            previously stored in the metadata is used, falling back to ``2.0``
            (i.e. an optical path difference step of ``1 / frequency``).

        """
        if frequency is None:
            frequency = 15798.26 * ur("cm^-1")

        if not isinstance(frequency, Quantity):
            frequency = frequency * ur("cm^-1")

        frequency.ito("Hz")
        self.meta.laser_frequency = frequency

        if sample_spacing is None:
            sample_spacing = self.meta.get("sample_spacing", 2.0)
        self.meta.sample_spacing = sample_spacing

        if self._use_time:
            spacing = 1.0 / frequency
            spacing.ito("picoseconds")
            self._data = np.arange(self.shape[-1]) * spacing.m
            self._units = ur.picoseconds
            self.title = "time"

        else:
            frequency.ito("cm^-1")
            spacing = sample_spacing / (2.0 * frequency)
            spacing.ito("mm")
            offset = -spacing.m * self._zpd
            self._data = np.arange(self.shape[-1]) * spacing.m + offset
            self._units = ur.mm
            self.title = "optical path difference"

        self._integer_float_grid = None
        self._keep_integer_storage = False
        if not self._rounding:
            self._uniform_grid = None
            self._linear = bool(
                self.size > 1
                and np.all(np.isfinite(self._data))
                and (
                    np.all(self._data[1:] > self._data[:-1])
                    or np.all(self._data[1:] < self._data[:-1])
                )
            )
            if self._linear:
                self._remember_uniform_grid()

    @property
    def _use_time_axis(self):
        # private property
        # True if timescale must be used for interferogram axis. Else it
        # will be set to optical path difference.
        return self._use_time

    @_use_time_axis.setter
    def _use_time_axis(self, val):
        self._use_time = val
        if "laser_frequency" in self.meta:
            self.set_laser_frequency(self.meta.laser_frequency)

    @property
    def show_datapoints(self):
        """Bool : True if axis must discard values and show only datapoints."""
        if (
            not self.has_units
            or "laser_frequency" not in self.meta
            or self.units.dimensionality not in ["[time]", "[length]"]
        ):
            return False

        return self._show_datapoints

    @show_datapoints.setter
    def show_datapoints(self, val):
        self._show_datapoints = val

    @property
    def laser_frequency(self):
        """Laser frequency if needed (Quantity)."""
        return self.meta.laser_frequency

    @laser_frequency.setter
    def laser_frequency(self, val):
        self.meta.laser_frequency = val

    def linearize(self, sigdigits=4):
        """
        Linearize the coordinate's data.

        Make coordinates with an equally distributed spacing, when possible, i.e.,
        if the spacings are not too different when rounded to the number of
        significant digits passed in parameters.
        If the spacings are too different, the coordinates are not linearized.
        In this case, the `linear` attribute is set to False.

        An integer axis is classified from its exact differences. A uniform
        grid uses floating storage when it is safe to do so and no integer
        dtype was explicitly requested. Otherwise its integer values are kept.

        Parameters
        ----------
        sigdigits :  Int, optional, default=4
            The number of significant digit for coordinates values.

        """
        if not self.has_data or self._data.size < 3:
            return

        data = self._data.squeeze()
        self._sigdigits = sigdigits

        integer_float_grid = self._has_integral_float_samples()
        if data.dtype.kind in "iu" or integer_float_grid:
            if integer_float_grid and not self._has_integer_float_grid():
                self._remember_integer_float_grid()
            differences = np.diff(
                data.astype(np.int64 if integer_float_grid else object)
            )
            step = differences[0]
            self._linear = bool(np.all(differences == step))
            if (
                not integer_float_grid
                and self._dtype is None
                and not self._keep_integer_storage
            ):
                if self._linear:
                    first, last = int(data[0]), int(data[-1])
                    # Keep the ordinary floating representation only when integer
                    # precision is safe for the grid and a neighboring sample in
                    # either direction. A later extension checks its full range.
                    if (
                        max(abs(first - step), abs(last + step), abs(last - first))
                        <= 2**53
                    ):
                        self._data = data.astype(float)
                        self._remember_integer_float_grid()
                elif (
                    data.dtype.kind == "u"
                    and self._rounding
                    and int(data.max()) <= 2**53
                ):
                    # Unsigned arithmetic wraps and fractional assignment
                    # truncates: display-oriented unsigned samples use float
                    # storage. Explicit unrounded requests keep their dtype.
                    self._data = data.astype(float)
                    self._remember_integer_float_grid()
            self._keep_integer_storage = self.dtype.kind in "iu"
            if self._linear and not self._rounding:
                self._remember_uniform_grid()
            else:
                self._uniform_grid = None
            return

        # The current values are genuinely floating. Do not retain a stale
        # integer reference across an intentional floating linearization.
        self._integer_float_grid = None
        self._keep_integer_storage = False
        spacing = spacings(self._data, sigdigits)

        makeitlinear = is_number(spacing)

        if not makeitlinear and is_iterable(spacing):
            # The spacings are not uniform at the requested precision.
            # Decide whether they are close enough to uniform to allow
            # linearization, using magnitude-based comparisons so that
            # ascending and descending axes are treated symmetrically.
            mags = np.abs(np.asarray(spacing, dtype=float))
            signs = np.sign(spacing)
            if (
                not np.all(np.isfinite(mags))
                or np.any(mags == 0)
                or np.unique(signs[signs != 0]).size > 1
            ):
                # A zero spacing (duplicated coordinate value), a non-finite
                # spacing, or spacings of opposite signs can never describe a
                # regularly spaced axis: keep the original data untouched.
                makeitlinear = False
            else:
                spacing_max = np.max(mags)
                spacing_min = np.min(mags)
                variation = (spacing_max - spacing_min) * 100.0 / spacing_max / 2.0
                if variation <= self._linearize_below:
                    makeitlinear = True

        if makeitlinear:
            if self._rounding:
                nd = get_n_decimals(np.diff(data).max(), self._sigdigits)
                data = np.around(data, nd)
            linear_data = np.linspace(data[0], data[-1], data.size)
            self._data = linear_data
            if not self._rounding:
                self._remember_uniform_grid()
            self._linear = True
        else:
            # from spectrochempy.application.application import debug_
            # debug_(
            #      "The coordinates spacing is not enough uniform to allow linearization."
            #  )
            self._linear = False

    @property
    def sigdigits(self):
        """
        Number of significant digits for rounding coordinate values.

        Notes
        -----
        The number of significant digits is used when linearizing the coordinates. It is
        also used when setting the coordinates values at the Coord initialization
        or every time the data array is changed.

        """
        return self._sigdigits

    @sigdigits.setter
    def sigdigits(self, val):
        self._sigdigits = val

    def _remember_integer_float_grid(self):
        # Keep independent samples so direct writes and derived coordinates
        # cannot carry integer provenance across a change in their values.
        self._integer_float_grid = self._data.copy()
        self._integer_float_grid.flags.writeable = False

    def _has_integer_float_grid(self):
        return (
            self._integer_float_grid is not None
            and self.has_data
            and self.dtype.kind == "f"
            and np.array_equal(self._data, self._integer_float_grid)
        )

    def _has_integral_float_samples(self):
        # Explicit reclassification can also use exact differences after an
        # edit, provided every edited sample remains an exactly stored integer.
        return (
            self._integer_float_grid is not None
            and self.has_data
            and self.dtype.kind == "f"
            and np.all(np.abs(self._data) <= 2**53)
            and np.all(self._data == np.trunc(self._data))
        )

    def _update_integer_float_grid_after_math(self, operands):
        if self._has_integer_float_grid():
            return
        if self._has_integral_float_samples() and all(
            (
                operand.dtype.kind in "iu" or operand._has_integral_float_samples()
                if isinstance(operand, Coord)
                else np.asarray(
                    operand.magnitude if isinstance(operand, Quantity) else operand
                ).dtype.kind
                in "iu"
            )
            for operand in operands or ()
        ):
            self._remember_integer_float_grid()
            intervals = np.diff(self._data.astype(np.int64))
            if intervals.size:
                self._linear = bool(np.all(intervals == intervals[0]))
            if not self._linear:
                self._uniform_grid = None
        else:
            self._integer_float_grid = None

    def _remember_uniform_grid(self):
        # The public data array is writable. Keep an independent reference so
        # even edits through ndarray views are visible to spacing.
        self._uniform_grid = self._data.copy()
        self._uniform_grid.flags.writeable = False

    def _has_uniform_grid(self):
        return self._uniform_grid is not None and np.array_equal(
            self._data, self._uniform_grid
        )

    @property
    def spacing(self):
        """
        Coordinate spacing.

        It will be a scalar if the coordinates are uniformly spaced, else
        an array of the different spacings.

        Notes
        -----
        The spacing is returned in the units of the coordinate. For a uniform
        numeric axis with ``rounding=False``, it is calculated from the stored
        endpoints and the number of intervals. Integer storage uses signed
        differences without significant-digit rounding.

        """
        units = self.units if self.units is not None else 1
        if self.has_units and self.units.dimensionality == "[temperature]":
            units = (Quantity(1, self.units) - Quantity(0, self.units)).units
        if self.has_data:
            integer_float_grid = self._has_integral_float_samples()
            if self.size > 1 and (self.dtype.kind in "iu" or integer_float_grid):
                if self.size == 2 or self._has_uniform_grid():
                    span = int(self._data[-1]) - int(self._data[0])
                    intervals = [span // (self.size - 1)]
                else:
                    values = (
                        self._data.astype(np.int64)
                        if integer_float_grid
                        else self._data.astype(object)
                    )
                    intervals = np.unique(np.diff(values)).tolist()
                if len(intervals) == 1:
                    step = intervals[0]
                    if integer_float_grid and float(step) == step:
                        step = float(step)
                    return step * units
                if integer_float_grid:
                    floating = np.asarray(intervals, dtype=float)
                    if np.array_equal(
                        floating.astype(object), np.asarray(intervals, dtype=object)
                    ):
                        return floating * units
                limits = np.iinfo(np.int64)
                dtype = (
                    np.int64
                    if limits.min <= intervals[0] and intervals[-1] <= limits.max
                    else object
                )
                return np.asarray(intervals, dtype=dtype) * units
            if not self._rounding and self.dtype.kind == "f" and self.size > 1:
                if self.size == 2 or self._has_uniform_grid():
                    values = self._data
                    step = (values[-1].item() - values[0].item()) / (self.size - 1)
                    return step * units
                if self._uniform_grid is not None:
                    # An edited generated grid can differ by less than the
                    # significant-digit rounding used for ordinary coordinates.
                    intervals = np.unique(np.diff(self._data))
                    return (intervals[0] if intervals.size == 1 else intervals) * units
            return spacings(self._data) * units
        return None


# ======================================================================================
# Set the operators
# ======================================================================================
_set_operators(Coord, priority=50)
