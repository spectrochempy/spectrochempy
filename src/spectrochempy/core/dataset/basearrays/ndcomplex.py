# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Module that implements a subclass of `NDArray` with complex data attributes."""

import contextlib
import itertools
import textwrap

import numpy as np
from traitlets import Bool
from traitlets import validate

from spectrochempy.core.dataset.basearrays.ndarray import NDArray
from spectrochempy.core.units import Quantity
from spectrochempy.utils.constants import TYPE_COMPLEX
from spectrochempy.utils.constants import TYPE_FLOAT
from spectrochempy.utils.print import _format_array_values


# ======================================================================================
# NDComplexArray
# ======================================================================================
class NDComplexArray(NDArray):
    _interleaved = Bool(False)

    def __init__(self, data=None, **kwargs):
        r"""
        Provide the complex related functionalities to `NDArray`.

        It is a subclass bringing complex related attributes.

        Parameters
        ----------
        data : array of complex number.
            Data array contained in the object. The data can be a list, a tuple, a
            `~numpy.ndarray` , a ndarray-like,
            a  `NDArray` or any subclass of  `NDArray` . Any size or shape of data is
            accepted. If not given, an empty `NDArray` will be inited.
            At the initialisation the provided data will be eventually casted to a
            `numpy.ndarray`.
            If a subclass of  `NDArray` is passed which already contains some mask,
            labels, or units, these elements will
            be used to accordingly set those of the created object. If possible, the
            provided data will not be copied
            for `data` input, but will be passed by reference, so you should make a
            copy of the `data` before passing
            them if that's the desired behavior or set the `copy` argument to True.

        Other Parameters
        ----------------
        dims : list of chars, optional.
            if specified the list must have a length equal to the number od data
            dimensions (ndim) and the chars must be
            taken among among x,y,z,u,v,w or t. If not specified, the dimension names
            are automatically attributed in
            this order.
        name : str, optional
            A user friendly name for this object. If not given, the automatic `id`
            given at the object creation will be
            used as a name.
        labels : array of objects, optional
            Labels for the `data` . labels can be used only for 1D-datasets.
            The labels array may have an additional dimension, meaning several series
            of labels for the same data.
            The given array can be a list, a tuple, a `~numpy.ndarray` , a ndarray-like,
            a  `NDArray` or any subclass of `NDArray` .
        mask : array of bool or `NOMASK` , optional
            Mask for the data. The mask array must have the same shape as the data.
            The given array can be a list,
            a tuple, or a `~numpy.ndarray` . Each values in the array must be `False`
            where the data are *valid* and True when
            they are not (like in numpy masked arrays). If `data` is already a
            :class:`~numpy.ma.MaskedArray` , or any
            array object (such as a  `NDArray` or subclass of it), providing a `mask`
            here will causes the mask from the
            masked array to be ignored.
        units : `Unit` instance or str, optional
            Units of the data. If data is a `Quantity` then `units` is set to the unit
            of the `data`; if a unit is also
            explicitly provided an error is raised. Handling of units use the
            `pint <https://pint.readthedocs.org/>`_
            package.
        title : str, optional
            The title of the dimension. It will later be used for instance for
            labelling plots of the data.
            It is optional but recommended to give a title to each ndarray.
        dlabel :  str, optional.
            Alias of `title` .
        meta : dict-like object, optional.
            Additional metadata for this object. Must be dict-like but no
            further restriction is placed on meta.
        author : str, optional.
            name(s) of the author(s) of this dataset. BNy default, name of the computer
            note where this dataset is
            created.
        description : str, optional.
            A optional description of the nd-dataset. A shorter alias is `desc` .
        history : str, optional.
            A string to add to the object history.
        copy : bool, optional
            Perform a copy of the passed object. Default is False.

        See Also
        --------
        NDDataset : Object which subclass  `NDArray` with the addition of coordinates.

        Examples
        --------
        >>> from spectrochempy import NDComplexArray
        >>> myarray = NDComplexArray([1. + 0j, 2., 3.])
        >>> myarray
        NDComplexArray: [complex128] unitless (size: 3)

        """
        super().__init__(data=data, **kwargs)

    def __eq__(self, other, attrs=None):
        if not isinstance(other, NDComplexArray):
            return super().__eq__(other, attrs)
        eq = super().__eq__(other, attrs)
        if eq is NotImplemented or not eq:
            return eq
        return self._dtype == other._dtype and self._interleaved == other._interleaved

    # ----------------------------------------------------------------------------------
    # validators
    # ----------------------------------------------------------------------------------
    @validate("_data")
    def _data_validate(self, proposal):
        # validation of the _data attribute
        # overrides the NDArray method

        data = proposal["value"]

        if data is None:
            return data

        # cast to the desired type
        if self._dtype is not None:
            if self._dtype == data.dtype:
                pass  # nothing more to do

            elif (
                not self._initializing
                and self._dtype.kind in "biufc"
                and data.dtype.kind in "biufc"
                and (self._dtype not in TYPE_COMPLEX or data.dtype.kind == "c")
            ):
                # Reassigning numeric data onto an already-initialized or copied
                # dataset (e.g., copy-then-assign functions, concatenation, or
                # in-place arithmetic): promote instead of downcasting back to
                # the source dtype or reinterpreting complex data as interleaved.
                with contextlib.suppress(TypeError, ValueError):
                    promoted = np.result_type(self._dtype, data.dtype)
                    if promoted != data.dtype:
                        data = data.astype(promoted, copy=False)
                    self._dtype = (
                        None
                        if promoted == np.float64 or promoted in TYPE_COMPLEX
                        else promoted
                    )

            elif self._dtype in TYPE_COMPLEX:
                data = self._make_complex(data)

            elif self._dtype not in TYPE_COMPLEX:
                # Standard numpy dtype (float, int, etc.) — cast to it.
                # Plugin-provided dtypes fall through silently.
                with contextlib.suppress(TypeError, ValueError):
                    data = data.astype(np.dtype(self._dtype), copy=False)

        elif data.dtype not in TYPE_COMPLEX and data.dtype.kind != "c":
            if (
                not self._initializing
                and self._data is not None
                and data.dtype.kind in "biufc"
            ):
                # Reassigning wider numeric data (e.g., longdouble) onto an
                # already-populated default-float64 dataset or its copy:
                # promote rather than narrowing back to float64.
                with contextlib.suppress(TypeError, ValueError):
                    promoted = np.result_type(np.float64, data.dtype)
                    if promoted != data.dtype:
                        data = data.astype(promoted, copy=False)
                    if promoted != np.float64:
                        self._dtype = None if promoted in TYPE_COMPLEX else promoted
            else:
                # By default data are float64 if the dtype is not fixed.
                # Plugin-provided dtypes fall through silently.
                with contextlib.suppress(TypeError, ValueError):
                    data = data.astype(np.float64, copy=False)

        # return the validated data
        if self._copy:
            return data.copy()
        return data

    # ----------------------------------------------------------------------------------
    # read-only properties / attributes
    # ----------------------------------------------------------------------------------
    @property
    def has_complex_dims(self):
        """
        True if at least one of the `data` array dimension is complex.

        (Readonly property).
        """
        if self._data is None:
            return False

        return self._data.dtype in TYPE_COMPLEX or self._data.dtype.kind == "c"

    @property
    def is_complex(self):
        """True if the 'data' are complex (Readonly property)."""
        if self._data is None:
            return False
        return self._data.dtype in TYPE_COMPLEX or self._data.dtype.kind == "c"

    @property
    def is_interleaved(self):
        """
        True if the `data` array is complex with interleaved data.

        (Readonly property).
        """
        if self._data is None:
            return False
        return self._interleaved

    @property
    def is_masked(self):
        """
        True if the `data` array has masked values.

        (Readonly property).
        """
        return super().is_masked

    @property
    def real(self):
        """
        The array with real component of the `data` .

        (Readonly property).
        """
        new = self.copy()
        ma = new.masked_data
        if not new.has_complex_dims:
            return new

        if ma.dtype in TYPE_FLOAT:
            new._data = ma
        elif ma.dtype in TYPE_COMPLEX or ma.dtype.kind == "c":
            new._dtype = None if ma.real.dtype == np.float64 else ma.real.dtype
            new._data = ma.real
        else:
            raise TypeError(f"dtype {ma.dtype!s} not recognized")

        if isinstance(ma, np.ma.masked_array):
            new._mask = ma.mask
        return new

    @property
    def imag(self):
        """
        The array with imaginary component of the `data` .

        (Readonly property).
        """
        new = self.copy()
        ma = new.masked_data
        if not new.has_complex_dims:
            return None

        if ma.dtype in TYPE_FLOAT:
            new._data = np.zeros_like(ma.data)
        elif ma.dtype in TYPE_COMPLEX or ma.dtype.kind == "c":
            new._dtype = None if ma.imag.dtype == np.float64 else ma.imag.dtype
            new._data = ma.imag.data
        else:
            raise TypeError(f"dtype {ma.dtype!s} not recognized")

        if isinstance(ma, np.ma.masked_array):
            new._mask = ma.mask
        return new

    @property
    def limits(self):
        """Range of the data."""
        if self.data is None:
            return None

        if self.data.dtype in TYPE_COMPLEX or self.data.dtype.kind == "c":
            return [self.data.real.min(), self.data.imag.max()]
        return [self.data.min(), self.data.max()]

    # ----------------------------------------------------------------------------------
    # Public methods
    # ----------------------------------------------------------------------------------
    def set_complex(self, inplace=False):
        """
        Set the object data as complex.

        When nD-dimensional array are set to complex, we assume that it is along the
        first dimension.
        Two succesives rows are merged to form a complex rows. This means that the
        number of row must be even
        If the complexity is to be applied in other dimension, either transpose/swapdims
        your data before applying this
        function in order that the complex dimension is the first in the array.

        Parameters
        ----------
        inplace : bool, optional, default=False
            Flag to say that the method return a new object (default)
            or not (inplace=True).

        Returns
        -------
        NDComplexArray
            Same object or a copy depending on the `inplace` flag.

        See Also
        --------
        has_complex_dims, is_complex

        """
        new = self.copy() if not inplace else self  # default is to return a new array

        if new.has_complex_dims:
            # not necessary in this case, it is already complex
            return new

        new._data = new._make_complex(new._data)

        return new

    def transpose(self, *dims, inplace=False):
        """
        Transpose the complex array.

        Parameters
        ----------
        dims : int, str or tuple of int or str, optional, default=(0,)
            Dimension names or indexes along which the method should be applied.
        inplace : bool, optional, default=False
            Flag to say that the method return a new object (default)
            or not (inplace=True)

        Returns
        -------
        transposed
            Same object or a copy depending on the `inplace` flag.

        """
        return super().transpose(*dims, inplace=inplace)

    def swapdims(self, dim1, dim2, inplace=False):
        """
        Swap dimension the complex array.

        swapdims and swapaxes are alias.

        Parameters
        ----------
        dim1 : int or str
            Name or index of the first dimension.
        dim2 : int or str
            Name or index of the second dimension.
        inplace : bool, optional, default=False
            Flag to say that the method return a new object (default)
            or not (inplace=True)

        Returns
        -------
        NDComplexArray
            Array with the two dimensions exchanged. This is the same object
            when `inplace=True`; otherwise, it is a copy.

        """
        return super().swapdims(dim1, dim2, inplace=inplace)

    # ----------------------------------------------------------------------------------
    # private methods
    # ----------------------------------------------------------------------------------
    def _str_shape(self):
        if self.is_empty:
            return "         size: 0\n"

        out = ""
        cplx = [False] * self.ndim
        display_flags = self._display_complex_dim_flags()
        if display_flags is not None:
            cplx = display_flags
        elif self.is_complex:
            cplx[-1] = True

        shcplx = (
            x
            for x in itertools.chain.from_iterable(
                list(zip(self.dims, self.shape, cplx, strict=False)),
            )
        )

        shape = (
            (", ".join(["{}:{}{}"] * self.ndim))
            .format(*shcplx)
            .replace("False", "")
            .replace("True", "(complex)")
        )

        size = self.size
        sizecplx = "" if not self.has_complex_dims else " (complex)"

        out += (
            f"         size: {size}{sizecplx}\n"
            if self.ndim < 2
            else f"        shape: ({shape})\n"
        )

        return out

    def _display_complex_dim_flags(self):
        """Return plugin-provided complex dimension flags for display, if any."""
        from spectrochempy.plugins import manager as manager_module  # noqa: PLC0415

        handler = manager_module.plugin_manager.registry.get_handler(
            "display.complex_dim_flags"
        )
        if handler is None:
            return None
        try:
            flags = handler(self)
        except Exception:
            return None
        if flags is None:
            return None
        if isinstance(flags, (str, bytes)):
            return None
        try:
            flags = list(flags)
        except TypeError:
            return None
        if len(flags) != self.ndim:
            return None
        if not all(isinstance(flag, (bool, np.bool_)) for flag in flags):
            return None
        return [bool(flag) for flag in flags]

    def _plugin_display_values(self, sep="\n", ufmt=" {:~P}"):
        """Return plugin-provided display values, if any."""
        from spectrochempy.plugins import manager as manager_module  # noqa: PLC0415

        handler = manager_module.plugin_manager.registry.get_handler(
            "display.array_values"
        )
        if handler is None:
            return None
        try:
            return handler(self, sep=sep, ufmt=ufmt)
        except Exception:
            return None

    def _format_display_values(self, sep="\n", ufmt=" {:~P}"):
        """Format array values for terminal and HTML display paths."""
        plugin_values = self._plugin_display_values(sep=sep, ufmt=ufmt)
        if plugin_values is not None:
            return plugin_values

        units = ufmt.format(self.units) if self.has_units else ""

        text = ""
        if not self.has_complex_dims:  # case of pure real data
            if self._data is not None:
                data = self.umasked_data
                if isinstance(data, Quantity):
                    data = data.magnitude
                text += _format_array_values(
                    data,
                    is_masked=self.is_masked,
                    dtype=self.dtype,
                    sep=sep,
                    prefix="",
                    units=units,
                )
            return text

        for pref in ("R", "I"):
            if self._data is not None:
                component = self.copy()
                comp_data = (
                    component._data.real if pref == "R" else component._data.imag
                )
                component._dtype = (
                    None if comp_data.dtype == np.float64 else comp_data.dtype
                )
                component._data = comp_data
                data = component.umasked_data
                if isinstance(data, Quantity):
                    data = data.magnitude
                text += _format_array_values(
                    data,
                    is_masked=self.is_masked,
                    dtype=self.dtype,
                    sep=sep,
                    prefix=pref,
                    units=units,
                )

        return text

    def _str_value(self, sep="\n", ufmt=" {:~P}", header="       values: ... \n"):
        if self.is_empty:
            return header + "{}".format(textwrap.indent("empty", " " * 9))
        text = self._format_display_values(sep=sep, ufmt=ufmt)

        out = "          DATA \n"
        out += f"        title: {self.title}\n" if self.title else ""
        out += header
        out += "\0{}\0".format(textwrap.indent(text.strip(), " " * 9))
        return out.rstrip()  # remove the trailings '\n'

    def _make_complex(self, data):
        dtype = self._dtype
        target = (
            dtype
            if dtype is not None and dtype.kind == "c"
            else np.dtype(np.complex128)
        )
        if data.dtype in TYPE_COMPLEX or data.dtype.kind == "c":
            return data.astype(target, copy=False)

        if data.shape[-1] % 2 != 0:
            raise ValueError(
                "An array of real data to be transformed to complex must have an even "
                "number of columns!.",
            )

        data = data.astype(np.empty((), dtype=target).real.dtype)

        # to work the data must be in C order
        fortran = np.isfortran(data)
        if fortran:
            data = np.ascontiguousarray(data)

        data = data.view(target)

        # restore the previous order
        data = np.asfortranarray(data) if fortran else np.ascontiguousarray(data)

        if dtype != target:
            self._dtype = None
        return data

    # ----------------------------------------------------------------------------------
    # special methods
    # ----------------------------------------------------------------------------------
    def __setitem__(self, items, value):
        super().__setitem__(items, value)
