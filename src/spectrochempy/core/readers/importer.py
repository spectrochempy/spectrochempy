# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Define a generic class to import directories, files, and contents."""

__all__ = ["read", "read_dir"]  # , "read_remote"]

import io
import re
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from warnings import warn
from zipfile import ZipFile

import numpy as np
import requests
import yaml
from pint.errors import PintError
from traitlets import Dict
from traitlets import HasTraits
from traitlets import List
from traitlets import Type
from traitlets import Unicode

from spectrochempy.core.dataset.coordset import CoordSet
from spectrochempy.core.readers.filetypes import registry
from spectrochempy.core.units import Quantity
from spectrochempy.core.units import ur
from spectrochempy.processing.transformation.concatenate import (
    _coordinate_for_dimension,
)
from spectrochempy.processing.transformation.concatenate import (
    _coordinate_representation,
)
from spectrochempy.processing.transformation.concatenate import concatenate
from spectrochempy.processing.transformation.concatenate import stack
from spectrochempy.utils._logging import debug_
from spectrochempy.utils._logging import info_
from spectrochempy.utils._logging import warning_
from spectrochempy.utils.exceptions import DimensionsCompatibilityError
from spectrochempy.utils.exceptions import ProtocolError
from spectrochempy.utils.exceptions import SpectroChemPyError
from spectrochempy.utils.exceptions import SpectroChemPyImportWarning
from spectrochempy.utils.exceptions import UnsupportedOriginError
from spectrochempy.utils.exceptions import WrongFileFormatError
from spectrochempy.utils.file import check_filename_to_open
from spectrochempy.utils.file import get_directory_name
from spectrochempy.utils.file import get_filenames
from spectrochempy.utils.file import pathclean
from spectrochempy.utils.jsonutils import UNSAFE_LEGACY_LOADING_MESSAGE
from spectrochempy.utils.meta import Meta
from spectrochempy.utils.objects import ScpObjectList

_IMPORT_DEPTH = ContextVar("spectrochempy_import_depth", default=0)


@contextmanager
def _import_session():
    """Track nested import assembly without sharing state between contexts."""
    token = _IMPORT_DEPTH.set(_IMPORT_DEPTH.get() + 1)
    try:
        yield
    finally:
        _IMPORT_DEPTH.reset(token)


# --------------------------------------------------------------------------------------
class Importer(HasTraits):
    # Private Importer class

    objtype = Type()
    datasets = List()
    files = Dict()
    default_key = Unicode()
    protocol = Unicode()

    protocols = Dict()
    filetypes = Dict()

    def __init__(self):
        super().__init__()

        self._skip_unreadable = False
        self._skipped = []
        self.filetypes = dict(registry.filetypes)
        temp = list(zip(*registry.filetypes, strict=False))
        temp.reverse()
        self.protocols = dict(zip(*temp, strict=False))

        #  add alias

        self.alias = dict(registry.aliases)

    @_import_session()
    def __call__(self, *args, **kwargs):
        self.datasets = []
        self._skipped = []
        self.default_key = kwargs.pop("default_key", ".scp")
        # Set by _read_dir, which itself raises when no file at all can be read.
        skip_requested = kwargs.pop("_skip_unreadable", False)

        if (
            "merge" not in kwargs
            and args
            and len(args) == 1
            and isinstance(args[0], list | tuple)
        ):
            # if merge is not specified, but the args are provided as a single list,
            # then we are supposed to merge the datasets. If merge is specified then
            # it has priority.
            # This is not useful for the 1D datasets, as if they are compatible they
            # are merged automatically
            kwargs["merge"] = True

        args, kwargs = self._setup_objtype(*args, **kwargs)
        res = check_filename_to_open(*args, **kwargs)
        if res:
            # Normal return
            self.files = res
        else:
            # Cancel in dialog!
            return None

        self._skip_unreadable = skip_requested or (
            sum(len(files) for files in self.files.values()) > 1
        )

        for key in self.files:
            if key == "frombytes":
                # here we need to read contents
                for filename, content in self.files[key].items():
                    files_ = check_filename_to_open(filename)
                    kwargs["content"] = content
                    key_ = list(files_.keys())[0]
                    self._switch_protocol(key_, files_, **kwargs)
                if len(self.datasets) > 1:
                    self.datasets = merge_datasets(self.datasets, **kwargs)

            elif (
                key
                and key[1:]
                not in list(zip(*registry.filetypes, strict=False))[0]
                + list(zip(*registry.aliases, strict=False))[0]
            ):
                filename = self.files[key][0]
                requested_protocol = kwargs.get("protocol")
                if requested_protocol == "ALL":
                    requested_protocol = None
                requested = (
                    f" with protocol='{requested_protocol}'"
                    if requested_protocol is not None
                    else ""
                )
                available = ", ".join(
                    f"'{item}'" for item in sorted(set(self.protocols.values()))
                )
                raise WrongFileFormatError(
                    f"Cannot read '{filename}'{requested}: detected file type "
                    f"'{key}' is unsupported.\n"
                    f"Supported protocols are: {available}."
                )
            else:
                # here files are read / or remotely from the disk using filenames
                self._switch_protocol(key, self.files, **kwargs)

        if self._skipped and not self.datasets and not skip_requested:
            raise self._skipped[0]

        # Directory discovery groups files by extension. Merge compatible results
        # across those groups only after all readers have completed.
        if (
            kwargs.get("merge", False)
            and len(self.files) > 1
            and len(self.datasets) > 1
        ):
            groups = group_datasets_by_origin(self.datasets)
            merged = []
            for group in groups.values():
                merged.extend(merge_datasets(group, **kwargs))
            self.datasets = merged

        if _IMPORT_DEPTH.get() == 1:
            for dataset in self.datasets:
                dataset.__dict__.pop("_import_measurement_identity", None)
                dataset.__dict__.pop("_import_single_source", None)

        # now we will reset preference for this newly loaded datasets
        if len(self.datasets) > 0:
            if all(self.datasets) is None:
                return None

            # try:
            #     prefs = self.datasets[0].preferences
            #     prefs.reset()
            # except (FileNotFoundError, AttributeError):
            #     pass
        else:
            return None

        if len(self.datasets) == 1:
            nd = self.datasets[0]  # a single dataset is returned
            name = kwargs.pop("name", None)
            if name:
                nd.name = name
            return nd

        nds = self.datasets
        names = kwargs.pop("names", None)
        if names and len(names) == len(nds):
            for nd, name in zip(nds, names, strict=False):
                nd.name = name
        elif names and len(names) != len(nds):
            warn(
                "length of the `names` list and of the list of datasets mismatch - names not applied",
                stacklevel=2,
            )
        return ScpObjectList(
            sorted(
                nds,
                key=str,
            )
        )  # return a sorted list (sorted according to their string representation)

    def _setup_objtype(self, *args, **kwargs):
        # check if the first argument is an instance of NDDataset or Project

        args = list(args)
        if (
            args
            and hasattr(args[0], "_implements")
            and args[0]._implements() in ["NDDataset"]
        ):
            # the first arg is an instance of NDDataset
            object = args.pop(0)
            self.objtype = type(object)

        else:
            # by default returned objtype is NDDataset (import here to avoid circular import)
            from spectrochempy.core.dataset.nddataset import NDDataset

            self.objtype = kwargs.pop("objtype", NDDataset)

        return args, kwargs

    def _switch_protocol(self, key, files, **kwargs):
        protocol = kwargs.get("protocol")
        if protocol is not None and protocol != "ALL":
            if not isinstance(protocol, list):
                protocol = [protocol]
            detected_protocol = self.alias.get(key[1:], key[1:])
            if key and key[1:] not in protocol and detected_protocol not in protocol:
                raise ProtocolError(
                    protocol[0] if len(protocol) == 1 else protocol,
                    list(self.protocols.values()),
                    filename=files[key][0],
                    detected_protocol=detected_protocol,
                )

        datasets = []
        files[key] = sorted(files[key], key=str)
        for filename in files[key]:
            read_ = getattr(self, f"_read_{key[1:]}")

            dataset = None
            try:
                # read locally or using url if filename is an url
                dataset = read_(self.objtype(), filename, **kwargs)

            except (FileNotFoundError, OSError) as exc:
                local_only = kwargs.get("local_only", False)
                is_url = _is_url(filename)

                # Explicit URLs, given contents, existing local paths and errors reported
                # by a nested read cannot be found remotely: preserve the reader
                # error instead of obscuring it with a remote download attempt.
                # Only a missing file within an existing path of the data directory
                # (partially downloaded test or plugin data) is looked for remotely.
                local_path = None if is_url else pathclean(filename)
                if (
                    is_url
                    or kwargs.get("content") is not None
                    or getattr(exc, "_scp_read_failure", False)
                    or (
                        local_path is not None
                        and local_path.exists()
                        and not (
                            isinstance(exc, FileNotFoundError)
                            and _is_in_datadir(local_path)
                        )
                    )
                ):
                    self._reraise_or_skip(filename, exc)
                    continue

                # An explicitly local request cannot use the fallback.
                if local_only:
                    raise FileNotFoundError from exc

                # else, we try on github
                try:
                    # Try to get the file from github
                    kwargs["read_method"] = read_
                    info_(
                        "File/directory not found locally: Attempt to download it from "
                        "the GitHub repository `spectrochempy_data`...",
                    )
                    dataset = _read_remote(self.objtype(), filename, **kwargs)

                except Exception as e:
                    self._reraise_or_skip(filename, e)

            except Exception as exc:
                self._reraise_or_skip(filename, exc)

            if dataset is not None:
                if not isinstance(dataset, list):
                    datasets.append(dataset)
                else:
                    datasets.extend(dataset)

        if len(datasets) > 1:
            datasets = merge_datasets(datasets, **kwargs)
            # if kwargs.get("merge", False):
            #     datasets[0].name = pathclean(filename).stem
            #     datasets[0].filename = pathclean(filename)

        self.datasets.extend(datasets)

    def _reraise_or_skip(self, filename, exc):
        # Reading a single file raises the reader error. Among several files, an
        # unreadable file is skipped with a warning, unless the error concerns the
        # call itself rather than the file.
        exc.add_note(f"Raised while reading '{filename}'.")
        exc._scp_read_failure = True
        if not self._skip_unreadable or _is_call_error(exc):
            raise exc
        _warn_skipped_file(filename, exc)
        self._skipped.append(exc)


# DECORATORS
# --------------------------------------------------------------------------------------
def _importer_method(func):
    # Decorator to define a given read function as belonging to Importer
    debug_(f"defining {func.__name__} as a method of Importer")
    setattr(Importer, func.__name__, staticmethod(func))
    return func


# --------------------------------------------------------------------------------------
# Public Generic Read function
# --------------------------------------------------------------------------------------


def read(*paths, **kwargs):
    r"""
    Read data from various file formats.

    This is the central user-facing entry point for SpectroChemPy file import.
    In the current API convention, ``read()`` is the generic dispatcher while
    namespace readers such as ``scp.omnic.read(...)``, ``scp.opus.read(...)``,
    ``scp.matlab.read(...)``, or plugin readers provide the explicit
    format-specific forms. Use ``read()`` when automatic format detection is
    desired and use a namespace reader when the data source is already known.

    `read()` generally detects the file format from the filename extension and
    then delegates to the corresponding public reader implementation. You can
    bypass detection by passing the ``protocol`` keyword explicitly.

    Depending on the input, `read()` may return either a single `NDDataset` or
    a list-like `ScpObjectList`. The latter occurs when several datasets are
    discovered and not merged into one result. In that case, helper features
    such as ``.names``, ``.select_largest()``, ``.select_by_name()``,
    ``.filter_by_ndim()``, and ``.filter_by_shape()`` provide an idiomatic
    public way to inspect and select the desired dataset without dropping down
    to ad hoc list-handling code.

    Parameters
    ----------
    *paths : `str`, `~pathlib.Path` object objects or valid urls, optional
        The data source(s) can be specified by the name or a list of name for the
        file(s) to be loaded:

        - e.g., ( filename1, filename2, ...,  kwargs )

        If the list of filenames are enclosed into brackets:

        - e.g., ( [filename1, filename2, ...], kwargs )

        The returned datasets are merged to form a single dataset,
        except if ``merge`` is set to ``False``.
    **kwargs : keyword parameters, optional
        See Other Parameters.

    Returns
    -------
    object : `NDDataset` or `ScpObjectList` of `NDDataset`
        The returned dataset(s). When several datasets are returned without
        merging, the result is a list-like `ScpObjectList` with convenience
        helpers such as ``.names``, ``.select_largest()``,
        ``.select_by_name()``, ``.filter_by_ndim()``, and
        ``.filter_by_shape()``.

    Other Parameters
    ----------------
    content : `bytes` object, optional
        Instead of passing a filename for further reading, a bytes content can be
        directly provided as bytes objects.
        The most convenient way is to use a dictionary. This feature is particularly
        useful for a web application to handle drag and drop of files into a
        Browser.
    csv_delimiter : `str`, optional, default: `~spectrochempy.preferences.csv_delimiter`
        Set the column delimiter in CSV file.
    description : `str`, optional
        A custom description.
    directory : `~pathlib.Path` object objects or valid urls, optional
        From where to read the files.
    download_only: `bool`, optional, default: `False`
        Used only when url are specified.  If True, only downloading and saving of the
        files is performed, with no attempt to read their content.
    merge : `bool`, optional, default: `False`
        Assemble compatible observations: stack 1D inputs or concatenate
        higher-dimensional inputs along their first dimension. Ordered dimension
        names and every retained coordinate must agree, including labels and
        alternative coordinates. Compatible coordinate units are converted only
        for comparison; the first input's coordinate is retained. Numeric values
        must be finite and agree within eight float64 epsilons relatively, with
        no absolute or instrumental tolerance. Shifted, reversed, missing or
        incompatible retained axes remain in separate groups with a warning.
        No interpolation or reordering of a retained axis is performed. Reader
        restrictions and origin/shape grouping still apply. Multiple groups are
        returned as a `ScpObjectList`; ``merge=True`` does not guarantee a single
        dataset. Contradictions between recognized absorbance, transmittance
        and Kubelka-Munk signal units, or recognized JCAMP modality declarations,
        also keep inputs separate. Missing/unknown identities are not inferred
        from vendor origins or free-text titles. The explicit `stack` and
        `concatenate` operations are unchanged.
    origin : str, optional
        If provided it may be used to define the type of experiment: e.g., 'ir', 'raman',..
        or the origin of the data, e.g., 'omnic', 'opus', ... It is often provided by the reader
        automatically, but can be set manually.

        It is used, for instance, when reading a directory with different types of
        files and merging compatible datasets into separate groups by origin.

        It is also used when reading with the CSV protocol. In order to properly interpret CSV file
        it can be necessary to set the origin of the spectra. Up to now only ``'omnic'`` and ``'tga'``
        have been implemented.
    pattern : `str`, optional
        A pattern to filter the files to read.

        .. versionadded:: 0.7.2
    protocol : `str`, optional
        ``Protocol`` used for reading, for example ``'scp'``, ``'omnic'``,
        ``'opus'``, ``'matlab'``, ``'jcamp'``, ``'csv'`` or a plugin-provided
        protocol. If not provided, the correct protocol is inferred whenever
        possible from the filename extension.
    read_only: `bool`, optional, default: `True`
        Used only when url are specified.  If True, saving of the
        files is performed in the current directory, or in the directory specified by
        the directory parameter.
    recursive : `bool`, optional, default: `False`
        Read also in subfolders.
    replace_existing: `bool`, optional, default: `False`
        Used only when url are specified. By default, existing files are not replaced
        so not downloaded.
    sortbydate : `bool`, optional, default: `True`
        Sort multiple filename by acquisition date.

    See Also
    --------
    :func:`spectrochempy.read_zip` : Read Zip archives (containing spectrochempy readable files)
    :func:`spectrochempy.read_dir` : Read an entire directory.
    :func:`spectrochempy.read_opus` : Read OPUS spectra.
    :func:`spectrochempy.read_labspec` : Read Raman LABSPEC spectra (:file:`.txt`).
    :func:`spectrochempy.read_omnic` : Read Omnic spectra (:file:`.spa`, :file:`.spg`, :file:`.srs`).
    :func:`spectrochempy.read_soc` : Read Surface Optics Corp. files (:file:`.ddr`, :file:`.hdr`, or :file:`.sdr`).
    :func:`spectrochempy.read_spc` : Read Galactic files (:file:`.spc`).
    :func:`spectrochempy.read_quadera` : Read a Pfeiffer Vacuum's QUADERA mass spectrometer software file.
    :func:`spectrochempy.read_csv` : Read CSV files (:file:`.csv`).
    :func:`spectrochempy.read_matlab` : Read Matlab files (:file:`.mat`, :file:`.dso`).
    :func:`spectrochempy.read_wire` : Read Renishaw Wire files (:file:`.wdf`).

    Examples
    --------
    Reading a single OPUS file  (providing a windows type filename relative
    to the default `~spectrochempy.preferences.datadir` )

    >>> scp.read('irdata\\OPUS\\test.0000')
    NDDataset: [float64] a.u. (shape: (y:1, x:2567))

    Reading a single OPUS file  (providing a unix/python type filename relative
    to the default ``datadir`` )
    Note that here read_opus is called as a classmethod of the NDDataset class

    >>> scp.read('irdata/OPUS/test.0000')
    NDDataset: [float64] a.u. (shape: (y:1, x:2567))

    Single file specified with pathlib.Path object

    >>> from pathlib import Path
    >>> folder = Path('irdata/OPUS')
    >>> p = folder / 'test.0000'
    >>> scp.read(p)
    NDDataset: [float64] a.u. (shape: (y:1, x:2567))

    Multiple files not merged (return a list-like multi-dataset result).
    Note that a directory is specified

    >>> le = scp.read('test.0000', 'test.0001', 'test.0002', directory='irdata/OPUS')
    >>> len(le)
    3
    >>> names = le.names
    >>> len(names)
    3
    >>> le[0]
    NDDataset: [float64] a.u. (shape: (y:1, x:2567))

    Multiple files merged as the `merge` keyword is set to true

    >>> scp.read('test.0000', 'test.0001', 'test.0002', directory='irdata/OPUS', merge=True)
    NDDataset: [float64] a.u. (shape: (y:3, x:2567))

    Multiple files to merge : they are passed as a list instead of using the keyword

    >>> scp.read(['test.0000', 'test.0001', 'test.0002'], directory='irdata/OPUS')
    NDDataset: [float64] a.u. (shape: (y:3, x:2567))

    Multiple files not merged : they are passed as a list but `merge` is set to false

    >>> le = scp.read(['test.0000', 'test.0001', 'test.0002'], directory='irdata/OPUS', merge=False)
    >>> len(le)
    3
    >>> largest = le.select_largest()
    >>> largest.shape
    (1, 2567)

    Read without a filename. This has the effect of opening a dialog for file(s)
    selection

    >>> nd = scp.read()

    Read in a directory (assume that only OPUS files are present in the directory
    (else we must use the generic `read` function instead)

    >>> le = scp.read(directory='irdata/OPUS')
    >>> len(le)
    2
    >>> largest = le.select_largest()
    >>> largest.ndim
    2

    Again we can use merge to stack all 4 spectra if they have compatible dimensions.

    >>> scp.read(directory='irdata/OPUS', merge=True)
    [NDDataset: [float64] a.u. (shape: (y:1, x:2567)), NDDataset: [float64] a.u. (shape: (y:4, x:2567))]
    """

    importer = Importer()

    protocol = kwargs.get("protocol")
    available_protocols = list(importer.protocols.values())
    available_protocols.extend(
        list(importer.alias.keys()),
    )  # to handle variants of protocols
    if protocol is None:
        kwargs["filetypes"] = list(importer.filetypes.values())
        kwargs["protocol"] = "ALL"
        default_filter = kwargs.get("default_filter")
        if default_filter is not None:
            kwargs["default_filter"] = importer.filetypes[default_filter]
    else:
        try:
            kwargs["filetypes"] = [importer.filetypes[protocol]]
        except KeyError as e:
            filename = paths[0] if paths else None
            if isinstance(filename, dict) and filename:
                filename = next(iter(filename))
            raise ProtocolError(
                protocol,
                list(importer.protocols.values()),
                filename=filename,
            ) from e

    return importer(*paths, **kwargs)


# for some reasons the doctring.getsection modify the signature of the function
# when used as a decorator, so we use it as a function


def read_dir(directory=None, **kwargs):
    r"""
    Read an entire directory.

    Open a list of readable files in a and store data/metadata in a dataset or a list of
    datasets according to the following rules :

    - 2D spectroscopic data (e.g. valid .spg files or matlab arrays, etc...) from
      distinct files are stored in distinct ``NDDataset`` objects.
    - 1D spectroscopic data (e.g., :file:`.spa` files) in a given directory are merged
      into single `NDDataset`, providing their unique dimension are compatible.
      If not, an error is generated.
    - files with an unsupported extension are ignored.
    - a file with a supported extension that cannot be read is skipped with a
      warning giving its name and the error. If no file can be read, the error of
      the first unreadable file is raised. Errors about the call rather than the
      file (unsupported protocol or origin, legacy file requiring
      ``allow_unsafe_legacy=True``) are always raised.

    Parameters
    ----------
    directory : str or pathlib
        Folder where are located the files to read.

    Returns
    -------
    object : `NDDataset` or `ScpObjectList` of `NDDataset`
        The returned dataset(s). When several datasets are returned without
        merging, the result is a list-like `ScpObjectList` with convenience
        helpers such as ``.names``, ``.select_largest()``,
        ``.select_by_name()``, ``.filter_by_ndim()``, and
        ``.filter_by_shape()``.
        Depending on the python version, the order of the datasets in the list
        may change.

    See Also
    --------
    :func:`spectrochempy.read` : Generic reader inferring protocol from the filename extension.
    :func:`spectrochempy.read_zip` : Read Zip archives (containing spectrochempy readable files)
    :func:`spectrochempy.read_opus` : Read OPUS spectra.
    :func:`spectrochempy.read_labspec` : Read Raman LABSPEC spectra (:file:`.txt`).
    :func:`spectrochempy.read_omnic` : Read Omnic spectra (:file:`.spa`, :file:`.spg`, :file:`.srs`).
    :func:`spectrochempy.read_soc` : Read Surface Optics Corps. files (:file:`.ddr` , :file:`.hdr` or :file:`.sdr`).
    :func:`spectrochempy.read_spc` : Read Galactic files (:file:`.spc`).
    :func:`spectrochempy.read_quadera` : Read a Pfeiffer Vacuum's QUADERA mass spectrometer software file.
    :func:`spectrochempy.read_csv` : Read CSV files (:file:`.csv`).
    :func:`spectrochempy.read_matlab` : Read Matlab files (:file:`.mat`, :file:`.dso`).
    :func:`spectrochempy.read_wire` : Read Renishaw Wire files (:file:`.wdf`).

    Examples
    --------
    >>> scp.preferences.csv_delimiter = ','
    >>> A = scp.read_dir('irdata')
    >>> len(A)
    4
    >>> names = A.names
    >>> len(names)
    4
    >>> largest = A.select_largest()
    >>> largest.ndim
    2

    >>> B = scp.read_dir()

    """
    kwargs["iterdir"] = True
    importer = Importer()
    return importer(directory, **kwargs)


# ======================================================================================
# Private read functions
# ======================================================================================
@_importer_method
def _read_dir(*args, **kwargs):
    _, directory = args
    directory = get_directory_name(directory)
    files = get_filenames(directory, **kwargs) or {}
    datasets = []
    valid_extensions = (
        list(zip(*registry.filetypes, strict=False))[0]
        + list(zip(*registry.aliases, strict=False))[0]
    )
    skipped = []
    for key in [key for key in files if key[1:] in valid_extensions]:
        if key:
            importer = Importer()
            nd = importer(files[key], _skip_unreadable=True, **kwargs)
            skipped.extend(importer._skipped)
            if nd is not None:
                if not isinstance(nd, list):
                    nd = [nd]
                datasets.extend(nd)
    if skipped and not datasets:
        raise skipped[0]
    return datasets


@_importer_method
def _read_scp(*args, **kwargs):
    dataset, filename = args
    return dataset.load(filename, **kwargs)


@_importer_method
def _read_(*args, **kwargs):
    _, filename = args

    if kwargs.pop("remote", False):
        return Importer._read_remote(*args, **kwargs)
    if not filename or filename.is_dir():
        return Importer._read_dir(*args, **kwargs)
    raise FileNotFoundError


# ======================================================================================
# Private functions
# ======================================================================================
def _is_call_error(exc):
    # Errors on the requested protocol, origin or format, and the explicit opt-in
    # required for unsafe legacy files, are not skipped among several files.
    # Neither are scientific validation failures or warnings promoted to errors.
    return (
        isinstance(exc, Warning)
        or getattr(exc, "_scp_import_identity_failure", False)
        or isinstance(
            exc, ProtocolError | UnsupportedOriginError | WrongFileFormatError
        )
        or (
            isinstance(exc, SpectroChemPyError)
            and exc.args[:1] == (UNSAFE_LEGACY_LOADING_MESSAGE,)
        )
    )


def _is_in_datadir(path):
    from spectrochempy.application.preferences import preferences as prefs

    return path.resolve().is_relative_to(pathclean(prefs.datadir).resolve())


def _warn_skipped_file(filename, exc):
    cls = type(exc)
    name = (
        cls.__qualname__
        if cls.__module__ == "builtins"
        else f"{cls.__module__}.{cls.__qualname__}"
    )
    warning_(f"Skipped '{filename}': {name}: {exc}")


def _is_url(filename):
    return (
        isinstance(filename, str)
        and re.match(r"http[s]?:[\/]{2}", filename) is not None
    )


def _openfid(filename, mode="rb", **kwargs):
    # Return a file ID

    # Check if Content has been passed?
    content = kwargs.get("content", False)

    # default encoding
    encoding = "utf-8"

    if _is_url(filename):
        # by default, we set the read_only flag to True when reading remote url
        kwargs["read_only"] = kwargs.get("read_only", True)

        # use request to read the remote content
        r = requests.get(filename, allow_redirects=True, timeout=10)
        r.raise_for_status()
        content = r.content
        encoding = r.encoding

    else:
        # Transform filename to a Path object is not yet the case
        filename = pathclean(filename)

    # Create the file ID
    if content:
        # if a content has been passed, then it has priority
        fid = (
            io.BytesIO(content)
            if mode == "rb"
            else io.StringIO(content.decode(encoding))
        )
    else:
        fid = open(filename, mode=mode)  # noqa: SIM115

    return fid, kwargs


def _write_downloaded_file(content, dst):
    if not dst.parent.exists():
        # create the eventually missing subdirectory
        dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(content)
    info_(f"{dst.name} has been downloaded and written in {dst.parent}")


def _get_url_content_and_save(url, dst, replace, read_only=False):
    if not replace and dst.exists():
        return None

    r = requests.get(url, allow_redirects=True, timeout=10)
    if r.status_code == 404:
        raise FileNotFoundError(f"Not found locally or at url: {url}")
    r.raise_for_status()

    if not read_only:
        _write_downloaded_file(r.content, dst)
    return r.content


def _download_full_testdata_directory():
    from spectrochempy.application.preferences import preferences as prefs

    datadir = prefs.datadir

    url = "https://github.com/spectrochempy/spectrochempy_data/archive/refs/heads/master.zip"

    resp = requests.get(url, timeout=10)
    resp.raise_for_status()
    zipfile = ZipFile(io.BytesIO(resp.content))
    files = [zipfile.open(file_name) for file_name in zipfile.namelist()]

    for file in files:
        name = file.name
        if name.endswith("/") or "testdata/" not in name:  # dir
            continue
        uncompressed = zipfile.read(name)
        p = list(pathclean(name).parts)[2:]
        dst = datadir.joinpath("/".join(p))
        _write_downloaded_file(uncompressed, dst)


def _download_from_github(path, dst, replace=False):
    # download on github (always save the downloaded files)
    relative_path = str(pathclean(path).as_posix())
    path = (
        f"https://github.com/spectrochempy/spectrochempy_data/raw/master/"
        f"testdata/{relative_path}"
    )

    # first determine if it is a directory
    r = requests.get(path + "/__index__", allow_redirects=True, timeout=10)
    index = None
    if r.status_code != 404:
        r.raise_for_status()
    if r.status_code == 200:
        index = yaml.safe_load(r.content)

    if index is None:
        return _get_url_content_and_save(path, dst, replace)

    # download folder
    for filename in index["files"]:
        _get_url_content_and_save(f"{path}/{filename}", dst / filename, replace)
    for folder in index["folders"]:
        _download_from_github(f"{relative_path}/{folder}", dst / folder)
    return None


def _is_relative_to(path, base):
    # try to emulate the pathlib is_relative_to method which does not work on python
    # 3.7 (needed for Colab!)
    # TODO: check as Colab is updated to 3.10
    pparts = path.parts
    bparts = base.parts
    if bparts[-1] in pparts:
        idx = pparts.index(bparts[-1])
        pparts_base = pparts[: idx + 1]
        return pparts_base == bparts
    return False


def _relative_to(path, base):
    pparts = path.parts
    bparts = base.parts
    if bparts[-1] in pparts:
        idx = pparts.index(bparts[-1])
        return pathclean("/".join(pparts[idx + 1 :]))
    raise ValueError(
        f"'{path}' is not in the subpath of '{base}' OR one path is "
        f"relative and the other absolute.",
    )


@_importer_method
def _read_remote(*args, **kwargs):
    from spectrochempy.application.preferences import preferences as prefs

    datadir = prefs.datadir
    dataset, path = args
    kwargs["merge"] = kwargs.get("merge", False)  # by default, no attempt to merge
    read_method = kwargs.pop("read_method", read)
    download_only = kwargs.pop("download_only", False)
    replace = kwargs.pop(
        "replace_existing",
        False,
    )  # by default we download only if needed.

    # downloaded file
    # we try to download the github testdata
    path = pathclean(path)
    requested_path = path
    download_root = None

    try:
        from spectrochempy.plugins import manager as manager_module  # noqa: PLC0415

        handler = manager_module.plugin_manager.registry.get_handler(
            "importer.remote_download_target"
        )
    except Exception:  # noqa: BLE001
        handler = None
    if handler is not None:
        target = handler(path, **kwargs)
        if target is not None:
            download_root = pathclean(target)
            path = download_root

    if _is_relative_to(path, datadir):
        # try to make it relative for remote downloading on github
        relative_path = _relative_to(path, datadir)
    else:
        # assume it is already relative
        relative_path = path

    # Try to download it
    dst = datadir / relative_path
    if dst.name == "testdata":
        # we are going to download the whole testdata directory
        # -> use a faster method
        _download_full_testdata_directory()
        return None
    content = _download_from_github(relative_path, dst, replace)

    if not download_only:
        if content is None:
            if download_root is not None:
                return read_method(
                    dataset,
                    dst / _relative_to(requested_path, download_root),
                    **kwargs,
                )
            return read_method(dataset, dst, **kwargs)
        return read_method(dataset, dst, content=content, **kwargs)
    return None


# Utilities
# --------------------------------------------------------------------------------------
def group_datasets_by_origin(datasets):
    """
    Group datasets by their origin attribute.

    Parameters
    ----------
    datasets : list of NDDataset
        List of datasets to group

    Returns
    -------
    dict
        Dictionary with origin as key and list of datasets as value
    """
    groups = {}
    for ds in datasets:
        origin = getattr(ds, "origin", None)
        if origin not in groups:
            groups[origin] = []
        groups[origin].append(ds)
    return groups


def _import_coordinates_match(first, second):
    """Compare retained coordinate structure and physically equivalent values."""
    if first is None or second is None:
        return first is None and second is None
    if _coordinate_representation(first) != _coordinate_representation(second):
        return False
    if isinstance(first, CoordSet):
        return (
            first.default_index == second.default_index
            and first.names == second.names
            and all(
                _import_coordinates_match(a, b)
                for a, b in zip(first.coords, second.coords, strict=True)
            )
        )
    if not np.array_equal(first.labels, second.labels):
        return False
    if first.units != second.units and (
        first.units is None
        or second.units is None
        or first.units.dimensionality != second.units.dimensionality
    ):
        return False
    if first.data is None:
        return first.units == second.units
    values = second.data
    if first.units != second.units:
        try:
            values = Quantity(values, second.units).to(first.units).magnitude
        except PintError:
            return False
    if np.shape(first.data) != np.shape(values):
        return False
    if not (np.isfinite(first.data).all() and np.isfinite(values).all()):
        return False
    if np.array_equal(first.data, values):
        return True
    if not (
        np.issubdtype(first.data.dtype, np.number)
        and np.issubdtype(values.dtype, np.number)
    ):
        return False
    return bool(
        np.allclose(first.data, values, rtol=8 * np.finfo(float).eps, atol=0)
        and np.allclose(values, first.data, rtol=8 * np.finfo(float).eps, atol=0)
    )


def _import_signal_quantity(dataset):
    """Identify explicitly named signal units without inferring free-text titles."""
    units = dataset.units
    if units is None or len(units._units) != 1:
        return None
    ((name, power),) = units._units.items()
    if power != 1:
        return None
    known = {
        "absorbance": "absorbance",
        "transmittance": "transmittance",
        "absolute_transmittance": "transmittance",
        "Kubelka_Munk": "Kubelka-Munk",
    }
    quantities = {
        known[root]
        for _prefix, root, _suffix in ur.parse_unit_name(name)
        if root in known
    }
    return next(iter(quantities)) if len(quantities) == 1 else None


def _import_jcamp_modality(dataset):
    """Read only recognized scalar JCAMP declarations, including native copies."""
    declared = dataset.meta.get("jcamp_data_type")
    if not isinstance(declared, str):
        return None
    return {
        "INFRARED SPECTRUM": "infrared",
        "RAMAN SPECTRUM": "Raman",
        "UV/VIS SPECTRUM": "UV-visible",
        "NMR SPECTRUM": "NMR spectrum",
        "NMR FID": "NMR FID",
    }.get(declared.strip().upper())


def _import_identity_values(dataset, key, identify):
    """Retain constraints across successive assembly passes within an import."""
    identified = identify(dataset)
    if identified is not None:
        return {identified}
    carried = getattr(dataset, "_import_measurement_identity", {})
    return set(carried.get(key, ()))


def _import_identities(datasets):
    """Snapshot core and plugin constraints before attempting any assembly."""
    from spectrochempy.plugins import manager as manager_module  # noqa: PLC0415

    handler = manager_module.plugin_manager.registry.get_handler(
        "importer.measurement_identity"
    )
    snapshots = {}
    for dataset in datasets:
        facts = dict(getattr(dataset, "_import_measurement_identity", {}))
        for key, identify in (
            ("signal quantities", _import_signal_quantity),
            ("declared JCAMP modalities", _import_jcamp_modality),
        ):
            facts[key] = _import_identity_values(dataset, key, identify)
        reason = None
        descriptor = handler(dataset) if handler is not None else None
        if descriptor is not None:
            if not isinstance(descriptor, dict) or set(descriptor) - {
                "constraints",
                "reason",
            }:
                raise ValueError("Invalid importer.measurement_identity descriptor")
            constraints = descriptor.get("constraints")
            reason = descriptor.get("reason")
            if (
                not isinstance(constraints, dict)
                or any(
                    not isinstance(key, str)
                    or "." not in key
                    or not key.strip()
                    or not isinstance(value, str)
                    or not value.strip()
                    for key, value in constraints.items()
                )
                or (
                    reason is not None
                    and (not isinstance(reason, str) or not reason.strip())
                )
            ):
                raise ValueError(
                    "Invalid importer.measurement_identity constraints or reason"
                )
            facts.update({key: {value} for key, value in constraints.items()})
        snapshots[id(dataset)] = (facts, reason)
    return snapshots


def _carry_import_identity(result, datasets, identities):
    """Preserve known constraints when generic combination metadata is cleared."""
    combined = {}
    for dataset in datasets:
        for key, values in identities[id(dataset)][0].items():
            combined.setdefault(key, set()).update(values)
    result._import_measurement_identity = {
        key: tuple(sorted(values)) for key, values in combined.items()
    }


def _import_merge_mismatch(first, second, identities):
    """Return why assembly would contradict retained geometry or known identity."""
    first_facts, first_reason = identities[id(first)]
    second_facts, second_reason = identities[id(second)]
    if first_reason or second_reason:
        return first_reason or second_reason
    for key in sorted(first_facts.keys() | second_facts.keys()):
        values = set(first_facts.get(key, ())) | set(second_facts.get(key, ()))
        if len(values) > 1:
            return f"{key} differ ({' versus '.join(sorted(values))})"
    if first.dims != second.dims:
        return "dimension names or order differ"
    retained = first.dims if first.ndim == 1 else first.dims[1:]
    for dim in retained:
        axis = first.dims.index(dim)
        if first.shape[axis] != second.shape[axis]:
            return f"sizes differ for retained dimension '{dim}'"
        first_refs = first.coordset.references if first.coordset is not None else {}
        second_refs = second.coordset.references if second.coordset is not None else {}
        if first_refs.get(dim) != second_refs.get(dim):
            return f"coordinate references differ for retained dimension '{dim}'"
        if not _import_coordinates_match(
            _coordinate_for_dimension(first, dim),
            _coordinate_for_dimension(second, dim),
        ):
            return f"coordinates differ for retained dimension '{dim}'"
    return None


def _grouping_warning(datasets, reason):
    origin = datasets[0].origin
    if not all(ds.origin == origin for ds in datasets):
        origin = None
    return SpectroChemPyImportWarning(
        "Imported datasets kept in separate groups: " + reason, origin=origin
    )


def _compatible_import_groups(datasets, identities, *, report=True):
    """Partition inputs without changing their spectral order or coordinates."""
    groups = []
    reasons = set()
    for dataset in datasets:
        for group in groups:
            mismatches = [
                _import_merge_mismatch(other, dataset, identities) for other in group
            ]
            if not any(mismatches):
                group.append(dataset)
                break
            reasons.update(reason for reason in mismatches if reason)
        else:
            groups.append([dataset])
    if report and len(groups) > 1:
        warn(
            _grouping_warning(datasets, "; ".join(sorted(reasons))),
            stacklevel=3,
        )
    return groups


def _restore_single_file_provenance(result, datasets, history):
    """
    Restore file-level provenance when every merged member comes from one read file.

    `concatenate` clears ``name`` and ``filename``, writes a generic
    description, and keeps ``meta`` and ``acquisition_date`` only when all
    inputs agree, because a multi-source result has no truthful single source. A reader that splits one file into several datasets (an OMNIC SPG
    group read with ``allow_inconsistent_x=True``) marks its members with a
    private token shared by that read only: when all merged members carry the
    same token, the merged group has a single truthful source. Equal file
    names alone are not enough (two ZIP members may share a base name).
    """
    tokens = {getattr(ds, "_import_single_source", None) for ds in datasets}
    if len(tokens) != 1 or None in tokens or not datasets[0].filename:
        return
    filename = pathclean(datasets[0].filename)
    result.filename = filename
    result.name = filename.stem

    descriptions = {ds.description for ds in datasets}
    if len(descriptions) == 1:
        result.description = descriptions.pop()

    dates = [ds._acquisition_date for ds in datasets if ds._acquisition_date]
    if dates:
        result._acquisition_date = min(dates)

    # Keep the metadata keys present in every member. A value shared by all
    # members is kept as is; a value that varies from one member to another
    # (e.g. the collection time of each spectrum) takes the last member's
    # value in file order, as the reader does for a consistent SPG group.
    meta = Meta()
    last = datasets[-1].meta
    for key in last:
        if all(key in ds.meta for ds in datasets[:-1]):
            setattr(meta, key, deepcopy(last[key]))
    result._meta = meta

    result.history = [f"{history} from {filename.name}"]


def merge_datasets(datasets, **kwargs):
    """Merge compatible retained grids along the observation dimension."""
    if not datasets:
        return datasets

    if kwargs.get("merge") is False:
        return datasets

    def has_explicit_jcamp_grid(dataset):
        data_type = dataset.meta.get("jcamp_data_type")
        if not isinstance(data_type, str):
            return False
        if data_type == "UV/VIS SPECTRUM":
            return True
        return getattr(dataset, "_read_raman_jcamp", False)

    if any(map(has_explicit_jcamp_grid, datasets)):
        other = [ds for ds in datasets if not has_explicit_jcamp_grid(ds)]
        merged_other = merge_datasets(other, **kwargs) if len(other) > 1 else other
        if len(merged_other) == len(other):
            return datasets
        result = []
        for ds in datasets:
            if has_explicit_jcamp_grid(ds):
                result.append(ds)
            elif merged_other:
                result.extend(merged_other)
                merged_other = []
        return result

    try:
        identities = _import_identities(datasets)
    except Exception as exc:
        # A nested directory must not turn missing scientific validation into
        # a skipped input while other files continue to be assembled.
        exc._scp_import_identity_failure = True
        raise

    # Override merge setting if explicitly set in kwargs
    if "merge" in kwargs:
        merged = kwargs["merge"]
        if not merged:
            return datasets

        # Try to merge all datasets regardless of origin
        try:
            mismatch = next(
                (
                    reason
                    for index, first in enumerate(datasets)
                    for second in datasets[index + 1 :]
                    if (reason := _import_merge_mismatch(first, second, identities))
                ),
                None,
            )
            if mismatch:
                warn(
                    _grouping_warning(datasets, mismatch),
                    stacklevel=2,
                )
                raise DimensionsCompatibilityError(mismatch)
            if datasets[0].ndim == 1:
                dataset = stack(datasets)
                dataset.history = f"Stacked {len(datasets)} imported datasets"
            else:
                dataset = concatenate(datasets, axis=0)
                dataset.history = f"Merged {len(datasets)} imported datasets"

            _carry_import_identity(dataset, datasets, identities)

            # Set merged origin and name
            origins = sorted({ds.origin for ds in datasets if ds.origin})
            if origins:
                merged_name = f"merged [{', '.join(origins)}]"
                dataset.origin = merged_name
                dataset.name = merged_name  # Set name to same as origin

            # Remove any filename that might have been set
            dataset.filename = None
            _restore_single_file_provenance(
                dataset, datasets, dataset.history_entries[-1]["message"]
            )

            if dataset.coordset is not None and kwargs.get("sortbydate", True):
                dataset.sort(dim=0, inplace=True)

            return [dataset]

        except Warning:
            # Respect the caller's warning filters before trying smaller groups.
            raise
        except Exception:  # noqa: S110
            pass  # warn(str(e), stacklevel=2)

    # Group datasets by origin
    groups = group_datasets_by_origin(datasets)

    # Process each group
    merged_datasets = []
    for _origin, group in groups.items():
        # Group by shape within each origin group
        shape_groups = {}
        for ds in group:
            shape = tuple(ds.shape)
            if shape not in shape_groups:
                shape_groups[shape] = []
            shape_groups[shape].append(ds)

        # Try to merge each shape group
        # A comprehension adds a frame on Python 3.11, shifting warning locations.
        compatible_groups = []
        for shape_group in shape_groups.values():
            compatible_groups.extend(
                _compatible_import_groups(
                    shape_group, identities, report=not kwargs.get("merge", False)
                )
            )
        for shape_group in compatible_groups:
            if len(shape_group) == 1:
                merged_datasets.extend(shape_group)
                continue
            try:
                if shape_group[0].ndim == 1:
                    merged = stack(shape_group)
                    merged.history = f"Stacked {len(shape_group)} imported datasets"
                else:
                    merged = concatenate(shape_group, axis=0)
                    merged.history = f"Merged {len(shape_group)} imported datasets"

                _carry_import_identity(merged, shape_group, identities)
                _restore_single_file_provenance(
                    merged, shape_group, merged.history_entries[-1]["message"]
                )

                if merged.coordset is not None and kwargs.get("sortbydate", True):
                    merged.sort(dim=0, inplace=True)
                merged_datasets.append(merged)
            except Warning:
                raise
            except Exception as e:
                warn(str(e), stacklevel=2)
                merged_datasets.extend(shape_group)

    return merged_datasets
