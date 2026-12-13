# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Define a generic class to import files and contents."""

__all__ = ["write"]
__dataset_methods__ = __all__

from traitlets import Any
from traitlets import HasTraits

from spectrochempy.core.readers.filetypes import registry
from spectrochempy.utils.decorators import warn_deprecated
from spectrochempy.utils.file import check_filename_to_save
from spectrochempy.utils.file import pathclean
from spectrochempy.utils.file import patterns


def _warn_deprecated_writer_kwargs(kwargs):
    if "protocol" in kwargs:
        warn_deprecated(
            "protocol",
            subject="Writer keyword argument `protocol`",
            kind="writer keyword argument",
            policy=True,
            action="is deprecated",
            replace=None,
            extra_msg=(
                "Writer dispatch is determined by the filename suffix or by "
                "using an explicit specialized / namespaced writer API; "
                "`protocol=` does not select the writer."
            ),
            stacklevel=4,
        )
    if "description" in kwargs:
        warn_deprecated(
            "description",
            subject="Writer keyword argument `description`",
            kind="writer keyword argument",
            policy=True,
            action="is deprecated",
            replace=None,
            extra_msg=(
                "Exported description metadata comes from "
                "`dataset.description`, not from a write-time "
                "`description=` override."
            ),
            stacklevel=4,
        )


# --------------------------------------------------------------------------------------
class Exporter(HasTraits):
    # Exporter class

    object = Any()

    def __init__(self):
        self.filetypes = dict(registry.exporttypes)
        self.protocols = {}
        for protocol, filter in self.filetypes.items():
            for s in patterns(filter, allcase=False):
                self.protocols[s[1:]] = protocol

    def __call__(self, *args, **kwargs):
        args = self._setup_object(*args)
        copy = kwargs.pop("copy", False)
        if not isinstance(copy, bool):
            raise TypeError("copy must be a bool")
        if copy:
            name = self.object.name
            self.object = self.object.copy(keepname=True)
            self.object.name = name

        try:
            _warn_deprecated_writer_kwargs(kwargs)
            if "filetypes" not in kwargs:
                kwargs["filetypes"] = list(self.filetypes.values())
                if args and args[0] is not None:  # filename
                    suffix = pathclean(args[0]).suffix
                    if suffix in self.protocols:
                        protocol = self.protocols[suffix]
                        kwargs["filetypes"] = [self.filetypes[protocol]]
            filename = check_filename_to_save(self.object, *args, **kwargs)
            if filename is None:
                return None
            if kwargs.get("suffix", ""):
                filename = filename.with_suffix(kwargs.get("suffix", ""))
            if filename.suffix not in self.protocols:
                supported = ", ".join(
                    sorted(
                        suffix if suffix.startswith(".") else f".{suffix}"
                        for suffix in self.protocols
                    )
                )
                raise ValueError(
                    f"Unsupported export format `{filename.suffix}`. "
                    f"Supported suffixes are: {supported}."
                )
            protocol = self.protocols[filename.suffix]
            if not hasattr(self, f"_write_{protocol}"):
                import importlib  # noqa: PLC0415

                importlib.import_module(f".write_{protocol}", __package__)
            write_ = getattr(self, f"_write_{protocol}")
            write_(self.object, filename, **kwargs)
            return filename

        except Exception as e:
            raise e

    def _setup_object(self, *args):
        # check if the first argument is an instance of NDDataset or Project
        args = list(args)

        if (
            args
            and hasattr(args[0], "_implements")
            and args[0]._implements() in ["NDDataset"]
        ):
            # the first arg is an instance of NDDataset
            self.object = args.pop(0)

        else:
            raise TypeError(
                "the API write method needs a NDDataset object as the first argument",
            )

        return args


def exportermethod(func):
    # Decorator
    setattr(Exporter, func.__name__, staticmethod(func))
    return func


# --------------------------------------------------------------------------------------
# Generic Read function
# --------------------------------------------------------------------------------------
def write(dataset, filename=None, **kwargs):
    """
    Write  the current dataset.

    Parameters
    ----------
    dataset : `NDDataset`
        Dataset to write.
    filename : str or pathlib object, optional
        If not provided, a dialog is opened to select a file for writing.
    **kwargs
        Optional keyword parameters (see Other Parameters).

    Returns
    -------
    output_path
        Path of the output file.

    Other Parameters
    ----------------
    copy : bool, optional, default=False
        Write an owned deep copy, preserving the original dataset, including
        its name, filename, data, coordinates, masks, units and history.
        The return value remains the output path. Without this option, native
        writes update the dataset name and filename after success.
    overwrite : bool, optional, default=False
        Allow replacing an existing destination. For native .scp files, False
        uses exclusive file creation, including if another writer creates the
        destination after the preliminary filename check. This protects against
        replacement, not partial output after an interrupted write.
    protocol : {'scp', 'matlab', 'jcamp', 'csv'}, optional
        Deprecated. Writer dispatch is determined by the file name extension or
        by using an explicit specialized writer API. Passing `protocol=` emits
        a `DeprecationWarning`; removal remains warning-first and is governed
        by the SpectroChemPy deprecation lifecycle policy.
    directory : str, optional
        Where to write the specified `filename` . If not specified, write in the current directory.
    description: str, optional
        Deprecated. Exported description metadata comes from
        `dataset.description`, not from a write-time override. Passing
        `description=` emits a `DeprecationWarning`; removal remains
        warning-first and is governed by the SpectroChemPy deprecation
        lifecycle policy.
    csv_delimiter : str, optional
        Set the column delimiter in CSV file.
        By default it is the one set in SpectroChemPy `Preferences` .

    See Also
    --------
    save : Generic function for saving a NDDataset in SpectroChemPy format.

    Examples
    --------
    write a dataset (providing a windows type filename relative to the default `Datadir` )

    >>> nd = scp.read_opus('irdata/OPUS')
    >>> f = nd.write('opus.scp') # doctest: +SKIP
    >>> f.name                   # doctest: +SKIP
    'opus.scp'                   # doctest: +SKIP

    """
    exporter = Exporter()
    return exporter(dataset, filename, **kwargs)


@exportermethod
def _write_scp(*args, **kwargs):
    dataset, filename = args
    kwargs.setdefault("overwrite", False)
    return dataset.dump(filename, **kwargs)
