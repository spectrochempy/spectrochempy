# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

"""
NDDataset Input/Output Module.

This module provides comprehensive I/O operations for NDDataset objects, including:

- Native format (.scp) save/load operations
- JSON serialization/deserialization
- Path and directory management
- File type handling and validation

The module centers around the NDIO class which serves as the base for all I/O
operations, providing a consistent interface for data persistence.
"""

__all__ = ["load"]

# Standard library imports
import io
import json
import os
import pathlib
import zipfile
from datetime import UTC
from typing import Any
from typing import BinaryIO

# Third party imports
import numpy as np
import traitlets as tr

# Local imports
from spectrochempy.application.preferences import preferences
from spectrochempy.utils import exceptions
from spectrochempy.utils.constants import TYPE_BOOL
from spectrochempy.utils.file import check_filename_to_save
from spectrochempy.utils.file import pathclean
from spectrochempy.utils.jsonutils import json_encoder
from spectrochempy.utils.zip import ScpFile

# Constants
SCPY_SUFFIX: dict[str, str] = {"NDDataset": ".scp", "Project": ".pscp"}


def zipfile_factory(
    file: str | pathlib.Path | BinaryIO,
    *args: Any,
    **kwargs: Any,
) -> "zipfile.ZipFile":
    """
    Create a ZipFile with Zip64 support enabled.

    Parameters
    ----------
    file : str | pathlib.Path | BinaryIO
        File path or file-like object to create zip from
    *args : Any
        Additional positional arguments for ZipFile
    **kwargs : Any
        Additional keyword arguments for ZipFile

    Returns
    -------
    zipfile.ZipFile
        Configured zip file object with Zip64 support
    """
    if not hasattr(file, "read"):
        file = os.fspath(file)
    kwargs["allowZip64"] = True
    return zipfile.ZipFile(file, *args, **kwargs)


class NDIO(tr.HasTraits):
    """
    Input/Output interface for NDDataset objects.

    Provides a comprehensive interface for data persistence operations including:
    - Native format save/load
    - Path management
    - File type handling
    - JSON serialization

    The class uses traitlets for robust attribute management and type checking.
    """

    _filename = tr.Union((tr.Instance(pathlib.Path), tr.Unicode()), allow_none=True)
    _filename_explicit_none = tr.Bool(False)

    def __init__(self, **kwargs):
        if "filename" in kwargs:
            self.filename = kwargs.get("filename")

    @property
    def directory(self) -> pathlib.Path | None:
        """Get current directory for this dataset."""
        if self._filename:
            return pathclean(self._filename).parent
        return None

    @property
    def filename(self) -> pathlib.Path | None:
        """Get current filename for this dataset."""
        if self._filename_explicit_none:
            return None
        if self._filename:
            filename = self._filename
            if isinstance(self._filename, str):
                filename = pathclean(self._filename)
            try:
                return filename.relative_to(preferences.datadir)
            except ValueError:
                return filename
        else:
            return pathlib.Path(self.name).with_suffix(SCPY_SUFFIX[self._implements()])

    @filename.setter
    def filename(self, val: str | pathlib.Path | None) -> None:
        self._filename = pathclean(val)
        self._filename_explicit_none = val is None

    @property
    def filetype(self) -> list[str]:
        """Type of current file."""
        klass = self._implements()
        return [f"SpectroChemPy {klass} file (*{SCPY_SUFFIX[klass]})"]

    @property
    def suffix(self) -> str:
        """
        Filename suffix.

        Read Only property - automatically set when the filename is updated
        if it has a suffix, else give
        the default suffix for the given type of object.
        """
        if self._filename and self._filename.suffix:
            return self._filename.suffix
        klass = self._implements()
        return SCPY_SUFFIX[klass]

    # ----------------------------------------------------------------------------------
    # Special methods
    # ----------------------------------------------------------------------------------
    def _attributes_(self) -> list[str]:
        return [
            "filename",
        ]

    # ----------------------------------------------------------------------------------
    # Public methods
    # ----------------------------------------------------------------------------------
    def save(self, **kwargs: Any) -> pathlib.Path | None:
        """
        Save dataset in native .scp format.

        Parameters
        ----------
        **kwargs : Any
            Optional arguments passed to save_as()

        Returns
        -------
        Optional[pathlib.Path]
            Path to saved file if successful, None if save failed
        """
        # By default we save the file in the self.directory and with the
        # name + suffix depending
        # on the current object type
        if self.directory is None:
            filename = pathclean(".") / self.name
        else:
            filename = pathclean(self.directory) / self.name

        default_suffix = SCPY_SUFFIX[self._implements()]
        filename = filename.with_suffix(default_suffix)

        if not filename.exists() and kwargs.get("confirm", True):
            # never saved
            kwargs["caption"] = f"Save the current {self._implements()} as ... "
            return self.save_as(filename, **kwargs)

        # was already saved previously with this name,
        # in this case we do not display a dialog and overwrite the same file

        return self.dump(filename, **kwargs)

    def save_as(self, filename: str = "", **kwargs: Any) -> pathlib.Path | None:
        """
        Save the current NDDataset in SpectroChemPy format (.scp).

        Parameters
        ----------
        filename : str
            The filename of the file where to save the current dataset.
        **kwargs
            Optional keyword parameters (see Other Parameters).

        Other Parameters
        ----------------
        overwrite : bool, optional, default=True
            Allow replacing the destination, preserving the historical default.
            False refuses an existing file at creation, including one created
            concurrently after the preliminary filename check.
        directory : str or pathlib.Path, optional
            Destination directory for a relative `filename`, overriding the
            source directory. An absolute `filename` takes precedence. If
            `filename` is omitted, use the current object name in this directory.

        See Also
        --------
        save : Save current dataset.
        write : Export current dataset to different format.

        Notes
        -----
        A successful save updates this object's name and filename. To preserve
        a dataset, use ``scp.write(dataset, path, copy=True, overwrite=False)``.
        Copying controls the in-memory object; overwrite controls the file.
        Exclusive creation prevents replacement but does not make an interrupted
        write transactional.

        Adapted from :class:`numpy.savez` .

        Examples
        --------
        Read some data from an OMNIC file

        >>> nd = scp.read_omnic('wodger.spg')
        >>> assert nd.name == 'wodger'

        Write it in SpectroChemPy format (.scp)
        (return a `pathlib` object)

        >>> filename = nd.save_as('new_wodger')

        Check the existence of the scp file

        >>> assert filename.is_file()
        >>> assert filename.name == 'new_wodger.scp'

        Remove this file

        >>> filename.unlink()

        """
        overwrite = kwargs.pop("overwrite", True)
        directory = kwargs.pop("directory", None)
        if directory is not None:
            filename = pathclean(directory) / pathclean(filename or self.name)
        elif filename:
            # we have a filename
            # by default it use the saved directory
            filename = pathclean(filename)
            if self.directory and self.directory != filename.parent:
                filename = self.directory / filename
        else:
            filename = self.directory

        # suffix must be specified which correspond to the type of the
        # object to save
        default_suffix = SCPY_SUFFIX[self._implements()]
        if filename is not None and not filename.is_dir():
            filename = filename.with_suffix(default_suffix)

        kwargs["filetypes"] = self.filetype
        kwargs["caption"] = f"Save the current {self._implements()} as ... "
        filename = check_filename_to_save(
            self,
            filename,
            overwrite=overwrite,
            suffix=default_suffix,
            **kwargs,
        )

        if filename:
            return self.dump(filename, overwrite=overwrite, **kwargs)
        return None

    @classmethod
    def load(cls, filename: str | pathlib.Path | BinaryIO, **kwargs: Any) -> Any:
        """
        Open data from a '*.scp' (NDDataset) or '*.pscp' (Project) file.

        Parameters
        ----------
        filename :  `str` , `pathlib` or `file` objects
            The name of the file to read (or a file objects).
        **kwargs
            Optional keyword parameters (see Other Parameters).

        Other Parameters
        ----------------
        content : str, optional
             The optional content of the file(s) to be loaded as a binary string.
        allow_unsafe_legacy : bool, optional, default=False
             Allow loading legacy SCP/PSCP payloads that require pickle-based
             native persistence. Enable this only for files from known and
             trusted sources.

        See Also
        --------
        read : Import dataset from various orgines.
        save : Save the current dataset.

        Notes
        -----
        Adapted from `numpy.load` .

        Examples
        --------
        >>> nd1 = scp.read('irdata/nh4y-activation.spg')
        >>> f = nd1.save()
        >>> f.name
        'nh4y-activation.scp'
        >>> nd2 = scp.load(f)

        Alternatively, this method can be called as a class method of NDDataset or Project object:

        >>> from spectrochempy import *
        >>> nd2 = NDDataset.load(f)

        """
        content = kwargs.get("content")
        allow_unsafe_legacy = kwargs.get("allow_unsafe_legacy", False)
        resolved_filename = None

        if content is not None:
            fid = io.BytesIO(content)
        else:
            # be sure to convert filename to a pathlib object with the
            # default suffix
            filename = pathclean(filename)
            suffix = cls().suffix
            filename = filename.with_suffix(suffix)
            if kwargs.get("directory") is not None:
                filename = pathclean(kwargs.get("directory")) / filename
            if not filename.exists():
                raise FileNotFoundError(f"No file with name {filename} could be found.")
                # filename = check_filenames(filename, **kwargs)[0]
            fid = open(filename, "rb")  # noqa: SIM115
            resolved_filename = filename

        # get zip file
        try:
            obj = ScpFile(fid, allow_unsafe_legacy=allow_unsafe_legacy)
        except FileNotFoundError as e:
            raise exceptions.SpectroChemPyError(
                f"File {filename} doesn't exist!",
            ) from e
        except Exception as e:
            if str(e) == "File is not a zip file":
                raise exceptions.SpectroChemPyError(
                    "File not in 'scp' or 'pscp' format!",
                ) from e
            raise exceptions.SpectroChemPyError("Undefined error!") from e

        with obj:
            js = obj[obj.files[0]]
        if kwargs.get("json", False):
            return js

        new = cls.loads(js)

        if resolved_filename is not None:
            restored_modified = getattr(new, "_modified", None)
            new._filename = resolved_filename
            new.name = resolved_filename.stem
            if restored_modified is not None:
                new._modified = restored_modified

        return new

    def dumps(self, encoding: str | None = None) -> str:
        js = json_encoder(self, encoding=encoding)
        return json.dumps(js, indent=2)

    @classmethod
    def loads(cls, js: dict[str, Any]) -> Any:
        """
        Deserialize dataset from JSON.

        Parameters
        ----------
        js : dict[str, Any]
            JSON object to deserialize

        Returns
        -------
        Any
            Deserialized dataset object

        Raises
        ------
        TypeError
            If JSON cannot be properly deserialized
        """
        from spectrochempy.core.dataset.coord import Coord
        from spectrochempy.core.dataset.coordset import CoordSet
        from spectrochempy.core.dataset.nddataset import NDDataset
        from spectrochempy.core.project.project import Project

        # .........................
        def restore_coordset_state(coordset: CoordSet, val: dict[str, Any]) -> CoordSet:
            default_index = val.get("default_index")
            if default_index is None and isinstance(val.get("default"), int):
                default_index = val["default"]
            if default_index is not None:
                coordset._default = default_index
            coordset._references = val.get("references", {})
            return coordset

        def restore_coord_values(value, name):
            if np.iscomplexobj(value):
                values = np.asarray(value)
                if np.any(values.imag != 0):
                    raise ValueError(
                        f"Saved coordinate {name!r} contains nonzero or undefined "
                        "imaginary values. Open the file with SpectroChemPy 1.5.0rc3 "
                        "and explicitly select the appropriate coordinate component "
                        "before saving a new file."
                    )
                return values.real.copy()
            return value

        def item_to_attr(obj: Any, dic: dict[str, Any]) -> Any:
            restored_modified = None
            legacy_ignored_fields = {
                "roi",
                "_roi",
                "modeldata",
                "_modeldata",
                "_scripts",
                "_others",
                "__format__",
                "__version__",
            }
            for key, val in dic.items():
                try:
                    if isinstance(obj, Coord) and key in {
                        "uniform_grid_reference",
                        "integer_float_grid",
                    }:
                        # Restore after the data, regardless of key order in the file.
                        continue
                    if key in legacy_ignored_fields:
                        continue

                    if "readonly" in dic and key in ["readonly", "name"]:
                        # case of the meta and preferences
                        pass

                    elif hasattr(obj, f"_{key}"):
                        # use the hidden attribute if it exists
                        key = f"_{key}"

                    if val is None:
                        pass

                    elif isinstance(obj, Coord) and key == "_data":
                        obj._data = restore_coord_values(val, dic.get("name"))
                        # The serialized array already records the storage
                        # choice. Restore it without adding a format field.
                        obj._keep_integer_storage = obj._data.dtype.kind in "iu"

                    elif key == "_created" and isinstance(obj, NDDataset):
                        obj._created = val if val.tzinfo else val.replace(tzinfo=UTC)

                    elif key == "_modified" and isinstance(obj, NDDataset):
                        # Restore the saved value after the other trait assignments.
                        # Older files serialized UTC timestamps without an offset.
                        restored_modified = (
                            val if val.tzinfo else val.replace(tzinfo=UTC)
                        )

                    elif key in ["_meta", "_preferences"]:  # "_ranges",
                        setattr(obj, key, item_to_attr(getattr(obj, key), val))

                    elif key in ["_coordset"]:
                        _coords = []
                        for v in val["coords"]:
                            if "data" in v:
                                # coords
                                _coords.append(item_to_attr(Coord(), v))
                            elif "coords" in v:
                                # likely a coordset (multicoordinates)
                                if v["is_same_dim"]:
                                    _mcoords = []
                                    for mv in v["coords"]:
                                        _mcoords.append(item_to_attr(Coord(), mv))

                                    cs = CoordSet(*_mcoords[::-1], name=v["name"])
                                    restore_coordset_state(cs, v)
                                    _coords.append(cs)
                                else:
                                    raise ValueError("Invalid : not a multicoordinate")

                        coords = {c.name: c for c in _coords}
                        obj.set_coordset(coords)
                        restore_coordset_state(obj._coordset, val)
                        obj._coordset._name = val["name"]

                    elif key in ["_datasets"]:
                        # datasets = [item_to_attr(NDDataset(name=k),
                        # v) for k, v in val.items()]
                        datasets = [item_to_attr(NDDataset(), js) for js in val]
                        obj.datasets = datasets

                    elif key in ["_projects"]:
                        projects = [item_to_attr(Project(), js) for js in val]
                        obj.projects = projects

                    elif key in ["_parent"]:
                        # automatically set
                        pass

                    elif key in ["_history"]:
                        from spectrochempy.core.dataset.nddataset import (
                            _restore_portable_history,
                        )

                        obj._history = _restore_portable_history(val)

                    else:
                        if isinstance(val, TYPE_BOOL) and key == "_mask":
                            val = np.bool_(val)
                        if isinstance(obj, NDDataset) and key == "_filename":
                            obj.filename = val  # This is a hack because for some reason fileame attribute is not
                            # found ????
                        else:
                            setattr(obj, key, val)

                except Exception as e:
                    raise TypeError(f"for {key} {e}") from e

            if (
                isinstance(obj, Coord)
                and "integer_float_grid" in dic
                and obj.has_data
                and obj.dtype.kind == "f"
            ):
                reference = dic["integer_float_grid"]
                if reference is True:
                    obj._remember_integer_float_grid()
                else:
                    obj._integer_float_grid = np.asarray(
                        restore_coord_values(reference, dic.get("name"))
                    )
                    obj._integer_float_grid.flags.writeable = False
                    intervals = np.diff(obj._integer_float_grid.astype(np.int64))
                    obj._linear = bool(
                        intervals.size and np.all(intervals == intervals[0])
                    )
            if isinstance(obj, Coord) and "uniform_grid_reference" in dic:
                reference = dic["uniform_grid_reference"]
                if reference is True:
                    obj._remember_uniform_grid()
                else:
                    obj._uniform_grid = np.asarray(
                        restore_coord_values(reference, dic.get("name"))
                    )
                    obj._uniform_grid.flags.writeable = False
                # The serialized linear property reflects edits. Its private flag
                # describes the reference grid when those edits are reverted.
                obj._linear = True
            if restored_modified is not None:
                obj._modified = restored_modified
            return obj

        # Create the class object and load it with the JSON content
        return item_to_attr(cls(), js)

    def dump(self, filename: str | pathlib.Path, **kwargs: Any) -> pathlib.Path:
        """
        Save the current object into compressed native spectrochempy format.

        Parameters
        ----------
        filename: str of  `pathlib` object
            File name where to save the current object.
        overwrite : bool, optional, default=True
            Allow replacing an existing destination. False uses exclusive file
            creation. The object name and filename change only after success.
            Partial output may remain if writing is interrupted.

        """
        import tempfile

        filename = pathclean(filename)
        js = self.dumps(encoding="base64")
        mode = "w" if kwargs.get("overwrite", True) else "x"
        with tempfile.TemporaryDirectory(prefix="spectrochempy-native-") as staging:
            member = pathlib.Path(staging) / "payload.json"
            member.touch(mode=0o600, exist_ok=False)
            member.write_bytes(js.encode("utf-8"))
            with zipfile_factory(
                filename, mode=mode, compression=zipfile.ZIP_DEFLATED
            ) as zipf:
                zipf.write(member, arcname=f"{self.name}.json")

        modified = getattr(self, "_modified", None)
        self.filename = filename
        self.name = filename.stem
        if modified is not None:
            self._modified = modified

        return filename


def load(filename: str | pathlib.Path | BinaryIO, **kwargs: Any) -> Any:
    """Load a native SpectroChemPy dataset or project from a `.scp` / `.pscp` file."""
    from spectrochempy.core.dataset.nddataset import NDDataset
    from spectrochempy.core.project.project import Project

    if isinstance(filename, str | pathlib.Path):
        suffix = pathclean(filename).suffix.lower()
        if suffix == ".pscp":
            return Project.load(filename, **kwargs)

    return NDDataset.load(filename, **kwargs)
