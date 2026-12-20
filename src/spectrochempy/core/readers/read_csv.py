# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
__all__ = ["read_csv"]

import csv

# --------------------------------------------------------------------------------------
# standard and other imports
# --------------------------------------------------------------------------------------
import locale
from contextlib import contextmanager
from datetime import datetime

import numpy as np

from spectrochempy.application.preferences import preferences as prefs
from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.readers.importer import Importer
from spectrochempy.core.readers.importer import _importer_method
from spectrochempy.core.readers.importer import _openfid
from spectrochempy.core.units import ur
from spectrochempy.utils._logging import warning_
from spectrochempy.utils.exceptions import UnsupportedOriginError


def _parse_spectrochempy_csv_header(row):
    """
    Parse the simple metadata header emitted by ``write_csv()``.

    The writer emits one cell for a data-only export or two cells for a
    coordinate-plus-data export. Each cell contains either a title alone or a
    title and unit separated by the explicit ``" / "`` marker.

    Metadata reconstruction is intentionally conservative: a one- or two-cell
    row is recognized only when at least one cell contains a well-formed
    separator. A row made only of titles remains ambiguous with a generic
    external CSV header and keeps the existing external-file semantics. Once a
    row is recognized, title-only cells retain their title with no unit, and a
    malformed cell does not discard valid metadata from the other cell.
    An empty unit after the separator represents the writer's explicit
    dimensionless unit and remains distinct from an absent unit.
    """

    def _split_title_and_unit(cell):
        if not isinstance(cell, str):
            return None, None, False
        stripped_cell = cell.strip()
        if not stripped_cell:
            return None, None, False
        if " / " not in cell:
            return stripped_cell, None, False
        title, unit = cell.rsplit(" / ", 1)
        title = title.strip()
        unit = unit.strip()
        if not title:
            return None, None, False
        return title, unit, True

    if not row:
        return {}

    if len(row) == 1:
        dataset_title, dataset_units, has_unit_marker = _split_title_and_unit(row[0])
        if not has_unit_marker:
            return {}
        return {
            "dataset_title": dataset_title,
            "dataset_units": dataset_units,
        }

    if len(row) == 2:
        coord_title, coord_units, coord_has_unit_marker = _split_title_and_unit(row[0])
        dataset_title, dataset_units, dataset_has_unit_marker = _split_title_and_unit(
            row[1]
        )
        if not (coord_has_unit_marker or dataset_has_unit_marker):
            return {}

        metadata = {}
        if coord_title is not None:
            metadata["coord_title"] = coord_title
        if coord_units is not None:
            metadata["coord_units"] = coord_units
        if dataset_title is not None:
            metadata["dataset_title"] = dataset_title
        if dataset_units is not None:
            metadata["dataset_units"] = dataset_units
        return metadata

    return {}


def _iter_meaningful_csv_lines(text):
    """
    Yield non-empty, non-comment CSV lines.

    Only the narrow comment prefixes requested for simple external CSV support
    are recognized here: ``#`` and ``;``.
    """

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#") or stripped.startswith(";"):
            continue
        yield line


def _detect_csv_delimiter(lines, fallback):
    """
    Detect a simple delimiter among comma, semicolon, and tab.

    The heuristic intentionally stays conservative and only looks for a stable
    repeated separator in the first few meaningful lines.
    """

    candidates = [",", ";", "\t"]
    sample = list(lines[:5])
    best = fallback
    best_score = 0

    for candidate in candidates:
        counts = [line.count(candidate) for line in sample]
        positive = [count for count in counts if count > 0]
        if not positive:
            continue
        if len(set(positive)) != 1:
            continue
        score = positive[0]
        if score > best_score:
            best = candidate
            best_score = score

    return best


def _read_named_csv_rows(text, column, fallback):
    """Detect the header delimiter without interpreting text cells as comments."""
    lines = iter(text.splitlines(keepends=True))
    for line in lines:
        if not line.strip():
            continue
        for delimiter in dict.fromkeys((fallback, ",", ";", "\t")):
            cells = next(csv.reader([line], delimiter=delimiter))
            if column in [cell.strip() for cell in cells]:
                break
        else:
            if line.lstrip().startswith(("#", ";")):
                continue
            delimiter = _detect_csv_delimiter([line], fallback)
        rows = csv.reader([line, *lines], delimiter=delimiter)
        return [row for row in rows if row], delimiter
    return [], fallback


# ======================================================================================
# Public functions
# ======================================================================================
def read_csv(*paths, **kwargs):
    r"""
    Open CSV (comma-separated values) files.

    This is the explicit CSV reader in the public import API. Use
    :func:`spectrochempy.read` for generic format autodetection and
    ``scp.csv.read(...)`` or :func:`spectrochempy.read_csv` when the CSV format
    is already known.

    By default, only the first data column is read: extra data columns are
    ignored with a warning. Use ``layout="columns"`` to read all data columns
    sharing the first column as their x coordinate.

    Non-merged multi-file reads may return a list-like `ScpObjectList`
    exposing helper methods for dataset selection. See
    :func:`spectrochempy.read` for the complete description of the generic
    import convention and multi-object return behavior.

    Parameters
    ----------
    *paths : `str`, `~pathlib.Path` object objects or valid urls, optional
        The data source(s) can be specified by the name or a list of name for the
        file(s) to be loaded:

        - e.g., ( filename1, filename2, ..., kwargs )

        If the list of filenames are enclosed into brackets:

        - e.g., ( [filename1, filename2, ...], kwargs )

        The returned datasets are merged to form a single dataset,
        except if ``merge`` is set to ``False``.
    csv_delimiter : `str`, optional, default: `~spectrochempy.preferences.csv_delimiter`
        Set the column delimiter in CSV file.
    layout : {"xy", "columns"}, optional, default: "xy"
        ``"xy"`` keeps the historical single-series behavior. ``"columns"``
        reads a rectangular numeric table with an x column and one or more
        data columns into a dataset of shape (number of series, number of
        points). A non-numeric first row supplies series labels from its
        cells after the first; numeric rows are always data. Without a header,
        series are numbered from zero. The x values are retained without
        coordinate rounding. All series share the dataset's units; arbitrary
        per-column units are not inferred. This layout supports generic CSV
        only: omit ``origin``. Rows and long/tidy layouts are not supported.
    column : `str`, optional
        Select one numeric column by its name in a non-numeric header row,
        ignoring the contents of other columns (which may contain text).
        Names are matched after stripping surrounding whitespace and must be
        unique. Returns a single series with an integer x coordinate, in file
        order. Its title defaults to the selected name; supply ``units``
        explicitly. Requires a rectangular table with at least one data row,
        ``layout="xy"`` and no ``origin``. Empty or non-numeric selected cells
        raise an error; no units or physical coordinates are inferred.
    **kwargs : keyword parameters, optional
        See Other Parameters.

    Returns
    -------
    object : `NDDataset` or `ScpObjectList` of `NDDataset`
        The returned dataset(s). When several datasets are returned, the
        result is a list-like `ScpObjectList` with helper attributes such as
        ``.names``, ``.select_largest()``, ``.select_by_name()``,
        ``.filter_by_ndim()``, and ``.filter_by_shape()``.

    Other Parameters
    ----------------
    content : `bytes` object, optional
        Instead of passing a filename for further reading, a bytes content can be
        directly provided as bytes objects.
        The most convenient way is to use a dictionary. This feature is particularly
        useful for a web application to handle drag and drop of files into a
        Browser.
    description : `str`, optional
        A custom description.
    directory : `~pathlib.Path` object objects or valid urls, optional
        From where to read the files.
    download_only: `bool`, optional, default: `False`
        Used only when url are specified.  If True, only downloading and saving of the
        files is performed, with no attempt to read their content.
    merge : `bool`, optional, default: `False`
        If `True` and several filenames or a ``directory`` have been provided as
        arguments, then a single `NDDataset` with merged dataset (stacked along the first
        dimension) is returned. In the case not all datasets have compatible dimensions or types/origins,
        then several NDDatasets can be returned for different groups of compatible datasets.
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
    :func:`spectrochempy.read` : Generic reader inferring protocol from the filename extension.
    :func:`spectrochempy.read_zip` : Read Zip archives (containing spectrochempy readable files)
    :func:`spectrochempy.read_dir` : Read an entire directory.
    :func:`spectrochempy.read_opus` : Read OPUS spectra.
    :func:`spectrochempy.read_labspec` : Read Raman LABSPEC spectra (:file:`.txt`).
    :func:`spectrochempy.read_omnic` : Read Omnic spectra (:file:`.spa`, :file:`.spg`, :file:`.srs`).
    :func:`spectrochempy.read_soc` : Read Surface Optics Corps. files (:file:`.ddr` , :file:`.hdr` or :file:`.sdr`).
    :func:`spectrochempy.read_spc` : Read Galactic files (:file:`.spc`).
    :func:`spectrochempy.read_quadera` : Read a Pfeiffer Vacuum's QUADERA mass spectrometer software file.
    :func:`spectrochempy.read_matlab` : Read Matlab files (:file:`.mat`, :file:`.dso`).
    :func:`spectrochempy.read_jcamp` : Read Infrared JCAMP-DX files (:file:`.jdx`, :file:`.dx`).
    :func:`spectrochempy.read_wire` : Read Renishaw Wire files (:file:`.wdf`).

    Examples
    --------
    Reading a CSV file made of an x column followed by one data column
    (here from in-memory content)

    >>> scp.read_csv({'spectrum.csv': b'1,2\n2,3\n3,4\n'})
    NDDataset: [float64] unitless (shape: (y:1, x:3))

    Using the explicit namespace API

    >>> scp.csv.read({'spectrum.csv': b'1,2\n2,3\n3,4\n'})
    NDDataset: [float64] unitless (shape: (y:1, x:3))

    Reading two signals sharing a time coordinate

    >>> signals = scp.read_csv(
    ...     {'signals.csv': b'time,reactor cell,gas cell\n0,1,2\n1,3,4\n'},
    ...     layout="columns",
    ... )
    >>> signals.shape
    (2, 2)
    >>> signals.x.title = "time"
    >>> signals.x.units = "s"

    """
    kwargs["filetypes"] = ["CSV files (*.csv)"]
    kwargs["protocol"] = ["csv"]
    importer = Importer()
    return importer(*paths, **kwargs)


# ======================================================================================
# Private functions
# ======================================================================================
@_importer_method
def _read_csv(*args, **kwargs):
    # read csv file
    dataset, filename = args
    layout = kwargs.get("layout", "xy")
    if layout not in ("xy", "columns"):
        raise ValueError("CSV layout must be 'xy' or 'columns'")
    if layout == "columns" and kwargs.get("origin", ""):
        raise ValueError("CSV layout='columns' requires generic CSV: omit origin")
    column = kwargs.get("column")
    if column is not None:
        if not isinstance(column, str) or not column.strip():
            raise ValueError("CSV column must be a non-empty string")
        column = column.strip()
        if layout != "xy" or kwargs.get("origin", ""):
            raise ValueError("CSV column requires layout='xy' and no origin")
    delimiter = kwargs.get("csv_delimiter", prefs.csv_delimiter)

    fid, kwargs = _openfid(filename, mode="r", **kwargs)

    txt = fid.read()
    fid.close()

    if column is not None:
        d, delimiter = _read_named_csv_rows(txt, column, delimiter)
    else:
        lines = list(_iter_meaningful_csv_lines(txt))
        delimiter = _detect_csv_delimiter(lines, delimiter)

        # Semicolon-delimited scientific exports often also use decimal commas.
        if delimiter == ";":
            lines = [line.replace(",", ".") for line in lines]

        d = list(csv.reader(lines, delimiter=delimiter))
    header_metadata = {}
    header = None

    # Skip header row if present (non-numeric first row from write_csv)
    def _is_numeric_row(row):
        """Check if a row contains only numeric values."""
        for item in row:
            try:
                float(item)
            except (ValueError, TypeError):
                return False
        return True

    if d and not _is_numeric_row(d[0]):
        header = d[0]
        header_metadata = _parse_spectrochempy_csv_header(d[0])
        d = d[1:]

    if column is not None:
        if header is None:
            raise ValueError("CSV column selection requires a non-numeric header")
        names = [name.strip() for name in header]
        if column not in names:
            raise ValueError(f"CSV column {column!r} not found in header")
        if names.count(column) != 1:
            raise ValueError(f"CSV column {column!r} is ambiguous in header")
        if not d or any(len(row) != len(header) for row in d):
            raise ValueError(
                "CSV column selection requires a non-empty rectangular table"
            )
        index = names.index(column)
        d = [[row[index]] for row in d]
        if delimiter == ";":
            d = [[row[0].replace(",", ".")] for row in d]
        header_metadata = {}

    if layout == "columns":
        if not d or len(d[0]) < 2:
            raise ValueError("CSV layout='columns' requires an x column and data")
        n_columns = len(d[0])
        if any(len(row) != n_columns for row in d) or (
            header is not None and len(header) != n_columns
        ):
            raise ValueError("CSV layout='columns' requires a rectangular table")

    d = np.array(d, dtype=float).T

    # Handle both single-column (data only) and multi-column (x + data) CSV files
    if layout == "columns":
        coordx = Coord(rounding=False)
        coordx._set_data(d[0])
        data = d[1:]
        coordy = Coord(np.arange(data.shape[0]))
        if header is not None:
            coordy.labels = [cell.strip() for cell in header[1:]]
    elif d.shape[0] == 1:
        # Single column: data only, create synthetic x coordinates
        data = d[0].reshape((1, d.shape[1]))
        coordx = Coord(np.arange(d.shape[1]))
    else:
        # Multiple columns: first is x, second is data
        coordx = Coord(d[0])
        data = d[1].reshape((1, coordx.size))
        n_ignored = d.shape[0] - 2
        if n_ignored > 0:
            warning_(
                f"{filename.name}: only the first data column (the second column, "
                f"after the x column) is read; {n_ignored} additional data "
                f"column{'s' if n_ignored > 1 else ''} ignored.",
                stacklevel=2,
            )

    if layout == "xy":
        coordy = Coord([0])

    # try:
    #     d = np.loadtxt(fid, unpack=True, delimiter=delimiter)
    #     fid.close()
    #
    # except ValueError:
    #     # it might be that the delimiter is not correct (default is ','), but
    #     # french excel export with the french locale for instance, use ";".
    #     _delimiter = ";"
    #     try:
    #         if fid:
    #             fid.close()
    #         fid, kwargs = _openfid(filename, mode="r", **kwargs)
    #         d = np.loadtxt(fid, unpack=True, delimiter=_delimiter)
    #         fid.close()
    #
    #     except Exception:  # pragma: no cover
    #         # in french, very often the decimal '.' is replaced by a
    #         # comma:  Let's try to correct this
    #         if fid:
    #             fid.close()
    #         fid, kwargs = _openfid(filename, mode="r", **kwargs)
    #         txt = fid.read()
    #         fid.close()
    #
    #         txt = txt.replace(",", ".")
    #
    #         fid = io.StringIO(txt)
    #         try:
    #             d = np.loadtxt(fid, unpack=True, delimiter=delimiter)
    #         except Exception:
    #             raise IOError(
    #                 "{} is not a .csv file or its structure cannot be recognized"
    #             )

    # Update the dataset
    dataset.data = data
    dataset.set_coordset(y=coordy, x=coordx)

    # set the additional attributes
    name = filename.stem
    dataset.filename = filename
    dataset.name = kwargs.get("name", name)
    dataset.title = kwargs.get("title", column)
    dataset.units = kwargs.get("units", None)
    dataset.description = kwargs.get("description", '"name" ' + "read from .csv file")
    dataset.history = f"Imported CSV file {filename.name}"
    if column is not None:
        dataset.history = f"Selected CSV column {column!r}"

    if kwargs.get("title", None) is None and "dataset_title" in header_metadata:
        dataset.title = header_metadata["dataset_title"]
    if kwargs.get("units", None) is None and "dataset_units" in header_metadata:
        dataset.units = header_metadata["dataset_units"]
    if "coord_title" in header_metadata:
        dataset.x.title = header_metadata["coord_title"]
    if "coord_units" in header_metadata:
        dataset.x.units = header_metadata["coord_units"]

    # here we can check some particular format
    origin = kwargs.get("origin", "")
    if origin == "omnic":
        # this will be treated as csv export from omnic (IR data)
        dataset = _add_omnic_info(dataset, **kwargs)
    elif origin == "tga":
        # this will be treated as csv export from tga analysis
        dataset = _add_tga_info(dataset, **kwargs)
    elif origin:
        raise UnsupportedOriginError(
            filename=filename,
            protocol="csv",
            origin=origin,
            supported_origins=("omnic", "tga"),
        )

    # reset modification date to cretion date
    dataset._modified = dataset._created

    return dataset


@contextmanager
def _english_dates():
    """
    Force an English date locale for ``strptime`` parsing only.

    ``datetime.strptime`` resolves weekday and month names through the current
    locale, so parsing OMNIC CSV exports that store English names fails on
    systems without an English locale installed. Setting only ``LC_TIME`` to
    the always-available ``"C"`` locale keeps this scoped to the parsing call
    and avoids mutating the process-wide locale for the rest of the
    application.
    """

    previous = locale.setlocale(locale.LC_TIME)
    try:
        locale.setlocale(locale.LC_TIME, "C")
        yield
    finally:
        locale.setlocale(locale.LC_TIME, previous)


def _relabel_legacy_units(array, units):
    if array.has_units and array.units != ur.Unit(units):
        try:
            array.to(units)
        except Exception as exc:
            raise TypeError(
                f"Provided units {units} do not match data units: {array.units}."
            ) from exc
        array.units = None
    array.units = units


def _add_omnic_info(dataset, **kwargs):
    # get the time and name
    name = desc = dataset.name

    # modify the dataset metadata
    _relabel_legacy_units(dataset, "absorbance")
    dataset.title = "absorbance"
    dataset.name = name
    dataset.description = f"Dataset from .csv file: {desc}\n"
    dataset.history = f"Applied OMNIC metadata to CSV file {dataset.filename.name}"
    dataset.origin = "omnic"

    # x axis
    _relabel_legacy_units(dataset.x, "cm^-1")

    # y axis ?
    if "_" in name:
        try:
            name, dat = name.split("_")
            # if needed convert weekday name to English
            dat = dat.replace("Lun", "Mon")
            dat = dat[:3].replace("Mar", "Tue") + dat[3:]
            dat = dat.replace("Mer", "Wed")
            dat = dat.replace("Jeu", "Thu")
            dat = dat.replace("Ven", "Fri")
            dat = dat.replace("Sam", "Sat")
            dat = dat.replace("Dim", "Sun")
            # convert month name to English
            dat = dat.replace("Aout", "Aug")

            # get the dates
            with _english_dates():
                acqdate = datetime.strptime(dat, "%a %b %d %H-%M-%S %Y")

            # Transform back to timestamp for storage in the Coord object
            # use datetime.fromtimestamp(d, timezone.utc))
            # to transform back to datetime obkct
            timestamp = acqdate.timestamp()

            dataset.y = Coord(np.array([timestamp]), name="y")
            dataset.set_coordtitles(y="acquisition timestamp (GMT)", x="wavenumbers")
            dataset.y.labels = np.array([[acqdate], [name]])
            dataset.y.units = "s"
        except (ValueError, AttributeError):
            # If date parsing fails, just keep default y coordinate
            pass

    # reset modification date to cretion date
    dataset._modified = dataset._created

    return dataset


def _add_tga_info(dataset, **kwargs):
    # for TGA, some information are needed.
    # we add them here
    _relabel_legacy_units(dataset.x, "hour")
    _relabel_legacy_units(dataset, "percent")
    dataset.x.title = "time-on-stream"
    dataset.title = "mass change"
    dataset.origin = "tga"

    return dataset
