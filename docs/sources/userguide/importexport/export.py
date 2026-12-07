# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     notebook_metadata_filter: all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
#   language_info:
#     codemirror_mode:
#       name: ipython
#       version: 3
#     file_extension: .py
#     mimetype: text/x-python
#     name: python
#     nbconvert_exporter: python
#     pygments_lexer: ipython3
#     version: 3.13.2
#   toc-showcode: false
#   toc-showtags: false
#   widgets:
#     application/vnd.jupyter.widget-state+json:
#       state: {}
#       version_major: 2
#       version_minor: 0
# ---

# %% [markdown]
# # Save and export your data
#
# Choose the destination before choosing a writer: save a working dataset for
# SpectroChemPy, exchange numerical values with another application, or share a
# figure or report. These operations preserve different amounts of information.
#
# ## Choose a format
#
# | Goal | Format and entry point | Preservation and limits |
# | --- | --- | --- |
# | Continue working in SpectroChemPy | Native `.scp`: `dataset.write(...)`, then `scp.read(...)` | The native scientific object, including coordinates, units, masks and supported metadata. |
# | Exchange a portable dataset | NetCDF: `dataset.to_netcdf(...)`, then `scp.NDDataset.from_netcdf(...)` | Values, dimensions, coordinates, units, masks and supported scientific metadata. JSON-compatible metadata and supported textual labels are portable; arbitrary Python objects and full `CoordSet` topology are outside this subset. |
# | Edit a spectrum in a spreadsheet | CSV: `scp.csv.write(...)`, then `scp.csv.read(...)` | Numerical coordinates and values for a single spectrum. Intact SpectroChemPy headers restore axis and signal titles/units; other metadata and the hidden original value behind a masked point are not preserved. |
# | Exchange supported IR spectra | JCAMP-DX: `scp.jcamp.write(...)`, then `scp.jcamp.read(...)` | Supported spectral axes and intensity units, selected metadata and missing values. This is an exchange format, with unit and shape restrictions. |
# | Exchange simple numerical data with MATLAB | `scp.write_matlab(...)` | A minimal numerical exchange payload with selected coordinates and metadata, not a full native round-trip. |
#
# The [reader catalog](readers.rst) describes import formats. For the precise
# supported shapes and options, see the writer's API reference. Keep a native
# copy when an exchange format does not preserve the context needed for later work.
#
# ## Create a dataset with context
#
# This small infrared spectrum has a wavenumber coordinate, absorbance units and
# one masked point. Displaying the dataset uses its rich notebook representation.

# %%
import spectrochempy as scp

spectrum = scp.NDDataset(
    [0.1, 0.2, 0.5, 0.9, 0.6, 0.3, 0.2, 0.1],
    coordset=[scp.Coord.linspace(1800, 1450, 8, units="cm^-1", title="wavenumber")],
    units="absorbance",
    title="absorbance",
    name="spectrum",
    description="Synthetic spectrum for saving and exchange",
    meta={"sample": "reference"},
)
spectrum[2] = scp.MASKED
spectrum

# %% [markdown]
# ## Save a working copy
#
# Use an explicit `.scp` filename. Newly written native files use the safe
# persistence format and can be reopened without enabling legacy decoding.
# The example uses a temporary directory, removed after reading; the restored
# dataset remains available in memory.
#
# `TemporaryDirectory` is a helper from Python's standard library. The `with`
# block creates a disposable folder for this demonstration, then deletes that
# folder and its files when the block ends, including if an error occurs.
# This keeps repeated tutorial runs from leaving exported files behind. It is
# not needed by the file format: use a permanent path for files you want to keep.

# %%
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    native_path = scp.pathclean(directory) / "spectrum.scp"
    _ = spectrum.write(native_path)
    native_copy = scp.read(native_path)
native_copy

# %% [markdown]
# Inspect the coordinates, units, mask and metadata in the output. For your own
# work, use a persistent path such as `spectrum.write("processed.scp")`.
# Existing files require an explicit `overwrite=True` before replacement.
#
# Only historical native files that need pickle-based decoding require
# `allow_unsafe_legacy=True`. Enable that option only for files you trust.
#
# ## Share a portable dataset with NetCDF
#
# NetCDF uses the same mapping as `spectrum.to_xarray()`. The supported portable
# subset retains the mask separately from the numerical values. It covers
# `NDDataset`; it is not a storage format for complete projects or fit-result
# containers. The [xarray and NetCDF example](../../gettingstarted/examples/gallery/auto_examples_core/b_interoperability/plot_xarray_netcdf_interoperability.rst)
# demonstrates the mapping in more detail.

# %%
with TemporaryDirectory() as directory:
    netcdf_path = scp.pathclean(directory) / "spectrum.nc"
    _ = spectrum.to_netcdf(netcdf_path)
    portable_copy = scp.NDDataset.from_netcdf(netcdf_path)
portable_copy

# %% [markdown]
# ## Exchange one spectrum with a spreadsheet
#
# Use the same delimiter for writing and reading. In Excel, choose **Data >
# From Text/CSV** and select that delimiter. Keep the coordinate column first
# and the intensity column second when saving an edited sheet.

# %%
with TemporaryDirectory() as directory:
    csv_path = scp.pathclean(directory) / "spectrum.csv"
    _ = scp.csv.write(spectrum, csv_path, delimiter=",")
    exchanged = scp.csv.read(csv_path, csv_delimiter=",")
exchanged

# %% [markdown]
# SpectroChemPy recognizes its own CSV header and restores the coordinate and
# signal titles and units, as shown in the rich output. If a spreadsheet changes
# that header, or a CSV comes from another tool, verify the result and reattach
# known units and titles explicitly. A generic numeric CSV does not declare them.
#
# CSV does not retain the complete native metadata or processing history. Masked
# values are written as `NaN`; their hidden original values are lost. Reading
# a missing value cannot establish why that point was missing.
#
# For a short runnable workflow, see the [CSV exchange example](../../gettingstarted/examples/gallery/auto_examples_core/c_importer/plot_roundtrip_csv.rst).
#
# ## Share a figure or a report
#
# A figure communicates the result; retain the dataset and the plotting commands
# if someone must repeat the analysis. Save a plot using its `output` argument:

# %%
with TemporaryDirectory() as directory:
    _ = native_copy.plot(output=scp.pathclean(directory) / "spectrum.png")

# %% [markdown]
# Replace the temporary path with a persistent filename to keep the image.
# To assemble figures, tables and text, follow the
# [Markdown report example](../../gettingstarted/examples/gallery/auto_examples_processing/transformations/plot_markdown_report.rst).
# A report or image accompanies a scientific dataset; it does not retain its
# editable values, mask or processing history.
