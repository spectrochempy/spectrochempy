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
# # Import Data in SpectroChemPy
#
# This tutorial shows how to import data in **SpectroChemPy (SCPy)** .
#
# First, let's `import spectrochempy as scp` in the current
# namespace, so that all spectrochempy commands will be called as
# `scp.method(<method parameters>)` .

# %%
import spectrochempy as scp

# %% [markdown]
# ## Generic read command

# %% [markdown]
# To read a file containing spectrocopic data or similar,
# the `read` method can be used.
# This method will try to guess the file format based on
# the file extension.

# %%
X = scp.read("wodger.spg")

# %% [markdown]
# The above command will extract the data from the file `wodger.spg`
# and store it in a `NDDataset` object named `X`.
# To display information about the dataset, simply type `X`
# in a cell and run it.
# %%
X

# %% [markdown]
# In this case, the data were in an OMNIC file format,
# and the `read` method guessed it correctly using the file name extension.
# The `read` method also handles formats such as OPUS, JCAMP-DX, CSV and
# MATLAB. Installing a reader plugin adds its formats, such as NMR formats
# with `spectrochempy-nmr`.

# %% [markdown]
# ## How the generic reader works

# %% [markdown]
# Under the hood, `scp.read(...)` acts as a **dispatcher** that inspects the
# file extension (or the optional `protocol=` keyword) and delegates the actual
# reading to the appropriate format-specific implementation:
#
#     scp.read(path)
#             │
#             ▼
#     format detection
#             │
#             ▼
#     appropriate namespace reader
#             │
#             ▼
#     scp.omnic.read(path)
#     scp.opus.read(path)
#     scp.jcamp.read(path)
#     ...
#
# The generic reader is convenient because you do not need to remember which
# namespace or alias to use.  However, the namespace API (`scp.omnic.read`,
# `scp.opus.read`, `scp.jcamp.read`, …) is useful when you want to make the
# format explicit in your code, or when the automatic detection is ambiguous.
#
# You can also force a protocol manually:

# %%
X = scp.read("wodger.spg", protocol="omnic")
X

# %% [markdown]
# ## Using a specific reader

# %% [markdown]
# Use a format-specific reader when you know the format, for example
# `scp.omnic.read(...)` for OMNIC data. To detect a format among the readers
# supplied by the optional NMR plugin, use `scp.nmr.read(...)`.
#
# See the [reader catalog](readers.rst) for formats, explicit readers, and
# the plugins that provide them.
#
# The `read_dir` function scans a directory and reads all supported files,
# returning a list of `NDDataset` objects.
# SOC readers remain explicit convenience APIs for Surface Optics Corporation
# files. Internally, `.ddr`, `.hdr` and `.sdr` files use the same SPA-compatible
# binary parser as OMNIC `.spa` files, while preserving SOC provenance and the
# SOC multi-file default of keeping datasets separate unless `merge=True` is set.
#
# Historical ``.scp`` and ``.pscp`` files are trusted native persistence
# archives. If such a file requires legacy pickle-based decoding, load it
# explicitly with:
#
#     scp.read("example.scp", allow_unsafe_legacy=True)
#
# For a short transition period, the contrast with newly written native files
# is worth keeping explicit:
#
#     # Newly written native file:
#     # ds = scp.read("new.scp")
#
#     # Portable NetCDF round-trip for NDDataset:
#     # ds.to_netcdf("new.nc")
#     # ds2 = scp.NDDataset.from_netcdf("new.nc")
#
#     # Historical trusted legacy file only:
#     # ds = scp.read("old.scp", allow_unsafe_legacy=True)
#
# Only enable ``allow_unsafe_legacy=True`` for files from known and trusted
# sources.
#
# NetCDF is a portable persistence path built on the canonical
# ``NDDataset ↔ xarray.Dataset`` mapping. It currently covers `NDDataset`
# only; full `CoordSet` fidelity and `Project` round-trips are not guaranteed
# by the current portable subset.
#
# MATLAB export is available as a minimal exchange writer through
# ``write_matlab()`` / ``write_mat()`` for simple numeric `NDDataset` objects.
# It is not SpectroChemPy native persistence and does not aim at full
# round-trip fidelity. For structured SpectroChemPy storage, prefer native safe
# persistence or the portable xarray / NetCDF path.
#
# Other reader functions return either a single `NDDataset` or multiple `NDDataset`
# objects, depending on the file type and content.
#
# Further details on specific cases are provided below, especially in the
# section on reading directories.

# %% [markdown]
# ## Using namespace APIs

# %% [markdown]
# Core I/O domains also expose a namespace-style API for explicit
# domain-qualified access:
#
#     scp.omnic.read("wodger.spg")
#     scp.opus.read("irdata/OPUS/test.0000")
#     scp.csv.read("irdata/csv/iris.csv")
#     scp.jcamp.read("irdata/jcamp/nh4y-activation.jdx")
#
# These are equivalent to their top-level aliases (`read_omnic`, `read_opus`,
# `read_csv`, `read_jcamp`, etc.) and are provided for API clarity and
# future-proofing.  The generic `scp.read(...)` entry point remains the
# recommended default.

# %% [markdown]
# ## Using relative or absolute pathnames

# %% [markdown]
# In the above examples, the file `wodger.spg` was read from the current working directory.
#
# If the file is located in another directory, the full path to the file can be provided. For example:
#
#     X = scp.read('/users/Brian/s/Life/wodger.spg')
#
# or, for Windows:
#
#     X = scp.read(r'C:\\users\\Brian\\s\\Life\\wodger.spg')
#
# Notes:
# - The path separator is a backslash ``\\`` on Windows, but in many contexts, backslash is also used as an escape character to
#   represent non-printable characters.
#   To avoid problems, either it has to be escaped itself, a double backslash `\\`, or one can also use raw string literals
#   to represent Windows paths.
#   These are string literals that have an `r` prepended to them. In raw
#   string literals, `\\` represents a literal backslash, e.g.
#   `r'C:\\users\\Brian'`.
# - In python, the slash `/` is used as the path separator in all systems (Windows, Linux, OSX, ...).
#   So it can be used in all cases. For example:
#
#       X = scp.read('C:/users/Brian/s/Life/wodger.spg')
#
# - The use of relative pathnames is a good practice. SpectroChemPy readers use relative paths.
#   If the given path is not absolute,
#   then SpectroChemPy will search relative to the current directory or to a
#   directory specified using the `directory` keyword.
#
#   For example:
#
#       X = scp.read('wodger.spg', directory='C:/users/Brian/s/Life')
#       X = scp.read('Life/wodger.spg', directory='C:\\users\\Brian\\s')
#
# - Use `scp.pathclean(...)` to construct paths and combine directories.
#   See the "Work with paths using SpectroChemPy" section below.
# - The `preferences.datadir` variable can be used to set a default directory where to look for data.
#   See the "Another default search directory: datadir" section below.
#

# %% [markdown]
# ## Good practices
# ### Use relative paths
#
# As path are system dependent, it is a good practice to use relative pathnames in scripts and notebooks.
#
# If, for instance, Brian has a project organised in a folder (`s`) with a
# directory dedicated to input data (`Life`) and a notebook for preprocessing
# (`welease.ipynb`) as illustrated below:
#
#     C:\users
#     |    +-- Brian
#     |    |    +-- s
#     |    |    |   +-- Life
#     |    |    |   |   +-- wodger.spg
#     |    |    |   +-- welease.ipynb
#
# Then running this project in John's Linux computer (e.g. in `/home/john/s_copy` )
# will certainly result in execution
# errors if absolute paths are used in the notebook:
#
#     OSError: Can't find this filename C:\\users\\Brian\\s\\life\\wodger.spg
#
# Fortunately, SpectroChemPy readers use relative paths. If the given path is not
# absolute, then SpectroChemPy will search in the current directory. Hence, the opening
# of the `spg` file from scripts in `welease.ipynb` can be made
# by the command:
#
#     X = scp.read('Life/wodger.spg')
#
# or:
#
#     X = scp.read('wodger.spg', directory='Life')
#
# ### Work with paths using SpectroChemPy
#
# `scp.pathclean(...)` constructs a path object, handles Windows and Unix
# separators, and expands `~` to the home directory. No separate `Path` import
# is needed:
#
#     scp.pathclean(".").resolve()        # current working directory
#     scp.pathclean("~")                  # user home directory
#     scp.pathclean("path1") / "path2" / "path3"
#
# The returned object is a standard `pathlib.Path`; its methods such as
# `glob`, `open` and `relative_to` remain available. Existing paths from
# `os` or `pathlib` can also be passed to SpectroChemPy readers.
#
# See the [pathlib documentation](https://docs.python.org/3/library/pathlib.html)
# for additional path operations.
#
# #### Another default search directory: datadir
#
# Spectrochempy also comes with the definition of a second default directory path where
# to look at the data: the `datadir` directory. It is defined in the variable `preferences.datadir` which
# is imported at the same time as spectrochempy. By default, `datadir` points in the
# `$HOME/.spectrochempy/testdata` directory.

# %%
DATADIR = scp.preferences.datadir
DATADIR

# %% [markdown]
# DATADIR is already a pathlib object and so can be used easily

# %%
scp.omnic.read(DATADIR / "wodger.spg")

# %% [markdown]
# It can be set to another pathname *permanently* (i.e., even after computer restart)
# by a new assignment:
#
#     scp.preferences.datadir = 'C:/users/Brian/s/Life'
#
# This will change the default value in the SCPy preference file located in the hidden
# folder
# `.spectrochempy/` at the root of the user home directory.
#
# Finally, by default, the import functions used in Spectrochempy will search the data
# files using this order of
# precedence:
#
# 1. try absolute path
# 2. try in current working directory
# 3. try in `datadir`
# 4. if none of these works: generate an OSError (file or directory not found)
#
# %% [markdown]
# ## Reading directories

# %% [markdown]
# The `read_dir` function is designed to read an entire directory, create
# NDDatasets for each file, and finally merge all compatible datasets. Let's
# see an example:

# %% [markdown]
# - Here is a list of the files present in `DATADIR/irdata/subdir/`.

# %%
folder = DATADIR / "irdata" / "subdir"
[str(item.relative_to(DATADIR)) for item in folder.glob("*.*")]

# %% [markdown]
# - Now read all files in the `DATADIR/irdata/subdir/` directory (*i.e.*, four
#   `.spa` files and one `.srs` file). Any file in an unknown format will be
#   ignored silently:

# %%
scp.read_dir(folder)
# %% [markdown]
# The above command reads all files in the `DATADIR/irdata/subdir/`
# directory and merges them into two groups of compatible NDDatasets:
#
# * a first `NDDataset` object (id: 0, shape [335,1868]) comes from the single `.srs` file.
# * a second `NDDataset` object (id: 1, shape [335,1868]) comes from the merging of four `.spa` files.

# %% [markdown]
# Merging compatible NDDatasets is the default behavior of `read_dir`
# (or, equivalently, `read`). If you want to read the files separately, you
# can use the `merge=False` keyword:
# %%
scp.read_dir(folder, merge=False)

# %% [markdown]
# As expected the result is a list of 5 NDDataset objects, one for each file in the directory.

# %% [markdown]
# ## Additional options for reading directories

# %% [markdown]
# The `read_dir`/`read` function has additional options to control the behavior of the reading process:
#
# - `recursive`: if `True`, the function scans the directory recursively and
#   reads all supported files in all subdirectories.
# - `pattern`: a string or a list of strings that can be used to filter the
#   files to be read. Only files whose name matches the pattern will be read.

# %% [markdown]
# Let's see an example with the `recursive` option:
#
# First we list files in all directories under `DATADIR/irdata/subdir/`:

# %%
[str(item.relative_to(DATADIR)) for item in folder.glob("**/*.*")]

# %% [markdown]
# The `irdata/subdir/` directory contains two subdirectories, `1-20` and
# `20-50`, with additional `.spa` files.
#
# Now we read all files (a total of 9) in the `DATADIR/irdata/subdir/` directory and its subdirectories:
# %%
scp.read_dir(folder, recursive=True, merge=False)
# %% [markdown]
# and we allow merging them:
# %%
scp.read_dir(folder, recursive=True)
# %% [markdown]
# As the 8 `.spa` files are compatible, they are merged into a single `NDDataset` object. The `.srs` file is read separately.

# %% [markdown]
# A specific reader can equivalently read the folder recursively:
# %%
scp.omnic.read(folder, recursive=True)

# %% [markdown]
# Let's see an example with the `pattern` option:
#
# We read all files in the `DATADIR/irdata/subdir/` directory and its subdirectories, but only those with the `.spa` extension and whose name contains the string `4`:
# %%
scp.read_dir(folder, recursive=True, pattern="*4*")

# %% [markdown]
# The above pattern `*4*` matches only two files, which are then merged and
# returned as a single `NDDataset` object.

# %% [markdown]
# This `pattern` option is obviously interesting to select only a type of extension:

# %%
scp.read_dir(folder, recursive=True, pattern="*.spa")

# %%
scp.read(folder, recursive=True, pattern="*.spa")  # equivalent

# %%
scp.omnic.read(folder, recursive=True, pattern="*4.spa")  # equivalent

# %% [markdown]
# This way the ".srs" file is ignored.

# %% [markdown]
# ## Reading remote files
#
# For a reader that accepts a single file, you can pass a public HTTP or HTTPS
# download URL directly instead of a local path. SpectroChemPy retrieves the
# file contents and sends them to the same reader used for a local file.
# `scp.read` selects the format from the filename extension, as before.
#
# Use a link that returns the file itself, rather than a web page showing or
# sharing it. For example, read the Corn MATLAB file directly from its URL:

# %% tags=["requires-corn"]
remote_url = "https://www.eigenvector.com/data/Corn/corn.mat"
remote_data = scp.read(remote_url, merge=False)
remote_data

# %% [markdown]
# This file contains several MATLAB arrays, so the result is a collection of
# datasets. The explicit `scp.matlab.read(remote_url, merge=False)` reader can
# be used for the same file when you want to state the format in your code.
#
# This downloads the contents before reading; it is not lazy access to a
# dataset stored on the server. An internet connection is needed for the URL.
# To work offline, keep a local copy and pass its path instead. A reader that
# needs a directory or companion files may require a local experiment folder.
#
# URLs can also point to supported archives, as in the ZIP example below.

# %% [markdown]
# ## Reading files from a ZIP archive

# %% [markdown]
# Pass a ZIP path or download URL to `scp.read` (or use `scp.read_zip`
# explicitly). Supported members are passed to their format-specific readers;
# no manual download or extraction is needed for the URL below.
# `merge=False` keeps the imported datasets separate instead of attempting
# to merge compatible datasets. Here the archive contains the Corn MATLAB file.

# %% tags=["requires-corn"]
scp.read(
    "https://eigenvector.com/wp-content/uploads/2019/06/corn.mat_.zip",
    merge=False,
)
