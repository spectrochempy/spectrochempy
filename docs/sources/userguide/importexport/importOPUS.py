# ---
# jupyter:
#   jupytext:
#     cell_metadata_json: true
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
#   widgets:
#     application/vnd.jupyter.widget-state+json:
#       state: {}
#       version_major: 2
#       version_minor: 0
# ---

# %% [markdown] {"editable": true, "slideshow": {"slide_type": ""}}
# # Import of Bruker OPUS files
#
# [Bruker OPUS](https://www.bruker.com/en/products-and-solutions/infrared-and-raman/opus-spectroscopy-software.html)
# files have also a proprietary file format. The Opus reader (`scp.opus.read()` ) of spectrochempy is essentially a wrapper of the python module
# [brukeropus](https://github.com/joshduran/brukeropus) developed by Josh Duran.
# The use of `scp.opus.read()` is similar to that of  `scp.omnic.read()`.

# %% [markdown]
# ## Basic loading of OPUS file

# %% [markdown]
# Individual Opus files can be opened and loaded as a new NDDataset using:

# %% {"editable": true, "slideshow": {"slide_type": ""}}
import spectrochempy as scp

# %% {"editable": true, "slideshow": {"slide_type": ""}}
Z = scp.opus.read("irdata/OPUS/test.0002")
Z

# %% [markdown]
# The historical `scp.read_opus(...)` alias remains available for compatibility.
# This guide uses the namespace form.
#
# Relative filenames are resolved using the current directory and configured
# data directory; see the [import guide](import.rst). An absolute path can be
# used for a file stored elsewhere.

# %% [markdown] {"editable": true, "slideshow": {"slide_type": ""}}
# For multifile loading, one can use:

# %% {"editable": true, "slideshow": {"slide_type": ""}}
Z1 = scp.opus.read("test.0000", "test.0001", "test.0002", directory="irdata/OPUS")
Z1

# %% [markdown] {"editable": true, "slideshow": {"slide_type": ""}}
# Compatible files are merged by default. Files with incompatible shapes or
# experiment types form separate datasets. Inspect each group in the rich
# collection output.

# %% [markdown] {"editable": true, "slideshow": {"slide_type": ""}}
# The following input combines sample files and a background; compatible
# samples are grouped separately from the background.

# %% {"editable": true, "slideshow": {"slide_type": ""}}
LZ1 = scp.opus.read(
    "test.0000", "test.0001", "test.0002", "background.0", directory="irdata/OPUS"
)
LZ1

# %% [markdown] {"editable": true, "slideshow": {"slide_type": ""}}
# To read every file in a directory while keeping datasets separate, pass
# `merge=False`. This is useful when the folder mixes sample and reference
# measurements with different coordinates.

# %%
LZ = scp.opus.read("irdata/OPUS", merge=False)
LZ

# %% [markdown]
# ## Loading given type of OPUS spectra

# %% [markdown]
# By default absorption spectra (**AB**) are loaded, if present in the file.
#
# Opus file however can contain several types of spectra and they can be retrieved eventually using the correct type in the call to `scp.opus.read`:
#
# Types possibly availables and readables by `scp.opus.read` are listed here:
#
# - `AB`: Absorbance (default if present in the file)
# - `TR`: Transmittance
# - `KM`: Kubelka-Munk
# - `RAM`: Raman
# - `EMI`: Emission
# - `RFL`: Reflectance
# - `LRF`: log(Reflectance)
# - `ATR`: ATR
# - `PAS`: Photoacoustic
# - `RF`: Single-channel reference spectra
# - `SM`: Single-channel sample spectra
# - `IGRF`: Reference interferogram
# - `IGSM`: Sample interferogram
# - `PHRF`: Reference phase
# - `PHSM`: Sample phase

# %% [markdown]
# It is possible to know which are the other types availables in the original file:

# %% {"editable": true, "slideshow": {"slide_type": ""}}
Z.meta.other_data_types

# %% [markdown] {"editable": true, "slideshow": {"slide_type": ""}}
# Thus if one wants to load the single-channel sample spectra, the read function syntax would be:

# %%
ZSM = scp.opus.read("irdata/OPUS/test.0002", type="SM")
ZSM

# %% [markdown] {"editable": true, "slideshow": {"slide_type": ""}}
# ## Reading OPUS file Metadata
#
# As just seen above, more information can be obtained on the experiment and spectrometer parameters using the dataset metadata (**meta** attribute).
#
# For instance, to get a display of all metadata:
#

# %% {"editable": true, "slideshow": {"slide_type": ""}}
Z.meta

# %% [markdown] {"editable": true, "slideshow": {"slide_type": ""}}
# To display only a sub-group of metadata, you can use :

# %% {"editable": true, "slideshow": {"slide_type": ""}}
Z.meta.params.fourier_transform

# %% [markdown] {"editable": true, "slideshow": {"slide_type": ""}}
# or a single parameter:

# %% {"editable": true, "slideshow": {"slide_type": ""}}
Z.meta.params.optical.bms

# %%
Z.meta.params.optical.bms.value

# %% [markdown] {"editable": true, "slideshow": {"slide_type": ""}}
# ## Acting on a parameter

# %% [markdown] {"editable": true, "slideshow": {"slide_type": ""}}
# Metadata modification, addition, deletion are forbidden by default (`readonly=True`).
#
# For instance, if one want to add a new parameters, the following is not permitted and then raise an error:

# %% {"editable": true, "slideshow": {"slide_type": ""}}
try:
    Z.meta.xxx = "forbidden"
except ValueError:
    print("The metadata are read-only; the attempted change was rejected.")

# %% [markdown] {"editable": true, "slideshow": {"slide_type": ""}}
# To add a new value (or to modify/delete an existing value), the `readonly` flag must be unset before the operation:

# %% {"editable": true, "slideshow": {"slide_type": ""}}
Z.meta.readonly = False
Z.meta.xxx = "permitted"
Z.meta

# %% [markdown] {"editable": true, "slideshow": {"slide_type": ""}}
# It is advised to set back the `readonly` flag to True.

# %%
Z.meta.readonly = True

# %% [markdown]
# Continue with the [processing guides](../processing/index.rst), or choose a
# format in [saving and export](export.rst).
