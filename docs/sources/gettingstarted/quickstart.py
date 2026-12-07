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
#   widgets:
#     application/vnd.jupyter.widget-state+json:
#       state: {}
#       version_major: 2
#       version_minor: 0
# ---

# %% [markdown]
# # Quickstart
#
# Load an infrared spectral series, inspect its metadata, plot it and select a
# spectral region. The [first processing workflow](../userguide/introduction/first_workflow.ipynb)
# continues with time conversion, subtraction, smoothing and baseline correction.
#
# ## Before you start
#
# Install SpectroChemPy with the [installation guide](install/index.rst).
# Run these cells in a [Jupyter notebook](../userguide/introduction/interface.ipynb)
# to see the expandable dataset displays. The sample file belongs to the
# [example data](install/install_adds.rst) used throughout the documentation.

# %% [markdown]
# ## Load and inspect a spectral series
#
# This OMNIC file contains spectra recorded during activation of NH4Y zeolite.
# The returned `NDDataset` holds the measured values together with coordinates,
# units and metadata. Expand its summary to inspect the spectral and time axes.

# %%
import spectrochempy as scp

ds = scp.omnic.read("irdata/nh4y-activation.spg")
ds

# %% [markdown]
# ## Plot the spectra
#
# Plotting uses the dataset coordinates and units for the axes. Assigning the
# returned axes to `_` keeps the figure while suppressing an extra object
# representation in the notebook.

# %%
_ = ds.plot()

# %% [markdown]
# ## Select a region
#
# Integers select positions: `:3` selects the first three spectra. Floating-point
# bounds select coordinate values: `4000.0:2000.0` selects a wavenumber interval
# on this descending axis. The subset retains its coordinates and units.

# %%
region = ds[:3, 4000.0:2000.0]
region

# %%
_ = region.plot()

# %% [markdown]
# ## Continue with your own task
#
# - [Follow the full first workflow](../userguide/introduction/first_workflow.ipynb)
#   to convert acquisition times, subtract a reference, smooth and correct a baseline.
# - [Read your own files](../userguide/importexport/readers.rst) or
#   [save and export a dataset](../userguide/importexport/export.ipynb).
# - [Understand datasets, coordinates, units and masks](../userguide/objects/index.rst).
# - [Choose a processing method](../userguide/processing/index.rst) or
#   [fit a first peak model](../userguide/analysis/fitting_quickstart.ipynb).
# - [Browse short examples](examples/index.rst) and consult the
#   [API reference](../reference/index.rst) for parameters.

# %% [raw] raw_mimetype="text/html"
# <span id="Quickstart-Tutorial-🚀"></span>
# <span id="Getting-Started"></span>
# <span id="Working-with-Spectroscopic-Data"></span>
# <span id="Loading-Data"></span>
# <span id="Exploring-the-Data"></span>
# <span id="Understanding-the-NDDataset-object"></span>
# <span id="Data-Visualization"></span>
# <span id="Data-Selection-and-Manipulation"></span>
# <span id="Mathematical-Operations"></span>
# <span id="Other-Operations"></span>
# <span id="Data-Processing-Techniques"></span>
# <span id="Spectral-Smoothing"></span>
# <span id="Baseline-Correction"></span>
# <span id="Advanced-Analysis"></span>
# <span id="Optional-plugin-workflows"></span>
# <span id="Other-Advanced-Analysis-Techniques"></span>
# <span id="Next-Steps-🎯"></span>
