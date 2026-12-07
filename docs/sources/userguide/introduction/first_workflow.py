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
# # A first spectral processing workflow
#
# **Contents**
# - [Getting Started](#getting-started)
# - [Working with Spectroscopic Data](#working-with-spectroscopic-data)
# - [Data Processing Techniques](#data-processing-techniques)
# - [Advanced Analysis](#advanced-analysis)
#
# > **What you'll learn**
# > * Load and visualize spectroscopic data
# > * Perform basic data manipulation and plotting
# > * Apply common processing techniques
# > * Find the guides for advanced analysis methods

# %% [markdown]
# ## Before you start
#
# Continue here after the [quickstart](../../gettingstarted/quickstart.ipynb)
# for a longer worked example. The processing settings below demonstrate one
# recipe for this spectral series; assess their suitability for your own data.
#
# This tutorial assumes that SpectroChemPy is already installed and that you
# run it in a Jupyter notebook. If not, follow the
# [Installation Guide](../../gettingstarted/install/index.rst) for your system, then see
# [how to start a Jupyter notebook](interface.ipynb).

# %% [markdown]
# ## Getting Started
#
# Import SpectroChemPy through its public namespace:

# %%
import spectrochempy as scp

# %% [markdown]
# ## Working with Spectroscopic Data
#
# ### Loading Data
#
# SpectroChemPy supports many file formats including:
# * OMNIC (.spa, .spg)
# * JCAMP-DX (.dx, .jdx)
# * CSV files
# * And [many more](../importexport/import.ipynb)
#
# Let's load an example FTIR dataset:

# %%
# Load FTIR data of NH4Y zeolite activation
ds = scp.omnic.read("irdata/nh4y-activation.spg")
ds

# %% [markdown]
# The `omnic.read` reader loads this OMNIC file. Other reader namespaces
# handle other formats. For a full list of supported formats, see the
# [Import tutorial](../importexport/import.ipynb) section.
#
# The reader returns an `NDDataset` object.
#
# SpectroChemPy can also write lightweight exchange files such as CSV,
# JCAMP-DX, and minimal MATLAB `.mat` files for simple numeric datasets.
# For structured SpectroChemPy storage and portable round-trips, prefer the
# native `.scp` format or the `NDDataset ↔ xarray ↔ NetCDF` path described in
# the import/export guide.

# %% [markdown]
# ## Exploring the Data

# %% [markdown]
# ### Understanding the NDDataset object
# The `NDDataset` is the core data structure in SpectroChemPy. It's designed specifically
# for spectroscopic data and provides:
#
# * Multi-dimensional data support
# * Coordinates and units handling
# * Built-in visualization
# * Processing methods

# %% [markdown]
# You can display the loaded NDDataset in a Jupyter notebook as follows:

# %%
ds

# %% [markdown]
# Basic information about the data are given in the summary: data type, units, shape, and name of the dataset.
#
# Clicking on the arrow on the left side of the summary will expand the metadata section,
# which contains additional information about the dataset.
#
# The `data` attribute provides a NumPy array for interoperability. Most
# processing can operate directly on the dataset, preserving its coordinates,
# units and masks. Inspect the array type and shape without dumping its values:

# %%
scp.Meta(array_type=type(ds.data).__name__, array_shape=ds.data.shape)

# %% [markdown]
# The `x` and `y` attributes contain the coordinates of the dataset.
# In this case, the x-axis represents the wavenumber:

# %%
ds.x

# %% [markdown]
# The y-axis represents the sample acquisition time:

# %%
ds.y

# %% [markdown]
# ### Data Visualization
#
# SpectroChemPy's plotting capabilities are built on matplotlib but provide
# spectroscopy-specific features:

# %%
_ = ds.plot()

# %% [markdown]
# ### Data Selection and Manipulation
#
# You can easily select specific regions of your spectra using intuitive slicing.
# Here we select wavenumbers between 4000 and 2000 cm⁻¹:

# %%
region = ds[:, 4000.0:2000.0]
_ = region.plot()

# %% [markdown]
# ### Mathematical Operations
#
# NDDataset supports various mathematical operations. Here's an example of basic operations on coordinates and data:

# %% [markdown]
# Make y coordinate (time) relative to the first spectrum, convert to hours (default are seconds), and update the title
# to reflect the new meaning of the y-axis.

# %%
region.y -= region.y[0]
region.y.ito("hour")
region.y.title = "Dehydration time"

# %% [markdown]
# Subtract the last spectrum from all spectra

# %%
region -= region[-1]

# %% [markdown]
# Plot with colorbar to show intensity changes

# %%
_ = region.plot(colorbar=True)

# %% [markdown]
# ### Other Operations
#
# NDDataset supports many other operations, such as:
# - Arithmetic operations
# - Statistical analysis
# - Data transformation
# - And more
#
# For more information, see:
#
# - [More insight on the NDDataset objects](../objects/dataset/dataset.ipynb) section.
# - [API Reference](../../reference/index.rst) for a full list of available operations.
# - [Plotting tutorial](../plotting/index.rst) for more information on advanced plotting.

# %% [markdown]
# ## Data Processing Techniques
#
# SpectroChemPy includes numerous processing methods. Here are some common examples:

# %% [markdown]
# ### Spectral Smoothing
#
# Smoothing averages neighbouring points. Here a 51-point Hanning window is
# applied along the spectral axis. Check that the chosen window does not
# distort features needed for your analysis:

# %%
smoothed = region.smooth(size=51, window="hanning")
_ = smoothed.plot(colormap="magma")

# %% [markdown]
# ### Baseline Correction
#
# Various algorithms are available for baseline correction, including polynomial
# fitting, rubberband, and more. Here is an example of multivariate polynomial
# baseline correction using PCHIP interpolation:

# %% [markdown]
# Configure baseline correction

# %%
blc = scp.Baseline()
blc.ranges = [[2000.0, 2300.0], [3800.0, 3900.0]]  # Baseline regions
blc.multivariate = True
blc.model = "polynomial"
blc.order = "pchip"
blc.n_components = 5

# %% [markdown]
# Apply correction

# %%
_ = blc.fit(smoothed)
_ = blc.corrected.plot()

# %% [markdown]
# SpectroChemPy provides many other processing techniques, such as:
# * Normalization
# * Derivatives
# * Peak detection
# * And more
#
# For more information, see the [Processing tutorial](../processing/index.rst) section.

# %% [markdown]
# ## Advanced Analysis
#
# ### Optional plugin workflows
#
# Some advanced workflows are provided by optional official plugins. For
# example, 2D-IRIS analysis is available through the ``spectrochempy-iris``
# plugin and NMR data reading through `spectrochempy-nmr`.
# The [reader catalog](../importexport/readers.rst) lists formats
# and identifies which ones require a plugin.
# These workflows are documented in the central examples gallery and in the
# [plugin guide](../plugins/index.rst), while this quickstart keeps to the
# standard SpectroChemPy experience.
# %% [markdown]
# ### Other Advanced Analysis Techniques
# SpectroChemPy includes many other advanced analysis techniques, such as:
# * Multivariate analysis
# * Peak fitting
# * Kinetic modeling
# * And more
#
# For more information, see the [Advanced Analysis tutorial](../analysis/index.rst) section.

# %% [markdown]
# ## Next steps
#
# Now that you've got a taste of SpectroChemPy's capabilities, here are some suggestions for diving deeper:
#
# - [Examples Gallery](../../gettingstarted/examples/index.rst) 📈: Browse through practical examples and use cases
# - [User Guide](../index.rst) 📖: Learn about specific features in detail
# - [API Reference](../../reference/index.rst) 🔍: Explore the complete API documentation
# - [Get Help](https://github.com/spectrochempy/spectrochempy/discussions) 💬: Join our community discussions
