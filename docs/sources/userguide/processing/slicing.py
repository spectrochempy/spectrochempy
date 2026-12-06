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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Slicing NDDatasets
#
# Select observations or spectral regions with integer indices or physical
# coordinates. The rich outputs below show the selected values, dimensions
# and coordinates. See the [short slicing example](../../gettingstarted/examples/gallery/auto_examples_core/a_nddataset/plot_d_slicing.rst)
# for one experimental time-window selection.

# %%
import spectrochempy as scp

# %% [markdown]
# ## What is slicing?
#
# `X[start:stop:step]` selects indices starting at `start` and stopping before
# `stop`. The default positive step is 1. Negative indices count from the end;
# a negative step reverses the traversal direction.

# %%
X = scp.arange(10)
X

# %% [markdown]
# Select indices 2, 3 and 4. The stop index 5 is excluded.

# %%
X[2:5]

# %% [markdown]
# Keep every second sample, or traverse backwards with a negative step.

# %%
X[::2]

# %%
X[::-2]

# %% [markdown]
# A negative stop counts from the end: this excludes the final three samples.

# %%
X[:-3]

# %% [markdown]
# ### Two dimensions
#
# A comma separates the selections for successive axes. `:` keeps all entries
# on an axis. The first selection below keeps rows 2 through 4, while the
# second also keeps every other column.

# %%
matrix = scp.arange(100).reshape((10, 10))
matrix[2:5, :]

# %%
matrix[2:5, ::2]

# %% [markdown]
# ## Slicing of NDDatasets
#
# Read an infrared series and express elapsed time in minutes.

# %%
series = scp.omnic.read(
    "irdata/CO@Mo_Al2O3.SPG", description="CO adsorption, difference spectra"
)
series.y = (series.y - series[0].y).to("minute")
series

# %%
_ = series.plot()

# %% [markdown]
# ### Slicing with indexes
#
# Integer selections apply to sample positions. These select the first four
# spectra, the last three spectra, and every second spectrum, respectively.

# %%
series[:4]

# %%
series[-3:]

# %%
series[::2]

# %% [markdown]
# Select the first three spectra and every second spectral sample between
# indices 200 and 999. Inspect `x` to see which wavenumbers were selected.

# %%
indexed = series[:3, 200:1000:2]
indexed

# %%
indexed.x

# %% [markdown]
# ### Slicing with coordinates
#
# Float bounds select coordinate values in the coordinate's current unit.
# Write `2300.0:1900.0` for wavenumbers, rather than `2300:1900`, which would
# select indices. Coordinate bounds map to the nearest available samples;
# both endpoint samples are included, unlike an integer slice's stop index.
# This also works for the descending wavenumber coordinate below.

# %%
carbonyl = series[:, 2300.0:1900.0]
carbonyl

# %%
_ = carbonyl.plot()

# %% [markdown]
# Combine a time interval with the same spectral region. The chosen time
# bounds are within this series; inspect the coordinate range before using
# bounds from another experiment.

# %%
window = series[80.0:137.0, 2300.0:1900.0]
window

# %%
_ = window.plot()

# %% [markdown]
# A single float selects the observation nearest to that coordinate value.
# Inspect its retained time coordinate rather than assuming an exact match.

# %%
selected = series[60.0]
selected.y

# %% [markdown]
# To change units, mask samples or transpose dimensions after selecting a
# region, continue with [Basic transformations](transformations.ipynb).
