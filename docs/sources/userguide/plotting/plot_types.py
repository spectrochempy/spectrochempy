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
# ---

# %% [markdown]
# # Plot Types
#
# SpectroChemPy provides several plotting methods. `ds.plot()` chooses
# automatically, but explicit methods give you control.

# %% [markdown]
# `ds.plot()` uses the default geometry for the dataset dimensionality. Use the
# explicit helpers below when you want the intended rendering to be obvious from
# the code itself.

# %% [markdown]
# ## Decision Guide
#
# | Method | Use When |
# |--------|----------|
# | `plot()` / `plot_lines()` | Showing spectra, time series, or stacked traces |
# | `plot_pen()` / `plot_scatter()` / `plot_bar()` | Explicit 1D line, marker, or bar rendering |
# | `plot_image()` | 2D numerical fields, including time–wavenumber maps |
# | `plot_contour()` | Smooth visualization of continuous 2D data |
# | `plot_contourf()` | Filled, image-like contour rendering |
# | `plot_surface()` | 3D perspective view of 2D data |
# | `plot_waterfall()` | 3D-style waterfall representation |

# %% [markdown]
# ## Line Plot
#
# The examples below keep the same crop, relative time axis and masked
# interval as the gallery. This is display preparation for this dataset, not
# a general preprocessing prescription. The rich outputs expose the coordinates
# and mask before plotting. Start with one measured spectrum:

# %%
import spectrochempy as scp

ds = scp.omnic.read("irdata/nh4y-activation.spg")
ds = ds[:, 4000.0:650.0]  # We keep only the region that we want to display
ds.y -= ds.y[0]  # Set y coordinates as relative time  for better visualization
ds.y.ito("hour")
ds.y.title = "Time on stream"  # Update y-axis title accordingly
ds[:, 1290.0:920.0] = scp.MASKED  # We also mask a region that we do not want to display
ds1 = ds[0].squeeze()  # Single spectrum
ds

# %%
ds1

# %%
_ = ds1.plot_pen()

# %% [markdown]
# The explicit 1D helpers are:
#
# - `plot_pen()` for line plots,
# - `plot_scatter()` for marker-based plots,
# - `plot_bar()` for bar charts.
#
# `scatter=True` is still accepted for compatibility, but `plot_scatter()` or
# `method="scatter"` is clearer in new code.
#
# %%
_ = ds1.plot_scatter(ms=5)

# %%
_ = ds1[:20].plot_bar()

# %% [markdown]
# Or using `plot_lines()` explicitly (canonical form):

# %%
_ = ds.plot_lines()

# %% [markdown]
# ## Image Plot
#
# For 2D data where both axes are numerical. Request a colorbar to show
# the intensity scale explicitly:

# %%
_ = ds.plot_image(colorbar=True)

# %% [markdown]
# ## Contour Plot
#
# Contours show selected intensity levels. A colorbar makes those levels
# easier to interpret:

# %%
_ = ds.plot_contour(colorbar=True)

# %% [markdown]
# ### Calculated Projections
#
# Add marginal curves by naming the dimensions to retain. In this time-series
# dataset, `x` is wavenumber and `y` is time. The top panel retains `x` and
# reduces over time; the right panel retains `y` and reduces over wavenumber.
#
# The reducers `sum`, `mean` and `max` exclude masked and non-finite samples.
# These are pointwise reductions, not coordinate-weighted integrals: on an
# irregular grid, a sum is not the area under a spectrum.

# %%
_ = ds.plot_contour(
    projections=("x", "y"),
    projection_reducer="mean",
    projection_size=0.25,
    colorbar=True,
    figsize=(8, 5),
)

# %% [markdown]
# `projections=True` selects both dimensions and `False` disables them for
# that call. If omitted, the `show_projections` and `show_projection_x/y`
# preferences apply. Names keep their numerical meaning after transposition:
# `ds.T.plot_contour(projections="x")` puts the retained wavenumber dimension
# on the right because it is now the vertical axis.
#
# To show measured spectra instead of reductions of the map, supply
# `projection_data`. The [advanced plotting tutorial](advanced.ipynb) shows
# external references, signed contours and complete multi-panel figures.

# %% [markdown]
# ## Filled Contour / Image-like Plot
#
# For image-like filled rendering, use `plot_contourf()` or `plot_image()`.
# In this version, both use filled-contour rendering. The selected levels
# determine the drawn intensity range; a blank or uniform region is not by
# itself proof of a measured zero. Inspect the mask and levels as needed.

# %%
_ = ds.plot_contourf(colorbar=True)

# %% [markdown]
# ## Surface Plot
#
# For a 3D perspective view of 2D data:

# %%
_ = ds.plot_surface(y_reverse=True, linewidth=0)

# %% [markdown]
# ## Waterfall Plot
#
# For a waterfall-style representation:

# %%
_ = ds.plot_waterfall(y_reverse=True, figsize=(6, 5))

# %% [markdown]
# ## Overlay Several Datasets on One Axes
#
# `plot_multiple()` overlays several 1D datasets on the same Matplotlib axes.
# Use it when you want one shared set of axes and one combined legend.

# %%
datasets = [ds[0], ds[5], ds[10]]
_ = scp.plot_multiple(
    datasets,
    method="scatter",
    labels=["t0", "t5", "t10"],
    legend="best",
    ms=4,
)

# %% [markdown]
# ## Arrange Several Datasets on a Grid
#
# `multiplot()` creates a grid of axes. Use it when each dataset should keep its
# own panel rather than being overlaid.

# %%
_ = scp.multiplot([ds[0], ds[5], ds[10], ds[15]], nrow=2, ncol=2, method="pen")

# %% [markdown]
# ## Combining with Options
#
# Common options such as limits and figure size work across geometries.
# Check the chosen method for its geometry-specific options:

# %%
_ = ds.plot_image(
    cmap="plasma",
    xlim=(2000, 1300),
    ylim=(1, 5),
)

# %% [markdown]
# The appropriate method is chosen automatically when you call `ds.plot()`,
# but explicit methods make your intent clear and provide specific functionality.

# %% [markdown]
# ## Deprecated Method Names
#
# The following legacy names still work, but the canonical names are preferred
# for new code:
#
# | Legacy name | Preferred name |
# |-------------|----------------|
# | `plot_stack()` or `method="stack"` | `plot_lines()` or `method="lines"` |
# | `plot_map()` or `method="map"` | `plot_contour()` or `method="contour"` |
#
# `plot_image()` is not deprecated: it remains a supported explicit helper for
# image-style plotting, alongside `plot_contourf()`. Choose the name that makes
# your intent clearer.

# %% [markdown]
# Short examples: [plot types](../../gettingstarted/examples/gallery/auto_examples_core/d_plotting/plot_plot_types.rst),
# [1D complex components and masks](../../gettingstarted/examples/gallery/auto_examples_core/d_plotting/plot_1d_options.rst)
# and [2D projections](../../gettingstarted/examples/gallery/auto_examples_core/d_plotting/plot_2d_projections.rst).
