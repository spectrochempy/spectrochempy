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
# # Plotting Overview
#
# Inspect the dataset, choose the geometry, then decide whether to overlay
# curves or use separate panels. Plot labels are derived from coordinates,
# titles and units; check that metadata before interpreting the figure.
#
# ## Your First Plot
#
# Once a dataset is loaded, simply call the `plot()` method:

# %%
import spectrochempy as scp

ds = scp.omnic.read("irdata/nh4y-activation.spg")
ds

# %%
_ = ds.plot()

# %% [markdown]
# Here SpectroChemPy automatically:
#
# - Detects that the dataset is 2D and chooses the default stacked-lines geometry.
# - Selects a suitable color mapping for that geometry.
# - Adds axis labels from dataset metadata.
# - Adjusts layout and scaling.
#
# In most situations, no additional configuration is needed.

# %% [markdown]
# ## A single spectrum
#
# Select one row and squeeze its singleton dimension. The rich output shows
# the spectral coordinate and units used for the labels.

# %%
first = ds[0].squeeze()
last = ds[-1].squeeze()
first

# %%
_ = first.plot(figsize=(7, 3))

# %% [raw] raw_mimetype="text/restructuredtext"
# .. _plotting-overlays-and-panels:

# %% [markdown]
# ## Overlays and separate panels
#
# `plot_multiple()` puts several spectra on the same axes. Keep comparable
# coordinates and signal units when interpreting an overlay. This example
# uses the first and last measured spectra without changing their values.

# %%
_ = scp.plot_multiple(
    [first, last],
    labels=["First spectrum", "Last spectrum"],
    method="pen",
    legend="best",
    figsize=(7, 3),
)

# %% [markdown]
# `multiplot()` creates a grid instead. Each panel keeps its own axes. These
# are different layouts, rather than alternative names for the same operation.

# %%
_ = scp.multiplot(
    [first, last],
    labels=["First spectrum", "Last spectrum"],
    method="pen",
    ncol=2,
    figsize=(9, 3),
)

# %% [markdown]
# ## Save the finished figure
#
# Pass `output` to the plotting call. The extension selects the file format;
# the complete figure is saved after legends and panels are drawn. Use an
# existing destination directory for a persistent export. This demonstration
# uses a temporary directory, removed when the context ends, so it leaves no
# example file in your working folder.

# %%
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    destination = scp.pathclean(folder) / "comparison.svg"
    _ = scp.plot_multiple(
        [first, last],
        labels=["First spectrum", "Last spectrum"],
        method="pen",
        legend="best",
        output=destination,
        show=False,
    )

# %% [markdown]
# `show=False` skips SCP's explicit display step. Notebook backends can still
# render the figure inline. In a downloaded Python script, use `scp.show()`
# after plotting to display figure windows with an interactive backend.
# See [advanced plotting](advanced.ipynb) for export options and panel layouts.

# %% [markdown]
# ## Automatic Plot Type Selection
#
# The `plot()` method adapts to the dimensionality of your dataset:
#
# | Dataset type | Default geometry |
# |--------------|------------------|
# | 1D dataset | `pen` |
# | 2D dataset | `lines` |
# | 3D dataset | `surface` |
#
# You can still choose the geometry explicitly when you want your code to be more
# descriptive:

# %%
_ = ds.plot_contour()


# %%
_ = ds.plot_image()

# %% [markdown]
# For 1D data, the equivalent explicit helpers are `plot_pen()`,
# `plot_scatter()`, and `plot_bar()`.

# %% [markdown]
# ## Automatic Color Selection
#
# SpectroChemPy chooses colors intelligently:
#
# - for lines:
#   - Sequential data → sequential palette lines (default viridis, defined by `prefs.colormap_sequential`)
#   - Categorical stacks → distinct categorical colors (default tab10 or tab20 depending on number of lines)
# - for contours and images:
#   - Data with both positive and negative values → diverging colormap (default RdBu_r, defined by `prefs.colormap_diverging`)
#   - Data with only positive or only negative values → sequential colormap (default viridis, defined by
#   `prefs.colormap_sequential`)
#
# This behavior works automatically — no configuration required.

# %% [markdown]
# For line plots, however, you can disable continuous colormaps and force use categorical colors:

# %%
_ = ds.plot_lines(palette="categorical")

# %% [markdown]
# For images and contours, you can also override the default sequential/diverging colormap behavior. Let's first
# create a dataset with both positive and negative values:

# %%
ds_neg = ds - ds.mean()
_ = ds_neg.plot_image(colorbar=True)

# %% [markdown]
# As expected, the default diverging colormap has been chosen. But this can be overridden using `cmap_mode`, which
# here forces a sequential colormap even for data with negative values:

# %%
_ = ds_neg.plot_image(cmap_mode="sequential")

# %% [markdown]
# The switch between sequential and diverging colormaps is based on the actual data values, with a `diverging_margin`
# which fixes the minimum ratio threshold for diverging auto-detection. If the data contains negative values, but they
# are small compared to the overall data range (i.e. they are less than `diverging_margin` of the data range), then a
# sequential colormap will be used instead of a diverging one. This prevents the use of diverging colormaps when the
# negative (resp. positive) values are negligible compared to the positive (resp. negative) values, which would not
# provide meaningful color differentiation. The default value for `diverging_margin` is 0.05, meaning that if the
# negative values are less than 5% of the data range, a sequential colormap will be used even if there are negative
# values present.
# You can adjust this threshold as needed. For example, in the above example, setting `diverging_margin=0.5`
# allows for a much larger proportion of negative values (up to 50% of the data range) before switching to a diverging
# colormap, which is why the sequential colormap is used in this case:

# %%
_ = ds_neg.plot_image(diverging_margin=0.5)

# %% [markdown]
# ## Colorbars
#
# By default, line plots do not show a colorbar, and image-like plots only show
# one when you ask for it. Use `colorbar=True` to force a colorbar or
# `colorbar="auto"` when you want SpectroChemPy to add one only when a
# continuous color mapping is meaningful.

# %%
_ = ds.plot_contour(colorbar="auto")  # shows colorbar whenever applicable

# %% [markdown]
# ## Changing the Colormap
#
# You can change colors per plot:

# %%
_ = ds.plot(cmap="plasma")  # note that palette="plasma" would also work for line plots

# %% [markdown]
# ## Colormap Precedence
#
# When choosing a colormap, SpectroChemPy follows this priority order:
#
# 1. **Explicit `cmap` kwarg** (i.e. `cmap=XXX` passed in plot() — highest priority
# 2. **Preferences colormap** — if set and not "auto" (see preferences documentation)
# 3. **Matplotlib style** — if the style sets `image.cmap` and prefs.colormap is "auto" (see styles documentation)
# 4. **Default preferences** — `prefs.colormap_sequential` or `prefs.colormap_diverging` (see preferences documentation)
#
# This means:
# - `ds.plot(cmap="inferno")` always uses inferno
# - `prefs.colormap = "cividis"` uses cividis (unless overridden by explicit cmap)
# - `ds.plot(style="grayscale")` with `prefs.colormap="auto"` uses grayscale
# - Default behavior uses preferences-defined sequential/diverging colormaps

# %% [markdown]
# ## Changing the Overall Style
#
# You can change the visual appearance using styles:

# %%
_ = ds.plot(style="grayscale")

# %% [markdown]
# Styles can affect fonts, grid appearance, backgrounds, and (in auto mode)
# colormap defaults. When passed to a `plot()` call, a style applies only to
# that plot. You can also set a style globally and persistently using
# `scp.preferences.style`, which affects subsequent plots.

# %% [markdown]
# ## The Mental Model
#
# In practice:
#
# - `ds.plot()` just works.
# - `method=` selects the geometry when the default is not what you want.
# - `cmap=` (or `palette=` for lines) changes colors.
# - `colorbar=` controls the colorbar.
# - `style=` changes the overall appearance.
# - `plot_multiple()` overlays several datasets, while `multiplot()` builds a
#   grid of axes.
# - `scp.preferences` changes defaults persistently.
#
# Continue with [customization](customization.ipynb), [plot types](plot_types.ipynb)
# or [styles](styles.ipynb) for the corresponding settings.
