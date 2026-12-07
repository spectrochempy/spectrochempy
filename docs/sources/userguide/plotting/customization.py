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
# # Customizing a Plot
#
# The default plot is designed to look good with minimal effort.
# However, every visual aspect can be adjusted using keyword arguments
# passed to `ds.plot()`. This page covers the most common customizations.

# %% [markdown]
# ## Line Appearance
#
# For 1D and 2D datasets, you can adjust how lines appear:

# %%
import spectrochempy as scp

ds = scp.omnic.read("irdata/nh4y-activation.spg")
ds

# %% [markdown]
# ### Color

# %%
_ = ds.plot(color="red")

# %% [markdown]
# ### Line Width

# %%
_ = ds.plot(linewidth=2)

# %% [markdown]
# The short alias `lw=...` is accepted as well:

# %%
_ = ds.plot(lw=2)

# %% [markdown]
# ### Line Style

# %%
_ = ds.plot(linestyle="--")

# %% [markdown]
# The corresponding short alias is `ls=...`:

# %%
_ = ds.plot(ls="--")

# %% [markdown]
# ### Marker

# %%
_ = ds.plot(marker="o")

# %% [markdown]
# Marker-related aliases such as `ms` (marker size) and `mew`
# (marker edge width) are normalized automatically:

# %%
_ = ds.plot(marker="o", ms=5, mew=1.5)


# %% [markdown]
# ## Axis Limits
#
# Restrict the displayed range with `xlim`. This changes the view, not the
# dataset. Coordinate slicing creates a subset and can also change automatic
# scaling; it is not generally the same operation as changing the view.
# %%
_ = ds.plot(xlim=(2000, 1000))

# %%
_ = ds.plot(ylim=(0, 0.5))

# %% [markdown]
# ## Figure Size
#
# Control the figure dimensions (width, height in inches):

# %%
_ = ds.plot(figsize=(10, 4))

# %% [markdown]
# ## Titles and Labels
#
# Set the title and labels in the plotting call:

# %%
_ = ds.plot(
    title="NH4Y Activation Spectrum",
    xlabel="Wavenumber (cm⁻¹)",
    ylabel="Absorbance (a.u.)",
)

# %% [markdown]
# ## Grid
#
# Add a grid for easier reading:

# %%
_ = ds.plot(grid=True)

# %% [markdown]
# ## Colormap
#
# As shown in the overview, change colors using the `cmap` argument:

# %%
_ = ds.plot(cmap="viridis")

# %% [markdown]
# The aliases `c=...` for line color and `colormap=...` for `cmap=...` are also
# accepted:

# %%
_ = ds[0].plot(c="darkred")

# %%
_ = ds.plot_image(colormap="plasma")

# %% [markdown]
# ### Categorical Colors (cmap=None)
#
# For line plots, passing `cmap=None` uses categorical colors instead of a continuous colormap:

# %%
_ = ds.plot_lines(cmap=None)

# %% [markdown]
# ## Colormap Normalization
#
# Customize how colors map to values with named normalizations:

# %%
# Centered norm - useful for data with a natural center (e.g., deviations from mean)
_ = ds.plot_image(cmap="RdBu_r", norm="centered")

# %%
# Log norm - useful for data spanning several orders of magnitude
_ = ds.plot_image(cmap="viridis", norm="log", vmin=0.01, vmax=1.0)

# %% [markdown]
# ## Combining Customizations
#
# Most arguments can be combined for a tailored plot:

# %%
_ = ds.plot(
    xlim=(1500, 4000),
    ylim=(0, 0.8),
    linewidth=1.5,
    linestyle="-",
    grid=True,
    figsize=(10, 5),
)

# %% [markdown]
# ## Composite Plot Customization
#
# Analysis and comparison plots such as `plot_score`, `plot_compare`,
# `plot_merit`, `plot_baseline`, and `plot_parity` accept keyword arguments
# for fine-grained control over visual appearance.
#
# ### Score Plot: Marker and Transparency
#
# The `plot_score` function (accessible via `PCA.plot_score` or standalone
# `scp.plot_score`) supports `marker`, `s` (marker size), and `alpha`
# (transparency). For a PCA model fitted on the dataset used above:

# %%
pca = scp.PCA(n_components=3)
_ = pca.fit(ds)
_ = pca.plot_score(marker="s", s=30, alpha=0.7)

# %% [markdown]
# These parameters are forwarded to `matplotlib.axes.Axes.scatter`.
#
# ### Compare / Merit Plot: Line Style Parameters
#
# The `plot_compare` function accepts domain-specific keyword aliases
# for style control:
#
# | Parameter | Effect | Default |
# |---|---|---|
# | `exp_linestyle`, `calc_linestyle`, `resid_linestyle` | Line style per category | `"-"`, `"--"`, `"-"` |
# | `exp_linewidth`, `calc_linewidth`, `resid_linewidth` | Line width per category | `1.0`, `1.6`, `1.0` |
# | `exp_c`, `calc_c`, `resid_c` | Color per category | Semantic defaults |
# | `offset` | Vertical separation between groups | `None` |
# | `nb_traces` | Number of traces to display | `"all"` |
#
# Example, comparing the dataset with its PCA reconstruction:

# %%
_ = scp.plot_compare(
    ds,
    pca.inverse_transform(),
    exp_linestyle="-",
    calc_linestyle=":",
    exp_linewidth=1.5,
    calc_linewidth=2.0,
    offset=0.1,
)

# %% [markdown]
#
# ### Parity Plot: Scatter Parameters
#
# The `plot_parity` function (accessible via `pls.plot_parity` or standalone
# `scp.plot_parity`) passes keyword arguments directly to
# `matplotlib.axes.Axes.scatter`:
#
# ```python
# plot_parity(Y, Y_hat, s=20, marker="o", alpha=0.5, c="tab:blue")
# ```
#
# ### Lifecycle Control for Composites
#
# All composite functions accept the same lifecycle parameters:
#
# - `ax`: Existing axes to plot on (creates new figure if `None`).
# - `clear`: Whether to clear the axes before plotting (`True` by default;
#   set to `False` to overlay on existing axes).
# - `show`: Whether to display the figure (`True` by default).

# %%
_, (ax1, ax2) = scp.subplots(1, 2, figsize=(12, 4))
_ = pca.plot_score(ax=ax1, show=False)
_ = pca.plot_scree(ax=ax2, show=True)

# %% [markdown]
#
# `scp.subplots()` creates an empty grid; the plotting methods fill its panels.
# Use `show=False` until the last plot. To export the whole figure, pass
# `output="pca.pdf"` on that last call after adding any annotations or legends.
# `sharex=True` or `sharey=True` links the corresponding axes. After drawing,
# `ax.label_outer()` can hide labels on inner panels.
# The returned figure and axes are Matplotlib objects, so their methods remain
# available for advanced customization without importing `pyplot`.

# %% [markdown]
#
# ## The Mental Model
#
# To summarize:
#
# - `ds.plot()` gives you a clean default.
# - Keyword arguments customize a single plot.
# - The returned Axes object provides full Matplotlib control.
# - Composite plots (`plot_score`, `plot_compare`, etc.) have their own
#   domain-specific parameters but follow the same `ax`/`clear`/`show` contract.
# - Persistent changes across sessions are handled via `scp.preferences` (covered elsewhere).
#
# These tools cover most day-to-day plotting needs.
