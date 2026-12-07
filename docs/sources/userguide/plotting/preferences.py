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
# # Plotting Preferences
#
# Keyword arguments customize one plot. Preferences change defaults for
# subsequent plots and are persisted for later sessions. Start with per-call
# options when you only need one figure to look different.
#
# ## Accessing Preferences
#
# Inspect a compact snapshot without printing the entire configuration.

# %%
import spectrochempy as scp

prefs = scp.preferences
ds = scp.omnic.read("irdata/nh4y-activation.spg")
scp.Meta(
    figure_size=list(prefs.figure.figsize),
    colormap=prefs.colormap,
    font_family=prefs.font.family,
    style=prefs.style,
)

# %% [markdown]
# ## Changing Defaults
#
# This opt-in snippet changes persistent defaults. Keep the values you need
# to restore rather than calling a full reset as routine cleanup.
#
# ```python
# original_cmap = prefs.colormap
# original_figsize = list(prefs.figure.figsize)
# try:
#     prefs.colormap = "magma"
#     prefs.figure.figsize = (8, 4)
#     _ = ds.plot_image()
# finally:
#     prefs.colormap = original_cmap
#     prefs.figure.figsize = original_figsize
# ```
#
# The executed illustration below uses the equivalent per-call options, so
# running this notebook does not change your plotting defaults. The selected
# spectrum series is unchanged.

# %%
_ = ds.plot_image(cmap="magma", figsize=(8, 4))

# %% [markdown]
# ## Resetting to Defaults
#
# `prefs.reset()` resets all plotting preferences and removes the saved ones.
# It restores the default `scpy` style; it does not restore an arbitrary prior
# user configuration. Use it deliberately when you want that complete reset:
#
# ```python
# prefs.reset()
# ```
#
# These persistent-setting snippets are not executed automatically by the
# notebook. They are separate from the per-call plotting examples.
#
# ## Common Preferences
#
# | Preference | Description |
# | --- | --- |
# | `prefs.colormap` | Colormap policy or an explicit default colormap |
# | `prefs.colormap_sequential` | Sequential colormap used by automatic selection |
# | `prefs.colormap_diverging` | Diverging colormap used by automatic selection |
# | `prefs.figure.figsize` | Figure width and height in inches |
# | `prefs.font.family` | Font family |
# | `prefs.font.size` | Font size |
# | `prefs.axes.grid` | Grid visibility |
# | `prefs.style` | Default visual style |
#
# For a single figure, pass explicit options instead:

# %%
_ = ds.plot(style="serif", cmap="plasma", figsize=(7, 3))

# %% [markdown]
# ## Group Access
#
# Groups provide focused views. Their existing rich representations show the
# available keys and values without a long console listing.

# %%
prefs.lines

# %%
prefs.font

# %% [markdown]
# ## Getting Help
#
# The public helper prints the description and current/default values for a
# setting when you request it:
#
# ```python
# prefs.help("colormap")
# ```
#
# `prefs.list_all()` prints the complete reference. Use it for inspection,
# rather than adding that full listing to every notebook execution.
#
# ## The Mental Model
#
# - `ds.plot(cmap="magma")`: option for this plot.
# - `prefs.colormap = "magma"`: persistent default for subsequent plots.
# - `ds.plot(style="grayscale")`: theme for this plotting call.
#
# See [styles](styles.ipynb) for style snapshots and
# [customization](customization.ipynb) for per-call options.
