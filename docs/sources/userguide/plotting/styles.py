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
# # Styles
#
# Styles provide theme-level control over visual appearance. They affect
# fonts, grids, backgrounds, and default colormaps without changing your code.

# %% [markdown]
# ## Available Styles
#
# SpectroChemPy includes several built-in styles:

# %%
import spectrochempy as scp

ds = scp.omnic.read("irdata/nh4y-activation.spg")

scp.Meta(available_styles=list(scp.preferences.available_styles))

# %% [markdown]
# ## Applying a Style
#
# Apply a style to a single plot:

# %%
_ = ds.plot(style="grayscale")

# %% [markdown]
# ## Combining Style with Options
#
# Styles work with all other plot options:

# %%
_ = ds.plot(style="grayscale", xlim=(1800, 1500), ylim=(0, 2.5), grid=True)

# %% [markdown]
# ## Setting a Default Style
#
# Assigning `prefs.style` changes the default for subsequent plots and is
# persisted. Run the following snippet only when you want to change that
# default. The plotting cells above use a call-local style instead.
#
# ```python
# prefs = scp.preferences
# original_style = prefs.style
# try:
#     prefs.style = "grayscale"
#     _ = ds.plot()
#     prefs.style = "ggplot"
#     _ = ds.plot()
# finally:
#     prefs.style = original_style
# ```
#
# Restoring the previous style is different from `prefs.reset()`, which also
# clears saved plotting preferences. See [preferences](preferences.ipynb).

# %% [markdown]
# ## Style Characteristics
#
# | Style | Characteristics |
# |-------|-----------------|
# | `scpy` | Default SpectroChemPy appearance |
# | `grayscale` | Grayscale colors, sets image.cmap to "gray" |
# | `serif` | Serif fonts |
# | `sans` | Sans-serif fonts |
# | `paper` | Smaller fonts, higher DPI |
# | `notebook` | Optimized for Jupyter |
# | `talk` | Large fonts for presentations |
# | `poster` | Very large fonts |

# %% [markdown]
# ## Creating Custom Styles
#
# Save a snapshot of the current plotting preferences. This includes settings
# inherited from the active style, rather than only settings changed explicitly.
# Global Matplotlib settings are not included.
#
# Files go to `~/.spectrochempy/stylesheets/`, or `stylesheets/` under a custom
# configuration directory (`SCP_CONFIG_HOME`). An explicitly configured
# `prefs.stylesheets` directory is also supported. The installed package is
# never used as the output directory.
#
# Text that Matplotlib's line-based style format cannot preserve, such as a
# multiline date format, raises `ValueError` before any style file is written.

# The following opt-in snippet changes preferences and writes a persistent
# style file. Choose a name for your own style before running it. It is shown
# as a snippet so that running this notebook does not create user style files
# or reset your preferences automatically.
#
# ```python
# prefs = scp.preferences
# prefs.colormap_sequential = "plasma"
# prefs.font.family = "monospace"
# prefs.font.size = 11
# prefs.axes.grid = True
# _ = prefs.makestyle("mycustom")
# prefs.style = "mycustom"
# _ = ds.plot()
# ```

# %% [markdown]
# `ds.plot(style="mycustom")` applies the Matplotlib appearance for one plot.
# SpectroChemPy-specific settings, such as `colormap_sequential`, are stored as
# `##@` entries and loaded through `prefs.style`.
#
# To also register a style for use by name in plain Matplotlib, pass
# `to_mpl=True` to `makestyle()`. SpectroChemPy otherwise leaves Matplotlib's
# style directories unchanged. Shipped styles can be used in plain Matplotlib
# by their dotted name, for example `spectrochempy.plotting.stylesheets.scpy`.

# %% [markdown]
# ## How Styles Affect Colormaps
#
# Styles affect colormaps only when:
# 1. The style explicitly sets `image.cmap` in its definition
# 2. `prefs.colormap` is set to "auto" (the default)
#
# The `grayscale` style sets `image.cmap = "gray"`, so it changes the colormap
# when `prefs.colormap = "auto"`. If you set a specific `prefs.colormap`, the style
# will not override it.

# %% [markdown]
# ## Best Practice
#
# - Use **styles** for theme-level changes (publication, presentation)
# - Use **kwargs** for plot-specific adjustments
# - Use **preferences** for session defaults
#
# This separation keeps your code flexible and reproducible.
