# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Inspect a Carroucell experiment by sample holder
#
# The [Carroucell plugin](carroucell.rst) reads a directory of OMNIC spectra
# recorded for different sample holders. Install the plugin and the
# [example data](../../gettingstarted/install/install_adds.rst) before running
# this walkthrough. The documentation fixture contains scans 1–3 for two
# holders, selected unchanged from the public example experiment, with no
# temperature spreadsheet. It inspects the imported groups without resampling or
# applying a processing model.

# %% [markdown]
# ## Import a numbered range of scans
#
# `spectra=(1, 3)` selects scan numbers 1 through 3, including both endpoints.
# `merge=False` retains the per-holder grouping. Background files are excluded
# by default. `local_only=True` uses the locally installed example directory.

# %%
import spectrochempy as scp

imported = scp.carroucell.read(
    "irdata/carroucell_samp",
    spectra=(1, 3),
    merge=False,
    local_only=True,
)
holders = [imported] if isinstance(imported, scp.NDDataset) else list(imported)
scp.Meta(groups=[{"name": group.name, "shape": group.shape} for group in holders])

# %% [markdown]
# The reader may return a single dataset or a list-like collection. Normalizing
# the container above makes the following inspection work for either case.
# Each group contains scans with compatible spectral grids and signal quantities.
# Incompatible scans remain separate even when they share a holder name; inspect
# the names and geometry rather than assuming one returned object per holder.

# %%
first = holders[0]
first

# %% [markdown]
# ## Inspect acquisition coordinates before plotting
#
# The spectral coordinate belongs to `x`; the acquisition coordinate belongs to
# `y`. Its labels retain source information. If the experiment contains a single
# supported temperature spreadsheet, the reader adds interpolated temperatures
# to those labels. The coordinate display below shows what is actually present
# in this imported group.

# %%
first.y

# %%
_ = first.plot()

# %% [markdown]
# ## Continue with your experiment
#
# Replace the example directory with `scp.pathclean("path/to/experiment")`.
# Choose the scan-number interval explicitly, then inspect each returned group.
# Use the [dataset guide](../objects/dataset/dataset.ipynb) for coordinate
# selection and the [processing guide](../processing/index.rst) before applying
# a common treatment to the imported spectra.
#
# The [plugin overview](carroucell.rst) describes grouping, `merge=True`,
# background selection and clock offsets for temperature labels. A requested
# merge does not make incompatible grids or signal quantities compatible.
