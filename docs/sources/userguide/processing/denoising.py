# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: title,-all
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
# ---

# %% [markdown]
# # Denoising and spike removal
#
# Use smoothing for local noise, PCA reconstruction for a spectral series, and
# spike detection for isolated outliers. These operations serve different
# purposes; compare each result with the original before combining them.
# See [Filtering and smoothing](smoothing.ipynb) for window choices.

# %%
import spectrochempy as scp

# %% [markdown]
# ## Denoising 2D spectra
# Filtering can be applied along the spectral dimension of each row in a 2D
# dataset. Here a Raman series contains noise and cosmic-ray spikes.
#
# e.g., let's take a series of Raman spectra for demonstration: These spectra present both a significant noise and cosmic rays spikes.

# %%
# Load the data
dataset = scp.read("ramandata/labspec/serie190214-1.txt")
dataset

# %%
# select the useful region (in particular spectra are 0 after 6500 s)
nd = dataset[0.0:6500.0, 70.0:]
# baseline correction the data (for a easier comparison)
nd1 = nd.snip()
# plot
prefs = scp.preferences
prefs.figure.figsize = (9, 5)
_ = nd1.plot()

# %% [markdown]
# We can apply a Savgol filter to denoise the spectra

# %%
nd2 = nd1.savgol(size=7, order=2)
_ = nd2.plot()

# %% [markdown]
# The problem is that, not only the spikes are not removed, but they are also broadened.

# %% [markdown]
# A better way to simply denoise this spectra is to use the `denoise` dataset method.
#
# This method fits PCA and reconstructs the series from the selected components.
# `ratio` is the requested percentage of explained variance (default 99.8%).
# It is not a percentage of noise removed. A lower value can discard weak
# chemical variation as well as noise; inspect the reconstruction carefully.

# %%
nd3 = nd1.denoise(ratio=90)
_ = nd3.plot()

# %% [markdown]
# Compare the reconstructed series with the input. PCA reconstruction is not
# a dedicated cosmic-ray detector, and spikes may remain.

# %% [markdown]
# ## Removing cosmic rays spike from Raman spectra

# %% [markdown]
# ### Median filter

# %% [markdown]
# A first way to perform this is to apply a median-filter to the data

# %%
filter = scp.Filter(method="median", size=5)
nd4 = filter(nd1)
_ = nd4.plot()

# %% [markdown]
# However, the spike are not fully removed, and are broadened.

# %% [markdown]
# ### `despike` method
#
# For isolated spikes, inspect the despike methods. The default method ('katsumoto') is based on
# `katsumoto:2003`{.interpreted-text role="cite:t"}. The second one ('whitaker') is based on `whitaker:2018`{.interpreted-text role="cite:t"}
# For both methods, tune `delta`, a threshold for the detection of spikes, and
# `size` the size of the window to consider around the spike to estimate the original intensity.

# %%
X = nd1[0]
nd5 = scp.despike(X, size=11, delta=5)
_ = X.plot()
_ = nd5.plot(clear=False, ls="-", c="r")

# %% [markdown]
# Getting the desired results require the tuning of size and delta parameters. And sometimes may need to repeat the procedure on a previously filtered spectra.
#
# For example, if size or delta are badly chosen, valid peaks could be removed.
# Use `return_mask=True` to inspect which samples changed on the original
# coordinates. These changes are not confirmed cosmic rays.

# %%
nd5b, changed = scp.despike(X, size=21, delta=2, return_mask=True)
_ = X.plot()
_ = nd5b.plot(clear=False, ls="-", c="r")

# %% [markdown]
# The boolean diagnostic shows the positions to inspect in the corrected spectrum.

# %%
_ = changed.plot()

# %% [markdown]
# Last we can apply it to the full 2D dataset

# %%
nd6 = scp.despike(nd1, size=11, delta=5)
_ = nd6.plot()

# %% [markdown]
# The choice of size and delta can depend on the spectrum. Inspect the changed
# samples rather than treating every correction as a confirmed cosmic ray.
#
# A possibility to improve it is to apply a denoise filter afterward.

# %%
nd7 = nd6.denoise(ratio=92)
_ = nd7.plot()

# %% [markdown]
# The 'whitaker' method is also available:
# %%
nd8 = scp.despike(nd1, size=11, delta=5, method="whitaker")
_ = nd8.plot()
