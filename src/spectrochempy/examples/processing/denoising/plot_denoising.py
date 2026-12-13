# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa

"""
Denoising a 2D Raman spectrum
=============================

Reconstruct a Raman series with PCA, then compare one measured spectrum with
its reconstruction. See the :doc:`denoising guide </userguide/processing/denoising>`
for smoothing, spike removal and parameter choices.

.. meta::
   :gallery-methods: detrend, denoise, PCA
"""

import spectrochempy as scp

# %%
# Prepare a spectral series
# --------------------------
# Keep the original spectral crop and linear detrending recipe. The guide
# retains the comparison with the default, 95% and 90% variance targets.
dataset = scp.read("ramandata/labspec/serie190214-1.txt")
prepared = dataset[:, 60.0:].detrend()
prepared

# %%
# Reconstruct with a chosen explained-variance target
# ----------------------------------------------------
# The default 99.8 is a percentage of explained variance, not noise removed.
# Weak chemical variation can be discarded together with noise.
reconstructed = prepared.denoise(dim="x")
reconstructed

# %%
_ = scp.plot_multiple(
    [prepared[0].squeeze(), reconstructed[0].squeeze()],
    labels=["Prepared measurement", "PCA reconstruction (default 99.8%)"],
    legend="best",
    method="pen",
    figsize=(7, 3),
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
