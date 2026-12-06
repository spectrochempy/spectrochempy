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
"""

import spectrochempy as scp

# %%
# Prepare a spectral series
# --------------------------
# Crop the inactive end of this acquisition. SNIP removes a background here;
# it is a separate choice from PCA reconstruction.
dataset = scp.read("ramandata/labspec/serie190214-1.txt")
prepared = dataset[0.0:6500.0, 70.0:].snip()
prepared

# %%
# Reconstruct with a chosen explained-variance target
# ----------------------------------------------------
# 95 is a percentage of explained variance, not a percentage of noise removed.
# Weak chemical variation can be discarded together with noise.
reconstructed = prepared.denoise(ratio=95, dim="x")
reconstructed

# %%
_ = scp.plot_multiple(
    [prepared[0].squeeze(), reconstructed[0].squeeze()],
    labels=["Prepared measurement", "PCA reconstruction (95%)"],
    legend="best",
    method="pen",
    figsize=(7, 3),
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
