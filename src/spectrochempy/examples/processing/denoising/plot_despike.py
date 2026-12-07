# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa

"""
Removing cosmic ray spikes from a Raman spectrum
================================================

Inspect one despiking result together with its correction diagnostic. See the
:doc:`denoising guide </userguide/processing/denoising>` for method comparisons
and checks on genuine narrow bands.
"""

import spectrochempy as scp

# %%
# Prepare one measured spectrum
# ------------------------------
dataset = scp.read("ramandata/labspec/serie190214-1.txt")
spectrum = dataset[0, 70.0:].squeeze().snip()
spectrum

# %%
# Inspect which values actually changed
# --------------------------------------
# These settings are illustrative. A changed value is not proof of a cosmic ray.
corrected, changed = spectrum.despike(
    method="katsumoto", dim="x", size=11, delta=5, return_mask=True
)
changed

# %%
_ = scp.plot_multiple(
    [spectrum, corrected],
    labels=["Prepared measurement", "Despiked"],
    legend="best",
    method="pen",
    figsize=(7, 3),
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
