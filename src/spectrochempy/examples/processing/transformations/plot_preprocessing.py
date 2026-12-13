# %%
# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa
"""
Chemometric preprocessing
=========================

Apply Standard Normal Variate (SNV) to an infrared series. Each spectrum is
centered and scaled using its own mean and standard deviation. This changes
relative amplitudes; it does not estimate a baseline or remove peaks.

For normalization methods, scaling dimensions, MSC and training statistics,
see the :doc:`transformation guide </userguide/processing/transformations>`.

.. meta::
   :gallery-methods: SNV
"""

import spectrochempy as scp

# %%
# Select a spectral region
# ------------------------
dataset = scp.omnic.read("irdata/nh4y-activation.spg")
region = dataset[:, 4000.0:2000.0]

# %%
# Normalize each spectrum with SNV
# --------------------------------
# SNV is equivalent to autoscaling along the spectral dimension, dim="x".
# The current implementation retains the input unit label; these scaled
# amplitudes should be interpreted as relative values.
corrected = region.snv()
corrected

# %%
# Compare the original and scaled series
# --------------------------------------
_ = scp.multiplot(
    [region, corrected],
    method="lines",
    ncol=2,
    labels=["Original series", "SNV (relative amplitudes)"],
    figsize=(10, 3.5),
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
