# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa
"""
Mask a saturated region and transform an IR dataset
===================================================

This example shows three common operations on a 2D infrared dataset:
masking a saturated region, transposing the dataset, and converting axis units.
See the :doc:`transformation guide </userguide/processing/transformations>`
for details on dimensions, masks and compatible units.
"""

import spectrochempy as scp

# %%
# Load and inspect the dataset
# ----------------------------
dataset = scp.omnic.read("irdata/nh4y-activation.spg")
dataset.y -= dataset.y[0]
dataset.y.title = "time"

prefs = scp.preferences
prefs.figure.figsize = (7, 3.5)
prefs.colormap = "Dark2"
prefs.colorbar = True
_ = dataset.plot()

# %%
# Mask a saturated region
# -----------------------
dataset[:, 1290.0:890.0] = scp.MASKED
_ = dataset.plot()

# %%
# The mask is respected by subsequent operations such as reductions:
dataset.max()

# %%
# Transpose the dataset
# ---------------------
# Transposition exchanges axes while preserving data and mask:
transposed = dataset.T
transposed

# %%
_ = transposed.plot()

# %%
# Convert coordinate units
# ------------------------
dataset.y.ito("hours")
_ = dataset.plot()

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
