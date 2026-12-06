# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa
"""
Choose an explicit plot type for a 2D IR dataset
================================================

Show the same prepared series as lines and contours. The
:doc:`plot-type guide </userguide/plotting/plot_types>` covers the other
geometries, colorbars, projections and panel layouts.
"""

import spectrochempy as scp

# %%
# Inspect the prepared series
# ----------------------------
dataset = scp.omnic.read("irdata/nh4y-activation.spg")
dataset = dataset[:, 4000.0:650.0]
dataset.y -= dataset.y[0]
dataset.y.ito("hour")
dataset.y.title = "Time on stream"
dataset[:, 1290.0:920.0] = scp.MASKED
dataset

# %%
# Use explicit geometries
# -------------------------
# The data and mask are the same in both views.
_ = dataset.plot_lines(figsize=(7, 3))

# %%
_ = dataset.plot_contour(colorbar=True, figsize=(7, 3))

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
