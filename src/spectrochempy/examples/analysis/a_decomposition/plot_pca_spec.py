# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Explore an IR series with PCA
=============================

Fit a variance-threshold PCA after selecting acquisitions and masking an
interval. See the :doc:`PCA guide </userguide/analysis/pca>` for a comparison
with the full range, loadings, reconstruction and labeled scores.
"""

import spectrochempy as scp

# %%
# Inspect the selected and masked spectra
# ---------------------------------------
dataset = scp.omnic.read("irdata/nh4y-activation.spg")[::5]
dataset[:, 882.0:1280.0] = scp.MASKED
dataset

# %%
# Inspect the fitted outputs
# --------------------------
# The threshold is a fraction of explained variance, not a species count.
pca = scp.PCA(n_components=0.999)
_ = pca.fit(dataset)
pca.result

# %%
_ = pca.plot_scree()

# %%
_ = pca.plot_score()

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
