# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Inspect non-negative factors of an IR series
============================================

Fit four non-negative components after masking and shifting the input.
See the :doc:`factorization guide </userguide/analysis/factorization>` for
input preparation, display offsets, reconstruction and interpretation.
"""

import spectrochempy as scp

# %%
# Inspect the non-negative input
# ------------------------------
dataset = scp.omnic.read("irdata/nh4y-activation.spg")
dataset[:, 882.0:1280.0] = scp.MASKED
dataset -= dataset.min()
dataset

# %%
# Inspect the fitted factors
# --------------------------
model = scp.NMF(n_components=4, max_iter=2000)
_ = model.fit(dataset)
model.result

# %%
_ = model.result.W.T.plot(title="Factor weights", colormap=None)

# %%
_ = model.result.components.plot(title="Components", colormap=None)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
