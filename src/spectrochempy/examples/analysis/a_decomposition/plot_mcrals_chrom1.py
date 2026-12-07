# %%
# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Resolve an HPLC-DAD run with supplied pure spectra
==================================================

Use the ALS2004 benchmark from :cite:t:`jaumot:2005` and
:cite:t:`jaumot:2015`. The :doc:`MCR-ALS guide </userguide/analysis/mcr_als>`
compares this initialization with EFA and explains constraints and augmentation.
"""

import spectrochempy as scp

# %%
# Inspect the experimental matrix
# --------------------------------
datasets = scp.matlab.read("matlabdata/als2004dataset.MAT", merge=False)
by_name = {dataset.name: dataset for dataset in datasets}
X = by_name["m1"]
guess = by_name["spure"]
X

# %%
# Fit four components from the reference spectra
# -----------------------------------------------
# The archive has no physical time or wavelength coordinates. Keep its indices.
mcr = scp.MCRALS()
_ = mcr.fit(X, guess)
mcr.result

# %%
_ = scp.multiplot(
    [mcr.C.T, mcr.St],
    nrow=1,
    ncol=2,
    labels=["Elution profiles", "Spectral profiles"],
    figsize=(8, 3),
)

# %%
# Inspect reconstruction and residuals
# -------------------------------------
_ = mcr.plot_merit(nb_traces=5)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
