# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Inspect evolving factors in an ordered IR series
================================================

Keep the original row order and masked intervals. See the
:doc:`initial-profile guide </userguide/analysis/initialization>` for backward
diagnostics, cutoff behavior, component profiles and comparison with PCA.
"""

import spectrochempy as scp

# %%
# Inspect the prepared series
# ----------------------------
dataset = scp.omnic.read("irdata/nh4y-activation.spg")
dataset.y -= dataset.y[0]
dataset[:, 1230.0:920.0] = scp.MASKED
dataset[:, 5997.0:5993.0] = scp.MASKED
dataset

# %%
# Inspect the forward diagnostics
# --------------------------------
efa = scp.EFA(n_components=None, cutoff=None)
_ = efa.fit(dataset)
efa.result

# %%
forward = efa.f_ev[:, :5]
_ = forward.T.plot(yscale="log", legend=forward.k.labels)

# %%
# Keep the original illustrative three-component choice.
efa.n_components = 3
profiles = efa.transform()
_ = profiles.T.plot(title="EFA determined concentrations", legend=profiles.k.labels)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
