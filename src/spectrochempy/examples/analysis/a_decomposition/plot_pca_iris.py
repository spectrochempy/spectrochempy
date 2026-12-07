# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Compare PCA component selection on Iris
========================================

Compare MLE selection and a variance threshold on the built-in Iris dataset.
See the :doc:`PCA guide </userguide/analysis/pca>` for loadings, scores and
interpretation. The data source is described by ``scp.load_iris`` and :cite:t:`fisher:1936`.
"""

import spectrochempy as scp

# %%
# Inspect the data
# -----------------
dataset = scp.load_iris()
dataset

# %%
# Compare selection rules
# -----------------------
# MLE requires n_observations >= n_features. A variance threshold answers a
# different question: how many components retain the requested variance?
mle = scp.PCA(n_components="mle")
_ = mle.fit(dataset)
pca = scp.PCA(n_components=0.999)
_ = pca.fit(dataset)
scp.Meta(
    mle_components=mle.n_components,
    mle_cumulative_variance_percent=mle.cumulative_explained_variance[-1].value,
    threshold_components=pca.n_components,
)

# %%
pca.result.scores

# %%
_ = pca.plot_scree()

# %%
_ = pca.plot_score(color_mapping="labels")

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
