# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Validate a fixed PLS model on corn spectra
==========================================

Keep five components and five shuffled folds with seed 7. See the
:doc:`cross-validation guide </userguide/analysis/cross_validation>` for
fold-local MSC, metric validity and the full two-model comparison.
"""

import spectrochempy as scp

# %%
# Inspect the data
# -----------------
datasets = scp.read("https://www.eigenvector.com/data/Corn/corn.mat", merge=False)
by_name = {dataset.name: dataset for dataset in datasets}
X = by_name["m5spec"]
X.title = "NIR spectra"
X.x.title = "Wavelength"
X.x.units = "nm"
X.y.title = "sample"
y = by_name["propvals"][:, "Moisture"].squeeze()
y.title = "Moisture content"
y.units = "%"
y.y.title = "sample"
X

# %%
_ = X[::8].plot(title="Every eighth M5 corn spectrum")

# %%
# Inspect out-of-fold predictions
# --------------------------------
model = scp.PLSRegression(n_components=5)
cv = scp.KFold(n_splits=5, shuffle=True, random_state=7)
result = scp.cross_validate(model, X, y, cv=cv, metrics=("rmsecv", "r2", "bias", "mae"))
result

# %%
_ = scp.plot_parity(result.observed, result.oof_predictions, label="Out-of-fold")

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
