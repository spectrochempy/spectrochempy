# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Predict corn moisture from NIR spectra
======================================

Keep the original 57/23 calibration/test split and five PLS components.
See the :doc:`PLS guide </userguide/analysis/pls>` for loading matrices,
calibration plots and interpretation.
"""

import spectrochempy as scp

# %%
# Inspect the M5 spectra
# ----------------------
datasets = scp.read("https://www.eigenvector.com/data/Corn/corn.mat", merge=False)
by_name = {dataset.name: dataset for dataset in datasets}
X = by_name["m5spec"]
X.title = "NIR spectra"
X.x.title = "Wavelength"
X.x.units = "nm"
y = by_name["propvals"][:, "Moisture"]
X

# %%
_ = X[::10].plot(title="Measured corn NIR spectra")

# %%
# Fit the calibration and inspect held-out predictions
# ----------------------------------------------------
model = scp.PLSRegression(n_components=5)
_ = model.fit(X[:57], y[:57])
predicted = model.predict(X[57:])
predicted

# %%
_ = model.plot_parity(y[57:], predicted, label="Held-out samples")

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
