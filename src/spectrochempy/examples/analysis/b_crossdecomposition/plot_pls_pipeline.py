# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Evaluate a fitted Corn PLS pipeline
====================================

Keep the original 60/20 split and autoscaling/PLS chain. See the
:doc:`pipeline guide </userguide/analysis/pipeline>` for fold-local
cross-validation, the split design and fitted step inspection.
"""

import spectrochempy as scp

# %%
# Inspect spectra and select moisture
# ------------------------------------
datasets = scp.read("https://www.eigenvector.com/data/Corn/corn.mat", merge=False)
by_name = {dataset.name: dataset for dataset in datasets}
X = by_name["m5spec"]
X.title = "NIR spectra"
X.x.title = "Wavelength"
X.x.units = "nm"
y = by_name["propvals"][:, "Moisture"]
y.title = "Moisture content"
y.units = "%"  # Same percentage convention as the existing pipeline workflow.
X

# %%
_ = X[::8].plot(title="Every eighth M5 corn spectrum")

# %%
# Keep the original deterministic split
# --------------------------------------
# This demonstration split does not establish experimental independence.
moisture_order = y.squeeze().argsort()
test_indices = sorted(moisture_order[3::4].tolist())
calibration_indices = [i for i in range(X.shape[0]) if i not in test_indices]
X_cal, y_cal = X[calibration_indices], y[calibration_indices]
X_test, y_test = X[test_indices], y[test_indices]

# %%
# Fit and inspect the held-out evaluation
# ----------------------------------------
pipeline = scp.Pipeline(
    [
        ("scale", scp.AutoscaleTransformer(dim="y")),
        ("pls", scp.PLSRegression(n_components=5, scale=False)),
    ]
)
_ = pipeline.fit(X_cal, y_cal)
result = pipeline.evaluate(X_test, y_test)
result

# %%
_ = scp.plot_parity(result.observed, result.predictions, label="Held-out samples")

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
