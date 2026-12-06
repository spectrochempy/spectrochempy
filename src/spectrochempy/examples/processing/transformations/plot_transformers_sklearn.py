# %%
# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa
"""
Preprocessing transformers and scikit-learn compatibility
=========================================================

Learn per-wavenumber scaling on training spectra and reuse it on held-out
spectra. The ordered split below illustrates the API, rather than evaluating
an independent predictive model.

For parameter inspection, cloning and sample-local operations, see the
:doc:`transformation guide </userguide/processing/transformations>` and the
:doc:`Pipeline guide </userguide/analysis/pipeline>`.
"""

import spectrochempy as scp

# %%
# Split observations before fitting
# ---------------------------------
dataset = scp.omnic.read("irdata/nh4y-activation.spg")
region = dataset[:, 4000.0:2000.0]
X_train = region[:40]
X_test = region[40:]

# %%
# Fit on training data and reuse its statistics
# ---------------------------------------------
scaler = scp.AutoscaleTransformer(dim="y")
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_test_scaled

# %%
# Inspect the held-out transformed spectra
# ----------------------------------------
# The current implementation retains the source unit label. The autoscaled
# values are relative amplitudes, not absolute absorbance measurements.
_ = X_test_scaled.plot(title="Held-out spectra: training mean and scale")

# %%
# Recover the training values with the same fitted scaler
# -------------------------------------------------------
X_train_restored = scaler.inverse_transform(X_train_scaled)
X_train_restored

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
