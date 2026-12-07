# %%
# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa
"""
NDDataset baseline correction
==============================

Fit a multivariate pchip baseline to an infrared series and inspect the
estimated background with the corrected spectra. The regions and component
count below are specific to this dataset.

For model comparisons, range selection, masks and one-step methods, see the
:doc:`baseline guide </userguide/processing/baseline>` and
:doc:`reweighted models </userguide/processing/reweighted_baseline>`.
"""

# %%
import spectrochempy as scp

# %%
# Prepare the spectral series
# ---------------------------
# Keep the spectral region of interest, remove a linear trend, and shift the
# series to positive values before fitting the multivariate baseline.
nd = scp.omnic.read("irdata/nh4y-activation.spg")
ndp = nd[:, 1291.0:5999.0].basc()
ndp -= ndp.min()
ndp

# %%
# Fit a baseline on selected regions
# ----------------------------------
# Choose regions expected to contain background rather than spectral bands.
processor = scp.Baseline(
    multivariate=True,
    model="polynomial",
    order="pchip",
    n_components=5,
    ranges=[
        [1556.30, 1568.26],
        [1795.00, 1956.75],
        [3766.03, 3915.81],
        [4574.26, 4616.04],
        [4980.10, 4998.01],
        [5437.52, 5994.70],
    ],
)
_ = processor.fit(ndp)
corrected = processor.corrected
corrected

# %%
# Inspect the fit before using corrected peaks
# --------------------------------------------
# The figure shows the original spectra, estimated baselines, corrected
# spectra and the baseline regions. Check for loss of broad or weak bands.
_ = processor.plot(show_regions=True)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
