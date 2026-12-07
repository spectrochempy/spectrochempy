# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa
"""
Explore an IR activation series with Noda's 2D-COS
==================================================

Calculate synchronous and asynchronous maps for a baseline-corrected NH4Y
activation series. The acquisition times include a missing scan; the transform
retains this uneven perturbation grid. The :doc:`2D-COS guide
</userguide/analysis/correlation_2d>` explains weighting, baseline choices,
interpretation and contours with reference spectra.
"""

# sphinx_gallery_thumbnail_number = 2

import spectrochempy as scp

# %%
# Prepare the spectral region
# ---------------------------
# Exclude saturation below 1250 cm-1 before fitting the same illustrative
# polynomial SVD baseline. Keep the temporal sampling unchanged.
spectra = scp.omnic.read("irdata/nh4y-activation.spg")
spectra.y.title = "acquisition time"
region = spectra[:, 4000.0:1250.0]
baseline = scp.Baseline(
    model="polynomial",
    order=2,
    multivariate="svd",
    n_components=3,
    ranges=[[3900.0, 3980.0], [2100.0, 2200.0], [1800.0, 1900.0]],
    include_limits=False,
)
_ = baseline.fit(region)
corrected = baseline.transform()
_ = corrected[::5].plot()

# %%
# Inspect the maps
# ----------------
# Downsample the spectral axis only. The returned maps retain squared signal
# units, with wavenumber on both axes.
result = scp.correlation_spectroscopy(corrected[:, ::4], perturbation_dim="y")
result.synchronous

# %%
result.asynchronous

# %%
# Compare relative contours
# -------------------------
# Scale each display copy independently; the original maps remain unchanged.
# Red solid contours are positive and blue dashed contours are negative.
maps = [result.synchronous, result.asynchronous]
maxima = [float(abs(dataset).max()) for dataset in maps]
display_maps = [
    (dataset / maximum if maximum else dataset.copy()).to(None, force=True)
    for dataset, maximum in zip(maps, maxima, strict=True)
]
fractions = [0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9]
_ = scp.multiplot(
    display_maps,
    method="contour",
    ncol=2,
    labels=["Synchronous (relative)", "Asynchronous (relative)"],
    levels=[-value for value in fractions[::-1]] + fractions,
    positive_color="#b2182b",
    negative_color="#2166ac",
    positive_linestyle="-",
    negative_linestyle="--",
    equal_aspect=True,
    diagonal=True,
    xlim=(4000, 1250),
    ylim=(4000, 1250),
    colorbar=False,
    figsize=(10, 4),
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
