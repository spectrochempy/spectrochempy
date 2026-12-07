# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Resample a spectrum onto a chosen grid
========================================

Use interpolation when the target positions fall between measured samples.
See the :doc:`alignment guide </userguide/processing/alignment>` for joins,
masks, range limits and aligning several datasets.
"""

import spectrochempy as scp

# %%
# Inspect the measured spectrum
# -----------------------------
spectrum = scp.NDDataset(
    [0.2, 0.7, 0.8, 0.3, 0.15, 0.08],
    coordset=[scp.Coord.linspace(1001, 1011, 6, units="cm^-1", title="wavenumber")],
    units="absorbance",
    title="absorbance",
    name="measured spectrum",
)
spectrum

# %%
# Choose positions inside the measured range
# ------------------------------------------
target = scp.Coord.linspace(1002, 1008, 4, units="cm^-1", title="wavenumber")
resampled = spectrum.interpolate(dim="x", coord=target, method="linear")
resampled

# %%
# Interpolation estimates values; it does not add spectral resolution.
_ = scp.plot_multiple(
    [spectrum, resampled],
    labels=["Measured", "Interpolated"],
    legend="best",
    method="pen",
    figsize=(7, 3),
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
