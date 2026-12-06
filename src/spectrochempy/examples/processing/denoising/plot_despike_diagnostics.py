# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa

"""
Inspect despiking corrections and narrow-band preservation
===========================================================

A controlled spike near a genuine band shows why corrections need inspection.
See the :doc:`denoising guide </userguide/processing/denoising>` for the full
four-case, three-method comparison, including the spike-free control.
"""

import spectrochempy as scp

# %%
# Create a known reference and add one spike
# -------------------------------------------
x = scp.Coord.linspace(200, 1800, 81, units="cm^-1", title="Raman shift")
band = scp.gaussian(
    x, center=1000, height=4, sigma=40, axis_unit="cm^-1", signal_unit="dimensionless"
)
baseline = 10 + 0.003 * scp.arange(81, coordset=[x])
reference = band + baseline + scp.normal(scale=0.02, size=81, seed=42, coordset=[x])
observed = reference.copy()
observed[1060.0] += 20

# %%
# Check the correction diagnostic on the original coordinates
# -------------------------------------------------------------
# A method can change the genuine band as well as the injected spike.
corrected, changed = observed.despike(
    method="neighbors", dim="x", delta=6, return_mask=True
)
changed

# %%
_ = scp.plot_multiple(
    [reference, observed, corrected],
    labels=["Spike-free reference", "Contaminated", "Neighbors correction"],
    method="pen",
    xlim=(800, 1200),
    legend="best",
    figsize=(7, 3),
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
