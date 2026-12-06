# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Transform an FTIR interferogram
================================

Read a calibrated interferogram, correct its offset and inspect the transform.
See the :doc:`FTIR guide </userguide/processing/interferogram>` for calibration,
apodization and comparison with instrument software.
"""

import spectrochempy as scp

# %%
# Inspect the measurement
# -----------------------
interferogram = scp.omnic.read("irdata/interferogram/interfero.SPA")
interferogram

# %%
# Correct the offset and transform
# --------------------------------
# Check that the final quarter represents the offset before using this setting.
# Zero filling samples the Fourier spectrum more finely without adding resolution.
corrected = interferogram.dc(dim="x", len=0.25)
spectrum = corrected.fft(dim="x", size=2 * corrected.size)
spectrum

# %%
# Plot a nonzero wavenumber range
# -------------------------------
# The result is a single-beam intensity spectrum, not an absorbance spectrum.
region = spectrum[..., 4000.0:400.0]
_ = region.plot(figsize=(7, 3))

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
