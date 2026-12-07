# %%
# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa
"""
Slice an NDDataset with indices and coordinates
===============================================

Select a time interval and a carbonyl region from an infrared series.
Float bounds select physical coordinates; integers select sample positions.
See the :doc:`slicing guide </userguide/processing/slicing>` for index strides,
endpoint conventions and nearest-coordinate selection.
"""

import spectrochempy as scp

# %%
# Read the experimental series
# ----------------------------
series = scp.omnic.read(
    "irdata/CO@Mo_Al2O3.SPG", description="CO adsorption, difference spectra"
)
series.y = (series.y - series[0].y).to("minute")
series

# %%
# Select by index or physical coordinates
# ---------------------------------------
first_four = series[:4]
window = series[80.0:137.0, 2300.0:1900.0]
window

# %%
# Plot the selected window
# ------------------------
_ = window.plot()

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
