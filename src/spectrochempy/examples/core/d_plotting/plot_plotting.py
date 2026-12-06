# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa
"""
Introduction to the plotting library
====================================

Inspect one measured spectrum, then plot it with labels from its metadata.
See the :doc:`plotting overview </userguide/plotting/overview>` for overlays,
separate panels and saving figures. The :doc:`style guide
</userguide/plotting/styles>` explains per-call and persistent appearance.
"""

import spectrochempy as scp

# %%
# Inspect a measured spectrum
# ----------------------------
dataset = scp.omnic.read("irdata/nh4y-activation.spg")
spectrum = dataset[0].squeeze()
spectrum

# %%
# Draw the spectrum
# -------------------
# Coordinates, title and units supply the default labels.
_ = spectrum.plot(figsize=(7, 3))

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
