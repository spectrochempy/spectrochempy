# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa
"""
Apply built-in plotting styles
==============================

Use a style for one plotting call, then combine it with explicit options.
The :doc:`style guide </userguide/plotting/styles>` covers available themes
and custom style files. The :doc:`preferences guide
</userguide/plotting/preferences>` explains persistent defaults.
"""

import spectrochempy as scp

# %%
# Inspect one measured spectrum
# ------------------------------
spectrum = scp.omnic.read("irdata/nh4y-activation.spg")[0].squeeze()
spectrum

# %%
# Apply a style to one call
# --------------------------
_ = spectrum.plot(style="grayscale", title="Grayscale style", figsize=(7, 3))

# %%
# Combine a style with explicit options
# --------------------------------------
_ = spectrum.plot(
    style="classic",
    linewidth=1.5,
    grid=True,
    title="Classic style with explicit options",
    figsize=(7, 3),
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
