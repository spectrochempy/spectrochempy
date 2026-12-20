# ruff: noqa
"""
Reading Galactic SPC files
==========================
This example shows reading of 'Galactic Industries’ SPC data file format. (``.spc`` format).

"""

# %%
# Import the package
import spectrochempy as scp

# %%
# Read a single spectrum file
# ----------------------------
ex1 = scp.spc.read("galacticdata/BENZENE.SPC")
_ = ex1.plot()
ex1

# %%
# Read merged subfiles
# --------------------
# When subfiles share the same x-coordinates, they are merged automatically:
ex2 = scp.spc.read("galacticdata/CONTOUR.SPC")
_ = ex2.plot()
ex2

# %%
# Read subfiles with different x-coordinates
# -------------------------------------------
# Subfiles with distinct x-coordinates are returned as a list:
ex3 = scp.spc.read("galacticdata/DRUG_SAMPLE_PEAKS.SPC")
for nd in ex3:
    _ = nd.plot_bar(width=0.1, clear=False)
ex3

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
