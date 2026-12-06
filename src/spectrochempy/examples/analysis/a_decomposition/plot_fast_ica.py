# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Inspect independent factors of an HPLC-DAD run
==============================================

Fit the original four-component ICA model to m1 from :cite:t:`jaumot:2005`.
See the :doc:`factorization guide </userguide/analysis/factorization>` for
the assumptions, factor accessors and reconstruction with the fitted mean.
"""

import spectrochempy as scp

# %%
# Inspect the data with index coordinates
# ---------------------------------------
arrays = scp.read_matlab("matlabdata/als2004dataset.MAT")
X = next(a for a in arrays if a.name == "m1")
X.title = "absorbance"
X.units = "absorbance"
X.y = scp.Coord.arange(X.shape[0], dtype="float", title="elution time (index)")
X.x.title = "wavelength (index)"
X

# %%
# Inspect the fitted factors
# --------------------------
ica = scp.FastICA(n_components=4)
_ = ica.fit(X)
ica.result

# %%
_ = ica.result.A.T.plot(title="Mixing System", colormap=None)

# %%
_ = ica.result.St.plot(title="Sources spectral profiles", colormap=None)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
