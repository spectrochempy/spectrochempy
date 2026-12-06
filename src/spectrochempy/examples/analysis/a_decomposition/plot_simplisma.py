# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Inspect SIMPLISMA initial profiles
==================================

Use the original HPLC-DAD example from :cite:t:`jaumot:2005`. See the
:doc:`initial-profile guide </userguide/analysis/initialization>` for the
parameter meanings, reconstruction and connection to MCR-ALS. The archived
input contains negative entries: fit warnings are shown in a rich summary,
without changing the data. The guide discusses the preprocessing choice.
"""

import warnings

import spectrochempy as scp

# %%
# Inspect the data with index axes
# --------------------------------
matrices = scp.matlab.read("matlabdata/als2004dataset.MAT", merge=False)
X = next(matrix for matrix in matrices if matrix.name == "m1")
X.title = "absorbance"
X.units = "absorbance"
X.set_coordset(None, None)
X.y.title = "elution time (index)"
X.x.title = "wavelength (index)"
X

# %%
# Inspect the selected profiles
# ------------------------------
simpl = scp.SIMPLISMA(n_components=20, tol=0.2, noise=3, interactive=False)
with warnings.catch_warnings(record=True) as fit_warnings:
    _ = simpl.fit(X)
scp.Meta(
    warnings="; ".join(f"{w.category.__name__}: {w.message}" for w in fit_warnings)
)

# %%
simpl.result

# %%
_ = simpl.result.C.T.plot(title="Concentration")

# %%
_ = simpl.result.components.plot(title="Pure profiles")

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
