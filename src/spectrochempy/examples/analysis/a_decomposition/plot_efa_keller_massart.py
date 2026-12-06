# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Inspect EFA on a simulated two-component mixture
================================================

Keep the Keller–Massart test construction :cite:t:`keller:1991`. See the
:doc:`initial-profile guide </userguide/analysis/initialization>` for the known
profiles, spectral inputs, backward diagnostics and cutoff illustration.
"""

import spectrochempy as scp

# %%
# Build the original noisy mixture
# --------------------------------
t = scp.Coord.arange(15, units="minutes", title="time")
c = scp.Coord(range(2), title="components")
profiles = scp.zeros((2, 15), coords=[c, t])
profiles[0, 3:8] = [1, 3, 6, 3, 1]
profiles[1, 5:11] = [1, 3, 5, 3, 1, 0.5]
w = scp.Coord.arange(1, 5, 1, units="nm", title="wavelength")
spectra = scp.NDDataset([[2.0, 3.0, 4.0, 2.0], [3.0, 4.0, 2.0, 1.0]], coords=[c, w])
dataset = scp.dot(profiles.T, spectra)
dataset += scp.normal(scale=0.1, size=dataset.shape, seed=42)
dataset.title = "intensity"
dataset

# %%
# Inspect evolving factors
# -------------------------
efa = scp.EFA(n_components=2, cutoff=None)
_ = efa.fit(dataset)
efa.result

# %%
_ = efa.f_ev.T.plot(yscale="log", legend=efa.f_ev.k.labels)

# %%
_ = efa.transform().T.plot(title="EFA concentration")

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
