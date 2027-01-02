# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Resolve spectra with a sequential kinetic model
================================================

Fit the original ``A -> B -> C`` concentration model to the UV-visible data
from :cite:t:`bijlsma:2001`. The
:doc:`hard-soft MCR-ALS guide </userguide/analysis/mcr_kinetics>` adds the
convergence checks and a comparison with a soft resolution. The explanation
:doc:`/userguide/analysis/hard_models` says why the fitted rates can differ
from a direct least-squares fit of the model to the spectra. The rate
constants are in min⁻¹ because the time coordinate is in minutes. Inspect
convergence and the result diagnostics before interpreting them.
"""

import spectrochempy as scp

ct = scp.constraints

# %%
# Prepare the same observation and wavelength grids
# --------------------------------------------------
datasets = scp.matlab.read("matlabdata/METING9.MAT", merge=False)
time = datasets.select_by_name("RelTime")
signal = datasets.select_by_name("x9b")
D = scp.NDDataset(signal[:, 1:].T, dims=["y", "x"])
D.y = scp.Coord(time.squeeze(), title="time", units="s").to("min")
D.x = scp.Coord(signal[:, 0].squeeze(), title="wavelength", units="nm")
D = D[::4]
X = D[:, 300.0:500.0]
X

# %%
# State the imposed kinetic model
# ---------------------------------
kinetics = scp.ActionMassKinetics(
    ("A -> B", "B -> C"), {"A": 5.0, "B": 0.0, "C": 0.0}, [0.5, 0.05]
)
initial = kinetics.integrate(D.y)
model = scp.MCRALS(
    max_iter=600,
    constraints=[
        ct.ModelProfile(
            "C",
            components=[0, 1, 2],
            model=kinetics.fit_to_concentrations,
            model_args=([0, 1, 2], [0, 1, 2], {"k[0]": 0.5, "k[1]": 0.05}),
            model_kwargs={
                "ivp_solver_kwargs": {"return_NDDataset": False},
                "optimizer_kwargs": {"options": {"disp": False}},
            },
        )
    ],
)
_ = model.fit(X, initial)
model.result

# %%
rates = model.extraOutputGetConc[-1]["x"]
scp.Meta(k1_per_minute=float(rates[0]), k2_per_minute=float(rates[1]))

# %%
# Inspect profiles and reconstruction
# ------------------------------------
_ = scp.multiplot(
    [model.C.T, model.St],
    nrow=1,
    ncol=2,
    labels=["Concentration profiles", "Spectral profiles"],
    figsize=(8, 3),
)
_ = model.plot_merit(nb_traces=10, offset=5)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
