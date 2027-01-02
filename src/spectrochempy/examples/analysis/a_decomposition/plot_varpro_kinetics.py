# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa: B018, D205, D400, D415
"""
Fit a hard kinetic model to spectra by variable projection
==========================================================

Fit the ``A -> B -> C`` model to the UV-visible data from
:cite:t:`bijlsma:2001` with `VarPro`. The rate constants are adjusted
directly against the data: for each trial pair, the spectra are the
least-squares solution. Compare with the hard-soft `MCRALS` fit of the
:doc:`kinetic MCR example <plot_mcrals_kinetics>`, which fits the model to the
current concentration profiles instead. The
:doc:`VarPro guide </userguide/analysis/varpro>` covers the checks of a fit,
and :doc:`/userguide/analysis/hard_models` explains how the two methods
differ.
"""

import spectrochempy as scp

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
# Write the profiles as a function of the rate constants
# -------------------------------------------------------
# The model receives the time coordinate of ``X`` and the rate constants, in
# min⁻¹ because the time is in minutes. The initial concentration of A only
# sets the scale of the profiles; the spectra absorb it.
def profiles(t, k1, k2):
    scheme = scp.ActionMassKinetics(
        ("A -> B", "B -> C"), {"A": 5.0, "B": 0.0, "C": 0.0}, [k1, k2]
    )
    return scheme.integrate(t)


# %%
# Fit from the start of the hard-soft example
# --------------------------------------------
# Logarithmic coordinates let the solver move each rate constant by a factor
# rather than by a fixed step.
model = scp.VarPro(
    profiles,
    {
        "k1": {"value": 0.5, "bounds": (1e-4, 10.0)},
        "k2": {"value": 0.05, "bounds": (1e-4, 10.0)},
    },
    parameter_coordinates={
        "k1": {"coordinate_transform": "log", "log_reference": 1.0},
        "k2": {"coordinate_transform": "log", "log_reference": 1.0},
    },
)
_ = model.fit(X)
model.result

# %%
rates = model.fitted_parameters
scp.Meta(
    k1_per_minute=round(rates["k1"], 4),
    k2_per_minute=round(rates["k2"], 4),
    lack_of_fit=float(model.result.diagnostics["lack_of_fit"]),
)

# %%
# With its default tolerances, the hard-soft example stops near k₁ = 0.302
# and k₂ = 0.029 min⁻¹. Its relative lack of fit, the norm of
# ``X - model.inverse_transform()`` divided by the norm of ``X``, is about
# 1.2 × 10⁻³. Run to convergence, it reaches k₂ ≈ 0.028 min⁻¹. The direct fit
# reaches a lower lack of fit, about 5.3 × 10⁻⁴, at k₁ ≈ 0.310 and
# k₂ ≈ 0.026 min⁻¹. With free
# spectra, exchanging k₁ and k₂ gives the same profiles up to a linear
# combination, so another start can return the exchanged pair with the same
# fit.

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
