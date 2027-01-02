# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Fit a hard kinetic model to spectra with VarPro
#

# %% [raw] raw_mimetype="text/restructuredtext"
# Use `VarPro` when every profile follows a model with a few parameters, such
# as the concentrations of a reaction scheme. The rate constants are then
# fitted directly to the data, and the spectra are solved by linear least
# squares at each step. The current implementation applies no constraint to
# the spectra. Use hard-soft `MCRALS` instead when some profiles have no
# model, or when the fitted spectra contradict what is known of them (see the
# :doc:`hard-soft MCR-ALS guide <mcr_kinetics>`). The explanation
# :doc:`hard_models` says what each method minimizes and how to choose.
#
# The data are the UV-visible spectra of the two-step reaction
# ``A -> B -> C`` from :cite:t:`bijlsma:2001`, as in the :doc:`hard-soft guide
# <mcr_kinetics>`.

# %%
import spectrochempy as scp

# %% [raw] raw_mimetype="text/restructuredtext"
# Prepare the data
# ----------------
# Give the time coordinate its units: the rate constants come out in the
# inverse unit. Here the time is converted to minutes, so the constants are
# in min⁻¹.

# %%
datasets = scp.matlab.read("matlabdata/METING9.MAT", merge=False)
time = datasets.select_by_name("RelTime")
signal = datasets.select_by_name("x9b")
D = scp.NDDataset(signal[:, 1:].T, dims=["y", "x"])
D.y = scp.Coord(time.squeeze(), title="time", units="s").to("min")
D.x = scp.Coord(signal[:, 0].squeeze(), title="wavelength", units="nm")
X = D[::4, 300.0:500.0]
_ = X.plot()


# %% [raw] raw_mimetype="text/restructuredtext"
# Write the profile model
# -----------------------
# The model is a function of the first coordinate of ``X`` (here the time)
# and of the parameters. It returns one row per spectrum, i.e., per time point, and one
# column per component, i.e., per species.
# `ActionMassKinetics` integrates the scheme on that coordinate. The initial
# concentration of A only sets the scale of the profiles: the spectra absorb
# it.


# %%
def profiles(t, k1, k2):
    scheme = scp.ActionMassKinetics(
        ("A -> B", "B -> C"), {"A": 5.0, "B": 0.0, "C": 0.0}, [k1, k2]
    )
    return scheme.integrate(t)


# %% [raw] raw_mimetype="text/restructuredtext"
# Declare the parameters and fit
# ------------------------------
# Declare each parameter with a starting value and bounds, as for
# ``Optimize(model=callable)`` (see :doc:`nd_log_parameters`). Logarithmic
# coordinates are well suited to optimizing rate constants: the solver then
# moves each constant by a factor rather than by a fixed step.

# %%
parameters = {
    "k1": {"value": 0.5, "bounds": (1e-4, 10.0)},
    "k2": {"value": 0.05, "bounds": (1e-4, 10.0)},
}
log_coordinates = {
    "k1": {"coordinate_transform": "log", "log_reference": 1.0},
    "k2": {"coordinate_transform": "log", "log_reference": 1.0},
}
model = scp.VarPro(profiles, parameters, parameter_coordinates=log_coordinates)
_ = model.fit(X)

# %% [raw] raw_mimetype="text/restructuredtext"
# Check how the fit stopped
# -------------------------
# Check the solver status before reading the constants: the fit can stop at
# its budget of solver evaluations (``max_fun_calls``) without a warning. A positive ``status`` means
# that a tolerance was met. A parameter listed in
# ``active_parameter_bounds`` sits on a bound, so its value is set by the
# bound and not by the data.

# %%
diagnostics = model.result.diagnostics
scp.Meta(
    status=diagnostics["status"],
    message=diagnostics["message"],
    solver_evaluations=diagnostics["n_calls"],
    active_bounds=diagnostics["active_parameter_bounds"],
    lack_of_fit=diagnostics["lack_of_fit"],
)

# %% [raw] raw_mimetype="text/restructuredtext"
# ``lack_of_fit`` is the norm of the residuals relative to that of ``X``.
# Check in the merit plot below that the residuals look like noise.

# %% [raw] raw_mimetype="text/restructuredtext"
# Read the constants and profiles
# -------------------------------
# ``fitted_parameters`` gives the constants, with units set by the time axis:
# here min⁻¹, since the time is in minutes.

# %%
rates = model.fitted_parameters
scp.Meta(k1_per_minute=round(rates["k1"], 4), k2_per_minute=round(rates["k2"], 4))

# %% [raw] raw_mimetype="text/restructuredtext"
# ``C`` holds the modeled profiles and ``St`` the least-squares spectra.
# Both keep the coordinates of ``X``.

# %%
_ = scp.multiplot(
    [model.C.T, model.St],
    nrow=1,
    ncol=2,
    labels=["Concentration profiles", "Spectral profiles"],
    figsize=(8, 3),
)
_ = model.plot_merit(nb_traces=10, offset=5)

# %% [raw] raw_mimetype="text/restructuredtext"
# Fit again from another start
# ----------------------------
# Refitting from other starts before reporting the constants is good
# practice: the fit is local and can stop at a local minimum. Here the fit is
# restarted with exchanged constants, to illustrate the slow-fast ambiguity of
# consecutive first-order reactions :cite:p:`schroder:2016`. It returns the
# exchanged pair with the same lack of fit, within the accuracy of the
# integration.

# %%
exchanged = {
    "k1": {"value": 0.05, "bounds": (1e-4, 10.0)},
    "k2": {"value": 0.5, "bounds": (1e-4, 10.0)},
}
other = scp.VarPro(profiles, exchanged, parameter_coordinates=log_coordinates)
_ = other.fit(X)
scp.Meta(
    k1_per_minute=round(other.fitted_parameters["k1"], 4),
    k2_per_minute=round(other.fitted_parameters["k2"], 4),
    lack_of_fit=other.result.diagnostics["lack_of_fit"],
)

# %% [raw] raw_mimetype="text/restructuredtext"
# The two solutions also differ in their profiles and spectra. Plot them on
# the same scales, the first fit on the left (A in blue, B in orange, C in
# green). A and C keep their spectra, and
# C keeps its profile. The profile of B shrinks by the ratio of the constants,
# about 12. Its spectrum becomes about 12 times that of B minus 11 times that
# of A, and turns negative where A absorbs more than B. Absorbances cannot be
# negative, so this exchanged pair can be safely rejected here.

# %%
_ = scp.multiplot(
    [model.C.T, other.C.T],
    nrow=1,
    ncol=2,
    sharey=True,
    labels=["Profiles, first fit", "Profiles, exchanged fit"],
    figsize=(8, 3),
)
_ = scp.multiplot(
    [model.St, other.St],
    nrow=1,
    ncol=2,
    sharey=True,
    labels=["Spectra, first fit", "Spectra, exchanged fit"],
    figsize=(8, 3),
)
