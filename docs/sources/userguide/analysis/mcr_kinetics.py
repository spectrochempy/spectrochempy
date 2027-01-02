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
# # Fit a hard kinetic model to spectra with MCR-ALS
#
# This guide fits a reaction scheme to a series of spectra with hard-soft
# MCR-ALS. The concentration profiles follow the kinetic model and the
# spectra are resolved by alternating least squares. The rate constants are
# read from the model step. The guide assumes that you know how to run
# MCR-ALS, as shown in the [MCR-ALS guide](mcr_als.ipynb). To fit the same model by least
# squares on the spectra themselves, use the [VarPro guide](varpro.ipynb).
# The explanation
# [Fitting spectra with hard physicochemical models](hard_models.rst)
# compares the two methods. The
# [short example](../../gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_mcrals_kinetics.rst)
# runs the same fit without the checks.

# %% [raw] raw_mimetype="text/restructuredtext"
#
# The data are UV-Vis spectra of the three-component reaction ``A -> B -> C``
# described in :cite:t:`bijlsma:2001`.
#
# File: `matlabdata/METING9.MAT <https://github.com/spectrochempy/spectrochempy_data/blob/98b76457610cb706f02995a4f4841535c1b765d8/testdata/matlabdata/METING9.MAT>`_.
# Source: Biosystems Data Analysis Group, University of Amsterdam.

# %%
import spectrochempy as scp

# %% [markdown]
# ## Prepare the data
#
# The file holds two datasets: `RelTime`, the time in seconds since the start
# of the reaction, and `x9b`, whose first column is the wavelength axis and
# whose other columns are the spectra (wavelengths × time points).

# %%
ds = scp.matlab.read("matlabdata/METING9.MAT")
scp.Meta(datasets={dataset.name: dataset.shape for dataset in ds})

# %% [markdown]
# Build a dataset with one spectrum per row, time in minutes as `y` and
# wavelength as `x`. Keep one spectrum in four, then restrict the fit to
# 300-500 nm.

# %%
time = ds.select_by_name("RelTime")
signal = ds.select_by_name("x9b")
D = scp.NDDataset(signal[:, 1:].T, dims=["y", "x"])
D.y = scp.Coord(time.squeeze(), title="time", units="s").to("min")
D.x = scp.Coord(signal[:, 0].squeeze(), title="wavelength", units="nm")
D = D[::4]
X = D[:, 300.0:500.0]
_ = D.plot()

# %% [markdown]
# ## Set up the kinetic model
#
# Declare the reaction scheme, the initial concentrations and a rough guess
# of the rate constants in an `ActionMassKinetics` object. The constants are
# in min⁻¹ because the `y` coordinate is in minutes. The profiles of this
# guess serve as the initial concentrations of the fit.

# %%
reactions = ("A -> B", "B -> C")
species_concentrations = {"A": 5.0, "B": 0.0, "C": 0.0}
k0 = [0.5, 0.05]
kin = scp.ActionMassKinetics(reactions, species_concentrations, k0)
Ckin = kin.integrate(D.y)
_ = Ckin.T.plot()

# %% [markdown]
# Impose the model on the three concentration profiles with the
# `ModelProfile` constraint. At each iteration, `kin.fit_to_concentrations`
# adjusts the constants listed in `param_to_optimize` to the profiles of the
# ALS step.

# %%
ct = scp.constraints

param_to_optimize = {"k[0]": 0.5, "k[1]": 0.05}
mcr_2 = scp.MCRALS(
    max_iter=600,
    constraints=[
        ct.ModelProfile(
            "C",
            components=[0, 1, 2],
            model=kin.fit_to_concentrations,
            model_args=([0, 1, 2], [0, 1, 2], param_to_optimize),
            model_kwargs={
                "ivp_solver_kwargs": {"return_NDDataset": False},
                "optimizer_kwargs": {"options": {"disp": False}},
            },
        )
    ],
)

# %% [markdown]
# ## Fit
#
# Pass the model profiles as initial concentrations: their rows must match
# the rows of `X`. `MCRALS` can also start from initial spectra, with one
# row per component and one column per wavelength of `X`, or from a
# `(concentrations, spectra)` pair. The section "Compare with a soft
# resolution" builds such a pair from a soft fit. The
# [MCR-ALS guide](mcr_als.ipynb) compares these starts.

# %%
_ = mcr_2.fit(X, Ckin)
mcr_2.result

# %% [markdown]
# ## Check how the fit stopped
#
# Check the stopping reason and compare the number of iterations performed
# with the returned iteration. If the fit stops without convergence, MCR-ALS
# returns the iterate with the lowest reconstruction error.

# %%
diagnostics = mcr_2.result.diagnostics
{
    key: diagnostics.get(key)
    for key in ("converged", "convergence_reason", "n_iter", "returned_iteration")
}

# %% [markdown]
# Here the convergence is not reliable. The fit stops with a residual change
# of exactly zero, because at its last iteration the Nelder-Mead search of the
# model step returned its starting values. Before quoting the constants,
# refit with a tighter inner tolerance (`"optimizer_kwargs": {"tol": 1e-10}`
# in `model_kwargs`), a smaller `tol_residual_change` and a larger
# `max_iter`, and check that the constants stop changing. Here they approach
# their limit slowly, over many more iterations than `mcr_2` performed.

# %% [markdown]
# ## Read the rate constants
#
# `extraOutputGetConc` holds the optimizer result of the returned iteration.
# The kinetic model was imposed; the fit alone does not establish a reaction
# mechanism.

# %%
rates = mcr_2.extraOutputGetConc[-1]["x"]
scp.Meta(k1_per_minute=float(rates[0]), k2_per_minute=float(rates[1]))

# %% [markdown]
# Read the constants from `extraOutputGetConc`, not from `param_to_optimize` or
# `kin`. The model updated both in place, so they hold the last iteration
# performed. That iteration can differ from the returned one when MCR-ALS stops
# without converging.

# %%
scp.Meta(**{key: float(value) for key, value in param_to_optimize.items()})

# %% [markdown]
# ## Check the spectra and the reconstruction
#
# Plot the resolved spectra, then the reconstruction $\hat{X} = C S^T$ of some
# spectra, with the data and the residuals.

# %%
_ = mcr_2.St.plot()
_ = mcr_2.plot_merit(nb_traces=10, offset=5)

# %% [markdown]
# ## Compare with a soft resolution
#
# A soft MCR-ALS fit, without the kinetic model, shows whether the data alone
# give similar profiles. Here it starts from EFA profiles, scaled to the
# initial concentration of A. The [MCR-ALS guide](mcr_als.ipynb) explains how
# PCA and EFA choose the number of components and the initial profiles. With
# these settings, the soft fit keeps its 50-iteration budget and does not
# converge: inspect its status before reading its profiles.

# %% [markdown]
# The reaction scheme fixes the number of components. PCA shows the variance
# that three components capture in the fitted wavelength range.

# %%
pca = scp.PCA(n_components=3)
_ = pca.fit(X)
pca.result.explained_variance_ratio

# %%
efa = scp.EFA()
_ = efa.fit(X)
efa.n_components = 3
C0 = efa.transform()
C0 = C0 / C0.max(dim="y") * 5.0

mcr_1 = scp.MCRALS()
_ = mcr_1.fit(D, C0)
diagnostics = mcr_1.result.diagnostics
{
    key: diagnostics.get(key)
    for key in ("converged", "convergence_reason", "n_iter", "returned_iteration")
}

# %%
_ = mcr_1.St.plot()

# %% [markdown]
# Compare the soft profiles with those of the rough kinetic guess.

# %%
_ = mcr_1.C.T.plot(linestyle="-", cmap=None)
_ = Ckin.T.plot(clear=False, cmap=None)

# %% [markdown]
# Compare the hard-soft profiles (solid lines) with the soft ones (dashed
# lines).

# %% tags=["nbsphinx-thumbnail"]
_ = mcr_2.C.T.plot()
_ = mcr_1.C_constrained.T.plot(clear=False, ls="--")

# %% [markdown]
# To start a hard-soft fit from both soft profiles, keep the component order
# of the soft fit and select the wavelengths of `X` in its spectra. The call
# would then be `mcr_2.fit(X, (Csoft, St0))`.

# %%
Csoft = mcr_1.C
St0 = mcr_1.St[:, 300.0:500.0]
scp.Meta(data=X.shape, concentrations=Csoft.shape, spectra=St0.shape)

# %% [markdown]
# ## What the hard-soft fit minimizes
#
# Even fully converged, the hard-soft constants are in general not the
# least-squares fit of the data. The model step fits the model to the
# concentrations $C_{ls}$ estimated by the ALS step, not to $X$. On these
# data, fitting the same model directly to $X$ leaves a clearly lower lack of
# fit and gives a different $k_2$. The explanation
# [Fitting spectra with hard physicochemical models](hard_models.rst) shows
# why. Use the hard-soft constants to check that a kinetic model is
# consistent with the data. When you need the rate constants that best fit
# the measured spectra, use the [VarPro guide](varpro.ipynb).
