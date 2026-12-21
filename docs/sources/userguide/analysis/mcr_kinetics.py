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
# # MCR-ALS with a kinetic concentration model
#
# Compare a soft resolution with a concentration profile constrained by a
# sequential reaction model. This retains the original example's every-fourth
# sampling, EFA initialization and fixed kinetic-model settings. The
# [short example](../../gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_mcrals_kinetics.rst)
# focuses on the constrained fit and its rich result.
#
# The soft fit retains its 50-iteration budget and does not converge with
# these settings. The kinetic fit has a larger budget. Inspect each result's
# convergence status before interpreting its profiles or fitted rates.

# %% [raw] raw_mimetype="text/restructuredtext"
#
# In this example, we perform MCR-ALS optimization on UV-Vis spectra from a
# three-component reaction ``A -> B -> C`` investigated by UV-Vis spectroscopy.
# Full details on the reaction and data acquisition conditions can be found in
# :cite:t:`bijlsma:2001`.
#
# File: `matlabdata/METING9.MAT <https://github.com/spectrochempy/spectrochempy_data/blob/98b76457610cb706f02995a4f4841535c1b765d8/testdata/matlabdata/METING9.MAT>`_.
# Source: Biosystems Data Analysis Group, University of Amsterdam.

# %%
import spectrochempy as scp

# %% [raw] raw_mimetype="text/restructuredtext"
# Loading a NDDataset
# -------------------
# Load the data with the ``read`` function.

# %%
ds = scp.matlab.read("matlabdata/METING9.MAT")

# %% [raw] raw_mimetype="text/restructuredtext"
# This file contains a pair of datasets. The first dataset contains the time in seconds since the start of the reaction
# (t=0). The second dataset contains the UV-VIS spectra of the reaction mixture, recorded at different time points.
# The first column of the matrix contains the wavelength axis and the remaining columns
# are the measured UV-VIS spectra (wavelengths x timepoints)

# %%
scp.Meta(datasets={dataset.name: dataset.shape for dataset in ds})

# %% [raw] raw_mimetype="text/restructuredtext"
# We select the experimental spectra and time arrays by name, add the ``y`` (time) and ``x``
# (wavelength) coordinates, and keep one spectrum out of 4:

# %%
time = ds.select_by_name("RelTime")
signal = ds.select_by_name("x9b")
D = scp.NDDataset(signal[:, 1:].T, dims=["y", "x"])
# The time values stored in the file are in seconds since the start of the
# reaction; converting them to minutes gives the ``y`` coordinate below.
D.y = scp.Coord(time.squeeze(), title="time") / 60
D.y.units = "min"
# The first column of ``signal`` holds the wavelength axis of the UV-Vis spectra
# (in nm):
D.x = scp.Coord(signal[:, 0].squeeze(), title="wavelength")
D.x.units = "nm"
D = D[::4]
D

# %%
_ = D.plot()

# %% [raw] raw_mimetype="text/restructuredtext"
# Each row of ``X`` is a time point and each column is a wavelength.
# Inspect the variance captured by the first three principal components in
# the selected wavelength interval. The reaction model supplies the choice
# of three species.

# %%
X = D[:, 300.0:500.0]
pca = scp.PCA(n_components=3)
_ = pca.fit(X)
pca.result.explained_variance_ratio

# %% [markdown]
# Fit EFA on the same matrix, in acquisition order. Its initial concentration
# matrix `C0` has one row per time point and one column per component.

# %%
efa = scp.EFA()
_ = efa.fit(X)
efa.n_components = 3
C0 = efa.transform()
C0 = C0 / C0.max(dim="y") * 5.0
_ = C0.T.plot()

# %% [raw] raw_mimetype="text/restructuredtext"
# We can get a better estimate of the concentration (C) and pure spectra profiles (St)
# by soft MCR-ALS:

# %%
mcr_1 = scp.MCRALS()
_ = mcr_1.fit(D, C0)
mcr_1.result

# %% [markdown]
# Check the stopping reason and compare the number of iterations performed
# with the returned iteration. If the fit stops without convergence, MCR-ALS
# returns the iterate with the lowest reconstruction error.

# %%
diagnostics = mcr_1.result.diagnostics
{
    key: diagnostics.get(key)
    for key in ("converged", "convergence_reason", "n_iter", "returned_iteration")
}

# %%
_ = mcr_1.C.T.plot()
_ = mcr_1.St.plot()

# %% [raw] raw_mimetype="text/restructuredtext"
# Kinetic constraints can be added, i.e., imposing that the concentration profiles obey
# a kinetic model. To do so we first define an ActionMassKinetics object with
# roughly estimated rate constants. Because the ``y`` time coordinate is in
# minutes, these rate constants are expressed per minute (min\ :sup:`-1`):

# %%
reactions = ("A -> B", "B -> C")
species_concentrations = {"A": 5.0, "B": 0.0, "C": 0.0}
k0 = [0.5, 0.05]
kin = scp.ActionMassKinetics(reactions, species_concentrations, k0)

# %% [raw] raw_mimetype="text/restructuredtext"
# The concentration profile obtained with this approximate model can be computed and
# compared with those of the soft MCR-ALS:

# %%
Ckin = kin.integrate(D.y)
_ = mcr_1.C.T.plot(linestyle="-", cmap=None)
_ = Ckin.T.plot(clear=False, cmap=None)

# %% [raw] raw_mimetype="text/restructuredtext"
# Even though very approximate, the same values can be used to run a hard-soft MCR-ALS,
# using the public ``ModelProfile`` constraint:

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
# Here the kinetic model supplies initial concentrations. The rows of
# `Ckin` must match the rows of `X`. Initial spectra have one row per
# component and one column per wavelength. To reuse both profiles from the
# soft fit, keep its component order and select the wavelengths in `X`.

# %%
Csoft = mcr_1.C
St0 = mcr_1.St[:, 300.0:500.0]
scp.Meta(data=X.shape, concentrations=Csoft.shape, spectra=St0.shape)

# %% [markdown]
# With both estimates available, the call would be `mcr_2.fit(X, (Csoft, St0))`.
# Here we pass only the kinetic concentrations and let MCR-ALS estimate the
# initial spectra. The [MCR-ALS guide](mcr_als.ipynb) compares the profiles
# and reconstructions obtained by starting from EFA concentrations or pure spectra.

# %%
_ = mcr_2.fit(X, Ckin)
mcr_2.result

# %% [raw] raw_mimetype="text/restructuredtext"
# Now, let's compare the concentration profile of the hard-soft modeling with
# the previous one:

# %% tags=["nbsphinx-thumbnail"]
_ = mcr_2.C.T.plot()
_ = mcr_1.C_constrained.T.plot(clear=False, ls="--")

# %% [raw] raw_mimetype="text/restructuredtext"
# Finally, let's plot the pure spectra profiles St, and some the
#  reconstructed dataset  (X_hat = C St) vs original dataset (X) and residuals.

# %%
_ = mcr_2.St.plot()
_ = mcr_2.plot_merit(nb_traces=10, offset=5)

# %% [markdown]
# ## Inspect the fitted rate constants
#
# The callback's retained optimizer output is available through the public
# `extraOutputGetConc` property. The constants use the same minute convention
# as the integration coordinate. The kinetic model was imposed; the fit alone
# does not establish a reaction mechanism.

# %%
rates = mcr_2.extraOutputGetConc[-1]["x"]
scp.Meta(k1_per_minute=float(rates[0]), k2_per_minute=float(rates[1]))
