# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     notebook_metadata_filter: all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.7
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
#   language_info:
#     codemirror_mode:
#       name: ipython
#       version: 3
#     file_extension: .py
#     mimetype: text/x-python
#     name: python
#     nbconvert_exporter: python
#     pygments_lexer: ipython3
#     version: 3.10.8
# ---

# %% [markdown]
# # Evolving factors and initial profiles
#
# Use EFA to inspect how contributions evolve along an ordered acquisition
# series, and SIMPLISMA to explore pure-variable initial profiles. These are
# complementary starting points for the [MCR-ALS guide](mcr_als.ipynb).
# The [analysis overview](index.rst) links the other methods.
#
# Short examples: [experimental EFA](../../gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_efa.rst),
# [simulated EFA](../../gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_efa_keller_massart.rst)
# and [SIMPLISMA](../../gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_simplisma.rst).

# %%
import warnings

import spectrochempy as scp

# %% [markdown]
# ## EFA on an ordered experimental series
#
# Keep the original NH4Y series, relative time origin and masked intervals.
# EFA operates on successive prefixes and suffixes of this row order, so
# that order is part of the analysis rather than a display preference.

# %%
dataset = scp.omnic.read("irdata/nh4y-activation.spg")
dataset.y -= dataset.y[0]
dataset[:, 1230.0:920.0] = scp.MASKED
dataset[:, 5997.0:5993.0] = scp.MASKED
dataset

# %%
_ = dataset.plot_lines(title="NH4_Y activation dataset")

# %%
efa = scp.EFA(n_components=None, cutoff=None)
_ = efa.fit(dataset)
efa.result

# %% [markdown]
# Inspect the first five forward and backward eigenvalue diagnostics on a
# logarithmic scale. The component coordinate is k; inspect dims when using
# an output with unfamiliar axes.

# %%
forward = efa.result.f_ev[:, :5]
backward = efa.result.b_ev[:, :5]
scp.Meta(forward_dims=list(forward.dims), backward_dims=list(backward.dims))

# %%
_ = forward.T.plot(yscale="log", legend=forward.k.labels)

# %%
_ = backward.T.plot(yscale="log", legend=backward.k.labels)

# %% [markdown]
# The original example keeps three components and takes the maximum of the
# fourth forward diagnostic as its illustrative cutoff. The public f_ev and
# b_ev properties apply that floor when presenting the diagnostics. In the
# current implementation, transform derives the abstract profiles from the
# stored unmodified diagnostics; changing the display cutoff does not change
# those profiles. This cutoff is not an automatically fitted noise model.

# %%
efa.n_components = 3
efa.cutoff = efa.f_ev[:, 3].max()
profiles = efa.transform()
profiles

# %%
_ = profiles.T.plot(title="EFA determined concentrations", legend=profiles.k.labels)

# %%
components = efa.get_components()
components

# %%
_ = components.plot(title="components", legend=components.k.labels)

# %% [markdown]
# The equivalent fit_transform form can be tried separately. Supplying the
# parameters explicitly makes the intended comparison clear:
#
# ```python
# other = scp.EFA(n_components=3, cutoff=efa.cutoff)
# other_profiles = other.fit_transform(dataset)
# assert profiles == other_profiles
# ```
#
# The original comparison with a three-component PCA is retained below. PCA
# scores and EFA profiles follow different constructions; matching the
# requested component count does not make the factors interchangeable.

# %%
pca = scp.PCA(n_components=3)
pca_scores = pca.fit_transform(dataset)
_ = pca_scores.T.plot(title="PCA scores")

# %%
_ = pca.loadings.plot(title="PCA components", legend=pca.loadings.k.labels)

# %% [markdown]
# ## The simulated Keller–Massart example
#
# This preserves the test construction used by the original example,
# associated with `keller:1991`{.interpreted-text role="cite:t"}: two overlapping
# profiles, four spectral channels and Gaussian noise with seed 42. The known
# two-component construction provides a reference for interpreting the
# evolving diagnostics; it is not an automatic selection rule for real data.

# %%
t = scp.Coord.arange(15, units="minutes", title="time")
c = scp.Coord(range(2), title="components")
known_profiles = scp.zeros((2, 15), coords=[c, t])
known_profiles[0, 3:8] = [1, 3, 6, 3, 1]
known_profiles[1, 5:11] = [1, 3, 5, 3, 1, 0.5]
known_profiles

# %%
_ = known_profiles.plot(title="concentration")

# %%
w = scp.Coord.arange(1, 5, 1, units="nm", title="wavelength")
known_spectra = scp.NDDataset(
    [[2.0, 3.0, 4.0, 2.0], [3.0, 4.0, 2.0, 1.0]], coords=[c, w]
)
_ = known_spectra.plot(title="spectra")

# %%
simulated = scp.dot(known_profiles.T, known_spectra)
simulated += scp.normal(scale=0.1, size=simulated.shape, seed=42)
simulated.title = "intensity"
simulated

# %%
_ = simulated.plot(title="calculated dataset")

# %%
simulated_efa = scp.EFA(n_components=None, cutoff=None)
_ = simulated_efa.fit(simulated)
_ = simulated_efa.f_ev.T.plot(yscale="log", legend=simulated_efa.f_ev.k.labels)

# %%
_ = simulated_efa.b_ev.T.plot(yscale="log", legend=simulated_efa.b_ev.k.labels)

# %% [markdown]
# As in the original example, retain two components and use the third forward
# component to set the diagnostic floor. Overlay the forward and backward
# curves without concatenating datasets with different coordinate meanings.

# %%
simulated_efa.n_components = 2
simulated_efa.cutoff = simulated_efa.f_ev[:, 2].max()
f2 = simulated_efa.f_ev[:, :2]
b2 = simulated_efa.b_ev[:, :2]
_ = f2.T.plot(yscale="log")
_ = b2.T.plot(yscale="log", clear=False)

# %%
simulated_profiles = simulated_efa.transform()
_ = simulated_profiles.T.plot(title="EFA concentration")

# %% [markdown]
# ## SIMPLISMA initial profiles
#
# Use the HPLC-DAD dataset from
# `jaumot:2005`{.interpreted-text role="cite:t"}. The archived file provides no
# physical time or wavelength coordinates; retain index axes. As in the
# original example, the signal is labeled absorbance.

# %%
matrices = scp.matlab.read("matlabdata/als2004dataset.MAT", merge=False)
scp.Meta(matrices={matrix.name: list(matrix.shape) for matrix in matrices})

# %%
X = next(matrix for matrix in matrices if matrix.name == "m1")
X.title = "absorbance"
X.units = "absorbance"
X.set_coordset(None, None)
X.y.title = "elution time (index)"
X.x.title = "wavelength (index)"
X

# %% [markdown]
# Keep the original non-interactive parameters: at most 20 components,
# tol=0.2 and noise=3. Here tol is a percent of unexplained variance, while
# noise is the percent correction for low-intensity variables. It is not a
# measured noise standard deviation. Inspect the result diagnostics rather
# than assuming that 20 components were retained.

# %% [markdown]
# This archived matrix contains negative entries. Collect the fit warnings
# locally and show every message in a rich summary, without a machine-specific
# filename or traceback. No warning filter is changed, and exceptions still
# propagate. The input is unchanged from the original example. The suitable treatment of those values depends on the data and
# must be decided before interpreting the profiles. No clipping, offset or
# baseline correction is silently applied here.
# For this dataset, a separate comparison with negative values set to zero
# gives three pure spectra correlated at least 0.9999 with these results.
# This observation does not establish that clipping is appropriate in general.

# %%
simpl = scp.SIMPLISMA(n_components=20, tol=0.2, noise=3, interactive=False)
with warnings.catch_warnings(record=True) as fit_warnings:
    _ = simpl.fit(X)
scp.Meta(
    warnings="; ".join(f"{w.category.__name__}: {w.message}" for w in fit_warnings)
)

# %%
simpl.result

# %%
simpl.result.C

# %%
simpl.result.components

# %%
_ = simpl.C.T.plot(title="Concentration")
_ = simpl.components.plot(title="Pure profiles")

# %%
_ = simpl.plot_merit(offset=0, nb_traces=5)

# %% [markdown]
# These uncalibrated profiles are initial estimates, not an independent proof
# of chemical purity or physical concentration. Follow the MCR-ALS guide to
# inspect the subsequent optimization and its constraints.
