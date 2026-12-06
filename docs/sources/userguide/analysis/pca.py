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
# # Principal Component Analysis

# %%
import spectrochempy as scp

# %% [markdown]
# ## Introduction
#
# PCA (standing for Principal Component Analysis) is one of the most popular
# method for dimensionality reduction by factorising a dataset $X$ into score ($S$) and
# loading ($L^T$) matrices of a limited number of components and minimize the error $E$.
# With the default settings, PCA centers each feature across observations:
# $$ X_c = X - \bar{X} = S L^T + E $$
# Here $\bar{X}$ repeats the mean spectrum in each row. Reconstructing the
# original input therefore requires adding that mean back. These equations
# describe the default unscaled, unwhitened fit used below.
# These matrices are such that the product of the first column of $S$ - the score vector $s_1$ -
# by the first line of $L^T$ - the loading vector $l_1$ - are those that best explain the variance
# of the dataset. These score and loading vectors are together called the ‘first component’. The
# second component best explain the remaining variance, etc...
#
# The implementation of PCA in spectrochempy is based on the [Scikit-Learn](https://scikit-learn.org/)
# implementation of [PCA](https://scikit-learn.org/stable/modules/decomposition.html#principal-component-analysis-pca).
# with similar methods and attributes on the one hands, and some that are specific to spectrochempy.
#
# ## Loading of the dataset
# Here we show how PCA is implemented in Scpy on a dataset corresponding to a HPLC-DAD run,
# from `jaumot:2005`{.interpreted-text role="cite:t"} and `jaumot:2015`{.interpreted-text role="cite:t"}.
# This dataset (and others) can be loaded from the [Multivariate Curve Resolution
# Homepage](https://mcrals.wordpress.com/download/example-data-sets). For the user convenience,
# this dataset is present in the 'datadir' of spectrochempy in 'als2004dataset.MAT' and can be
# read as follows in Scpy:
# %%
A = scp.read_matlab("matlabdata/als2004dataset.MAT")

# %% [markdown]
# The .mat file contains 6 matrices which are thus returned in A as a list of 6
# NDDatasets. Inspect their names and shapes without printing raw arrays:
# %%
scp.Meta(matrices={a.name: list(a.shape) for a in A})

# %% [markdown]
# In this tutorial, we are first interested in the dataset named ('m1') that contains
# a single HPLC-DAD run.
# As usual, the rows correspond to the 'time axis' of the HPLC run(s), and the columns
# to the 'wavelength' axis of the UV spectra.
#
# Let's name it `X` (as in the matrix equation above), display its content and plot it:

# %%
X = next(a for a in A if a.name == "m1")
X

# %%
_ = X.plot()

# %% [markdown]
# This original matrix ('m1') does not contain information as to the actual elution time, wavelength,
# and data units. Hence, the resulting NDDataset has no coordinates and on the plot,
# only the matrix line and row # indexes are indicated.
# For the clarity of the tutorial, we add: (i) a proper title to the data, (ii)
# the default coordinates (index) do the NDDataset and (iii) a proper name for these
# coordinates. These remain sample indices, not measured physical coordinates:
# %%
X.title = "absorbance"
X.set_coordset(None, None)
X.set_coordtitles(y="elution time index", x="wavelength index")

# %% [markdown]
# From now on, these names will be taken into account by Scpy in the plots as well as
# in the analysis treatments (PCA, EFA, MCR-ALS ...). For instance to plot X as a surface:
# %%
_ = X.plot_surface(linewidth=0.0)

# %% [markdown]
# ## Running a PCA
# First, we create a PCA object with default parameters and we compute the components with the fit() method:
# %%
pca = scp.PCA()
_ = pca.fit(X)

# %% [markdown]
# The default number of components is given by min(X.shape). As often in spectroscopy
# the number of observations/spectra is lower that the number of wavelength/features, the number of components
# often equals the number of spectra. This is the available component count;
# after centering, at most min(n_observations - 1, n_features) components can
# have nonzero variance.
# %%
pca.n_components

# %% [markdown]
# As the main purpose of PCA is dimensionality reduction, we generally limit the PCA to a limited number of components.
# This can be done by either resetting the number of components of an existing object:
# %%
pca.n_components = 8
_ = pca.fit(X)

# %% [markdown]
# Or directly by creating a PCA instance with the desired number of components:
# %%
pca = scp.PCA(n_components=8)
_ = pca.fit(X)

# %% [markdown]
# The grouped PCA outputs are available from `pca.result`. This is the most
# convenient grouped API when you want related fitted outputs together:
# %%
scores = pca.result.scores
loadings = pca.result.loadings
variance = pca.result.explained_variance
pca.result

# %% [markdown]
# The mapping form, such as `pca.result.outputs["scores"]`, remains available
# for introspection and programmatic access. Historical direct estimator
# accessors such as `pca.scores`, `pca.loadings`, and `pca.transform()` also
# remain supported in this release, so `.result` is promoted without being
# mandatory.

# %% [markdown]
# The choice of the optimum number of components to describe a dataset is always a delicate matter. It can be based on:
# - examination of the explained variance
# - examination of the scores and loadings
# - comparison of the experimental vs. reconstructed dataset
#
# Inspect the explained variance ratio with its rich dataset representation.
# The cumulative ratio is available as `pca.cumulative_explained_variance`.

# %%
pca.result.explained_variance_ratio

# %% [markdown]
# The ratios and their cumulative sum can also be plotted as a scree plot:
# %%
_ = pca.plot_scree()

# %% [markdown]
# The number of significant PC's is clearly larger or equal to 2. It is, however,
# difficult to determine whether
# it should be set to 3 or 4...  Let's look at the score and loading matrices.
#
# The scores and loadings can be obtained using the `scores` and `loadings` PCA attribute or
# obtained by the Scikit-Learn-like methods/attributes `pca.transform()` and `pca.components`,
# respectively.
#
# Scores and Loadings can be plotted using the usual plot() method, with prior transpositon
# for the scores:
# %%
_ = pca.scores.T.plot()
_ = pca.loadings.plot()

# %% [markdown]
# Examination of the plots above indicate that the 4th component has a structured,
# nonrandom loading and score, while they are random for the next ones. Hence, one could
# reasonably assume that 4 PC are enough to correctly account of the dataset.
#
# Another possibility can be a visual comparison of the modeled dataset $\hat{X} = \bar{X} + S L^T$,
# the original dataset $X$ and the residuals $E = X - \hat{X}$. This can be done using
# the `plot_merit()` method which plots both $X$, $\hat{X}$ (in orange) and the residuals (in grey):
# %%
pca = scp.PCA(n_components=4)
_ = pca.fit(X)
_ = pca.plot_merit()


# %% [markdown]
# Score plots can be used to see the projection of each observation/spectrum
# onto the span of the principal components:
# %%
_ = pca.plot_score()
_ = pca.plot_score(components=(1, 2, 3))


# %% [markdown]
# ## Inspect the reconstruction
#
# inverse_transform adds the fitted mean back. Compare the reconstruction and
# residuals with the original input; a high variance ratio alone does not
# validate a chemical interpretation or determine a number of species.

# %%
reconstructed = pca.inverse_transform()
reconstructed

# %%
residuals = X - reconstructed
residuals

# %% [markdown]
# ## A variance threshold on an IR series
#
# The [short spectral PCA example](../../gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_pca_spec.rst)
# uses every fifth acquisition and masks the same 882–1280 cm$^{-1}$ interval
# as the original example. The comparison below keeps that sampling and fits
# both before and after masking. It illustrates the effect of this chosen
# interval on this series, not an automatic rule for selecting a mask.

# %%
spectral_series = scp.omnic.read("irdata/nh4y-activation.spg")[::5]
full_model = scp.PCA(n_components=0.999)
_ = full_model.fit(spectral_series)
masked_series = spectral_series.copy()
masked_series[:, 882.0:1280.0] = scp.MASKED
masked_model = scp.PCA(n_components=0.999)
_ = masked_model.fit(masked_series)
scp.Meta(
    observations=spectral_series.shape[0],
    threshold=0.999,
    full_range_components=full_model.n_components,
    masked_components=masked_model.n_components,
)

# %% [markdown]
# After masking the saturated region, fewer components are needed to reach the
# same 99.9% variance threshold, as shown below. The masked interval (882 to
# 1280 cm^-1) is dominated by a strongly saturated (truncated) detector
# response: masking it removes a large, non-informative source of variance, so
# the number of retained components decreases accordingly. The saturated band
# is not chemically meaningful, so it must be excluded before the analysis.
#
# A variance threshold retains components until their cumulative explained
# variance reaches the requested fraction. It is not the effective matrix
# rank or a count of chemical species. Inspect the mask and loadings as well
# as the scores before interpreting a component.

# %%
masked_model.result.loadings

# %% [markdown]
# For a labeled score plot, add short acquisition labels to the score copy.
# Assigning labels adds a column rather than replacing existing columns.
# The optional adjustText package improves collision avoidance; without it,
# the plot uses offset labels.

# %%
labeled_scores = masked_model.transform()
labels = [label[:6] for label in masked_series.y.labels[:, 1]]
labeled_scores.y.labels = labels
_ = masked_model.plot_score(scores=labeled_scores, show_labels=True, labels_column=2)

# %% [markdown]
# ## Component selection on Iris
#
# The Iris data used here are associated with
# `fisher:1936`{.interpreted-text role="cite:t"}.
#
# The [short Iris example](../../gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_pca_iris.rst)
# contrasts MLE selection with a variance threshold. MLE requires at least as
# many observations as features. Inspect the returned number rather than
# treating the example's count as a universal choice.

# %%
iris = scp.load_iris()
iris_mle = scp.PCA(n_components="mle")
_ = iris_mle.fit(iris)
iris_threshold = scp.PCA(n_components=0.999)
_ = iris_threshold.fit(iris)
scp.Meta(
    mle_components=iris_mle.n_components,
    mle_cumulative_variance_percent=iris_mle.cumulative_explained_variance[-1].value,
    threshold_components=iris_threshold.n_components,
)

# %% [markdown]
# Compare two and three score coordinates with labels from the dataset.
# Explained variance measures reconstruction of the features; species
# separation in a score plot is a different question.

# %%
_ = iris_threshold.plot_score(color_mapping="labels")

# %%
ax = iris_threshold.plot_score(components=(1, 2, 3), color_mapping="labels")
_ = ax.view_init(10, 75)


# %% [markdown]
# In the Iris example, the original visual interpretation is that the 2D score
# plot (first two PCs) separates Iris-setosa from the other species, while the
# third PC does not further distinguish versicolor from virginica. This is a
# visual assessment of these plots, not a supervised classification test.
