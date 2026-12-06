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
# # Non-negative and independent factorizations
#
# These methods impose different assumptions on the factors. Start with the
# [analysis overview](index.rst) to choose a workflow, and use
# [PCA](pca.ipynb) when the aim is to explore variance. The short
# [NMF](../../gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_nmf.rst)
# and [FastICA](../../gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_fast_ica.rst)
# examples show the main fitted outputs; this guide keeps preparation,
# display offsets and reconstruction together.

# %%
import spectrochempy as scp

# %% [markdown]
# ## Non-negative matrix factorization
#
# Here we use a FTIR dataset corresponding to the dehydration of a NH4Y zeolite,
# recorded in the OMNIC format. Mask the same saturated interval as in the
# original example, using floating-point coordinate limits rather than indices.
# Subtract the minimum to make the unmasked input non-negative. This offset
# changes the input: retain it when relating the reconstruction to the original
# measurements.

# %%
original = scp.omnic.read("irdata/nh4y-activation.spg")
original[:, 882.0:1280.0] = scp.MASKED
offset = original.min()
dataset = original - offset
dataset

# %%
_ = dataset.plot()

# %% [markdown]
# Fit four components, as in the original example. The example's component
# count is supplied explicitly; this fit does not select a chemical model.
# The default logging level is preserved rather than enabling verbose output.
# The old 200-iteration budget stops before convergence on these data. Allow
# 2000 iterations while keeping the same component count, loss, solver and
# tolerance; the fitted diagnostics expose the actual number used.

# %%
nmf = scp.NMF(n_components=4, max_iter=2000)
_ = nmf.fit(dataset)
nmf.result

# %% [markdown]
# The original example denotes the factors as concentration profiles C and
# spectral profiles St. The public transform and components accessors remain
# available; the grouped result exposes the same factors as W and components.
# A factorization alone does not calibrate physical concentrations.

# %%
C = nmf.result.W
St = nmf.result.components
C

# %%
St

# %%
_ = C.T.plot(title="Concentration", colormap=None, legend=C.k.labels)

# %% [markdown]
# For the component display, preserve the fitted factors and offset a copy by
# the same amount as the original example. These vertical offsets are only a
# visual separation of the curves; do not use the offset copy to reconstruct.

# %%
component_view = St.copy()
spacing = St.ptp()
for i in range(St.shape[0]):
    component_view[i] -= i * spacing / 2
ax = component_view.plot(title="Components", colormap=None, legend=St.k.labels)
_ = ax.set_yticks([])

# %% [markdown]
# inverse_transform reconstructs the shifted input used for the fit. Add the
# saved offset back to compare with the original masked measurements.

# %%
nmf_reconstructed = nmf.inverse_transform() + offset
nmf_reconstructed

# %%
nmf_residuals = original - nmf_reconstructed
nmf_residuals

# %% [markdown]
# ## Independent component analysis
#
# Independent component analysis (ICA) separates a multivariate signal such
# as spectra into additive components. The original example assumes that at
# most one subcomponent is Gaussian and that the components are statistically
# independent from each other.
#
# Use the HPLC-DAD dataset from
# `jaumot:2005`{.interpreted-text role="cite:t"}. The archived file does not
# store the physical elution time and wavelength coordinates, so the axes are
# sample/channel indices without physical coordinate units. The absorbance
# title and signal unit follow the convention used in the original example.

# %%
arrays = scp.read_matlab("matlabdata/als2004dataset.MAT")
X = next(a for a in arrays if a.name == "m1")
X.title = "absorbance"
X.units = "absorbance"
X.y = scp.Coord.arange(X.shape[0], dtype="float", title="elution time (index)")
X.x.title = "wavelength (index)"
X

# %%
_ = X.plot()

# %% [markdown]
# Keep the original four-component fit. No fixed initialization was specified
# in the original example: component signs, scale and order should not be
# interpreted as physical identifiers. Set random_state explicitly when you
# need to repeat a particular initialization.

# %%
ica = scp.FastICA(n_components=4)
_ = ica.fit(X)
ica.result

# %% [markdown]
# The mixing system A and source spectral profiles St are available as ica.A
# and ica.St, or together in the rich result. The sklearn-style alternatives
# transform() and mixing.T remain available.

# %%
A = ica.result.A
St = ica.result.St
A

# %%
St

# %%
_ = A.T.plot(title="Mixing System", colormap=None)
_ = St.plot(title="Sources spectral profiles", colormap=None)

# %% [markdown]
# ## Reconstruction and the fitted mean
#
# The original manual reconstruction uses Xhat = mean(X) + A St. Keep that
# demonstration alongside inverse_transform, which handles the fitted mean.
# The factor outputs do not carry a signal unit. In this explicit identity,
# their product reconstructs X minus its mean, so label that product with
# the input signal unit before adding the mean. This assigns missing
# metadata; it is not a conversion of the numerical values. Prefer
# inverse_transform for the usual workflow, which handles this automatically.

# %%
factor_product = scp.dot(A, St)
factor_product.units = X.units
manual_reconstruction = factor_product + X.mean(dim="y")
_ = manual_reconstruction.plot(title=r"$\hat{X} = \bar{X} + A S^t$")

# %%
ica_reconstructed = ica.inverse_transform()
ica_reconstructed

# %%
_ = ica_reconstructed.plot(title=r"$\hat{X} =$ ica.inverse_transform()")

# %% [markdown]
# Finally, inspect the original data, reconstruction and residuals using
# plot_merit. A visually small residual does not by itself establish the
# chemical identity or uniqueness of the recovered factors.

# %%
_ = ica.plot_merit(nb_traces=15)
