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
# # CP/PARAFAC with sample, time and spectral axes
#
# The [Tensor plugin](tensor.rst) adds `scp.tensor.CP` for three-dimensional
# datasets. This walkthrough constructs a controlled tensor, fits its known
# rank, inspects the factors and reconstructs the observations. Install the
# plugin before running the cells.
#
# CP represents a tensor as a sum of products of one profile per axis:
#
# $$X_{ijk} \simeq \sum_{r=1}^{R} w_r A_{ir} B_{jr} C_{kr}.$$
#
# Each column of a factor belongs to one component. The factor order follows
# the input axis order. Here the axes are sample (`z`), time (`y`) and
# wavenumber (`x`); reshaping makes their positions explicit.

# %% [markdown]
# ## Construct and label the tensor
#
# The example retains one Gaussian band, a reciprocal-time decay and four
# sample amplitudes. The response has no declared physical unit. Seconds and
# inverse centimetres label the corresponding coordinates. The final
# coordinate assignment associates each tensor axis with its measured positions.

# %%
import spectrochempy as scp

samples = scp.Coord([1, 2, 3, 4], title="sample")
time = scp.Coord.linspace(0.0, 10.0, 16, title="time", units="s")
x = scp.Coord.linspace(1800.0, 1400.0, 101, title="wavenumber", units="cm^-1")
amplitudes = scp.NDDataset(samples.values, dims=["z"])
time_values = scp.NDDataset(time.values, dims=["y"])
band = scp.gaussian(
    x,
    height=1.0,
    center=1650.0,
    sigma=40.0 / 2.3548,
    axis_unit="cm^-1",
    signal_unit="dimensionless",
)
decay = 1.0 / (1.0 + time_values / (1.0 * scp.ur.s))
dataset = (
    amplitudes.reshape((4, 1, 1), dims=("z", "y", "x"))
    * decay.reshape((1, 16, 1), dims=("z", "y", "x"))
    * band.reshape((1, 1, 101), dims=("z", "y", "x"))
)
dataset.set_coordset(z=samples, y=time, x=x)
# Keep the numerical response untyped; coordinate units are retained.
dataset = dataset.to(None, force=True)
dataset.title = "absorbance"
dataset

# %% [markdown]
# ## Fit the known rank and inspect the factors
#
# This construction has rank one, so one component is used. On experimental
# data, rank and initialization need their own assessment; a small residual
# alone does not establish a physically appropriate decomposition.

# %%
model = scp.tensor.CP(n_components=1)
_ = model.fit(dataset)
model.result

# %%
sample_factor, time_factor, spectral_factor = model.result.factors
sample_factor

# %%
time_factor

# %%
spectral_factor

# %% [markdown]
# The factors retain the positions of their respective axes. Their amplitudes
# have reciprocal scaling ambiguity: a scale transferred between factors
# leaves the reconstructed tensor unchanged. Component order can also vary.
# Treat them as latent profiles unless an explicit calibration justifies a
# physical interpretation; do not identify chemical concentrations from shape
# alone. The returned weights participate in reconstruction as well.

# %%
_ = scp.multiplot(
    [sample_factor.T, time_factor.T, spectral_factor.T],
    nrow=1,
    ncol=3,
    labels=["Sample factor", "Time factor", "Spectral factor"],
    figsize=(10, 3),
)

# %% [markdown]
# ## Reconstruct on the original grid
#
# Use `inverse_transform` to combine the factors and weights. The first
# spectrum below compares the original and reconstructed values at the same
# sample and time. Inspect the returned dataset to check the tensor geometry.

# %%
reconstructed = model.inverse_transform()
_ = scp.plot_multiple(
    datasets=[dataset[0, 0], reconstructed[0, 0]],
    labels=["Original", "Reconstructed"],
    legend="best",
)

# %%
relative_error = (((dataset - reconstructed) ** 2).sum() / (dataset**2).sum()) ** 0.5
scp.Meta(relative_reconstruction_error=float(relative_error))

# %% [markdown]
# The near-zero residual is expected for this controlled rank-one construction.
# Experimental tensor workflows also require an assessment of residual
# structure, rank sensitivity, initialization and the assumptions that allow
# the same component profiles to describe the different axes.
#
# CP currently accepts three-dimensional datasets. Use the
# `two-dimensional factorization guide <../analysis/factorization>`{.interpreted-text role="doc"} for
# NMF or ICA, or `PCA <../analysis/pca>`{.interpreted-text role="doc"} to explore a matrix. The
# [short CP example](../../gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_tensor_cp.rst)
# keeps only the construction, fit and reconstruction.
