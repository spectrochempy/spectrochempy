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
# # Augmented MCR-ALS with fixed reference concentrations
#
# In this example, the spectra of independent mixtures are augmented with the
# spectra of reference samples of known composition. The concentrations of the
# reference samples are fixed at each ALS iteration with a ``ModelProfile``
# constraint, which replaces the deprecated ``hardConc`` and ``getConc``
# parameters. The resolved concentrations of the mixtures are then expressed in
# the units of the reference concentrations.

# %%
import spectrochempy as scp
from spectrochempy.analysis import constraints as ct

# %% [markdown]
# ## Synthetic data
# Three pure components are built from Gaussian bands.

# %%
x = scp.Coord.linspace(1000.0, 1800.0, 401, units="cm^-1", title="wavenumber")


def band(height, center, width):
    return scp.gaussian(
        x,
        height=height,
        center=center,
        sigma=width / 2.3548,
        axis_unit="cm^-1",
        signal_unit="dimensionless",
    )


pure = scp.stack(
    band(1.0, 1200.0, 80.0) + band(0.4, 1500.0, 60.0),
    band(0.8, 1350.0, 100.0),
    band(0.6, 1550.0, 70.0) + band(0.3, 1250.0, 50.0),
).to(None, force=True)

# %% [markdown]
# Twelve mixtures of random composition and three reference samples, each
# containing a single component at a known concentration, are measured with
# some noise.

# %%
c_mix = 2.0 * scp.random((12, 3), seed=7)
c_ref = scp.diag([0.5, 1.0, 1.5])

X_mix = scp.dot(c_mix, pure) + 0.005 * scp.normal(size=(12, 401), seed=1)
X_mix.x = x
X_mix.title = "absorbance"
X_ref = scp.dot(c_ref, pure) + 0.005 * scp.normal(size=(3, 401), seed=2)
X_ref.x = x
X_ref.title = "absorbance"
_ = X_mix.plot()

# %% [markdown]
# ## Constraints
# The mixtures are independent samples, not a time series: the unimodality
# of the concentration profiles, applied by default, is not relevant here. The
# constraints are therefore given explicitly. The model function receives the
# current concentrations of the selected block (here the reference block,
# ``blocks=[1]``) and returns the known concentrations.


# %%
def reference_concentrations(C):
    return c_ref


constraints = [
    ct.NonNegative("C"),
    ct.NonNegative("St"),
    ct.ModelProfile("C", model=reference_concentrations, blocks=[1]),
]

# %% [markdown]
# ## Vertical augmentation
# Both blocks share the spectral axis, so the datasets are stacked vertically.
# The measured reference spectra are used as the initial guess of the pure
# spectra.

# %%
mcr = scp.MCRALS(constraints=constraints, max_iter=200)
_ = mcr.fit([X_mix, X_ref], X_ref)
mcr.result

# %%
mcr.C_blocks[1]

# %% [markdown]
# For comparison, the same fit without the reference constraint gives
# concentrations in the arbitrary scale of the initial guess.

# %%
mcr_free = scp.MCRALS(constraints=constraints[:2], max_iter=200)
_ = mcr_free.fit([X_mix, X_ref], X_ref)
mcr_free.result

# %%
scp.Meta(
    fixed_reference_max_error=float(abs(mcr.C_blocks[0] - c_mix).max()),
    free_fit_max_error=float(abs(mcr_free.C_blocks[0] - c_mix).max()),
)

# %% [markdown]
# Resolved concentrations of the mixtures against the true ones, all
# components together:

# %%
_ = scp.plot_parity(
    c_mix.reshape(-1),
    mcr.C_blocks[0].reshape(-1),
    label="mixture concentrations",
)

# %% [markdown]
# Resolved pure spectra:

# %%
_ = mcr.St.plot()

# %% [markdown]
# The explicit Gaussian calls retain the original width-to-sigma divisor,
# `2.3548`, and the same random seeds. The synthetic response has no declared
# physical unit. Reference values fix a relative concentration scale here;
# physical concentration units require calibrated reference values.
#
# The unconstrained reference comparison above is retained to show how the
# recovered concentration scale can differ.
#
# Continue with [classical MCR](mcr_als.ipynb) for other constraints and
# augmentation patterns, or use the
# [short fixed-reference example](../../gettingstarted/examples/gallery/auto_examples_analysis/a_decomposition/plot_mcrals_fixed_references.rst).
