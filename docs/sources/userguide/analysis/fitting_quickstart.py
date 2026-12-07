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
# # Fit two peaks and inspect the result
#
# Start with a complete one-dimensional fit: construct a small dataset,
# compose two peaks and a background, constrain the parameters, then inspect
# the fitted result and residuals. The [Python models reference](python_models.rst)
# explains the full parameter, unit and uncertainty contracts.
#
# This synthetic example uses numerical positions and responses without a
# physical unit contract. It illustrates the fitting API, not an assignment
# of two chemical species or a choice of an experimental model.

# %%
import spectrochempy as scp

position = scp.Coord.linspace(1560.0, 1670.0, 221, title="position", rounding=False)
ds = (
    scp.gaussian(position, height=3.0, center=1600.0, fwhm=10.0)
    + scp.gaussian(position, area=12.0, center=1630.0, fwhm=10.0)
    + 0.1
)
ds += scp.normal(scale=0.01, size=position.size, seed=7)
ds.title = "response"
ds

# %%
_ = ds.plot(title="Synthetic observations")

# %% [markdown]
# ## Compose a model and state the constraints
#
# Prefixes distinguish parameters of the two peaks and the linear background.
# The first peak uses height and FWHM; the second uses area and sigma. These
# are explicit alternative conventions, not sampling-dependent amplitudes.

# %%
model = (
    scp.GaussianModel(prefix="p1_", height=3, center=1600, fwhm=10)
    + scp.GaussianModel(prefix="p2_", area=12, center=1630, sigma=4)
    + scp.LinearModel(prefix="bg_")
)
params = model.make_params(bg_slope=0, bg_intercept=0.1)
_ = params["p1_fwhm"].set(min=1, max=30)
_ = params["p2_sigma"].set(expr="p1_sigma")
_ = params["p1_center"].set(vary=False)

# %% [markdown]
# The first center is fixed and its width is bounded. Linking the second
# sigma to the first sigma imposes a shared width, including the conversion
# from the first peak's FWHM. It is an assumption stated before fitting.
# For the synthetic data above, both peaks were constructed with that width.
# Fixing a parameter does not estimate its uncertainty.

# %%
fit = scp.Optimize(
    model=model,
    params=params,
    bounds_mode="native",
    method="least_squares",
).fit(ds)
fit.result

# %% [markdown]
# ## Read the summary, then inspect the residuals
#
# The rich result contains the fit summary and parameter table. Expand its
# uncertainty and diagnostic sections for the retained details. An unavailable
# standard error is not zero; solver success alone does not establish that
# an experimental model is identifiable or scientifically adequate.
#
# `plot` compares observations with the fitted model and shows the residuals.
# Here the observations were generated from the same model family. An
# experimental fit also needs a justified model and an assessment of systematic
# residuals, parameter dependence and sensitivity to the fitting window.

# %%
_ = fit.plot()

# %% [markdown]
# ## Continue with your data
#
# Replace `ds` with your one-dimensional `NDDataset` and choose initial values,
# bounds and links justified for that experiment. For unit-bearing data, follow
# the explicit typed-model contracts in the
# [Python models reference](python_models.rst). Do not assign units merely to
# make an incompatible model fit.
#
# `Historical scripts <fitting>`{.interpreted-text role="doc"}, `continuous_script_models`{.interpreted-text role="ref"}
# and `multidimensional fitting <global_fitting>`{.interpreted-text role="doc"} have their own conventions.
# See the [fit result reference](../../reference/fit_result.rst) for the returned
# outputs and the scope of uncertainty diagnostics.
