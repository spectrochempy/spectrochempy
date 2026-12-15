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
#     name: python
#     version: 3.10.8
# ---

# %% [markdown]
# # Cross-validation of supervised models
#
# Cross-validation estimates how one **fixed** model configuration predicts
# observations that were not used to fit it. In each fold, the calibration
# observations fit a fresh estimator and the validation observations are
# predicted once. The predictions from all folds are then restored to the
# original sample order; these are out-of-fold (OOF) predictions.
#
# Any preprocessing that learns from data must be inside a `Pipeline`. It is
# then fitted from the calibration part of each fold, preventing validation
# spectra from leaking into centering, scaling, or reference estimates.
# See the API reference for
# [scp.cross_validate](../../reference/generated/spectrochempy.cross_validate.rst)
# and
# [CrossValidationResult](../../reference/generated/spectrochempy.CrossValidationResult.rst).

# %%
import spectrochempy as scp

sample = scp.Coord.arange(18, title="sample")
wavenumber = scp.Coord.linspace(1000.0, 1200.0, 24, title="wavenumber", units="cm^-1")
concentration = scp.linspace(0.2, 1.8, sample.size, coordset=[sample], dims=["y"])
grid = scp.NDDataset(wavenumber.values, coordset=[wavenumber], dims=["x"])
band = scp.exp(
    -0.5 * ((grid - 1100.0 * scp.ur("cm^-1")) / (22.0 * scp.ur("cm^-1"))) ** 2
)
noise = scp.normal(scale=0.015, size=(sample.size, wavenumber.size), seed=7)
X = concentration.reshape((sample.size, 1), dims=("y", "x")) * band + noise
X.units = "absorbance"
X.title = "spectra"
y = concentration.copy()
y.units = "mol/L"
y.title = "concentration"
X

# %%
y

# %% [markdown]
# ## A fixed validation design
#
# `cv` may be an integer, `KFold`, `GroupKFold`, or `LeaveOneOut`. An integer
# creates an unshuffled `KFold`, or a `GroupKFold` when `groups` is supplied.
# Pass one group identity per observation when experimental batches, subjects,
# or replicate families must stay together. Do not create arbitrary groups to
# make a grouped analysis possible.
#
# The default observation dimension is `"y"`; use `sample_dim` when observations
# use another dimension name. SpectroChemPy checks that X, y, their observation
# coordinates, and any groups are aligned in the same order.

# %%
splitter = scp.KFold(n_splits=6, shuffle=True, random_state=7)
pipeline = scp.Pipeline(
    [
        ("center", scp.CenterTransformer(dim="y")),
        ("pls", scp.PLSRegression(n_components=2, scale=False)),
    ]
)
result = scp.cross_validate(
    pipeline,
    X,
    y,
    cv=splitter,
    metrics=("rmsecv", "r2", "bias", "mae"),
)

result

# %% [markdown]
# `CrossValidationResult` contains:
#
# - `observed`, `oof_predictions`, and `residuals`, in the original target
#   geometry, order, coordinates, and units;
# - `metric(name)`, returning values plus per-target `defined` flags and
#   `reasons` for `rmsecv`, `r2`, `bias`, or `mae`;
# - `folds`, whose read-only calibration/validation positions, `n_valid`, and
#   fold metrics make the split auditable;
# - `n_valid`, the number of finite, unmasked observed/predicted pairs per
#   target;
# - snapshots of the estimator and splitter configuration, plus optional
#   independent fitted fold estimators when `return_estimators=True`.
#
# RMSECV, bias, and MAE carry the target units; R² is unitless. Global RMSECV
# is computed directly from all OOF residuals. Equivalently, it is the square
# root of the fold-size-weighted mean of the squared fold RMSE values. It is
# **not** their arithmetic mean, even when every fold has the same size.

# %%
result.oof_predictions

# %% [markdown]
# ## Undefined values, masks, and limits
#
# Observed targets containing masks or non-finite values are rejected, as are
# non-finite predictors and predictor masks that vary between observations.
# Features masked for every observation are retained for preprocessing and
# handled consistently by PLS. A masked or non-finite prediction reduces
# `n_valid` and makes the requested metrics for that target explicitly
# undefined; metrics are not silently recomputed on the remaining finite subset.
# `defined`, `reasons`, and `undefined_metrics` expose why. For example, fold R²
# is undefined for a leave-one-out fold because that fold has only one validation
# observation; global OOF R² can still be defined.
#
# The supplied estimator and datasets are not fitted or mutated. Result
# datasets are isolated copies, but remain mutable `NDDataset` objects.
# `cross_validate` does not refit a final model on all observations, select
# hyperparameters, implement nested cross-validation, persist results, or
# capture complete provenance. Selection performed after inspecting these
# scores is subject to selection bias; use a separate design, such as nested
# cross-validation, when model selection itself must be evaluated.
#
# For unmasked data, folds run on plain arrays when the estimator is a
# `PLSRegression`, or a `Pipeline` ending in `PLSRegression` whose other steps
# are `CenterTransformer`, `AutoscaleTransformer`, `ParetoScaleTransformer`,
# `RangeScaleTransformer` or `RobustScaleTransformer` along the observation
# dimension, `SNVTransformer`, `NormalizeTransformer`, `MSCTransformer`,
# `LogTransformer`, `SavGolTransformer` or `SpectralWindowTransformer`. Leading
# steps that learn nothing from other spectra are applied once. Results are the
# same up to floating-point rounding; other configurations, masked data and
# `return_estimators=True` use the slower dataset-based execution. When a step
# cannot run on arrays in its configuration, an information message names it.
#
# The real-data comparison below preserves the original two fixed models
# and their shared folds. The
# [short gallery example](../../gettingstarted/examples/gallery/auto_examples_analysis/b_crossdecomposition/plot_cross_validation.rst)
# focuses on OOF predictions from the raw PLS model.


# %% [markdown]
# ## Corn: compare fixed PLS models
#
# The moisture percentage label follows the convention of the existing Corn
# validation workflow. The archive itself does not store a reference unit.

# %% [raw] raw_mimetype="text/restructuredtext"
#
# This example evaluates fixed PLS configurations on real near-infrared corn
# spectra. It shows out-of-fold predictions, global metrics, and fold-local
# preprocessing without using the validation observations during fitting.
#
# The public `Eigenvector Corn data
# <https://www.eigenvector.com/Docs/EigenNews_3.html>`_ contain 80 corn samples
# measured on three instruments, with reference values for moisture, oil,
# protein, and starch. The measurements were made at Cargill and are distributed
# by Eigenvector with permission. Here we use only the M5 spectra and moisture.

# %% [raw] raw_mimetype="text/restructuredtext"
# Import package

# %% [raw] raw_mimetype="text/restructuredtext"
# Load and identify the data
# --------------------------
# The remote archive is an existing SpectroChemPy example dependency. A failed
# download raises normally, so a documentation build cannot silently publish a
# partially executed analysis.

# %% tags=["requires-corn"]
datasets = scp.read(
    "https://www.eigenvector.com/data/Corn/corn.mat",
    merge=False,
)
corn_X = next(dataset for dataset in datasets if dataset.name == "m5spec").copy()
properties = next(dataset for dataset in datasets if dataset.name == "propvals").copy()
corn_y = properties[:, "Moisture"].squeeze()

# The ``corn.mat`` archive does not record whether the intensities are stored
# as reflectance or as ``log(1/R)`` absorbance, so the series is labeled with
# the neutral title "NIR spectra" and no intensity unit is imposed.
corn_X.title = "NIR spectra"
corn_X.x.title = "Wavelength"
corn_X.x.units = "nm"
corn_X.y.title = "sample"
corn_y.title = "Moisture content"
corn_y.units = "%"
corn_y.y.title = "sample"

corn_X

# %% tags=["requires-corn"]
corn_y

# %% tags=["requires-corn"]
ax = corn_X[::8].plot(cmap="viridis", show=False)
_ = ax.set_title("Every eighth M5 corn spectrum")

# %% [raw] raw_mimetype="text/restructuredtext"
# Define one validation design
# ----------------------------
# There is one M5 spectrum per sample and the distributed file does not expose
# a batch or replicate grouping. We therefore use a reproducible shuffled
# K-fold design, without inventing groups. A domain analysis should use grouped
# cross-validation when its experimental design identifies dependent samples.
#
# Five PLS components match the established fixed configuration used in the
# SpectroChemPy corn tutorial. They are fixed before this comparison and are
# not selected from the scores below.

# %% tags=["requires-corn"]
corn_splitter = scp.KFold(n_splits=5, shuffle=True, random_state=7)
corn_metrics = ("rmsecv", "r2", "bias", "mae")

pls = scp.PLSRegression(n_components=5)
pls_result = scp.cross_validate(
    pls, corn_X, corn_y, cv=corn_splitter, metrics=corn_metrics
)

# %% [raw] raw_mimetype="text/restructuredtext"
# Add fold-local scatter correction
# ---------------------------------
# NIR spectra commonly exhibit multiplicative scatter. With no explicit
# reference, ``MSCTransformer`` learns the mean reference spectrum during
# ``fit``. Keeping it inside the Pipeline therefore learns a different
# reference from each fold's calibration spectra only; there is no global MSC
# reference and no validation leakage.

# %% tags=["requires-corn"]
msc_pls = scp.Pipeline(
    [
        ("msc", scp.MSCTransformer(dim="y")),
        ("pls", scp.PLSRegression(n_components=5)),
    ]
)
msc_result = scp.cross_validate(
    msc_pls, corn_X, corn_y, cv=corn_splitter, metrics=corn_metrics
)

# %% [raw] raw_mimetype="text/restructuredtext"
# Inspect global OOF metrics
# --------------------------
# RMSECV, bias, and MAE retain the moisture unit; R² is unitless. Global
# RMSECV is calculated from all OOF residuals together: it is the square root
# of the fold-size-weighted mean of squared fold RMSE values, not their
# arithmetic mean. The comparison is descriptive: this example does not claim
# that MSC should improve this dataset or use the displayed scores to select a
# model.

# %% tags=["requires-corn"]
pls_result

# %% tags=["requires-corn"]
msc_result

# %% [raw] raw_mimetype="text/restructuredtext"
# Plot parity and residuals with NDDataset
# ----------------------------------------
# Both result objects preserve the original sample order and target geometry.
# The observed moisture values become the coordinate of small plotting
# datasets, so the plots use the regular SpectroChemPy 1D plotting API. These
# plotting datasets alone are sorted by reference moisture to provide the
# monotonic coordinate expected by a 1D plot; the OOF result order is unchanged.

# %% tags=["requires-corn"]
parity_ax = scp.plot_parity(
    pls_result.observed, pls_result.oof_predictions, label="PLS", c="C0", show=False
)
_ = scp.plot_parity(
    msc_result.observed,
    msc_result.oof_predictions,
    ax=parity_ax,
    clear=False,
    label="MSC + PLS",
    c="C1",
    show=False,
)

# %% tags=["requires-corn"]
reference = pls_result.observed.squeeze()
plot_order = reference.argsort()
reference_coordinate = scp.Coord(
    reference[plot_order], title="Reference moisture", units=reference.units
)
residual_curves = [
    scp.NDDataset(
        comparison.residuals.squeeze()[plot_order],
        coordset=[reference_coordinate.copy()],
        dims=["x"],
        title="OOF residual",
        units=comparison.residuals.units,
    )
    for comparison in (pls_result, msc_result)
]
residual_ax = scp.plot_multiple(
    residual_curves,
    method="scatter",
    pen=False,
    labels=["PLS", "MSC + PLS"],
    legend="best",
    title="Out-of-fold residuals",
    show=False,
)
_ = (residual_curves[0] * 0.0).plot_pen(
    ax=residual_ax,
    clear=False,
    color="0.35",
    ls="--",
    label="zero residual",
    legend=True,
    show=False,
)

# %% [raw] raw_mimetype="text/restructuredtext"
# The template estimators remain unfitted. ``cross_validate`` fits independent
# clones inside each fold and does not perform a final fit on all 80 samples.

# %% tags=["requires-corn"]
scp.Meta(
    observation_order_preserved=pls_result.observed.y == corn_y.y,
    n_splits=pls_result.n_splits,
)
