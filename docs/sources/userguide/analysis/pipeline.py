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
# # Pipeline
#
# ``Pipeline`` composes a small, reproducible sequence of SpectroChemPy
# preprocessing transformers and a final transformer or supervised estimator.
# It is useful when you want to fit preprocessing and a model together, then
# reuse exactly the preprocessing learned from calibration spectra on new
# spectra.
#
# The first public version is intentionally modest. Its goal is not to replace a
# workflow engine or scikit-learn's full ``Pipeline`` API, but to make common
# SpectroChemPy estimator workflows easier to repeat without data leakage:
# preprocessing steps are fitted only when ``Pipeline.fit()`` is called, so test
# spectra do not accidentally influence centering or scaling statistics.
#
# The synthetic concentrations, spectral profiles, and noise below remain
# ``NDDataset`` objects. Reshaping concentration as a column lets the public
# arithmetic operations broadcast it over the spectral dimension while preserving
# the sample and spectral coordinates.

# %%
import spectrochempy as scp

samples = scp.Coord.arange(12, title="sample")
concentration = scp.linspace(
    0.1,
    1.2,
    samples.size,
    coordset=[samples],
    dims=["y"],
)

wavenumbers = scp.linspace(
    1000.0,
    1200.0,
    80,
    dims=["x"],
    units="cm^-1",
)
wavenumbers.set_coordset(x=scp.Coord(wavenumbers, title="wavenumber"))
band_a = scp.exp(
    -0.5 * ((wavenumbers - 1060.0 * scp.ur("cm^-1")) / (12.0 * scp.ur("cm^-1"))) ** 2
)
band_b = scp.exp(
    -0.5 * ((wavenumbers - 1140.0 * scp.ur("cm^-1")) / (18.0 * scp.ur("cm^-1"))) ** 2
)
baseline = (wavenumbers - wavenumbers.mean()) * (0.0005 * scp.ur.cm)
baseline += 0.03

concentration_column = concentration.reshape((samples.size, 1), dims=("y", "x"))
contribution_a = concentration_column * band_a
contribution_b = 0.35 * concentration_column * band_b

noise = scp.normal(
    scale=0.015,
    size=(samples.size, wavenumbers.size),
    seed=42,
    dims=["y", "x"],
)
dataset = contribution_a + baseline + contribution_b + noise
dataset.units = "absorbance"
dataset.title = "calibration spectra"

target = concentration.copy()
target.units = "mol/L"
target.title = "concentration"
_ = dataset.plot(show=False)

# %% [markdown]
# Broadcasting is positional and right-aligned: dimension names do not align or
# reorder operands, and coordinates are never interpolated. A singleton axis
# inherits the name and coordinate of the operand providing the
# non-singleton axis. Duplicate result dimension names are rejected explicitly.

# %% [markdown]
# A complete calibration/test example
# -----------------------------------
#
# A typical supervised use is to fit preprocessing and regression together on a
# calibration subset, then apply the fitted pipeline to separate test spectra.
# The scaler below learns its statistics from ``X_cal`` only; those fitted
# statistics are reused when predicting ``X_test``.

# %%
test_indices = [2, 5, 8, 11]
cal_indices = [i for i in range(concentration.size) if i not in test_indices]

X_cal = dataset[cal_indices]
y_cal = target[cal_indices]
X_test = dataset[test_indices]
y_test = target[test_indices]

regression_pipeline = scp.Pipeline(
    [
        ("scale", scp.AutoscaleTransformer(dim="y")),
        ("pls", scp.PLSRegression(n_components=2, scale=False)),
    ]
)

regression_pipeline.fit(X_cal, y_cal)
evaluation = regression_pipeline.evaluate(
    X_test, y_test, metrics=("rmsep", "r2", "bias", "mae")
)
y_pred = evaluation.predictions
residuals = evaluation.residuals
rmsep = evaluation.metric("rmsep").values

summary = scp.concatenate(y_test, y_pred, residuals, axis=1)
summary.x = scp.Coord.arange(
    3,
    labels=["observed", "predicted", "residual"],
    title="quantity",
)
summary.title = f"test predictions, RMSEP = {rmsep.magnitude.item():.3f}"
summary

# %% [markdown]
# ``evaluate`` predicts on a copy of the already fitted chain, without fitting
# or changing its learned state or prediction caches. Its result keeps the
# supplied target geometry and units, including compatible unit conversions.
# It evaluates each target separately: ``metric("r2").defined`` and
# ``metric("r2").reasons`` make undefined metrics explicit. Invalid predictions
# remain at their observation positions and invalidate metrics for their target.
# Inputs follow the conservative CV mask policy: finite X with the same feature
# mask for every observation, and finite unmasked targets.
#
# This first evaluation API accepts PLS-ending pipelines. It does not create
# folds, choose parameters, or establish that a supplied test set is independent.
# ``score`` retains its existing estimator-defined aggregation conventions.
# The public parity plotter accepts explicit calibration and test predictions.

# %%
ax = scp.plot_parity(
    y_cal, regression_pipeline.predict(X_cal), label="calibration", s=120, show=False
)
_ = scp.plot_parity(
    y_test,
    y_pred,
    ax=ax,
    s=120,
    c="red",
    label="test",
    clear=False,
    show=False,
)
_ = ax.legend(loc="lower right")

# %% [markdown]
# Transformer-final pipelines
# ---------------------------
#
# A transformer-final pipeline ends with a preprocessing transformer or with
# ``PCA``. ``fit_transform(X)`` is equivalent to ``fit(X).transform(X)``.

# %%
pca_pipeline = scp.Pipeline(
    [
        ("center", scp.CenterTransformer(dim="y")),
        ("pca", scp.PCA(n_components=3)),
    ]
)
scores = pca_pipeline.fit_transform(dataset)
scores

# %% [markdown]
# Template and fitted steps
# -------------------------
#
# The steps passed to ``Pipeline`` are templates. Calling ``fit()`` clones those
# templates, fits the clones, and leaves the original step objects unchanged.
# Template steps remain available through ``steps`` and ``named_steps``.
# Learned runtime state is available after fitting through ``fitted_steps_``
# and ``fitted_named_steps_``.

# %%
print(
    regression_pipeline.named_steps["scale"]
    is regression_pipeline.fitted_named_steps_["scale"]
)
print(regression_pipeline.steps[0][1] is regression_pipeline.fitted_steps_[0][1])

# %% [markdown]
# Nested parameters
# -----------------
#
# Template parameters are visible and editable with ``step__parameter`` names,
# using the step name followed by a double underscore and the parameter name.
# Any effective change invalidates the fitted state, so you must call
# ``fit()`` again before using ``predict()`` or ``transform()``.

# %%
regression_pipeline.get_params(deep=True)["pls__n_components"]
regression_pipeline.set_params(pls__n_components=1)
regression_pipeline.fit(X_cal, y_cal)
regression_pipeline.predict(X_test)

# %% [markdown]
# Spectral selection and smoothing or derivatives
# -----------------------------------------------
#
# A fixed coordinate window and Savitzky–Golay processing can also live inside
# the pipeline. The same operations are then applied to calibration, validation
# and test spectra, without repeating preparation outside the pipeline.
# ``start`` and ``stop`` are coordinate values, including when written as
# integers; they are not array positions. ``deriv=0`` smooths the signal and
# ``deriv=1`` computes its first derivative using the coordinate spacing.
# These illustrative settings are fixed before validation, rather than chosen
# by comparing validation scores.

# %%
spectral_pipeline = scp.Pipeline(
    [
        ("region", scp.SpectralWindowTransformer(1020.0, 1180.0)),
        ("derivative", scp.SavGolTransformer(size=7, order=2, deriv=1)),
        ("scale", scp.AutoscaleTransformer(dim="y")),
        ("pls", scp.PLSRegression(n_components=2, scale=False)),
    ]
)
spectral_cv = scp.cross_validate(spectral_pipeline, X_cal, y_cal, cv=3)
print(spectral_cv.metric("rmsecv").values)
spectral_pipeline.fit(X_cal, y_cal)
spectral_evaluation = spectral_pipeline.evaluate(X_test, y_test)
spectral_evaluation.metric("rmsep").values

# %% [markdown]
# Selection and Savitzky–Golay operate independently on each spectrum. Their
# ``fit`` records the spectral grid, while the scaler learns population
# statistics only from training observations in each fold. Transforming new
# spectra requires the same input spectral coordinates and units as fitting;
# resampling or coordinate-unit conversion must be performed explicitly before
# using the pipeline. The named spectral dimension defaults to ``"x"``;
# ``"y"`` is reserved for observations. Neither operation has an inverse.
# Savitzky–Golay retains the existing ``scp.savgol`` spacing, derivative-unit,
# edge and mask policies; ``mask_policy="split"`` processes contiguous
# unmasked segments separately. Cross-validation still enforces its own input
# mask requirements. The default transform policy requires the same feature
# mask on every spectrum; use ``"split"`` for observation-varying masks.

# %% [markdown]
# What Pipeline v1 does and does not do
# -------------------------------------
#
# ``Pipeline`` is deliberately linear. Steps are ordered ``(name, step)`` pairs,
# intermediate steps must transform an ``NDDataset`` into another
# ``NDDataset``, and the final step is either a transformer or a supervised
# estimator. A final transformer supports ``transform()`` and
# ``fit_transform()``. A final supervised estimator supports ``predict()`` and,
# when available on that estimator, ``score()``.
#
# ``Pipeline`` does not choose train/test splits, run cross-validation, search
# hyperparameters, cache intermediate results, branch into multiple paths, or
# route arbitrary fit parameters. For cross-validation, the split loop must fit
# a fresh pipeline inside each fold so that every preprocessing statistic stays
# fold-local.

# %% [markdown]
# Supported v1 classes
# --------------------
#
# Intermediate positions accept ``CenterTransformer``, ``AutoscaleTransformer``,
# ``ParetoScaleTransformer``, ``RangeScaleTransformer``,
# ``RobustScaleTransformer``, ``SNVTransformer``, ``NormalizeTransformer``,
# ``MSCTransformer``, ``LogTransformer``, ``SpectralWindowTransformer`` and
# ``SavGolTransformer``.
#
# Final positions accept those transformers, ``PCA``, ``PLSRegression``,
# ``LSTSQ`` and ``NNLS``.
#
# Version 1 intentionally excludes ``Baseline``, ``SVD``, ``PSD``, ``Filter``,
# functional processing wrappers, ``MCRALS``, ``Optimize``, optional steps,
# branching, caching, persistence guarantees and arbitrary fit-parameter
# routing.
