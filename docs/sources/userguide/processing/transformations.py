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
#     version: 3.13.2
# ---

# %% [markdown]
# # Basic transformations
#
# Prepare a spectral series by masking unwanted samples, transposing axes or
# converting compatible units. Then choose a chemometric scaling operation
# and learn how to reuse its fitted state on new observations.
#
# For short worked examples, browse the
# [transformation gallery](../../gettingstarted/examples/gallery/auto_examples_processing/transformations/index.rst).

# %%
import spectrochempy as scp

# %%
dataset = scp.omnic.read("irdata/nh4y-activation.spg")
dataset.y -= dataset.y[0]
dataset.y.title = "time"
dataset

# %%
prefs = scp.preferences
prefs.figure.figsize = (6, 3)
prefs.colormap = "Dark2"
prefs.colorbar = True
_ = dataset.plot()

# %% [markdown]
# ## Masking data
#
# Saturated values around 1100 cm$^{-1}$ dominate the maximum below. Masking
# excludes these samples from reductions; it does not reconstruct their signal.

# %%
dataset.max()

# %% [markdown]
# Assign `scp.MASKED` to the coordinate interval to exclude. Float slice bounds
# select wavenumbers; integer bounds select sample indices. Assigning `True`
# would change the data values rather than mark them as masked.

# %%
dataset[:, 1290.0:890.0] = scp.MASKED
_ = dataset.plot()

# %% [markdown]
# The maximum is now computed over the unmasked samples.

# %%
dataset.max()

# %% [markdown]
# Remove masks when the original samples should participate again. This reveals
# the stored values; it does not repair saturation.

# %%
_ = dataset.remove_masks()
_ = dataset.plot()

# %% [markdown]
# ## Transposition
#
# Reapply the mask, then transpose. The axis order changes from `(y, x)` to
# `(x, y)` while dimension names remain attached to their coordinates. The
# rich output shows the resulting dimensions, units and mask.

# %%
dataset[:, 1290.0:890.0] = scp.MASKED
t_dataset = dataset.T
t_dataset

# %%
_ = t_dataset.plot()

# %% [markdown]
# ## Changing units
#
# Convert the time coordinate to hours on a copy. `ito()` changes that
# coordinate in place; the original dataset below retains its time units.
# The absorbance values and their units are unchanged.

# %%
converted = dataset.copy()
converted.y.ito("hours")
converted

# %%
_ = converted.plot()

# %% [markdown]
# Unit conversion requires compatible physical dimensions. Converting time
# to a length raises `DimensionalityError`. `force=True` overrides that check;
# it does not supply a physical calibration. See
# [Units](../objects/dataset/dataset.ipynb#Units) for the full unit workflow.

# %% [markdown]
# ### Forced unit assignment
#
# A forced change is useful when an imported unit label is missing or wrong
# and the physical meaning of the stored values is already known. For example,
# suppose a file contains values already calibrated in volts, but labels them
# as dimensionless. Reproduce that import state with a small dataset:

# %%
imported_voltage = scp.NDDataset(
    [0.1, 0.2, 0.3],
    units="dimensionless",
    title="voltage",
    name="voltage",
)
imported_voltage

# %% [markdown]
# `force=True` overrides the dimensionality check. Here it attaches the known
# volt unit without rescaling the values; the original object is unchanged.
# This does not turn raw instrument counts into calibrated voltages: apply a
# known calibration first if the numerical values still need to change.

# %%
voltage = imported_voltage.to("volt", force=True)
voltage

# %% [markdown]
# ## Chemometric preprocessing
#
# SpectroChemPy provides standard preprocessing operations commonly used in
# chemometrics and spectroscopic data analysis. Choose the dimension deliberately:
# `dim="x"` processes each spectrum across its spectral points; `dim="y"`
# computes each variable's statistics across observations. Scaling operations
# preserve coordinates and masks. In the current implementation, normalized
# and autoscaled datasets also retain the input unit label. Their amplitudes
# are relative scales, so that label must not be interpreted as absolute
# absorbance after scaling.

# %%
# Load a dataset and focus on a small region for clarity
ds = scp.omnic.read("irdata/nh4y-activation.spg")
ds = ds[:, 4000.0:2000.0]

# %% [markdown]
# ### Normalization
#
# `normalize` scales data along a dimension. The default method is `"max"`,
# which divides by the maximum absolute value, including for negative spectra.

# %%
nd = ds.normalize(method="max", dim="x")
_ = nd.plot(title="Max-normalized spectra")

# %% [markdown]
# Other methods include ``'sum'``, ``'vector'`` (L2 norm), and ``'minmax'``.

# %%
nd = ds.normalize(method="minmax", dim="x")
_ = nd.plot(title="Min-max scaled to [0, 1]")

# %% [markdown]
# ### Mean-centering and autoscaling
#
# `center` subtracts the mean.  `autoscale` mean-centres and divides by the
# standard deviation (z-score). Autoscaling can amplify low-variance noise;
# inspect the result before selecting it for an analysis. By default these operate per variable
# (``dim='y'``), which is the convention before PCA or PLS.

# %%
nd = ds.center(dim="y")
_ = nd.plot(title="Mean-centered (per wavenumber)")

# %%
nd = ds.autoscale(dim="y")
_ = nd.plot(title="Autoscaled (z-score per wavenumber)")

# %% [markdown]
# ### Standard Normal Variate (SNV)
#
# SNV is equivalent to autoscaling each spectrum individually (``dim='x'``).
# It is a classic NIR preprocessing step.

# %%
nd = ds.snv()
_ = nd.plot(title="SNV corrected")

# %% [markdown]
# ### Multiplicative Scatter Correction (MSC)
#
# MSC corrects for multiplicative and additive scattering effects by linearly
# regressing each spectrum against a reference (the mean spectrum by default).
# In transformer workflows, `MSCTransformer.fit()` learns only the reference
# spectrum.  The intercept and slope remain local to each transformed spectrum,
# so `inverse_transform()` is intentionally unsupported.

# %%
nd = ds.msc()
_ = nd.plot(title="MSC corrected")

# %% [markdown]
# ## Reuse training statistics
#
# For a train/test split, fit feature-wise scaling on training observations
# and reuse it on test observations. Calling `autoscale()` separately on each
# subset would learn two different sets of statistics.
#
# This ordered split illustrates the API; it is not an independent validation
# of a predictive model. See the [Pipeline guide](../analysis/pipeline.ipynb)
# for training and evaluation workflows.

# %%
X_train = ds[:40]
X_test = ds[40:]
scaler = scp.AutoscaleTransformer(dim="y")
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_test_scaled

# %% [markdown]
# Invert the transform with the same fitted scaler to recover the original
# numerical data, up to numerical precision. The input unit label is retained
# throughout this transformer workflow.

# %%
X_train_restored = scaler.inverse_transform(X_train_scaled)
X_train_restored

# %%
abs(X_train_restored - X_train).max()

# %% [markdown]
# The small maximum difference above checks the numerical round-trip.
# `get_params()` exposes the configuration, not the learned means or scales.
# The mapping below is intentionally displayed as a compact parameter list.

# %%
scaler.get_params()

# %% [markdown]
# ### Sample-local transformations
#
# `SNVTransformer` and `NormalizeTransformer(dim="x")` compute statistics
# within each incoming spectrum. `MSCTransformer.fit()` learns the reference
# spectrum from training data; its `transform()` still estimates each incoming
# spectrum's intercept and slope against that reference.
# These operations do not support an inverse transform because the transformed
# result does not carry the required per-spectrum state.
#
# ### Configuration and scikit-learn cloning
#
# Changing parameters with `set_params()` invalidates the fitted state. Refit
# before transforming again. The example below deliberately uses scikit-learn
# to check estimator cloning: the clone keeps the configuration and must be
# fitted independently before use.

# %%
from sklearn.base import clone

cloned_scaler = clone(scaler)
same_parameters = cloned_scaler.get_params() == scaler.get_params()
same_parameters

# %% [markdown]
# The one-step functions used above also accept `inplace=True`. Their default
# returns a transformed dataset without modifying the input. Transformer
# objects keep the fitted state needed for reuse on compatible new data.
