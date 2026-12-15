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
#     version: 3.11.5
# ---

# %% [markdown]
# # Baseline corrections
#
# This tutorial shows how to perform baseline correction with **SpectroChemPy**
# using the `Baseline` class processor, which provides access to all implemented
# correction models with a high degree of flexibility, or using equivalent
# SpectroChemPy API or NDDataset methods for more direct one-step corrections.
#
# For a short worked example, see the
# [baseline gallery example](../../gettingstarted/examples/gallery/auto_examples_processing/baseline/plot_baseline_correction.rst).
# Keep the fitted baseline as well as the corrected spectrum and inspect both:
# a flat corrected spectrum alone does not establish that broad bands were preserved.
#
# As a prerequisite, the user is expected to have read the [Import](../importexport/import.ipynb)
# and [Import IR](../importexport/importIR.rst) tutorials.


# %% [markdown]
# We first import spectrochempy

# %%
import spectrochempy as scp

# %% [markdown]
# Then we load an FTIR series of spectra on which we will demonstrate the processor capabilities.

# %%
# loading
X = scp.omnic.read("irdata/nh4y-activation.spg")
X

# %%
# plot the spectra
_ = X.plot()

# %% [markdown]
# ## The `Baseline` processor
#
# The `Baseline` class processor provides several algorithms (models) for baseline determination.
#
# - `detrend` : Remove polynomial trend along a dimension from dataset.
# - `polynomial` : Perform a polynomial interpolation on predetermined regions.
# - `asls` : Perform an Asymmetric Least Squares Smoothing baseline correction.
# - `snip` : Perform Statistics-sensitive Non-linear Iterative Peak-clipping.
# - `rubberband` : Perform a Rubberband baseline correction.
# - `arpls` and `aspls`: reweighted penalized least-squares models. See
#   [Reweighted baseline models](reweighted_baseline.rst) for their input
#   requirements, convergence checks and scientific limits.
# - `distribution`: experimental signal/noise classification and interpolation.
#
# Start with `polynomial` when you can identify baseline-only regions, or
# `detrend` for a simple offset or drift. `rubberband` gives a parameter-free
# estimate to inspect. AsLS and SNIP require tuning; the examples below are
# dataset-specific choices, not universal presets.
#
# ### How it works?
#
# Basically, determining a correct `baseline` belongs to the decomposition-type
# methods (see `Analysis`):
#
# The sequence of command is thus quite similar:
#
# 1) Initialize an instance of the processor and set the model parameters.
# 2) Fit the model on a given dataset to extract a `baseline`.
# 3) Transform the original spectra by subtracting the determined baseline.
#
# ### Example
# Let's fit a `rubberband` correction model, which has no smoothing parameter
# to tune. Inspect its lower envelope before interpreting corrected peaks.
#

# %%
blc = scp.Baseline(model="rubberband")
# fit the model on the first spectra in X (index:0)
_ = blc.fit(X[0])
# get the new dataset with the baseline subtracted
X1 = blc.transform()
# plot X, X1 and the baseline using the processor plot method
_ = blc.plot()

# %% [markdown]
# One can also use the property `corrected` instead of the method `transform()`,
# both giving equivalent results. In both cases, `baseline` and `corrected`
# preserve the logical shape of the input dataset: a strictly 1D input remains
# 1D, while an explicitly 2D input remains 2D.

# %%
X1 = blc.corrected
X1

# %% [markdown]
# Of course, we can also apply the model sequentially to the complete series.

# %%
# fit the model on the full X series
_ = blc.fit(X)
# get the new dataset with the baseline subtracted
X2 = blc.transform()
# plot the baseline corrected series of spectra
_ = X2.plot()

# %% [markdown]
# The rubberband model demonstrated here can handle masked samples.
# Mask support depends on the model: arPLS, asPLS and the experimental
# distribution model require unmasked input and reject masked data.
#
# For instance, let's consider masking the saturated region of the spectra.

# %%
X[:, 891.0:1234.0] = scp.MASKED
_ = X.plot()

# %% [markdown]
# Fitting the baseline is done transparently, and the masked region is preserved on both
# the computed baseline and the corrected dataset.

# %%
_ = blc.fit(X)
X3 = blc.transform()
_ = blc.plot()

# %%
X3[:, 891.0:1234.0].mask.all(), blc.baseline[:, 891.0:1234.0].mask.all()

# %% [markdown]
# ### Overview of the other models

# %% [markdown]
# #### Polynomial
# With this model, a polynomial is fitted using coordinate ranges that are
# considered to belong to the baseline.

# %% [markdown]
# - The first step is then to select the various regions that we expect to belong to
#   the baseline.
# - Then the degree of the polynomial is set (using the `order` parameter).
#   A special case is encountered if `order` is set to `"pchip"`. In this case, a piecewise cubic Hermite interpolation
#   is performed in place of the classic polynomial interpolation.
#
# **Range selection**
#
# Each spectral range is defined by a list of two values indicating the limits of the
# spectral ranges, e.g. `[4500.,
# 3500.]` to
# select the 4500-3500 cm$^{-1}$ range. Note that the ordering has no importance and
# using `[3500.0, 4500.]` would
# lead to exactly the same result. It is also possible to formally pick a single
# wavenumber `3750.`.
#
# The selected support must contain enough distinct coordinate points for the
# requested fit. In practice, polynomial orders require more support points than
# the requested degree, while `order="pchip"` requires at least two distinct
# points. Ranges that do not intersect the coordinate domain now raise a clear
# `ValueError`.

# %%
ranges = (
    [5900.0, 5400.0],
    4550.0,
    [4230.0, 4330.0],
    3780.0,
    [2100.0, 2000.0],
    [1550.0, 1555.0],
    1305.0,
    840.0,
)

# %% [markdown]
# **Polynomial of degree: order**
#
# In this case, the base methods used for the interpolation are those of the
# [polynomial module](
# https://numpy.org/doc/stable/reference/routines.polynomials.polynomial.html)
# of NumPy, in particular the
# [numpy.polynomial.polynomial.polyfit()](
# https://numpy.org/doc/stable/reference/generated/numpy.polynomial.polynomial.polyfit.html#numpy.polynomial.polynomial.polyfit)
# method.

# %%
# set the model
blc.model = "polynomial"
# set the polynomial order
blc.order = 7
# set the ranges
blc.ranges = ranges
# fit the model on the first spectra X[0]
_ = blc.fit(X[0])
# get and plot the corrected dataset with regions displayed
X4 = blc.transform()
_ = blc.plot(show_regions=True)

# %%
blc.used_ranges

# %% [markdown]
# **Polynomial and pchip interpolation**
#
# An interpolation using cubic Hermite spline interpolation can be used:
# `order='pchip'` (`pchip` stands for **P**iecewise **C**ubic **H**ermite **I**nterpolating **P**olynomial).
#
# This option triggers the use of
# [scipy.interpolate.PchipInterpolator()](
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html)
# to which we refer the interested readers.

# %%
# set the polynomial order to 'pchip'
blc.order = "pchip"
# fit the model on the first spectra X[0]
_ = blc.fit(X[0])
# get and plot the corrected dataset
X5 = blc.transform()
_ = blc.plot()

# %% [markdown]
# **AsLS :  Asymmetric Least Squares Smoothing baseline correction**
#
# Example:

# %%
blc.model = "asls"
blc.lamb = 3 * 10**8
blc.asymmetry = 0.001
_ = blc.fit(X)
X6 = blc.transform()
_ = X6.plot()

# %% [markdown]
# **SNIP : Statistics-sensitive Non-linear Iterative Peak-clipping**
#
# Example:

# %%
blc.model = "snip"
blc.snip_width = 180
_ = blc.fit(X)
X7 = blc.transform()
_ = X7.plot()

# %% [markdown]
# ### Multivariate approach
# In the previous example, we fitted the model sequentially on all spectra.
#
# Another useful approach is multivariate, where SVD/PCA or NMF is used to perform
# a dimensionality reduction into principal components (eigenvectors), followed by
# model fitting on each of these components. This obviously requires a 2D dataset,
# so it is not applicable to single spectra.
#
# The `multivariate` option is useful when the signal-to-noise ratio is low and/or
# when baseline changes in different regions of the spectrum are correlated. It
# consists of (i) modeling the baseline regions by principal component analysis
# (PCA), (ii) interpolating the loadings of the first principal components over
# the whole spectrum, and (iii) modeling the baselines of the spectra from the
# product of the PCA scores and the interpolated loadings. For details, see
# `vilmin:2015`{.interpreted-text role="cite:t"}.
#
# If this option is selected, the user must also set the `n_components`
# parameter, i.e. the number of principal components used to model the baseline.
# In a sense, this parameter has the same role as the `order` parameter, except
# that it affects how the baseline fits the selected regions on both dimensions:
# wavelength and acquisition time. In particular, a large value of
# `n_components` will lead to overfitting of the baseline variation with time,
# while a value that is too small may fail to detect a main component underlying
# the baseline variation over time. Typical optimal values are
# `n_components=2` or `n_components=3`.
#
# Let's demonstrate this on the previously used dataset.
#

# %%
# set to multivariate (SVD by default)
blc.multivariate = True
# set the model
blc.model = "polynomial"
blc.order = 10
# Set the number of components
blc.n_components = 3
# Fit the model on X
_ = blc.fit(X)
# get the corrected dataset
X8 = blc.transform()
# plot the result
_ = X8.plot()

# %% [markdown]
# Finally, in all the examples shown above, we used the same `Baseline`
# instance. It may become difficult to remember which settings have been applied,
# and this may affect subsequent outputs. To inspect the current state, use the
# `params` method. This lists all current parameters.
#

# %%
settings = blc.params()
{name: settings[name] for name in ("model", "order", "multivariate", "n_components")}

# %% [markdown]
# ## Baseline correction using NDDataset or API methods

# %% [markdown]
# The `Baseline` processor is very flexible, but it can also be useful to use
# simpler one-step methods to compute a baseline. This is the role of the
# methods described below, which call the `Baseline` processor transparently.

# %% [markdown]
# As an example, we can now use a dataset consisting of 80 samples of corn measured on a NIR
# spectrometer.
#
# File: `corn.mat`. Source: [Eigenvector data](https://www.eigenvector.com/data/).

# %% tags=["requires-corn"]
A = scp.read(
    "https://www.eigenvector.com/data/Corn/corn.mat",
    merge=False,
)[4]

# %% [markdown]
# Add some labels for easier reading of the data axis.

# %% tags=["requires-corn"]
A.title = "absorbance"
A.units = "a.u."
A.x.title = "Wavelength"
A.x.units = "nm"

# %% [markdown]
# Now plot the original dataset A:

# %% tags=["requires-corn"]
prefs = scp.preferences
prefs.figure.figsize = (7, 3)
prefs.colormap = "tab20"
_ = A.plot()

# %% [markdown]
# ### Detrending
#
# It is quite clear that this spectrum series has an increasing trend with both a
# vertical shift and a drift.
#
# The `detrend` method can help remove such trends. Note that, although we have
# not discussed it yet, the model is also available in the `Baseline`
# processor with `model="detrend"`.

# %% [markdown]
# #### Constant trend
#
# When the trend is simply a shift, one can subtract the mean absorbance from each spectrum.

# %% tags=["requires-corn"]
A1 = A.detrend(order="constant")  # Here we use a NDDataset method
_ = A1.plot()

# %% [markdown]
# #### Linear trend
# But here the trend is clearly closer to a linear trend. So we can use a linear correction
# with `A.detrend(order="linear")` or simply `A.detrend()` as "linear" is the default.

# %% tags=["requires-corn"]
A2 = scp.detrend(
    A
)  # Here we use the API method (this is fully equivalent to the NDDataset method)
_ = A2.plot()

# %% [markdown]
# #### Polynomial trend
#
# If a higher degree of polynomial is necessary, it is possible to use a nonnegative integer scalar to define order (degree).
# Note that for degree 2 and 3, the "quadratic" and "cubic" keywords are also available to define 2 and 3-degree of polynomial.

# %% tags=["requires-corn"]
A3 = A.detrend(order="quadratic")  # one can also use `order=2`
_ = A3.plot()

# %% [markdown]
# #### Detrend independently on several data segment
#
# For this we must define a vector (`bp`) which contains the location of the break-points,
# which determine the limits of each segments.
#
# For example, let's try on a single spectrum for clarity:

# %% tags=["requires-corn"]
# without breakpoint
R = A[0]
R1 = R.detrend()

# plots
_ = R.plot(label="original")
_ = R1.plot(label="detrended", clear=False)
ax = (R - R1).plot(label="trend", clear=False, cmap=None, color="red", ls=":")
_ = ax.legend(loc="upper left")
_ = ax.set_ylim([-0.3, 0.8])

# %% [markdown]
# > **Coordinate breakpoints:** use floats for coordinate values. Integers
# > select sample indices; index 1856 is outside this 700-point spectrum.

# %% tags=["requires-corn"]
# with breakpoints
bp = [1300.0, 1856.0]  # warning must be float to set location, in int for indices
R2 = R.detrend(breakpoints=bp)
_ = R.plot()
_ = R2.plot(clear=False)
ax = (R - R2).plot(clear=False, cmap=None, color="red", ls=":")
_ = ax.set_ylim([-0.3, 0.8])

# %% [markdown]
# ### basc
# Make a baseline correction using the `Baseline` class.
#
# Examples:

# %% [markdown]
# **Automatic linear baseline correction**
#
# When the baseline to remove is a simple linear correction, one can use `basc` without
# entering any parameter. This performs an automatic linear baseline correction.
# This is close to detrend(order=1), except that the linear baseline is fitted on the
# the spectra limit to fit the baseline. This is useful when the spectra limits are
# signal free.

# %% tags=["requires-corn"]
Aa = A.basc()
_ = Aa.plot()  # range are automatically set to the start and end of the spectra, model='polynomial', order='linear'

# %% [markdown]
# All parameters of `Baseline` can be used in basc. It is thus probably quite convenient if one wants to write shorter code.

# %% [markdown]
# ### Rubberband
#
# Method such as `ruberband`, `asls` and `snip` can be called directly.
#
# Example:
#

# %% tags=["requires-corn"]
Ab = scp.rubberband(A)
_ = Ab.plot()

# %% [markdown]
# ### Code snippet for 'advanced' baseline correction
# The following code in which the user can change any of the parameters and look at
# the changes after re-running
# the cell:

# %%
# Create a baseline instance and give it a name (here basc)
# ---------------------------------------------------------
basc = scp.Baseline(model="polynomial", order="pchip", multivariate=False)

# user defined parameters
# -----------------------
basc.ranges = (  # ranges can be pair or single values
    [5900.0, 5400.0],
    [4000.0, 4500.0],
    4550.0,
    [2100.0, 2000.0],
    [1550.0, 1555.0],
    [1250.0, 1300.0],
    [800.0, 850.0],
)
# Use an integer order for a polynomial fit instead of pchip interpolation.
# Set multivariate=True to fit components of a spectral series.
basc.n_components = 3  # only used for 'multivariate'

# fit baseline, plot original and corrected NDDatasets and ranges
# ---------------------------------------------------------------
_ = basc.fit(X)
Xc = basc.corrected
_ = basc.plot(show_regions=True)


# %% [markdown]
# ## Exercises
#
# **basic:**
# - write commands to subtract (i) the first spectrum from a dataset and (ii)
# the mean spectrum from a dataset
# - write a code to correct the baseline of the last 10 spectra of the above dataset
# in the 4000-3500 cm$^{-1}$ range
#
# **intermediate:**
# - what would be the parameters to use in 'advanced' baseline correction to mimic
# 'detrend' ? Write a code to check
# your answer.
#
# **advanced:**
# - simulate noisy spectra with baseline drifts and compare the performances of
# `multivariate` vs `sequential` methods
