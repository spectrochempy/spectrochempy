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
# # Partial Least Squares Regression (PLSRegression)

# %%
import spectrochempy as scp

# %% [markdown]
# ## Introduction
#
# PLSRegression estimates an $n \times l$ response matrix $Y$ from an
# $n \times m$ predictor matrix $X$ using $k$ latent components.
# The backend centers both blocks and, by default, scales each variable.
# Write these preprocessed matrices as $X_*$ and $Y_*$. In regression mode,
# the fitted decompositions use the X-score matrix $S_X$:
# $$ X_* = S_X L_X^T + E_X $$
# $$ Y_* = S_X L_Y^T + E_Y $$
# $S_X$ has shape $n \times k$, while $L_X^T$ and $L_Y^T$ have shapes
# $k \times m$ and $k \times l$. The residual matrices are $E_X$ and $E_Y$.
# Latent directions are extracted sequentially using covariation between
# predictors and responses. The estimator also exposes Y scores; the
# regression-mode approximation of Y above uses X scores.
#
# These expressions concern preprocessed data. Prediction and inverse
# transformation restore the fitted scales and means. With scale=False,
# centering still applies. See the backend's
# [PLSRegression algorithm](https://scikit-learn.org/stable/modules/cross_decomposition.html#plsregression)
# for the deflation convention.
#
# The implementation of PLSRegression in spectrochempy is based on the [Scikit-Learn implementation of
# PLSRegression](https://scikit-learn.org/stable/modules/generated/sklearn.cross_decomposition.PLSRegression.html)
# with similar methods and attributes on the one hand, and some that are specific to spectrochempy.
#
# ## Loading of the dataset
# Here we show how PLSRegression is implemented in Scpy on a dataset consisting of 80 samples of corn measured
# on 3 different NIR spectrometers, together with moisture, oil,
# protein and starch values for each of the samples. This dataset (and others) can be loaded from
# [Eigenvector data](https://www.eigenvector.com/data/).
# %% tags=["requires-corn"]
A = scp.read(
    "https://www.eigenvector.com/data/Corn/corn.mat",
    merge=False,
)

# %% [markdown]
# The .mat file contains 7 eigenvectors's datasets which are thus returned in A as a list of 7
# NDDatasets. Inspect their names and shapes:
# %% tags=["requires-corn"]
by_name = {dataset.name: dataset for dataset in A}
scp.Meta(matrices={name: list(dataset.shape) for name, dataset in by_name.items()})

# %% [markdown]
# In this tutorial, we are first interested in the dataset named `'m5spec'`, corresponding to the 80 spectra
# on one of the instruments and `'propvals'` giving the property values of the 80 corn samples.
#
# Let's name the spectra NDDataset `X`, add a few pieces of information about the x-scale and plot it, before and
# after detrend. The ``corn.mat`` archive does not record whether the intensities are stored as reflectance
# or as ``log(1/R)`` absorbance, so the series is labeled with the neutral title "NIR spectra" and no
# intensity unit is imposed:

# %% tags=["requires-corn"]
X = by_name["m5spec"]
X.title = "NIR spectra"
X.x.title = "Wavelength"
X.x.units = "nm"
_ = X.plot(cmap=None)

# %% tags=["requires-corn"]
X_ = X.detrend()
_ = X_.plot(cmap=None)
# %% [markdown]
# Let's plot the properties of the sample:

# %% tags=["requires-corn"]
Y = by_name["propvals"]
_ = Y.T.plot(cmap=None, legend=Y.x.labels)

# %% [markdown]
# Standardization of the values allows better visualization:

# %% tags=["requires-corn"]
Y_std = Y.autoscale(dim="y")
_ = Y_std.T.plot(cmap=None, legend=Y.x.labels)

# %% [markdown]
# ## Running PLSRegression
# First we select the first 57 samples (out of the 80 total) to train/calibrate the model and the remaining ones
# to evaluate the model, using moisture as the response. This fixed split
# reproduces the example; choose a validation design suited to future use in
# a calibration study. Keep experimental replicates together when they exist.
# Select model complexity using calibration data before held-out evaluation:

# %% tags=["requires-corn"]
X_train = X[:57]
X_test = X[57:]
y_train = Y[:57, "Moisture"]
y_test = Y[57:, "Moisture"]

# %% [markdown]
# Then we create a PLSRegression object with 5 components and fit the train datasets:

# %% tags=["requires-corn"]
pls = scp.PLSRegression(n_components=5)
_ = pls.fit(X_train, y_train)
pls.result

# %% [markdown]
# Grouped fitted outputs are also available from `pls.result`, for example
# `pls.result.x_loadings` and `pls.result.coef`.
#
# In this example we keep using the direct estimator surface, which remains
# supported in this release. In particular, `score()` stays an estimator method
# because it depends on the evaluation data. Let's for instance plot the
# $X$ loading matrix $L_X$ (the ``x_loadings`` output):

# %% tags=["requires-corn"]
_ = pls.x_loadings.plot()

# %% [markdown]
# Once fitted, the PLS model can be used to predict the property values of another dataset, for instance:

# %% tags=["requires-corn"]
y_test_hat = pls.predict(X_test)
y_test_hat

# %% tags=["requires-corn"]
_ = y_test_hat.T.plot(title="predicted moisture for $X_{test}$", marker="o")

# %% [markdown]
# We can generate a parity plot to compare the predicted and actual values, for
# both train set and test set.

# %% tags=["requires-corn"]
ax = pls.plot_parity(label="calibration")
_ = pls.plot_parity(
    y_test,
    y_test_hat,
    ax=ax,
    c="red",
    label="validation",
    clear=False,
)
_ = ax.legend(loc="lower right")

# %% [markdown]
# The goodness of fit (as expressed by R-squared) can also be obtained using the `score()` method. For the training dataset
# it is obtained by passing no arguments, while for validation datasets, $X$ and $Y$ must be
# passed.

# %% tags=["requires-corn"]
scp.Meta(calibration_r2=pls.score(), test_r2=pls.score(X_test, y_test))

# %% [markdown]
# Compare calibration and held-out R² with the parity plot. Points on the
# diagonal have matching measured and predicted values; systematic departures
# help identify a bias over the reference range. These scores describe this
# fixed split and do not establish independence of samples.
#
# The [short gallery example](../../gettingstarted/examples/gallery/auto_examples_analysis/b_crossdecomposition/plot_pls.rst)
# keeps the calibration, prediction and held-out parity view.
