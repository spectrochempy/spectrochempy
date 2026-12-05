# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa
"""
PLS regression with a Pipeline
==============================

This example predicts corn moisture from NIR spectra using a SpectroChemPy
``Pipeline``. The pipeline learns preprocessing from the calibration spectra
only, then reuses the fitted preprocessing when evaluating test spectra.
Cross-validation and held-out evaluation keep predictions, residuals and
unit-bearing metrics together without reaching into the final PLS step.
"""

# sphinx_gallery_thumbnail_number = 2

# %%
# Import the packages
from os import getenv

import spectrochempy as scp

# %%
# Load the corn NIR dataset
# -------------------------
# The data is available from the Eigenvector archive:
try:
    ds_list = scp.read(
        getenv("SCPY_CORN_DATA", "https://www.eigenvector.com/data/Corn/corn.mat"),
        merge=False,
    )
except FileNotFoundError:
    if getenv("SCPY_CORN_DATA"):
        raise
    ds_list = None
    print(
        "Eigenvector corn dataset not reachable; skipping the remote Pipeline example."
    )
else:
    ds_list_names = [f"{i} : {ds.name}({ds.shape})" for i, ds in enumerate(ds_list)]
    print(ds_list_names)

# %%
if ds_list is not None:
    # Inspect the spectra and select moisture
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # The 5th dataset ``m5spec`` contains NIR spectra from 80 corn samples
    # recorded on the same instrument. The properties to predict are in the
    # ``propval`` dataset. The ``corn.mat`` archive does not record whether the
    # intensities are stored as reflectance or as ``log(1/R)`` absorbance, so
    # the series is labeled with the neutral title "NIR spectra":
    X = ds_list[4]
    X.title = "NIR spectra"
    X.x.title = "Wavelength"
    X.x.units = "nm"
    _ = X.plot(cmap=None, show=False)

    Y = ds_list[3]
    y = Y[:, "Moisture"]
    # The archive does not specify reference units. The moisture values are
    # taken as percentages, consistently with their range and the publication
    # workflow; predictions, residuals and error metrics retain that unit.
    y.title = "Moisture content"
    y.units = "%"

    # %%
    # Split calibration and test samples
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # Use regularly spaced samples after sorting by moisture so the test
    # set spans the concentration range instead of becoming a simple high-index
    # holdout. This deterministic split is used only for demonstration;
    # real validation splits should follow the experimental design. Equal
    # moisture values retain original file order through the stable SCP sort.
    # Both subsets are restored to original row order. This same-instrument
    # split establishes neither experimental independence nor performance on
    # other batches, populations or instruments.
    moisture_order = y.squeeze().argsort()
    test_indices = sorted(moisture_order[3::4].tolist())
    calibration_indices = [i for i in range(X.shape[0]) if i not in test_indices]

    X_cal = X[calibration_indices]
    y_cal = y[calibration_indices]
    X_test = X[test_indices]
    y_test = y[test_indices]

    # %%
    # Define preprocessing and PLS together
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # ``AutoscaleTransformer`` owns the centering/scaling step, so the internal
    # scaling of ``PLSRegression`` is disabled to keep responsibilities clear.
    pipeline = scp.Pipeline(
        [
            ("scale", scp.AutoscaleTransformer(dim="y")),
            ("pls", scp.PLSRegression(n_components=5, scale=False)),
        ]
    )
    # %%
    # Cross-validate the fixed pipeline
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # The five components are fixed before validation. Only the 60 calibration
    # observations enter CV. Every fold learns its own scaling statistics,
    # and OOF predictions return in the original calibration order.
    splitter = scp.KFold(n_splits=5, shuffle=True, random_state=7)
    cv_result = scp.cross_validate(
        pipeline, X_cal, y_cal, cv=splitter, metrics=("rmsecv", "r2")
    )
    rmsecv = cv_result.metric("rmsecv").values
    print(f"RMSECV: {rmsecv.magnitude.item():.3f} {rmsecv.units}")

    # %%
    # Fit the final model and evaluate the test set
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # Cross-validation leaves the supplied pipeline unfitted. Fit the final
    # model separately on all calibration rows. Evaluation applies a copy of
    # that fitted chain without refitting it, retaining target units,
    # coordinates, predictions, residuals and per-target metric validity.
    pipeline.fit(X_cal, y_cal)
    test_result = pipeline.evaluate(X_test, y_test)
    rmsep = test_result.metric("rmsep").values
    print(f"RMSEP: {rmsep.magnitude.item():.3f} {rmsep.units}")
    print(f"Test R2: {test_result.metric('r2').values.magnitude.item():.3f}")

    # %%
    # Compare OOF and test predictions
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # OOF errors and errors from the separately fitted final model answer
    # different questions. Neither establishes independence of this split.
    ax = scp.plot_parity(
        cv_result.observed,
        cv_result.oof_predictions,
        label="cross-validation (OOF)",
        s=22,
        facecolors="none",
        edgecolors="#7a8790",
        show=False,
    )
    _ = ax.set_title(
        f"Corn moisture prediction, RMSEP = {rmsep.magnitude.item():.3f} {rmsep.units}"
    )
    _ = scp.plot_parity(
        test_result.observed,
        test_result.predictions,
        ax=ax,
        s=28,
        marker="s",
        color="#1f5a7a",
        label="test",
        clear=False,
        show=False,
    )
    _ = ax.legend(loc="upper left")

    # %%
    # Template and fitted steps
    # ^^^^^^^^^^^^^^^^^^^^^^^^^
    # The public ``steps`` and ``named_steps`` are templates. The fitted scaler
    # used for test evaluation is a fitted clone.
    print(pipeline.named_steps["scale"] is pipeline.fitted_named_steps_["scale"])

    # %%
    # Updating a nested parameter
    # ^^^^^^^^^^^^^^^^^^^^^^^^^^^
    # Any effective ``set_params()`` call invalidates fitted state. Fit again
    # before predicting with the updated configuration.
    pipeline.set_params(pls__n_components=4)
    pipeline.fit(X_cal, y_cal)
    _ = pipeline.predict(X_test)

# %%
# Uncomment the following line to display all figures when running the script
# directly with Python.

# %%

# scp.show()
