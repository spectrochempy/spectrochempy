# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: title,-all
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
# # Denoising and spike removal
#
# Choose the operation from the feature you need to address. Smoothing,
# PCA reconstruction and spike correction are different operations; none
# guarantees preservation of weak or narrow chemical features.
#
# | Your goal | Start with | What to inspect |
# | --- | --- | --- |
# | Reduce local spectral noise | [Filtering and smoothing](smoothing.ipynb) | Peak height, width and derivative shape |
# | Reconstruct a spectral series | `denoise(ratio=...)` | Weak variation and reconstruction residuals |
# | Correct isolated outliers | `despike(return_mask=True)` | Changed samples and genuine narrow bands |
# | Compare adjacent acquisitions | `despike(method="neighbors", dim="y")` | Fast real transients and boundary samples |
#
# ## Denoising 2D spectra
#
# This Raman series contains noise and isolated spikes. Crop the inactive end
# of this acquisition and use SNIP to remove a background for this comparison.
# Background correction is a separate preparation choice, not a prerequisite
# for every denoising problem.

# %%
import spectrochempy as scp

dataset = scp.read("ramandata/labspec/serie190214-1.txt")
prepared = dataset[0.0:6500.0, 70.0:].snip()
prepared

# %% [markdown]
# `denoise()` fits PCA and reconstructs the 2D series. `ratio` is the requested
# percentage of explained variance (default 99.8%), not a percentage of noise
# removed. A lower value can discard weak chemical variation as well as noise.
# It is not a dedicated cosmic-ray detector.

# %%
reconstructed = prepared.denoise(ratio=90, dim="x")
reconstructed

# %%
_ = scp.plot_multiple(
    [prepared[0].squeeze(), reconstructed[0].squeeze()],
    labels=["Prepared measurement", "PCA reconstruction (90%)"],
    legend="best",
    method="pen",
    figsize=(7, 3),
)

# %% [markdown]
# The historical guide also compares a seven-point, second-order Savitzky–Golay
# filter with this reconstruction. Inspect spike broadening as well as noise;
# these settings are a comparison recipe, not a general recommendation.

# %%
smoothed = prepared.savgol(size=7, order=2)
_ = smoothed.plot(figsize=(7, 3), title="Savitzky–Golay, 7 points, order 2")

# %% [markdown]
# ### Retain the gallery's detrending comparison
#
# The historical gallery uses a different preparation: all acquisitions,
# a spectral crop starting at 60 cm⁻¹ and linear detrending. Keep that protocol
# separate from the SNIP recipe above. Its default, 95% and 90% reconstructions
# make the trade-off in retained variance visible.

# %%
gallery_prepared = dataset[:, 60.0:].detrend()
gallery_default = gallery_prepared.denoise(dim="x")
gallery_95 = gallery_prepared.denoise(ratio=95, dim="x")
gallery_90 = gallery_prepared.denoise(ratio=90, dim="x")
_ = scp.plot_multiple(
    [
        item[0].squeeze()
        for item in [gallery_prepared, gallery_default, gallery_95, gallery_90]
    ],
    labels=["Detrended", "Default 99.8%", "95%", "90%"],
    method="pen",
    legend="best",
    figsize=(7, 3),
)

# %% [markdown]
# Inspect residuals across the series too. A small residual alone does not
# demonstrate that the retained components represent only chemistry or that
# every spike was removed. Use the [PCA guide](../analysis/pca.ipynb) when you
# need to inspect components and explained variance directly.

# %%
residual = prepared - reconstructed
_ = residual.plot(figsize=(7, 3), title="Measurement minus PCA reconstruction")

# %% [markdown]
# ```{=rst}
# .. raw:: html
#
#    <span id="Removing-cosmic-rays-spike-from-Raman-spectra"></span>
#
# ```

# %% [markdown]
# ## Inspect spike corrections in Raman spectra
#
# ### Median filter
#
# A median filter is another local operation. Its window can alter genuine
# narrow bands. The example below compares one spectrum with a five-point
# median result; it is not an identification of cosmic rays.

# %%
spectrum = prepared[0].squeeze()
median_filter = scp.Filter(method="median", size=5)
median_result = median_filter.transform(spectrum, dim="x")
_ = scp.plot_multiple(
    [spectrum, median_result],
    labels=["Prepared measurement", "Median, 5 points"],
    method="pen",
    legend="best",
    figsize=(7, 3),
)

# %% [markdown]
# ### `despike` method
#
# Katsumoto is the default method, based on
# `katsumoto:2003`{.interpreted-text role="cite:t"}. Whitaker is based on
# `whitaker:2018`{.interpreted-text role="cite:t"}; this is distinct from
# Whittaker smoothing. `delta` is a method-dependent detection threshold,
# not a common calibrated probability. `size` controls the moving-average
# window for Katsumoto and the replacement neighbourhood for Whitaker.
# `neighbors` uses two immediate neighbours and does not use `size`.
#
# Always specify the dimension you intend to compare. For a single spectrum,
# use `dim="x"`. On a time series, `neighbors` along `dim="y"` compares adjacent
# acquisitions at each spectral position: see the
# [Raman acquisition-neighbour example](../../gettingstarted/examples/gallery/auto_examples_processing/raman/plot_raman_despike_neighbors.rst).
# It can mistake a genuine fast transient for a spike.

# %%
corrected, changed = spectrum.despike(
    method="katsumoto", dim="x", size=11, delta=5, return_mask=True
)
changed

# %%
_ = scp.plot_multiple(
    [spectrum, corrected],
    labels=["Prepared measurement", "Despiked"],
    method="pen",
    legend="best",
    figsize=(7, 3),
)

# %% [markdown]
# The original parameter comparison uses `size=21, delta=2` on this same
# spectrum. Retain it to inspect changes to genuine bands alongside the
# less aggressive settings above.

# %%
aggressive, aggressive_changes = spectrum.despike(
    method="katsumoto", dim="x", size=21, delta=2, return_mask=True
)
_ = scp.plot_multiple(
    [spectrum, corrected, aggressive],
    labels=["Prepared measurement", "Size 11, delta 5", "Size 21, delta 2"],
    method="pen",
    legend="best",
    figsize=(7, 3),
)
aggressive_changes

# %% [markdown]
# The median comparison also applies to the complete series. The following
# sequence retains the historical full-series despiking and subsequent 92%
# reconstruction, as well as the separate Whitaker comparison. Corrections
# along the spectral dimension do not use neighbouring acquisitions.

# %%
median_series = median_filter.transform(prepared, dim="x")
_ = median_series.plot(figsize=(7, 3), title="Median, full series")
despiked_series = prepared.despike(method="katsumoto", dim="x", size=11, delta=5)
_ = despiked_series.plot(figsize=(7, 3), title="Katsumoto, full series")
despiked_reconstruction = despiked_series.denoise(ratio=92, dim="x")
_ = despiked_reconstruction.plot(figsize=(7, 3), title="Despiked, then PCA 92%")
whitaker_series = prepared.despike(method="whitaker", dim="x", size=11, delta=5)
_ = whitaker_series.plot(figsize=(7, 3), title="Whitaker, full series")

# %% [markdown]
# `changed` is a boolean dataset on the original coordinates. It flags finite,
# unmasked values actually modified; it is not a list of confirmed cosmic rays.
# The input stays unchanged. Masked and non-finite samples are preserved, and
# no method reconstructs a masked gap. Katsumoto and Whitaker process valid
# runs separately; Katsumoto skips runs shorter than its window.
#
# ## Validate corrections against a controlled signal
#
# The following comparison keeps the signal and settings of the diagnostic
# gallery's controlled experiment. A Gaussian band has a standard deviation
# of two samples. Reuse the same seeded noise in a spike-free control and
# three cases with an injected positive spike. Positions are Raman shifts
# in cm⁻¹; intensities are dimensionless synthetic values.

# %%
x = scp.Coord.linspace(200, 1800, 81, units="cm^-1", title="Raman shift")
band = scp.gaussian(
    x, center=1000, height=4, sigma=40, axis_unit="cm^-1", signal_unit="dimensionless"
)
baseline = 10 + 0.003 * scp.arange(81, coordset=[x])
reference = band + baseline + scp.normal(scale=0.02, size=81, seed=42, coordset=[x])
methods = ("katsumoto", "whitaker", "neighbors")
cases = {"spike-free": None, "isolated": 1500.0, "near band": 1060.0, "on band": 1000.0}
region = slice(800.0, 1200.0)
reference_area = band[region].trapezoid()
results = {}
counts, outside_counts, biases, residual_spikes = [], [], [], []

# %% [markdown]
# Count changed samples and changes outside the injected position. The latter
# can include neighbouring samples changed by interpolation; it is a conservative
# modification diagnostic. In the spike-free control, every change is a false
# positive relative to the injected contamination.
#
# Band-area bias is relative to the noiseless band after subtracting the known
# baseline. Residual spike intensity is the absolute difference from the noisy,
# spike-free reference at the injected position. A threshold of six is only
# illustrative. These cases do not establish a universal ranking of methods.

# %%
for case, position in cases.items():
    observed = reference.copy()
    if position is not None:
        observed[position] += 20
    case_counts, case_outside, case_biases, case_residuals = [], [], [], []
    for method in methods:
        estimate, flags = observed.despike(
            method=method, dim="x", size=9, delta=6, return_mask=True
        )
        count = int(flags.sum())
        outside = count - int(flags[position].sum()) if position is not None else count
        area = (estimate - baseline)[region].trapezoid()
        bias = 100 * (float((area / reference_area).values) - 1)
        remaining = (
            float(abs((estimate - reference)[position].values))
            if position is not None
            else 0.0
        )
        case_counts.append(count)
        case_outside.append(outside)
        case_biases.append(bias)
        case_residuals.append(remaining)
        results[case, method] = observed, estimate, flags
    counts.append(case_counts)
    outside_counts.append(case_outside)
    biases.append(case_biases)
    residual_spikes.append(case_residuals)

# %% [markdown]
# Display each metric separately so that it retains its own meaning and units.
# The compact rich tables show the case labels, method labels and values
# directly. Expand Dataset details when you need the full metadata.

# %%
case_coord = scp.Coord(labels=list(cases), title="case")
method_coord = scp.Coord(labels=list(methods), title="method")
changed_counts = scp.NDDataset(
    counts,
    coordset=[case_coord, method_coord],
    name="Number of changed samples",
)
changed_counts

# %%
scp.NDDataset(
    outside_counts,
    coordset=[case_coord, method_coord],
    name="Changes outside the injected position",
)

# %%
scp.NDDataset(
    biases,
    coordset=[case_coord, method_coord],
    units="percent",
    name="Band-area bias relative to the noiseless band",
)

# %% [markdown]
# The residual-spike metric is not applicable to the spike-free control;
# that row is masked rather than interpreted as a measured zero residual.

# %%
residual_table = scp.NDDataset(
    residual_spikes,
    coordset=[case_coord, method_coord],
    name="Residual at the injected spike position",
)
residual_table[0] = scp.MASKED
residual_table

# %% [markdown]
# ### Inspect the band, not just the injected spike
#
# Plot the difficult near-band case with the spike-free reference. Successful
# removal of the spike does not guarantee preservation of the genuine band.

# %%
observed = results["near band", "katsumoto"][0]
_ = scp.plot_multiple(
    [reference, observed] + [results["near band", method][1] for method in methods],
    labels=["Spike-free reference", "Contaminated"] + list(methods),
    method="pen",
    xlim=(800, 1200),
    legend="best",
    figsize=(7, 4),
)

# %% [markdown]
# With these settings, Whitaker changes nine points in the spike-free control
# and biases band area by about −31%; neighbors changes the genuine band
# maximum and biases area by about −2%. Katsumoto leaves the control unchanged,
# but its nearby-spike area bias is about +6%.
#
# When the spike falls on the band maximum, Whitaker leaves its +20 contribution
# intact in this case. Katsumoto reduces the spike and part of the band
# (area bias about −34%). An unchanged value therefore does not prove that it
# is clean, either. These observations apply only to this signal and settings.
#
# Katsumoto uses circular averaging inside each valid run; Whitaker retains
# endpoint candidacy. Inspect boundaries as well as interior bands before
# applying a chosen setting to a full acquisition.
#
# Short examples: [PCA reconstruction](../../gettingstarted/examples/gallery/auto_examples_processing/denoising/plot_denoising.rst),
# [measured-spectrum despiking](../../gettingstarted/examples/gallery/auto_examples_processing/denoising/plot_despike.rst)
# and [controlled diagnostic](../../gettingstarted/examples/gallery/auto_examples_processing/denoising/plot_despike_diagnostics.rst).
