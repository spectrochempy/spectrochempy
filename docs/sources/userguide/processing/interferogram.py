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
#     display_name: Python 3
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
#     version: 3.9.1
#   widgets:
#     application/vnd.jupyter.widget-state+json:
#       state: {}
#       version_major: 2
#       version_minor: 0
# ---

# %% [markdown]
# # FTIR interferogram processing
#
# Convert a real FTIR interferogram to a single-beam intensity spectrum.
# This is different from transforming a complex NMR FID: use the
# [NMR plugin guide](../plugins/nmr.rst) for NMR acquisition and processing.
#
# | Step | Purpose | Check before continuing |
# | --- | --- | --- |
# | Read the interferogram | Recover samples and instrument metadata | Interferogram marker, laser calibration and sampling |
# | Remove the DC offset | Subtract an estimate from the tail | The tail should represent the offset, not a remaining signal |
# | Apply a window, if needed | Change the truncation behaviour | Broader peaks and changed amplitudes are possible |
# | Zero-fill and transform | Sample the Fourier spectrum on a finer grid | Zero filling does not add measured resolution |
#
# A short version is available in the
# [FTIR gallery example](../../gettingstarted/examples/gallery/auto_examples_processing/ftir/plot_ftir.rst).
#
# ## Inspect the interferogram
#
# The OMNIC reader retains instrument metadata. Displaying the dataset uses
# its rich representation: expand the data, coordinate and metadata sections
# to inspect the sample count and calibration.

# %%
import spectrochempy as scp

interferogram = scp.omnic.read("irdata/interferogram/interfero.SPA")
interferogram

# %% [markdown]
# The initial plot shows sample positions. Zoom around the central burst,
# near sample 64 in this file. The FTIR transform locates the zero optical path
# difference (ZPD) from the largest absolute signal in each trace.

# %%
_ = interferogram.plot(xlim=(0, 128), figsize=(7, 3))

# %% [markdown]
# ## Check the optical path calibration
#
# Setting `show_datapoints=False` exposes the calibrated optical path
# difference coordinate instead of sample numbers. The laser wavenumber and
# sampling factor determine its spacing; the ZPD determines its origin.
# The reader has already supplied these values for this file.

# %%
interferogram.x.show_datapoints = False
interferogram.x

# %%
interferogram.meta

# %% [markdown]
# If calibration is missing, recover the laser value and sampling convention
# from the instrument or acquisition file. The public
# `Coord.set_laser_frequency()` setter accepts the laser wavenumber and
# `sample_spacing` factor. It reconstructs the coordinate, so also check the
# ZPD origin after calibration. Do not reapply a guessed default to an already
# calibrated file. This example keeps the coordinate supplied by the reader.

# %% [markdown]
# Dataset and coordinate copies retain the calibration metadata, the stored
# ZPD index and the optical-path or time-axis mode. Reapplying the same
# explicit laser value to an unmodified copy reconstructs the same coordinate
# grid, within floating-point precision. Here the laser value comes from the
# reader; the operation demonstrates copy behaviour without changing the
# measured interferogram or its calibration.

# %%
calibrated_copy = interferogram.copy()
calibrated_copy.x.set_laser_frequency(interferogram.x.laser_frequency.copy())
calibrated_copy.x

# %% [markdown]
# An explicitly different laser frequency changes the coordinate spacing using
# the retained native sampling factor. In optical-path mode, zero remains at
# the stored ZPD index; copying does not locate a new central burst. Check the
# calibration against the acquisition before making such a change.

# %% [markdown]
# ## Correct the offset and transform
#
# `dc(len=0.25)` estimates a constant from the final quarter of the selected
# dimension and subtracts it. Inspect the tail before choosing this fraction.
# It is not a frequency-domain baseline correction. These operations return
# new datasets by default, leaving the measured interferogram available.

# %%
corrected = interferogram.dc(dim="x", len=0.25)
corrected

# %% [markdown]
# Double the number of input points with zero filling, then transform along
# `x`. The denser output grid interpolates the Fourier representation; it
# does not improve the resolution set by the measured optical path range.
# The core FTIR path performs a Mertz phase correction and returns a real
# intensity spectrum. It does not convert it to absorbance: that requires
# an appropriate background/reference measurement.

# %% [markdown]
# Pass the zero-filled input length directly to `fft(size=...)`. This public
# path pads the interferogram internally before transforming it.

# %%
transform_size = 2 * corrected.size
spectrum = corrected.fft(dim="x", size=transform_size)
spectrum

# %% [markdown]
# To inspect the padded interferogram before transforming, use `zf()` and
# `fft()` separately. Zero filling exposes a time coordinate for this input;
# the FTIR transform returns a finite, descending wavenumber coordinate,
# including the zero-wavenumber (DC) bin. That bin is retained without a
# division-by-zero warning.

# %%
padded = corrected.zf(dim="x", size=transform_size)
padded_spectrum = padded.fft(dim="x")
padded_spectrum

# %% [markdown]
# Select the nonzero wavenumber range of interest before plotting. The FFT
# also contains a zero-wavenumber bin, outside this spectral window.

# %%
spectral_region = spectrum[..., 4000.0:400.0]
_ = spectral_region.plot(figsize=(7, 3))

# %% [markdown]
# ## Compare an apodization window
#
# A Hamming (Happ–Genzel) window changes the truncation of the interferogram.
# Compare it with the unwindowed transform on the same zero-filled grid.
# Apodization can reduce truncation artefacts at the cost of broader features
# and changed amplitudes; it does not selectively remove water bands.

# %%
windowed = corrected.hamming(dim="x")
windowed_spectrum = windowed.fft(dim="x", size=transform_size)
windowed_region = windowed_spectrum[..., 4000.0:400.0]
windowed_region

# %%
_ = scp.plot_multiple(
    [spectral_region, windowed_region],
    labels=["No Hamming window", "Hamming window"],
    legend="best",
    method="pen",
    figsize=(7, 3),
)

# %% [markdown]
# ## Comparison with the OMNIC processing.
#
# The companion file contains the instrument-software spectrum. Plot it with
# the two transforms for a visual comparison. The offsets below are only for
# readability; the datasets used in the processing above are unchanged.
# This comparison alone does not establish quantitative equivalence: check
# phase, apodization, normalization and background handling for your workflow.

# %%
omnic = scp.omnic.read("irdata/interferogram/spectre.SPA")
omnic

# %%
_ = scp.plot_multiple(
    [omnic[..., 4000.0:400.0], spectral_region + 0.4, windowed_region + 0.2],
    labels=["OMNIC", "No Hamming (+0.4)", "Hamming (+0.2)"],
    legend="best",
    method="pen",
    figsize=(7, 4),
)

# %% [markdown]
# See [apodization](apodization.rst), [time-domain offset correction](td_baseline.rst)
# and [Fourier transformation](fourier.rst) for the corresponding public APIs.
