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
# # Alignment of datasets
#
# Before combining spectra, decide whether to keep measured samples or estimate
# values on a new grid. `scp.align()` makes this choice explicit. Arithmetic
# does not automatically join datasets by dimension name or coordinate value.
# For a simple crop on an existing grid, use [slicing](slicing.ipynb) instead.
# For a short worked example, see [resampling a spectrum](../../gettingstarted/examples/gallery/auto_examples_processing/transformations/plot_align_coordinates.rst).
#
# | Your goal | Method | What happens to the values? |
# | --- | --- | --- |
# | Keep every measured position | `outer` | Missing positions are masked. |
# | Keep only shared measured positions | `inner` | Samples outside the intersection are dropped. |
# | Keep the first or last grid | `first`, `last` | Unmatched positions are masked. |
# | Estimate values on one grid | `interpolate` | Values are resampled; this changes the data. |
#
# ## Example
#
# These small synthetic spectra overlap at three wavenumbers. Their point
# spacing is identical, but their ranges differ. Inspect the coordinates in
# each rich dataset output before aligning them.

# %%
import spectrochempy as scp

first = scp.NDDataset(
    [0.1, 0.4, 1.0, 0.5, 0.2],
    coordset=[
        scp.Coord([1000, 1002, 1004, 1006, 1008], units="cm^-1", title="wavenumber")
    ],
    units="absorbance",
    title="absorbance",
    name="first spectrum",
)
second = scp.NDDataset(
    [0.8, 0.4, 0.2, 0.1, 0.05],
    coordset=[
        scp.Coord([1004, 1006, 1008, 1010, 1012], units="cm^-1", title="wavenumber")
    ],
    units="absorbance",
    title="absorbance",
    name="second spectrum",
)
first

# %%
second

# %% [markdown]
# ## Methods for alignments
#
# ### Keep all coordinates with `outer`
#
# `outer` is the default. It returns two datasets on the union of their grids.
# A missing measurement is masked, not filled with a measured zero. The inputs
# are copied by default. Inspect the returned coordinate order as well: spectral
# coordinates such as wavenumber can be ordered in the decreasing direction.

# %%
outer_first, outer_second = scp.align(first, second, dim="x", method="outer")
outer_first

# %%
outer_second

# %% [markdown]
# Adding the aligned spectra propagates the union of their masks: only the
# three shared measurements contribute valid values. An outer join does not
# turn addition into a sum over whichever spectrum is available.

# %%
summed = outer_first + outer_second
summed

# %%
_ = scp.plot_multiple(
    [outer_first, outer_second, summed],
    labels=["First", "Second", "Sum"],
    legend="best",
    method="pen",
    figsize=(7, 3),
)

# %% [markdown]
# ### `inner` method
#
# `inner` keeps just the three shared positions, without estimating new
# intensities. It is useful when discarding unmatched measurements is intended.
# An empty intersection raises an error.

# %%
inner_first, inner_second = scp.align(first, second, dim="x", method="inner")
inner_first + inner_second

# %% [markdown]
# ### `first` method
#
# Keep the first spectrum's five positions. The second spectrum has two masked
# positions at the start; its measurements above 1008 cm⁻¹ are discarded.

# %%
_, on_first = scp.align(first, second, dim="x", method="first")
on_first

# %% [markdown]
# ### `last` method
#
# Keep the last spectrum's five positions instead. Here the first spectrum
# lacks the last two measurements.

# %%
on_last, _ = scp.align(first, second, dim="x", method="last")
on_last

# %% [markdown]
# ### How coordinates are matched
#
# Alignment requires compatible coordinate titles and units. Compatible units
# are converted to the reference units. The joins use coordinate precision,
# not an adjustable proximity window: ordinary coordinates match at at least
# five significant digits. `outer`, `first` and `last` use full precision if an
# input coordinate disables rounding. See
# [align](../../reference/generated/spectrochempy.align.rst) for the exact contract.
#
# Two nearly offset grids can therefore share few or no measured positions.
# `inner` warns when it keeps a sparse or irregular intersection of otherwise
# regular grids. Check that warning rather than assuming an intersection is a
# resampled spectrum. Use interpolation when estimating intermediate values
# is scientifically appropriate.
#
# ## Interpolate onto a chosen grid
#
# This third spectrum samples the same region at odd wavenumbers. Matching
# coordinates cannot supply its intensity at the even wavenumbers of `first`.
# Linear interpolation estimates these values from neighbouring samples.

# %%
shifted = scp.NDDataset(
    [0.2, 0.7, 0.8, 0.3, 0.15, 0.08],
    coordset=[
        scp.Coord(
            [1001, 1003, 1005, 1007, 1009, 1011], units="cm^-1", title="wavenumber"
        )
    ],
    units="absorbance",
    title="absorbance",
    name="offset grid",
)
shifted

# %% [markdown]
# By default, `method="interpolate"` uses the first dataset's grid. Here, pass
# an explicit target inside the range shared by both inputs. `coord` is
# supported for alignment along a single dimension. `interpolate_sampling`
# only supports `"auto"`, which leaves the selected target grid unchanged.

# %%
target = scp.Coord([1002, 1004, 1006, 1008], units="cm^-1", title="wavenumber")
reference, resampled = scp.align(
    first,
    shifted,
    dim="x",
    method="interpolate",
    coord=target,
    interpolate_method="linear",
)
resampled

# %%
_ = scp.plot_multiple(
    [shifted, resampled],
    labels=["Measured", "Interpolated"],
    legend="best",
    method="pen",
    figsize=(7, 3),
)

# %% [markdown]
# To resample just one dataset, call its public `interpolate()` method. Use
# `method="pchip"` for piecewise cubic, shape-preserving interpolation; in
# `align()`, the corresponding option is `interpolate_method="pchip"`.
# Neither method adds spectral resolution or corrects a physical peak shift.
# Compare peak shapes and areas before using resampled data for quantification.

# %%
shifted.interpolate(dim="x", coord=target, method="pchip")

# %% [markdown]
# ### Masks and range limits
#
# Interpolated points depending on masked samples remain masked. Exact source
# positions retain their source mask. PCHIP can depend on more neighbouring
# samples than linear interpolation, so a masked region can affect a wider
# interval. This example masks one source sample before linear interpolation.

# %%
with_gap = shifted.copy()
with_gap[2] = scp.MASKED
with_gap.interpolate(dim="x", coord=target, method="linear")

# %% [markdown]
# `align(method="interpolate")` masks positions outside each source range.
# Direct `interpolate()` returns NaN outside the range by default; it also
# offers explicit fill and extrapolation options. Do not treat either a mask
# or a NaN as a measured zero. Restricting the target to a shared valid range
# avoids extrapolation, but does not remove gaps within that range.
#
# ## Alignment along several dimensions
#
# For a spectral series, align both acquisition and spectral coordinates with
# `dims=["y", "x"]`. These two crops come from the same experimental grid, so
# an inner join is sufficient; no interpolation is needed.

# %%
series = scp.omnic.read("irdata/nh4y-activation.spg")
series.y -= series.y[0]
series.y.title = "time"
early = series[:30, :4000]
late = series[10:55, 2000:]
early_common, late_common = scp.align(early, late, dims=["y", "x"], method="inner")
early_common

# %%
late_common

# %% [markdown]
# Both results now refer to the same measured points in both dimensions.
# Subtracting these particular crops gives zero because their shared region
# comes from the same source. In a real comparison, check acquisition conditions
# and intensity units as well as coordinates before interpreting a difference.

# %%
difference = early_common - late_common
difference

# %% [markdown]
# For additional options, see [align](../../reference/generated/spectrochempy.align.rst) and
# [interpolate](../../reference/generated/spectrochempy.interpolate.rst) in the API reference.
# Multidimensional interpolation is sequential along the requested axes,
# rather than a general scattered-data interpolation.
