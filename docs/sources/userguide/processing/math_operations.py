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
# # Mathematical operations
#
# Work directly on `NDDataset` objects to retain coordinates, units and masks.
# This guide covers arithmetic, reductions, elementary functions and complex
# data, followed by a compact function reference.

# %%
import spectrochempy as scp

# %% [markdown]
# ## Arithmetic with units
#
# Start with a small distance series. Its coordinate records time in seconds;
# the data themselves are lengths in centimetres.

# %%
length = scp.NDDataset(
    [1.0, 2.0, 3.0, 4.0],
    coordset=[scp.Coord([0.0, 1.0, 2.0, 3.0], units="s", title="time")],
    units="cm",
    title="distance",
    name="distance",
)
length

# %% [markdown]
# Addition converts compatible units. These two operands describe the same
# values and coordinates, so their sum is twice the original distance.

# %%
length + length.to("m")

# %% [markdown]
# Multiplication, division and powers transform units with the calculation.
# The square has area units; taking its square root recovers length units.

# %%
area = length**2
area

# %%
area**0.5

# %%
1.0 / length

# %% [markdown]
# Adding incompatible physical quantities raises `DimensionalityError`.
# `force=True` is a separate, deliberate unit-reassignment operation, described
# in [Changing units](transformations.ipynb#Forced-unit-assignment); it does not
# make incompatible quantities physically additive.
#
# Dataset operands also need compatible dimensions and coordinates. Broadcasting
# a shape is not a replacement for aligning measurements to the same grid.
# See [Alignment](alignment.ipynb) when the coordinate grids differ.

# %% [markdown]
# ## Reductions along a named dimension
#
# Read an infrared series and mask the saturated region before computing its
# mean spectrum. `dim="y"` reduces over observations; `dim="x"` would reduce
# over spectral points within each observation.

# %%
series = scp.omnic.read("irdata/nh4y-activation.spg")
series[:, 1290.0:890.0] = scp.MASKED
mean_spectrum = series.mean(dim="y")
mean_spectrum

# %% [markdown]
# Subtracting the mean spectrum broadcasts it across observations. The
# coordinate and mask context stays attached to the resulting series.

# %%
centered = series - mean_spectrum
centered

# %%
_ = centered.plot(title="Series minus its mean spectrum")

# %% [markdown]
# Other reductions include `sum`, `min`, `max` and `std`. Choose `dim`
# explicitly when a multidimensional result could otherwise be ambiguous.

# %%
series.max(dim="x")

# %% [markdown]
# ## Masks and invalid values
#
# Unary arithmetic preserves explicit masks. For binary operations on datasets,
# the result combines the masks of the broadcast operands. A masked point is
# excluded from subsequent analysis; arithmetic does not repair its stored value.

# %%
first = length.copy()
first[1] = scp.MASKED
second = length.copy()
second[2] = scp.MASKED
combined = first + second
combined

# %% [markdown]
# New non-finite results are not automatically added to the mask. Domain errors
# may produce NaN, infinity or complex promotion, with the corresponding runtime
# warnings. Inspect such results rather than assuming they were excluded.
#
# NumPy's finiteness diagnostic is used explicitly below: the current SCP API
# does not expose a top-level `isfinite` helper. Its boolean result is useful
# for indexing, and is intentionally shown as an array.

# %%
import numpy as np

measurements = scp.NDDataset([1.0, float("nan"), float("inf")], name="measurements")
finite = np.isfinite(measurements)
finite

# %%
measurements[~finite] = scp.MASKED
measurements

# %% [markdown]
# ## Elementary functions
#
# Use the public `scp.exp`, `scp.log`, `scp.log10`, `scp.sin` and `scp.cos`
# aliases where available. Exponentials and logarithms require dimensionless
# inputs. Use physically meaningful ratios before applying them to measured
# quantities; the small values below are illustrative dimensionless inputs.

# %%
ratios = scp.NDDataset([0.1, 1.0, 10.0], units="dimensionless", name="ratios")
scp.log(ratios)

# %%
scp.exp(scp.log(ratios))

# %% [markdown]
# Trigonometric functions accept angle data. Declaring the angle unit makes the
# intended meaning clearer than applying a sine to arbitrary spectral amplitudes.

# %%
angles = scp.NDDataset([0.0, 30.0, 90.0], units="degree", title="angle")
scp.sin(angles)

# %% [markdown]
# ### NumPy interoperability
#
# Other NumPy universal functions (ufuncs) can operate directly on an NDDataset.
# There is no top-level `scp.sqrt` alias in this version. The power expression
# above uses the public SCP arithmetic API; NumPy's equivalent spelling below
# demonstrates interoperability while keeping the result as an NDDataset.

# %%
root = np.sqrt(area)
root

# %% [markdown]
# ## Complex NDDatasets
#
# Construct complex-valued data directly when real and imaginary values are
# already known. The output shows the actual complex dtype; `.real`, `.imag`
# and `abs()` give the corresponding real-valued views or magnitudes.

# %%
complex_signal = scp.NDDataset([1.0 + 2.0j, 2.0 + 0.5j, -1.0 + 0.0j])
complex_signal

# %%
complex_signal.real

# %%
complex_signal.imag

# %%
abs(complex_signal)

# %% [markdown]
# An explicitly complex input can represent a complex logarithm directly.

# %%
scp.log(complex_signal)

# %% [markdown]
# `set_complex()` serves a different purpose: it interprets adjacent stored
# real values as pairs. In this example the spectral length is halved. Use it
# only when the input values actually have this paired encoding, not simply
# because a measurement is described as complex.

# %%
paired_values = scp.arange(8).reshape((2, 4))
paired_values

# %%
packed = paired_values.set_complex()
packed

# %% [markdown]
# For NMR-specific multidimensional complex representations and processing,
# follow the [NMR plugin guides](../plugins/nmr.rst).

# %% [markdown]
# ## Function reference
#
# The groups below summarize common supported NumPy ufuncs. The SCP aliases
# listed above and ordinary operators cover many everyday operations; the
# remaining function names use NumPy's `np.<name>(dataset)` interface.
# This is an interoperability reference, not a recommendation to apply every
# operation to an experimental spectrum.
#
# | Group | Functions | Units and result |
# | --- | --- | --- |
# | Signs, magnitude and rounding | `negative`, `absolute`, `fabs`, `conj`, `rint`, `floor`, `ceil`, `trunc` | Preserve input units; use `absolute` rather than `fabs` for complex data. |
# | Powers and reciprocal | `sqrt`, `square`, `cbrt`, `reciprocal` | Transform units with the operation. For negative real values, a real cube root and a fractional complex power are different operations. |
# | Exponentials | `exp`, `exp2`, `expm1` | Require dimensionless inputs. |
# | Logarithms | `log`, `log2`, `log10`, `log1p` | Require dimensionless inputs; inspect the domain and any non-finite results. |
# | Trigonometry | `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan` | Respect angle and dimensionless-input requirements. |
# | Angle conversion | `deg2rad`, `rad2deg` | Declare the intended angle unit explicitly. |
# | Hyperbolic functions | `sinh`, `cosh`, `tanh`, `arcsinh`, `arccosh`, `arctanh` | Check dimensional and numerical domains. |
# | Array diagnostics | `sign`, `signbit`, `isfinite`, `isinf`, `isnan`, `logical_not` | These return NumPy arrays rather than the rich dataset representation. |
# | Binary arithmetic | `add`, `subtract`, `multiply`, `divide`, `true_divide`, `floor_divide` | Ordinary `+`, `-`, `*`, `/` and `//` provide the corresponding dataset arithmetic. |
#
# ```{=rst}
# .. raw:: html
#
#    <span id="Ufuncs-(Universal-Numpy&#x27;s-functions)"></span>
#    <span id="List-of-UFuncs-working-on-NDDataset:"></span>
#    <span id="Functions-affecting-magnitudes-of-the-number-but-keeping-units"></span>
#    <span id="Functions-affecting-magnitudes-of-the-number-but-also-units"></span>
#    <span id="Functions-that-require-no-units-or-dimensionless-units-for-inputs.-Returns-dimensionless-objects."></span>
#    <span id="Functions-that-return-numpy-arrays-(Work-only-for-NDDataset)"></span>
#    <span id="Trigonometric-functions.-Require-unitless-data-or-radian-units."></span>
#    <span id="Hyperbolic-functions"></span>
#    <span id="Unit-conversions"></span>
#    <span id="Binary-Ufuncs"></span>
#    <span id="Usage"></span>
#    <span id="Unary-functions"></span>
#    <span id="id1"></span>
#    <span id="negative"></span>
#    <span id="abs"></span>
#    <span id="absolute-(alias-of-abs)"></span>
#    <span id="fabs-(absolute-for-float-arrays)"></span>
#    <span id="rint"></span>
#    <span id="floor"></span>
#    <span id="ceil"></span>
#    <span id="trunc"></span>
#    <span id="id2"></span>
#    <span id="sqrt"></span>
#    <span id="square"></span>
#    <span id="cbrt"></span>
#    <span id="reciprocal"></span>
#    <span id="id3"></span>
#    <span id="exp"></span>
#    <span id="exp2"></span>
#    <span id="expm1"></span>
#    <span id="log"></span>
#    <span id="log2"></span>
#    <span id="log10"></span>
#    <span id="log1p"></span>
#    <span id="id4"></span>
#    <span id="sign"></span>
#    <span id="logical_not"></span>
#    <span id="isfinite"></span>
#    <span id="isinf"></span>
#    <span id="isnan"></span>
#    <span id="signbit"></span>
#    <span id="Trigonometric-functions.-Require-dimensionless/unitless-dataset-or-radians."></span>
#    <span id="sin"></span>
#    <span id="cos"></span>
#    <span id="tan"></span>
#    <span id="arcsin"></span>
#    <span id="arccos"></span>
#    <span id="arctan"></span>
#    <span id="Angle-units-conversion"></span>
#    <span id="rad2deg"></span>
#    <span id="deg2rad"></span>
#    <span id="id5"></span>
#    <span id="sinh"></span>
#    <span id="cosh"></span>
#    <span id="tanh"></span>
#    <span id="arcsinh"></span>
#    <span id="arccosh"></span>
#    <span id="arctanh"></span>
#    <span id="Binary-functions"></span>
#    <span id="Arithmetic"></span>
#    <span id="add"></span>
#    <span id="subtract"></span>
#    <span id="multiply"></span>
#    <span id="divide"></span>
#    <span id="floor_divide"></span>
# ```
