# ---
# jupyter:
#   jupytext:
#     cell_metadata_json: true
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
#   widgets:
#     application/vnd.jupyter.widget-state+json:
#       state: {}
#       version_major: 2
#       version_minor: 0
# ---

# %% [markdown]
# # Import/Export of JCAMP-DX files
#
# [JCAMP-DX](https://artefacts.ceda.ac.uk/formats/jcamp_dx/) is an open format
# used by several spectroscopies. Use `scp.jcamp.read()`
# to open infrared spectra and supported processed NMR spectra in 1D and 2D.
# The reader selects the workflow from the data type declared in the file. If that type
# is ambiguous, use `jcamp_kind="ir"` or `jcamp_kind="nmr"`.
#
# The IR reader supports AFFN and DIFDUP spectra on a regular grid, including
# linked series on a shared grid. Reading processed NMR spectra requires
# the [SpectroChemPy NMR plugin](https://www.spectrochempy.fr/projects/nmr/latest/getting_started/installation.html).
# For a supported real 2D spectrum stored in JCAMP-DX NTUPLES, install
# nmrglue-ng 1.3 or later and call `scp.jcamp.read("cosy.jdx")`. The reader
# returns a 2D dataset with the F1 and F2 axes from the file.
#
# The example below shows how to export and read back an infrared spectrum.
#

# %%
import spectrochempy as scp

X = scp.omnic.read("irdata/CO@Mo_Al2O3.SPG")
S0 = X[0]
S0

# %% [markdown]
# Export and read back a spectrum using the explicit JCAMP namespace. A temporary
# directory keeps this demonstration from overwriting files in your working
# directory. Use a persistent filename to exchange the file with another tool.

# %%
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    filename = scp.pathclean(directory) / "spectrum.jdx"
    _ = scp.jcamp.write(S0, filename, confirm=False)
    newS0 = scp.jcamp.read(filename)
newS0

# %% [markdown]
# Historical top-level aliases remain available for compatibility. The
# [saving and export guide](export.rst) compares this exchange format with
# native persistence and NetCDF.
#
# It is important to note here that the conversion to JCAMP-DX changes the last digits
# of absorbance and wavenumbers:

# %% [markdown]
# The writer preserves the numeric scale. The precision of the file format
# can change the last digits of the values. The writer does not silently
# convert wavelength to wavenumber or transmittance to absorbance. Current
# export support is limited to exact-scale JCAMP mappings:
#
# - x: `cm^-1`, `um`, `nm`, or no unit (`ARBITRARY UNITS`);
# - y: `absorbance`, `transmittance`, or no unit (`ARBITRARY UNITS`).
#
# Other merely convertible or named arbitrary units are rejected until you
# convert them explicitly before export.
#
# The comparison below expects finite values in the same units and pairs
# them by sample position. The wavenumber comparison measures differences
# in the coordinate values themselves. The helper ignores masks. The relative
# difference excludes points where either value is zero and reports `nan` if no
# other points are available. The absolute difference still includes those points.


# %%
from spectrochempy.utils.compare import difference

# %%
max_error, max_rel_error = difference(S0, newS0)
print(f"Max absolute difference in absorbance: {max_error:.3g}")
print(f"Max relative difference in absorbance: {max_rel_error:.3g}")

# %%
max_error, max_rel_error = difference(S0.x, newS0.x)
print(f"Max absolute difference in wavenumber: {max_error:.3g}")
print(f"Max relative difference in wavenumber: {max_rel_error:.3g}")

# %% [markdown]
# Compare these numerical differences with the precision required by your own
# workflow. Keep a native copy when coordinates, masks and complete metadata
# must remain available for later work.
