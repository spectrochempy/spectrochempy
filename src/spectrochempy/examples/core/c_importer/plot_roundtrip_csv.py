# ruff: noqa: B018, D205, D400, D415
"""
Exchange a spectrum with Excel using CSV
========================================

Export one spectrum and read it back with its coordinate and signal units. See the
:doc:`saving and export guide </userguide/importexport/export>` for format
choices, metadata limits and spreadsheet settings.
"""

import spectrochempy as scp

# %%
# Create a spectrum with one coordinate and one value per row in the CSV file.
x = scp.Coord.linspace(1800.0, 1400.0, 101, title="wavenumber", units="cm^-1")
spectrum = scp.gaussian(
    x,
    center=1650.0,
    height=1.0,
    fwhm=35.0,
    axis_unit="cm^-1",
    signal_unit="absorbance",
)
spectrum.title = "absorbance"
spectrum.units = "absorbance"

# %%
# Use an explicit delimiter for both export and import.
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    filename = scp.pathclean(directory) / "spectrum.csv"
    _ = scp.csv.write(spectrum, filename, delimiter=",")
    restored = scp.csv.read(filename, csv_delimiter=",")

# %%
# Inspect the restored dataset. Keep the SpectroChemPy header when editing a
# CSV in a spreadsheet; a generic numeric CSV does not declare titles or units.
restored

# %%
# Plot the spectrum without displaying the returned axes object.
_ = restored.plot()

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
