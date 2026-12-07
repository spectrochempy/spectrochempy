# ruff: noqa: D205, D400, D415
"""
Save and reload a native SpectroChemPy dataset
==============================================

Use the native SpectroChemPy format (``.scp``) to save an NDDataset with its
coordinates, units and metadata. Galactic SPC files use the ``.spc`` extension
and have a separate reader.
"""

import spectrochempy as scp

# %%
# Create a small spectrum with a calibrated wavenumber axis and a description.
x = scp.Coord.linspace(1800.0, 1400.0, 101, title="wavenumber", units="cm^-1")
spectrum = scp.gaussian(x, pos=1650.0, width=35.0, normalized=False)
spectrum.title = "absorbance"
spectrum.units = "absorbance"
spectrum.description = "Simulated infrared absorption band"

# %%
# Save and reload the dataset. The temporary directory is removed on exit.
from tempfile import TemporaryDirectory

with TemporaryDirectory() as directory:
    filename = spectrum.save_as(scp.pathclean(directory) / "spectrum.scp")
    restored = scp.NDDataset.load(filename)

_ = restored.plot()

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
