# ruff: noqa: B018, D205, D400, D415
"""
Show complex components and masks in 1D
=======================================

Use the public ``plot_pen`` helper to show complex components and a masked
interval. See the :doc:`plot-type guide </userguide/plotting/plot_types>`.
"""

import spectrochempy as scp

# %%
# Inspect the synthetic complex spectrum
# ----------------------------------------
x = scp.Coord.linspace(1800.0, 1400.0, 201, title="wavenumber", units="cm^-1")
real = scp.gaussian(
    x,
    center=1650,
    height=1,
    sigma=45 / 2.3548,
    axis_unit="cm^-1",
    signal_unit="dimensionless",
)
imaginary = scp.gaussian(
    x,
    center=1620,
    height=1,
    sigma=45 / 2.3548,
    axis_unit="cm^-1",
    signal_unit="dimensionless",
)
spectrum = real + 0.5j * imaginary
spectrum.title = "intensity"
spectrum

# %%
_ = spectrum.plot_pen(show_complex=True, xlim=(1730.0, 1550.0), figsize=(7, 3))

# %%
# Show a masked interval on a copy
# ---------------------------------
masked = spectrum.real.copy()
masked[1590.0:1550.0] = scp.MASKED
_ = masked.plot_pen(show_mask=True, figsize=(7, 3))

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
