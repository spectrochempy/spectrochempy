"""
Absorption and dispersion of a complex Lorentzian
============================================================

Construct a continuous complex profile and inspect its two channels. Height
and FWHM describe the real absorption before any phase rotation.
"""

import spectrochempy as scp

x = scp.Coord.linspace(-100, 100, 401, units="Hz", title="Frequency")
profile = scp.complex_lorentzian(
    x,
    center=0,
    height=1,
    fwhm=18,
    axis_unit="Hz",
    signal_unit="dimensionless",
)
_ = scp.plot_multiple(
    [profile.real, profile.imag],
    labels=["Absorption", "Dispersion"],
    legend=True,
    title="Complex Lorentzian — unphased channels",
)

# %%
# The default dispersion is negative above the center. Set
# ``dispersion_sign=+1`` for the conjugate convention. Reversing the grid
# does not change the convention. The profile does not infer a Fourier or
# acquisition convention from the coordinate.
#
# The other sign conjugates the response, preserving the real absorption.
conjugate = scp.complex_lorentzian(
    x,
    center=0,
    height=1,
    fwhm=18,
    axis_unit="Hz",
    signal_unit="dimensionless",
    dispersion_sign=+1,
)
_ = scp.plot_multiple(
    [profile.imag, conjugate.imag],
    labels=["Dispersion sign −1", "Dispersion sign +1"],
    legend=True,
    title="Choose the dispersion convention explicitly",
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
