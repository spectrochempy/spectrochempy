"""
Compare complex peak profiles
=============================

Construct Gaussian, Lorentzian, Voigt and pseudo-Voigt profiles, then compare
absorption and dispersion directly. Each profile has unit absorption height
at the continuous center, before phase rotation.
"""

# %%
import spectrochempy as scp

x = scp.Coord.linspace(-5, 5, 401, units="Hz", title="Frequency")
options = {"center": 0, "height": 1, "axis_unit": "Hz", "signal_unit": "dimensionless"}
gaussian = scp.complex_gaussian(x, fwhm=2, **options)
lorentzian = scp.complex_lorentzian(x, fwhm=2, **options)
voigt = scp.complex_voigt(x, sigma=0.6, gamma=0.4, **options)
pseudovoigt = scp.complex_pseudovoigt(x, fwhm=2, gaussian_fraction=0.35, **options)

# %%
# Gaussian, Lorentzian and pseudo-Voigt share an absorption FWHM of 2 Hz.
# Voigt uses its separate Gaussian standard deviation and Lorentzian HWHM;
# these do not specify a total Voigt FWHM.

_ = scp.plot_multiple(
    [gaussian.real, lorentzian.real, voigt.real, pseudovoigt.real],
    labels=["Gaussian", "Lorentzian", "Voigt", "Pseudo-Voigt"],
    method="pen",
    legend=True,
    title="Compare real absorption",
)

# %%
# The default dispersion is negative above the center, independently of grid
# order. ``dispersion_sign=+1`` conjugates each response. The pseudo-Voigt's
# ``gaussian_fraction`` is an area fraction in both channels, even when its
# total intensity is supplied as a height. Area always describes the real
# absorption; the dispersive tail is not absolutely integrable.

_ = scp.plot_multiple(
    [gaussian.imag, lorentzian.imag, voigt.imag, pseudovoigt.imag],
    labels=["Gaussian", "Lorentzian", "Voigt", "Pseudo-Voigt"],
    method="pen",
    legend=True,
    title="Compare imaginary dispersion",
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
