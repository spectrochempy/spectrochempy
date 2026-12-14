"""
Compare spectral smoothers on noisy peaks
=========================================

Compare explicitly configured filters against a known synthetic reference.
The native table keeps each spectrum and its settings, reports units and
unavailable metrics, and does not choose a preferred smoother.
"""

import spectrochempy as scp
from spectrochempy.utils.optional import import_optional_dependency

axis = scp.Coord.linspace(1000, 1255.75, 1024, units="cm^-1")
reference = scp.gaussian(
    axis, center=1075, height=1, sigma=1.5, axis_unit="cm^-1", signal_unit="absorbance"
)
reference += scp.gaussian(
    axis, center=1160, height=0.65, sigma=3, axis_unit="cm^-1", signal_unit="absorbance"
)
reference.title = "absorbance"
filters = {
    "Butterworth": scp.Filter(method="butterworth", cutoff=0.18, order=3),
    "Savitzky-Golay": scp.Filter(method="savgol", size=17, order=3),
    "Whittaker": scp.Filter(method="whittaker", lamb=32, order=2),
    "Gaussian": scp.Filter(method="gaussian", sigma=2.0),
}

# %%
# Install the wavelets extra to include Symlet-4 soft thresholding.
if import_optional_dependency("pywt", errors="ignore") is not None:
    filters["Wavelet"] = scp.Filter(method="wavelet")

noise = scp.normal(
    size=reference.shape, seed=1852, units=reference.units, coordset=[axis]
)


def compare(noise_std):
    return scp.compare_smoothing(
        reference + noise_std * noise,
        filters,
        reference=reference,
        baseline_regions=[(1000, 1049.75), (1200.25, 1255.75)],
        edge_regions=[(1000, 1004.75), (1250.25, 1255.75)],
        peak_regions=[(1067.25, 1082.75), (1152.25, 1167.75)],
    )


# %%
# Compare the lower noise level
# ------------------------------
# Each metric compares with the reference. Peak errors are the largest absolute
# differences over the two explicit windows; widths use interpolated half-height
# crossings. All trials use the same noise realization and physical windows.
low_noise = compare(0.02)
low_noise

# %%
# Compare the higher noise level
# ------------------------------
high_noise = compare(0.06)
high_noise

# %%
# Select one method without recomputing it. Exact quantities, settings and
# availability codes remain in rows and to_dict(); trials keep the spectra.
high_noise.select("Gaussian")

# %%
# Plot the higher-noise spectra around the first peak.
comparison = scp.stack(reference, *[trial.spectrum for trial in high_noise])
comparison.y = scp.Coord(labels=["Reference", *[trial.label for trial in high_noise]])
comparison.title = reference.title
comparison = comparison[:, 1063.25:1086.75]
_ = comparison.plot(method="lines", legend=True)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
