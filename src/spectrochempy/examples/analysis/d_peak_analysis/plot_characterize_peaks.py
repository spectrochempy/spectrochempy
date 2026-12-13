"""
Inspect peak widths in a native result table
=============================================

Measure apparent full widths at half maximum from sampled peaks and inspect
the results directly. The table keeps units and reports unavailable widths;
it does not fit overlapping contributions or establish that a peak is isolated.
"""

import spectrochempy as scp

# %%
# Measure two sampled peaks
# --------------------------
x = scp.Coord.linspace(-4, 4, 129, units="Hz")
grid = scp.linspace(-4, 4, 129, coordset=[x])
spectrum = scp.gaussian(
    grid, center=-1, height=3, sigma=0.4, axis_unit="Hz", signal_unit="V"
)
spectrum += scp.gaussian(
    grid, center=1.5, height=2, sigma=0.3, axis_unit="Hz", signal_unit="V"
)
peaks = spectrum.find_peaks(height=0.2, use_coord=False, as_result=True)
measurements = spectrum.characterize_peaks_1d(peaks.sample_index)
measurements

# %%
# Inspect one peak with the same units and width availability.
measurements.rows[0]

# %%
# The Python records retain their full precision and status codes. Displaying
# the result does not change those records or the spectrum.
_ = spectrum.plot()

# %%
# Keep a peak whose width is unavailable
# --------------------------------------
# A masked sample on one flank prevents the required half-height crossing.
# The row remains visible and explains why its width could not be calculated.
masked = spectrum.copy()
masked[int(peaks.sample_index[0]) - 1] = scp.MASKED
with_missing = masked.characterize_peaks_1d(peaks.sample_index)
with_missing

# %%
with_missing.rows[0]

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
