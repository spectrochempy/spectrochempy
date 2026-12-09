"""
Several integration windows in one notebook table
=================================================

Define physical windows, call ``integrate_regions`` and display the result.
This example integrates two regions of a synthetic spectrum and reports their
areas, uncertainties and numerical status together.
"""

import spectrochempy as scp

spectrum = scp.NDDataset(
    [0, 1, 4, 1, 0, 2, 5, 2, 0],
    coordset=[scp.Coord([4, 3.5, 3, 2.5, 2, 1.5, 1, 0.5, 0], units="Hz")],
    units="V",
)
results = spectrum.integrate_regions(
    regions=[
        {
            "label": "Peak 1",
            "region_id": "first",
            "bounds": {"x": (0, 1.8)},
            "peak_position": 1 * scp.ur.Hz,
        },
        {
            "label": "Peak 2",
            "region_id": "second",
            "bounds": {"x": (2.2, 4)},
            "peak_position": 3 * scp.ur.Hz,
        },
    ],
    noise_std=0.1 * scp.ur.V,
)

# %%
# In a notebook, leaving ``results`` as the last expression displays the native
# table, with separate units for position and area. Bounds are always ordered
# low to high even though the coordinate axis here is descending.
results

# %%
# The individual results keep the same fields as ``integrate_region``.
# Iteration and indexing expose these results; ``rows`` or ``to_dict()`` expose
# detached dictionaries with unit-bearing bounds, values and optional positions.
first_integral = results[0]

# %%
# Display one row directly for a rich table. Its values remain accessible as
# dictionary fields, for example ``results.rows[0]["value"]``.
results.rows[0]

# %%
# Select a region by name to display it as the same rich notebook table.
# ``head(2)`` would show the first two regions; ``select("Peak 2")`` shows
# the region named "Peak 2". The original collection remains unchanged.
results.select("Peak 2")

# %%
# A masked sample needed for boundary interpolation makes an integral
# unavailable. Its row remains visible, including the numerical failure reason.
masked_spectrum = spectrum.copy()
masked_spectrum[0] = scp.MASKED
with_missing = masked_spectrum.integrate_regions(
    [
        {"label": "Available", "bounds": {"x": (0, 1.8)}},
        {"label": "Masked support", "bounds": {"x": (2.2, 4)}},
    ]
)
with_missing

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
