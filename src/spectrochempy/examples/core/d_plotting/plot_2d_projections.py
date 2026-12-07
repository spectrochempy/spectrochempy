# ruff: noqa: B018, D205, D400, D415
"""
Add projections to a 2D contour plot
====================================

Use the public ``plot_contour`` helper with marginal curves. See the
:doc:`plot-type guide </userguide/plotting/plot_types>` for reducer choices
and the distinction between pointwise sums and integration.
"""

import spectrochempy as scp

# %%
# Inspect the separable synthetic peak
# -------------------------------------
x = scp.Coord.linspace(0.0, 10.0, 101, title="direct dimension", units="ppm")
y = scp.Coord.linspace(0.0, 10.0, 81, title="indirect dimension", units="ppm")
direct = scp.gaussian(
    x,
    center=6,
    height=1,
    sigma=1.5 / 2.3548,
    axis_unit="ppm",
    signal_unit="dimensionless",
)
indirect = scp.gaussian(
    y,
    center=4,
    height=1,
    sigma=2 / 2.3548,
    axis_unit="ppm",
    signal_unit="dimensionless",
)
spectrum = scp.dot(indirect.reshape((81, 1)), direct.reshape((1, 101)))
spectrum.set_coordset(y=y, x=x)
spectrum

# %%
# Each marginal sums intensities along the other dimension.
_ = spectrum.plot_contour(
    projections=True,
    projection_reducer="sum",
    figsize=(7, 4),
)

# %%
# Retain x and show the maximum along y at each x value.
_ = spectrum.plot_contour(
    projections="x",
    projection_reducer="max",
    figsize=(7, 4),
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
