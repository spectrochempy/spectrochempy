# ruff: noqa
"""
Reading Renishaw WiRE files
===========================
This example shows how to read a Renishaw WiRE files (``.wdf`` format).

Files: ``ramandata/wire/*.wdf``.
Source: `py-wdf-reader <https://github.com/alchem0x2A/py-wdf-reader>`_
(MIT licence).

Adapted from the `py-wdf-reader examples
<https://github.com/alchem0x2A/py-wdf-reader/tree/master/examples>`_.
"""

# %%
# Import the package
import spectrochempy as scp

# %%
# Read a single spectrum
# ----------------------
dataset = scp.wire.read("ramandata/wire/sp.wdf")
_ = dataset.plot()

# %%
# Read a depth series
# --------------------
dataset = scp.wire.read("ramandata/wire/depth.wdf")
_ = dataset.plot(method="image")

# %%
# Handle diverging colormaps
# ~~~~~~~~~~~~~~~~~~~~~~~~~~
# A diverging colormap is triggered when negative values are present.
# Enforce a sequential colormap explicitly:
_ = dataset.plot_image(cmap="cividis")

# %%
# Alternatively, adjust ``diverging_margin`` to keep the default colormap:
_ = dataset.plot(method="image", diverging_margin=0.1)

# %%
# Filter blank spectra
# --------------------
dataset = dataset[dataset.data.mean(axis=1) > 0]
_ = dataset.plot_image()

# %%
# Read line scan and grid scan data
# ----------------------------------
# Line scan from a StreamLine HR measurement:
dataset = scp.read("ramandata/wire/line.wdf")
_ = dataset.plot_image()

# %%
# Grid scan data:
# This sample mapping does not store an explicit map-area type. SpectroChemPy
# therefore warns and assumes the usual XY column-major scan order.
dataset = scp.wire.read("ramandata/wire/mapping.wdf")
_ = dataset.sum(dim=2).plot_image(equal_aspect=True)
_ = dataset[..., 1529.0].plot_image(equal_aspect=True)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
