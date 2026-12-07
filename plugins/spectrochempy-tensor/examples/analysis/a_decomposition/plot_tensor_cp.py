# ruff: noqa: B018, D205, D400, D415
"""
Decompose a 3D dataset with CP/PARAFAC
======================================

Retain the rank-one sample/time/spectral tensor and reconstruct it with
``scp.tensor.CP``. The :doc:`Tensor walkthrough </userguide/plugins/tensor_workflow>`
explains the axes, factor interpretation and rank limitations.
"""

# %%
# Construct the labelled tensor
# ------------------------------
import spectrochempy as scp

samples = scp.Coord([1, 2, 3, 4], title="sample")
time = scp.Coord.linspace(0.0, 10.0, 16, title="time", units="s")
x = scp.Coord.linspace(1800.0, 1400.0, 101, title="wavenumber", units="cm^-1")
amplitudes = scp.NDDataset(samples.values, dims=["z"])
time_values = scp.NDDataset(time.values, dims=["y"])
band = scp.gaussian(
    x,
    height=1.0,
    center=1650.0,
    sigma=40.0 / 2.3548,
    axis_unit="cm^-1",
    signal_unit="dimensionless",
)
decay = 1.0 / (1.0 + time_values / (1.0 * scp.ur.s))
dataset = (
    amplitudes.reshape((4, 1, 1), dims=("z", "y", "x"))
    * decay.reshape((1, 16, 1), dims=("z", "y", "x"))
    * band.reshape((1, 1, 101), dims=("z", "y", "x"))
)
dataset.set_coordset(z=samples, y=time, x=x)
# Keep the numerical response untyped; coordinate units are retained.
dataset = dataset.to(None, force=True)
dataset.title = "absorbance"
dataset

# %%
# Fit the known rank
# --------------------
model = scp.tensor.CP(n_components=1)
_ = model.fit(dataset)
model.result

# %%
# Compare a reconstructed spectrum
# ---------------------------------
reconstructed = model.inverse_transform()
_ = scp.plot_multiple(
    datasets=[dataset[0, 0], reconstructed[0, 0]],
    labels=["Original", "Reconstructed"],
    legend="best",
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
