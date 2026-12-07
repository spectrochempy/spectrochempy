# ruff: noqa: D205, D400, D415, B018
"""
Raman modulation in the time and phase domains.
===============================================

Inspect one phase-resolved result from the Hoyer and Hess Raman experiment.
The :doc:`detailed experimental workflow </userguide/processing/modulation_raman>`
retains the original preparation, cycle-block, Fourier and nominal-stimulus
comparisons. The data are distributed under
`CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>`_ at
`Zenodo <https://doi.org/10.5281/zenodo.13929684>`_.
"""

import warnings

import spectrochempy as scp

# %%
# .. raw:: html
#
#    <details><summary>Read and prepare the experimental spectra</summary>

relative_path = "ramandata/hoyer_hess_2024/Fig_2-a-c_raw-data.txt"
filename = scp.preferences.datadir / relative_path
if not filename.is_file():
    _ = scp.read(relative_path, download_only=True)
lines = filename.read_text().splitlines()
table = scp.NDDataset(
    [line.split() for line in lines[1:] if line.strip()], dtype="float64"
)

raw = table[:, 1:]
raw.title = "Raman intensity"
raw.set_coordset(
    x=scp.Coord(lines[0].split(), dtype="float64", title="Raman shift", units="cm^-1"),
    y=scp.Coord(
        ((table[:, 0] - table[0, 0]) * 86400).squeeze(),
        title="acquisition time",
        units="s",
        rounding=False,
        sigdigits=15,
        linearize_below=0,
    ),
)
cleaned = raw.despike(method="neighbors", dim="y", delta=8)


# %%
# .. raw:: html
#
#    </details>

# %%
# Group the cycles using the original preparation
# ------------------------------------------------
n_times = 60
cycle_shape = (-1, n_times, cleaned.shape[-1])
# The detailed guide records the acquisition-time warning and its scope.
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Offsets differ between blocks on coordinate 'acquisition time'\.",
        category=UserWarning,
    )
    cycles = cleaned[n_times:].reshape(cycle_shape, coord_policy="split")
scale = cycles.mean(dim="z")[:, 450.0:470.0].max()
spectra = cycles / scale
spectra.title = "Relative Raman intensity"

average = spectra.mean(dim="z")
variations = average - average.mean(dim="y")
spectra

# %%
# Inspect the fundamental
# -------------------------
fundamental = scp.PSD(harmonic=1, integration_rule="riemann").transform(spectra)
fundamental.prs

# %%
_ = fundamental.prs.plot_contour(
    title="Fundamental (k=1)", cmap="RdBu_r", colorbar=True
)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
