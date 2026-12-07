# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa
"""
Augmented MCR-ALS with fixed reference concentrations
=====================================================

Resolve twelve synthetic mixtures together with three reference samples,
whose known concentration rows are fixed by a ``ModelProfile`` constraint.
The :doc:`fixed-reference guide </userguide/analysis/mcr_fixed_references>`
explains the augmentation and compares the same fit without this constraint.
"""

# sphinx_gallery_thumbnail_number = 2

import spectrochempy as scp
from spectrochempy.analysis import constraints as ct

# %%
# Synthetic data
# --------------
# Three pure components are built from Gaussian bands.
x = scp.Coord.linspace(1000.0, 1800.0, 401, units="cm^-1", title="wavenumber")


def band(height, center, width):
    return scp.gaussian(
        x,
        height=height,
        center=center,
        sigma=width / 2.3548,
        axis_unit="cm^-1",
        signal_unit="dimensionless",
    )


pure = scp.stack(
    band(1.0, 1200.0, 80.0) + band(0.4, 1500.0, 60.0),
    band(0.8, 1350.0, 100.0),
    band(0.6, 1550.0, 70.0) + band(0.3, 1250.0, 50.0),
).to(None, force=True)

# %%
# Twelve mixtures of random composition and three reference samples, each
# containing a single component at a known concentration, are measured with
# some noise.
c_mix = 2.0 * scp.random((12, 3), seed=7)
c_ref = scp.diag([0.5, 1.0, 1.5])

X_mix = scp.dot(c_mix, pure) + 0.005 * scp.normal(size=(12, 401), seed=1)
X_mix.x = x
X_mix.title = "absorbance"
X_ref = scp.dot(c_ref, pure) + 0.005 * scp.normal(size=(3, 401), seed=2)
X_ref.x = x
X_ref.title = "absorbance"


# %%
# Constraints
# -----------
# These independent mixtures use explicit non-negative constraints and a
# fixed concentration block for the references.
def reference_concentrations(C):
    return c_ref


constraints = [
    ct.NonNegative("C"),
    ct.NonNegative("St"),
    ct.ModelProfile("C", model=reference_concentrations, blocks=[1]),
]

# %%
# Vertical augmentation
# ---------------------
# Fit both blocks, initialized with the measured reference spectra.
mcr = scp.MCRALS(constraints=constraints, max_iter=200)
_ = mcr.fit([X_mix, X_ref], X_ref)
mcr.result

# %%
mcr.C_blocks[1]

# %%
# Resolved concentrations of the mixtures against the true ones, all
# components together:
_ = scp.plot_parity(
    c_mix.reshape(-1),
    mcr.C_blocks[0].reshape(-1),
    label="mixture concentrations",
)

# %%
# Resolved pure spectra:
_ = mcr.St.plot()

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
