# ruff: noqa: B018, D205, D400, D415, T201
"""
Compose Python models with an explicitly shared width
=====================================================

Fit two Gaussian components and an additive linear background. Gaussian
height and area are continuous physical quantities, independent of sampling.
The DSL remains available for the same canonical fitting infrastructure.
"""

import spectrochempy as scp

x = scp.Coord.linspace(1560, 1680, 481, units="cm^-1")
grid = scp.linspace(1560, 1680, 481, coordset=[x])
observed = scp.gaussian(
    x,
    center=1600,
    height=3,
    fwhm=10,
    axis_unit="cm^-1",
    signal_unit="dimensionless",
)
observed += scp.gaussian(
    x,
    center=1630,
    height=2,
    fwhm=10,
    axis_unit="cm^-1",
    signal_unit="dimensionless",
)
observed += 0.00003 * grid - 0.04
observed += scp.normal(scale=0.002, size=observed.shape, seed=42, coordset=[x])
observed.title = "intensity"

model = (
    scp.GaussianModel(prefix="p1_", height=2.5, center=1600, fwhm=12)
    + scp.GaussianModel(prefix="p2_", area=18, center=1630, sigma=5)
    + scp.LinearModel(prefix="bg_")
)
params = model.make_params()
params["p1_fwhm"].set(min=1, max=30)
params["p2_sigma"].set(expr="p1_sigma")
params["p1_center"].set(vary=False)
params["p2_center"].set(vary=False)
params["p1_height"].set(min=0, max=10)
params["p2_area"].set(min=0, max=100)

opt = scp.Optimize(model=model, params=params, bounds_mode="native").fit(observed)
result = opt.result
result

# %%
# The notebook summary separates solver success from physical stationarity.
# Its parameter table uses the same named values, units and uncertainty statuses
# as the result properties. Detailed diagnostics and correlations are collapsible.

print("Initial FWHM:", opt.initial_params["p1_fwhm"].value)
width = result.params["p2_sigma"]
print("Linked sigma:", width.value, "+/-", width.stderr)
print("Availability:", width.uncertainty_status, width.source_reason)
print("Local first-order linked error; confidence intervals remain free-only.")
_ = opt.plot()

# %%
# A personal function uses the same configuration and result objects.


def decay(t, amplitude, rate=0.5, offset=0.0):
    return amplitude * scp.exp(-rate * t) + offset


time = scp.Coord.linspace(0, 5, 101)
signal = scp.NDDataset(decay(time.data, 2, 0.8, 0.1), coordset=[time])
personal = scp.Model(decay, prefix="custom_")
initial = personal.make_params(custom_amplitude=1, custom_offset=0.1)
initial["custom_rate"].set(min=0.001, max=5)
initial["custom_offset"].set(vary=False)
fit = scp.Optimize(model=personal, params=initial, method="least_squares").fit(signal)
fit.result

# %%
# A plain-text report remains available for terminal sessions and log files.

print(fit.report())
_ = fit.plot()

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
