# ruff: noqa: B018, D205, D400, D415, T201
"""
Fit native profiles with explicit centers and logarithmic widths
======================================================================

Fit a frequency-by-delay recovery grid with native Gaussian and recovery
profiles. The center remains linear with an explicit origin; width and recovery
time use logarithmic coordinates. Height is the limiting spectral peak height
in volts, width is FWHM in hertz, and time is in seconds.
See the :doc:`ND parameter guide </userguide/analysis/nd_log_parameters>`
for the coordinate contract and supported fitting routes.
"""

# %%
# Prepare a recovery series
# --------------------------
import spectrochempy as scp

frequency = scp.Coord.linspace(-5, 5, 41, units="Hz", rounding=False)
delay = scp.Coord([0, 0.2, 0.5, 1, 2, 4, 8, 16], units="s")
grid = scp.zeros((delay.size, frequency.size), coordset=[delay, frequency], units="V")
observed = scp.simulate_peaks(
    grid,
    [
        {
            "height": 2,
            "axes": {
                "x": {"model": "gaussian", "center": 0.4, "width": 2},
                "y": {"model": "saturation_recovery", "parameters": {"tau": 3}},
            },
        }
    ],
)
observed += scp.normal(scale=0.002, size=grid.shape, seed=42, units="V")
observed[2:4, 5:8] = scp.MASKED
# %%
# Fit the center, width and recovery time
# ---------------------------------------
fit = scp.Optimize(
    peaks=[
        {
            "height": {"value": 1.5, "bounds": (0.1, 4)},
            "axes": {
                "x": {
                    "model": "gaussian",
                    "parameters": {
                        "center": {"shared": "position"},
                        "width": {"shared": "linewidth"},
                    },
                },
                "y": {
                    "model": "saturation_recovery",
                    "parameters": {
                        "tau": {"shared": "tau"},
                    },
                },
            },
        }
    ],
    shared_parameters={
        "position": {"value": 0, "bounds": (-2, 2), "unit": "Hz"},
        "linewidth": {"value": 1.5, "bounds": (0.1, 5), "unit": "Hz"},
        "tau": {"value": 1, "bounds": (0.01, 100), "unit": "s"},
    },
    parameter_coordinates={
        "shared_parameters['position']": {"origin": 0 * scp.ur.Hz},
        "shared_parameters['linewidth']": {
            "coordinate_transform": "log",
            "log_reference": 1 * scp.ur.Hz,
        },
        "shared_parameters['tau']": {
            "coordinate_transform": "log",
            "log_reference": 1000 * scp.ur.ms,
        },
    },
).fit(observed)
# %%
# Inspect the resolved peaks
# --------------------------
# Display the resolved values without the full fit report. Native values use
# the dataset units (V) and each coordinate's units (Hz and s).
result = fit.result
result.peaks  # noqa: B018

# %%
# Compare the fitted spectrum and residuals
# -----------------------------------------
_ = scp.plot_multiple(
    [observed[-1].squeeze(), fit.result.fitted[-1].squeeze()],
    labels=["Observed", "Fitted"],
    legend="best",
    method="pen",
)
_ = fit.result.residuals.plot(method="lines", colorbar=True, title="Residuals")

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
