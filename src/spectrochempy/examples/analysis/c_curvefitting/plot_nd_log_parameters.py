# ruff: noqa: D205, D400, D415, T201
"""
Fit a grid callback with logarithmic parameters
===============================================

Fit a synthetic frequency-by-delay matrix with an explicit logarithmic time
constant. The callback uses the existing separable simulator; this is a grid
fit, not a new kinetic-mechanism or multi-experiment adapter. The peak height
is in volts and the recovery time is in seconds. Spectral center and FWHM are
fixed; the limiting spectral height and recovery time are fitted together.
"""

import spectrochempy as scp


def recovery(template, height, tau):
    return scp.simulate_peaks(
        template,
        [
            {
                "height": height,
                "axes": {
                    "x": {"model": "gaussian", "center": 0.0, "width": 2.0},
                    "y": {"model": "saturation_recovery", "parameters": {"tau": tau}},
                },
            }
        ],
    )


frequency = scp.Coord.linspace(-5, 5, 41, units="Hz", rounding=False)
delay = scp.Coord([0, 0.2, 0.5, 1, 2, 4, 8, 16], units="s")
grid = scp.zeros((delay.size, frequency.size), coordset=[delay, frequency], units="V")
observed = recovery(grid, height=2.0, tau=3.0)
observed += scp.normal(scale=0.002, size=grid.shape, seed=42, units="V")
observed[2:4, 5:8] = scp.MASKED
fit = scp.Optimize(
    model=recovery,
    parameters={
        "height": {"value": 1.5, "bounds": (0.1, 4), "unit": "V"},
        "tau": {"value": 1.0, "bounds": (0.01, 100), "unit": "s", "scale": 2.0},
    },
    parameter_coordinates={
        "tau": {"coordinate_transform": "log", "log_reference": 1000 * scp.ur.ms},
    },
).fit(observed)
print(fit.result.fitted_parameters)
print(fit.result.parameter_names)
print(fit.result.stderr)
print(fit.result.parameters["parameter_coordinates"]["tau"])
print(fit.report())
_ = scp.plot_multiple(
    [observed[-1].squeeze(), fit.result.fitted[-1].squeeze()],
    labels=["Observed", "Fitted"],
    legend="best",
    method="pen",
)
_ = fit.result.residuals.plot(method="lines", colorbar=True, title="Residuals")

# %%
# The fitted values, Jacobian and uncertainty arrays remain physical. The
# reference above converts to 1 second; ``scale=2`` remains the physical
# inference scale and is not reused as the dimensionless log conditioning.
# Without an explicit normalization_scale, log conditioning is 1. Solver
# success does not by itself prove physical stationarity or identifiability.

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
