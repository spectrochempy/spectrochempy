# ruff: noqa: D205, D400, D415, T201
"""
Project amplitudes while fitting a logarithmic parameter
========================================================

The callback supplies component shapes on a frequency-by-delay grid. NNLS
estimates their nonnegative coefficients at each residual evaluation while
TRF fits a recovery time in log coordinates. This reuses the existing SCP
simulator and projection engine, not a kinetic-mechanism adapter.
"""

import spectrochempy as scp


def components(template, tau):
    return {
        "decay": scp.simulate_peaks(
            template,
            [
                {
                    "height": 1.0,
                    "axes": {
                        "x": {"model": "gaussian", "center": 0.0, "width": 2.0},
                        "y": {"model": "exponential_decay", "parameters": {"tau": tau}},
                    },
                }
            ],
        ),
        "background": scp.ones(
            template.shape,
            coordset=template.coordset,
            units=template.units,
        ),
    }


frequency = scp.Coord.linspace(-5, 5, 41, units="Hz", rounding=False)
delay = scp.Coord([0, 0.2, 0.5, 1, 2, 4, 8, 16], units="s")
grid = scp.zeros((delay.size, frequency.size), coordset=[delay, frequency], units="V")
truth = components(grid, tau=3.0)
observed = 1.8 * truth["decay"] + 0.1 * truth["background"]
observed += scp.normal(scale=0.002, size=grid.shape, seed=42, units="V")
observed[2:4, 5:8] = scp.MASKED
fit = scp.Optimize(
    model=components,
    parameters={"tau": {"value": 1.0, "bounds": (0.01, 100), "unit": "s"}},
    linear_amplitudes=True,
    parameter_coordinates={
        "tau": {"coordinate_transform": "log", "log_reference": 1000 * scp.ur.ms},
    },
).fit(observed)
print("Nonlinear physical parameter:", fit.result.fitted_parameters)
print("Dimensionless component coefficients:", fit.result.amplitudes)
print("Uncertainty status:", fit.result.diagnostics["covariance_reason"])
print("Standard errors:", fit.result.stderr)
_ = scp.plot_multiple(
    [observed[0].squeeze(), fit.result.fitted[0].squeeze()],
    labels=["Observed", "Fitted"],
    legend="best",
    method="pen",
)
_ = fit.result.residuals.plot(method="lines", colorbar=True, title="Profiled residuals")

# %%
# The coefficients multiply component values whose peak height and background
# level were each one volt. Only tau has a solver coordinate. The retained
# Jacobian differentiates the profiled residual in physical seconds. No joint
# covariance, standard errors or confidence intervals are qualified here;
# projection does not make rank-deficient components identifiable.

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
