# ruff: noqa: D205, D400, D415, T201
"""
Fit Python functions with explicit units and physical references
================================================================

Choose the function's units, the parameters' declared and calculation units,
and physical references for the diagnostic. The same canonical Optimize
backend returns fitted magnitudes and uncertainty in the declared units.
"""

import spectrochempy as scp


def ramp(time, gain=2.0, offset=0.5):
    return gain * time + offset


time = scp.Coord.linspace(0, 2000, 129, units="ms", rounding=False)
elapsed = scp.linspace(0, 2, 129, units="s", coordset=[time])
observed = (elapsed * (2 * scp.ur.V / scp.ur.s) + 0.5 * scp.ur.V).to("mV")
observed += scp.sin(elapsed / (0.11 * scp.ur.s)) * (0.25 * scp.ur.mV)
observed[15:18] = scp.MASKED
observed.title = "voltage"

model = scp.Model(
    ramp,
    prefix="signal_",
    input_units={"time": "s", "gain": "V/s", "offset": "V"},
    output_unit="V",
)
params = model.make_params(
    signal_gain=scp.Parameter(
        1500,
        min=500,
        max=5000,
        unit="mV/s",
        backend_unit="V/s",
        diagnostic_reference=2 * scp.ur.V / scp.ur.s,
    ),
    signal_offset=scp.Parameter(
        400,
        min=0,
        max=1000,
        unit="mV",
        backend_unit="V",
        diagnostic_reference=0.5 * scp.ur.V,
    ),
)
fit = scp.Optimize(model=model, params=params, bounds_mode="native").fit(observed)
print(fit.report())
print("Free parameter order:", fit.result.parameter_names)
print("Declared units:", fit.result.parameter_units)
print("Initial gain:", fit.initial_params["signal_gain"].value)
print("Raw Jacobian coordinates:", fit.result.diagnostics["jacobian_coordinates"])
_ = fit.plot(show=False)

# %%
# Compose functions with different axis and output units. An auxiliary fixed
# voltage defines the background through an explicit dimensional link.


def trend(time, gain=2.0):
    return gain * time


def background(time, offset=500.0):
    return 0 * time + offset


composed = scp.Model(
    trend,
    prefix="signal_",
    input_units={"time": "s", "gain": "V/s"},
    output_unit="V",
) + scp.Model(
    background,
    prefix="bg_",
    input_units={"time": "ms", "offset": "mV"},
    output_unit="mV",
)
linked = composed.make_params(
    signal_gain=scp.Parameter(
        1500,
        min=500,
        max=5000,
        unit="mV/s",
        backend_unit="V/s",
        diagnostic_reference=2 * scp.ur.V / scp.ur.s,
        scale="log",
        log_reference=1 * scp.ur.V / scp.ur.s,
    ),
    bg_offset=scp.Parameter(0, unit="mV", backend_unit="mV", expr="floor"),
)
linked.add("floor", value=0.5, unit="V", backend_unit="V", vary=False)
second = scp.Optimize(model=composed, params=linked, bounds_mode="native").fit(observed)
print(second.report())
print("Linked background in mV:", second.result.fitted_parameters["bg_offset"])
print("Fixed auxiliary in V:", second.result.fitted_parameters["floor"])
print("Log-coordinate Jacobian:", second.result.diagnostics["jacobian_coordinates"])
_ = second.plot(show=False)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
