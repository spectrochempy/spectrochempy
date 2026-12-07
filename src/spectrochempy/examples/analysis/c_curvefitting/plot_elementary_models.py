# ruff: noqa: D205, D400, D415, T201
"""
Fit a polynomial background and a logistic transition
=======================================================

Compose a constant, an explicitly scaled polynomial and a logistic transition.
This example fits numerical wavenumber magnitudes. Model parameter units are
not inferred from the coordinate; complete typed declarations are a separate
explicit mode. Historical polynomial and sigmoid helpers keep their conventions.
"""

import spectrochempy as scp

x = scp.Coord.linspace(1000, 2000, 161, units="cm^-1")
grid = scp.linspace(1000, 2000, 161, coordset=[x])
z = (grid - 1500) / 500
observed = 0.3 - 0.15 * z + 0.04 * z**2
observed += 0.9 / (1 + scp.exp(-(grid - 1600) / 35))
observed += scp.normal(scale=0.002, size=observed.shape, seed=42, coordset=[x])
observed.title = "intensity"

model = (
    scp.ConstantModel(prefix="bg_", level=0.2)
    + scp.PolynomialModel(2, origin=1500, axis_scale=500, prefix="p_")
    + scp.SigmoidModel(prefix="s_", step=0.8, center=1580, width=50)
)
params = model.make_params(p_c0=scp.Parameter(0, vary=False), p_c1=0.1, p_c2=0.02)
params["bg_level"].set(min=0, max=1)
params["s_step"].set(min=0, max=2)
params["s_center"].set(min=1450, max=1750)
params["s_width"].set(min=5, max=150)

opt = scp.Optimize(model=model, params=params, bounds_mode="native").fit(observed)
print(opt.report())
print("Fixed origin:", opt.initial_params["p_origin"].value)
print("Fitted transition width:", opt.result.params["s_width"].value)
_ = opt.plot()

# %%
# The fixed c0 avoids duplicating the independent constant background.
# Script declarations feed the same canonical models. Degree, origin and scale
# remain fixed configuration; every coefficient and transition input is explicit.
script = """CONVENTIONS: continuous-1
MODEL: bg
shape: ConstantModel
    $ level: 0.2, 0, 1
MODEL: p
shape: PolynomialModel
    * degree: 2
    * origin: 1500
    * axis_scale: 500
    * c0: 0
    $ c1: 0.1
    $ c2: 0.02
MODEL: s
shape: SigmoidModel
    $ step: 0.8, 0, 2
    $ center: 1580, 1450, 1750
    $ width: 50, 5, 150
"""
scripted = scp.Optimize(script=script, bounds_mode="native").fit(observed)
print(scripted.script)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
