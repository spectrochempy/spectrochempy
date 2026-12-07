# ruff: noqa: D205, D400, D415, T201
"""
Fit continuous profiles from an explicit versioned script
=========================================================

Use the same Gaussian kernels, parameter graph and results as Python models.
An unmarked COMMON script keeps its historical conventions. The continuous
script is numerical 1D; it does not infer a unit contract from the data.
"""

import spectrochempy as scp

x = scp.Coord.linspace(-5, 5, 121)
grid = scp.linspace(-5, 5, 121, coordset=[x])
observed = scp.gaussian(grid, center=-1, height=3, sigma=0.4)
observed += scp.gaussian(grid, center=1.3, height=1.5, sigma=0.4)
observed += 0.01 * grid + 0.1
observed += scp.normal(scale=0.001, size=observed.shape, seed=42, coordset=[x])

script = """CONVENTIONS: continuous-1
COMMON:
    $ shared_sigma: 0.45, 0.1, 1
MODEL: p1
shape: GaussianModel
    $ height: 2.5, 0, 10
    * center: -1
    > sigma: shared_sigma
MODEL: p2
shape: GaussianModel
    > height: p1_height / 2
    * center: 1.3
    > sigma: p1_sigma
MODEL: bg
shape: LinearModel
    * slope: 0.01
    $ intercept: 0.08, -0.5, 0.5
"""
opt = scp.Optimize(script=script, bounds_mode="native").fit(observed)
print(opt.report())
print("Initial height:", opt.initial_params["p1_height"].value)
print("Fitted area:", opt.result.params["p1_area"].value)
_ = opt.plot()

# %%
# The original text stays in initial_script. The adjusted script retains the
# version, bounds and links, with full-precision values for the free parameters.
# Export text explicitly; this does not save the dataset or solver options.
# A fitted value on a bound may be refused as a new initial value.
print("Initial text preserved:", opt.initial_script == script)
print(opt.script)
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    target = scp.pathclean(folder) / "definition.txt"
    _ = target.write_text(opt.script, encoding="utf-8")
    restored = scp.Optimize(
        script=target.read_text(encoding="utf-8"), bounds_mode="native", dry=True
    ).fit(observed)
    print("Reloaded height:", restored.result.params["p1_height"].value)

# %%

# sphinx_gallery_start_ignore
if __name__ == "__main__":
    scp.show()
# sphinx_gallery_end_ignore
