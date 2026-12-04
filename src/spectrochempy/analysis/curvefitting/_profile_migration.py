"""
Private numerical Gauss/Lorentz migration drafts, never automatic dispatch.

The original independent variables, bounds and qualified M1 expression semantics
are retained. Continuous area/width quantities are owned canonical expressions.
The grid must be the actual stored coordinate magnitudes evaluated by Optimize,
including any prior coordinate representation changes. Every kernel call checks
this full evaluation grid and explicit pointwise
absolute/relative tolerances against the historical kernel, including solver and
diagnostic probes. Initial agreement is not a proof over a whole feasible domain.
Changing a returned configuration defines another problem; the per-call guard
still applies. Units, sampled-height mode, automatic options, other profiles and
serialization/dialect migration remain outside this private increment.
"""

import ast
import math
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _vector
from spectrochempy.analysis.curvefitting._computed_model import (
    _with_computed_quantities,
)
from spectrochempy.analysis.curvefitting._continuous_profiles import _ContinuousPeak
from spectrochempy.analysis.curvefitting._continuous_profiles import (
    _validate_profile_width,
)
from spectrochempy.analysis.curvefitting._models import gaussianmodel
from spectrochempy.analysis.curvefitting._models import lorentzianmodel
from spectrochempy.analysis.curvefitting._parameter_plan import _compile_parameter_plan
from spectrochempy.analysis.curvefitting.model import Model
from spectrochempy.analysis.curvefitting.model import Parameter
from spectrochempy.analysis.curvefitting.model import Parameters
from spectrochempy.analysis.curvefitting.model import _prepare_public_model

_GAUSSIAN_SCALE = 2.3548
_FWHM_PER_SIGMA = math.sqrt(8 * math.log(2))


@dataclass(frozen=True)
class _MigrationKernel:
    family: str
    grid: tuple
    rtol: float
    atol: float

    def __call__(self, x, ampl, pos, width):
        x = _vector(x, 1.0)
        if not np.array_equal(x, self.grid):
            raise ValueError("Migration requires the original full evaluation grid")
        ampl, pos, width = (_scalar(v, 1.0) for v in (ampl, pos, width))
        if width <= 0:
            raise ValueError("Migration width must be strictly positive")
        delta = float(abs(x[1] - x[0]))
        factor = _GAUSSIAN_SCALE if self.family == "gaussian" else 2.0
        area, size = ampl * delta, width / factor
        if not math.isfinite(area) or (ampl != 0 and area == 0) or size <= 0:
            raise ValueError("Migration conversion outside qualified numerical range")
        target = _ContinuousPeak(
            self.family, "area", "sigma" if self.family == "gaussian" else "gamma"
        )(x, area, pos, size)
        source = (gaussianmodel if self.family == "gaussian" else lorentzianmodel)()
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            old = source.f(x, ampl, pos, width)
            error = np.abs(target - old)
            budget = self.atol + self.rtol * np.abs(old)
        if not np.all(np.isfinite(old)) or not np.all(np.isfinite(budget)):
            raise ValueError("Historical migration evaluation outside numerical range")
        if not np.all(error <= budget):
            raise ValueError(
                f"Migration numerical reproduction failed for {self.family}: "
                f"max absolute error {np.max(error):.8g} exceeds pointwise tolerance"
            )
        return target

    def _validate_profile_parameters(self, configured, initial, prefix):
        _validate_profile_width(configured, initial, prefix, "width")


@dataclass(frozen=True)
class _MigrationDraft:
    source_script: str
    source_version: str
    grid: tuple
    rtol: float
    atol: float
    name_map: tuple
    source_free_names: tuple
    _model: Model
    _params: Parameters

    @property
    def model(self):
        return deepcopy(self._model)

    @property
    def params(self):
        return self._params.copy()


def _positive_width(parameter, common):
    active = set()
    while parameter.reference is not None:
        name = parameter.reference.strip()
        if name not in common or name in active:
            raise ValueError(
                "Migration width links require a positive COMMON alias chain"
            )
        active.add(name)
        parameter = common[name]
    value = _scalar(parameter.value, 1.0)
    lower = parameter.bounds[0]
    if value <= 0 or (parameter.vary and (lower is None or lower <= 0)):
        raise ValueError("Migration requires a strictly positive width domain")


def _migrate_gauss_lorentz(
    script,
    grid,
    *,
    source_version,
    rtol,
    atol,
    amplitude_mode,
    autobase,
    autoampl,
    constraints=None,
    usermodels=None,
):
    """Propose copied numerical configuration; no source file or public API changes."""
    from spectrochempy.analysis.curvefitting.optimize import _parse_script_to_modelspec

    if source_version != "1.4.0":
        raise ValueError("Migration requires explicit supported source_version='1.4.0'")
    if not isinstance(script, str):
        raise TypeError("Migration requires the original script text")
    if amplitude_mode != "area" or autobase is not False or autoampl is not False:
        raise ValueError("Migration requires raw area mode and automatic options off")
    if constraints is not None or usermodels is not None:
        raise ValueError("Migration does not accept constraints or usermodels")
    rtol, atol = (_scalar(v, 1.0) for v in (rtol, atol))
    if rtol < 0 or atol < 0:
        raise ValueError("Migration tolerances must be finite and nonnegative")
    x = _vector(grid, 1.0).copy()
    if x.size < 2 or not (np.all(np.diff(x) > 0) or np.all(np.diff(x) < 0)):
        raise ValueError("Migration requires a strictly monotonic numerical 1D grid")
    with np.errstate(over="ignore", invalid="ignore"):
        delta = float(abs(x[1] - x[0]))
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("Migration grid step outside numerical range")
    spec, errors = _parse_script_to_modelspec(script)
    if errors:
        raise ValueError(f"Migration script is invalid: {errors[0].message}")
    if not spec.components or spec.expvars or spec.expnumber != 1:
        raise ValueError("Migration requires scalar 1D components")
    for component in spec.components:
        if component.model_name not in ("gaussianmodel", "lorentzianmodel"):
            raise ValueError("Migration only accepts Gaussian/Lorentzian shapes")
        if set(component.params) != {"ampl", "pos", "width"}:
            raise ValueError("Migration shapes require exactly ampl, pos and width")
    plan = _compile_parameter_plan(spec)
    if plan.fallback:
        raise ValueError(
            f"Migration expression is not qualified: {plan.fallback_reason}"
        )
    for component in spec.components:
        _positive_width(component.params["width"], spec.common_params)
    names = {name: "common_" + name for name in spec.common_params}
    for index, component in enumerate(spec.components):
        for name in component.params:
            names[f"{name}_{component.label}"] = f"p{index}_{name}"
    symbols = {symbol: names[key] for key, symbol, *_ in plan.sources}

    class Rename(ast.NodeTransformer):
        def visit_Name(self, node):
            return ast.copy_location(
                ast.Name(id=symbols[node.id], ctx=ast.Load()), node
            )

    expressions = {
        step.name: ast.unparse(Rename().visit(ast.parse(step.source, mode="eval")))
        for step in plan.expressions
    }
    definitions = {}
    for key, _, identifier, *_ in plan.sources:
        parameter = (
            spec.common_params[identifier[1]]
            if identifier[0] == "common"
            else next(c for c in spec.components if c.label == identifier[1]).params[
                identifier[2]
            ]
        )
        definitions[key] = Parameter(
            _scalar(parameter.value, 1.0),
            min=None
            if parameter.bounds[0] is None
            else _scalar(parameter.bounds[0], 1.0),
            max=None
            if parameter.bounds[1] is None
            else _scalar(parameter.bounds[1], 1.0),
            vary=parameter.vary,
            expr=expressions.get(key),
        )
    model = None
    quantities = {}
    for index, component in enumerate(spec.components):
        prefix = f"p{index}_"
        family = "gaussian" if component.model_name == "gaussianmodel" else "lorentzian"
        part = Model(_MigrationKernel(family, tuple(x), rtol, atol), prefix=prefix)
        model = part if model is None else model + part
        size = (
            f"{prefix}width/{_GAUSSIAN_SCALE!r}"
            if family == "gaussian"
            else f"{prefix}width/2"
        )
        normalization = _ContinuousPeak(
            family, "area", "sigma" if family == "gaussian" else "gamma"
        )._normalization
        expr = {
            "area": f"{prefix}ampl*{delta!r}",
            "center": f"{prefix}pos",
            "sigma" if family == "gaussian" else "gamma": size,
            "fwhm": f"({size})*{_FWHM_PER_SIGMA!r}"
            if family == "gaussian"
            else f"{prefix}width",
            "height": f"{prefix}area*{normalization!r}/({size})",
        }
        quantities.update(
            {prefix + key: Parameter(expr=value) for key, value in expr.items()}
        )
    quantities.update(
        {
            names[key]: Parameter(expr=expressions[key])
            for key, p in spec.common_params.items()
            if p.reference is not None
        }
    )
    model = _with_computed_quantities(model, quantities)
    params = model.make_params(
        **{
            names[key]: value
            for key, value in definitions.items()
            if key not in spec.common_params
        }
    )
    for key in spec.common_params:
        params[names[key]] = definitions[key]
    model, params, _, resolved, registry = _prepare_public_model(model, params)
    from spectrochempy.analysis.curvefitting._modelspec import prepare_model

    ready = prepare_model(resolved)
    for component in ready.components:
        entry = registry[component.model_name]
        entry.f(x, *(component.params[name].value for name in entry.args))
    return _MigrationDraft(
        script,
        source_version,
        tuple(x),
        rtol,
        atol,
        tuple(names.items()),
        plan.free_names,
        model,
        params,
    )
