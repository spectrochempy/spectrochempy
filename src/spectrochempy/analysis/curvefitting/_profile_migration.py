"""
Private numerical profile migration drafts, never automatic dispatch.

The original independent variables, bounds and qualified M1 expression semantics
are retained. Continuous area/width quantities are owned canonical expressions.
The grid must be the actual stored coordinate magnitudes evaluated by Optimize,
including any prior coordinate representation changes. Every kernel call checks
this full evaluation grid and explicit pointwise
absolute/relative tolerances against the historical kernel, including solver and
diagnostic probes. Initial agreement is not a proof over a whole feasible domain.
Changing a returned configuration defines another problem; the per-call guard
still applies. Units, sampled-height mode, automatic options, asymmetric shapes and
serialization/dialect migration remain outside this private increment.

The separate pseudo-Voigt entry recomposes historical Gaussian and Lorentzian
terms with their distinct exact widths. It retains ampl/pos/width/ratio as source
coordinates, rather than approximating the curve by a common-FWHM model.
Ratio domains must be declared in [0, 1], directly or through COMMON aliases.
Numerical reproduction is guarded on the sum at each evaluation. This does not
qualify arbitrary ratio expressions, units or other historical modes.

The separate Voigt entry preserves the historical convolution widths and the
ratio < 1e-16 Lorentz branch. Fixed ratios cover [0, 1]; varying ratios require
a declared domain strictly inside (1e-16, 1). No derivative across the historical
branch or a pure-limit crossing is qualified by this increment.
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
from spectrochempy.analysis.curvefitting._continuous_profiles import _VoigtAreaPeak
from spectrochempy.analysis.curvefitting._expression_functions import (
    _PrivateExpressionFunction,
)
from spectrochempy.analysis.curvefitting._models import gaussianmodel
from spectrochempy.analysis.curvefitting._models import lorentzianmodel
from spectrochempy.analysis.curvefitting._models import pseudovoigtmodel
from spectrochempy.analysis.curvefitting._models import voigtmodel
from spectrochempy.analysis.curvefitting._parameter_plan import _compile_parameter_plan
from spectrochempy.analysis.curvefitting._voigt_center import _VoigtCenterDensity
from spectrochempy.analysis.curvefitting.model import Model
from spectrochempy.analysis.curvefitting.model import Parameter
from spectrochempy.analysis.curvefitting.model import Parameters
from spectrochempy.analysis.curvefitting.model import _prepare_public_model

_GAUSSIAN_SCALE = 2.3548
_FWHM_PER_SIGMA = math.sqrt(8 * math.log(2))
_VOIGT_BRANCH = 1e-16


@dataclass(frozen=True)
class _MigrationKernel:
    family: str
    grid: tuple
    rtol: float
    atol: float

    def _grid(self, x):
        x = _vector(x, 1.0)
        if not np.array_equal(x, self.grid):
            raise ValueError("Migration requires the original full evaluation grid")
        return x

    def _checked(self, x, target, source, args):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            old = source.f(x, *args)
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

    def __call__(self, x, ampl, pos, width):
        x = self._grid(x)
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
        return self._checked(
            x,
            target,
            (gaussianmodel if self.family == "gaussian" else lorentzianmodel)(),
            (ampl, pos, width),
        )

    def _validate_profile_parameters(self, configured, initial, prefix):
        _validate_profile_width(configured, initial, prefix, "width")


@dataclass(frozen=True)
class _MigrationPseudoVoigtKernel(_MigrationKernel):
    def __call__(self, x, ampl, pos, width, ratio):
        x = self._grid(x)
        ampl, pos, width, ratio = (_scalar(v, 1.0) for v in (ampl, pos, width, ratio))
        if width <= 0 or not 0 <= ratio <= 1:
            raise ValueError("Migration requires width > 0 and ratio in [0, 1]")
        area = ampl * float(abs(x[1] - x[0]))
        gaussian_area, lorentzian_area = area * ratio, area * (1 - ratio)
        if (
            not all(math.isfinite(v) for v in (area, gaussian_area, lorentzian_area))
            or (ampl != 0 and area == 0)
            or (
                area != 0
                and (
                    (ratio != 0 and gaussian_area == 0)
                    or (ratio != 1 and lorentzian_area == 0)
                )
            )
        ):
            raise ValueError("Migration conversion outside qualified numerical range")
        gaussian = _ContinuousPeak("gaussian", "area", "sigma")(
            x, gaussian_area, pos, width / _GAUSSIAN_SCALE
        )
        lorentzian = _ContinuousPeak("lorentzian", "area", "gamma")(
            x, lorentzian_area, pos, width / 2
        )
        with np.errstate(over="ignore", invalid="ignore"):
            target = _vector(gaussian + lorentzian, 1.0)
        return self._checked(x, target, pseudovoigtmodel(), (ampl, pos, width, ratio))

    def _validate_profile_parameters(self, configured, initial, prefix):
        super()._validate_profile_parameters(configured, initial, prefix)
        parameter = configured["ratio"]
        if "ratio" in initial and not 0 <= initial["ratio"] <= 1:
            raise ValueError(f"Migration ratio {prefix + 'ratio'!r} must lie in [0, 1]")
        if parameter.vary and (
            parameter.min is None
            or parameter.max is None
            or parameter.min < 0
            or parameter.max > 1
        ):
            raise ValueError(
                "A varying migration ratio requires explicit bounds within [0, 1]"
            )


@dataclass(frozen=True)
class _MigrationVoigtKernel(_MigrationPseudoVoigtKernel):
    lorentz_branch: bool

    def __call__(self, x, ampl, pos, width, ratio):
        x = self._grid(x)
        ampl, pos, width, ratio = (_scalar(v, 1.0) for v in (ampl, pos, width, ratio))
        if width <= 0 or not 0 <= ratio <= 1:
            raise ValueError("Migration requires width > 0 and ratio in [0, 1]")
        if (ratio < _VOIGT_BRANCH) != self.lorentz_branch:
            raise ValueError("Voigt migration cannot cross the historical ratio branch")
        area = ampl * float(abs(x[1] - x[0]))
        sigma = 0.0 if self.lorentz_branch else ratio * width / _GAUSSIAN_SCALE
        gamma = (1 - ratio) * width / 2
        if (
            not all(math.isfinite(v) for v in (area, sigma, gamma))
            or (ampl != 0 and area == 0)
            or (not self.lorentz_branch and sigma == 0)
            or (ratio != 1 and gamma == 0)
        ):
            raise ValueError("Migration conversion outside qualified numerical range")
        target = _VoigtAreaPeak()(x, area, pos, sigma, gamma)
        return self._checked(x, target, voigtmodel(), (ampl, pos, width, ratio))

    def _validate_profile_parameters(self, configured, initial, prefix):
        super()._validate_profile_parameters(configured, initial, prefix)
        parameter = configured["ratio"]
        if parameter.vary and (
            self.lorentz_branch or parameter.min <= _VOIGT_BRANCH or parameter.max >= 1
        ):
            raise ValueError(
                "Varying Voigt migration ratio requires bounds inside (1e-16, 1)"
            )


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


def _alias_terminal(parameter, common, message):
    active = set()
    while parameter.reference is not None:
        name = parameter.reference.strip()
        if name not in common or name in active:
            raise ValueError(message)
        active.add(name)
        parameter = common[name]
    return parameter


def _positive_width(parameter, common):
    parameter = _alias_terminal(
        parameter, common, "Migration width links require a positive COMMON alias chain"
    )
    value = _scalar(parameter.value, 1.0)
    lower = parameter.bounds[0]
    if value <= 0 or (parameter.vary and (lower is None or lower <= 0)):
        raise ValueError("Migration requires a strictly positive width domain")


def _bounded_ratio(parameter, common):
    parameter = _alias_terminal(
        parameter, common, "Migration ratio links require a bounded COMMON alias chain"
    )
    value = _scalar(parameter.value, 1.0)
    lower, upper = parameter.bounds
    if not 0 <= value <= 1 or (
        parameter.vary
        and (
            lower is None
            or upper is None
            or _scalar(lower, 1.0) < 0
            or _scalar(upper, 1.0) > 1
        )
    ):
        raise ValueError("Migration requires a ratio domain within [0, 1]")
    return parameter


def _voigt_ratio(parameter, common):
    parameter = _bounded_ratio(parameter, common)
    if parameter.vary and (
        parameter.bounds[0] <= _VOIGT_BRANCH or parameter.bounds[1] >= 1
    ):
        raise ValueError(
            "Varying Voigt migration ratio requires bounds inside (1e-16, 1)"
        )
    return parameter.value < _VOIGT_BRANCH


def _migrate_profiles(
    allow_pseudovoigt,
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
    allow_voigt=False,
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
        if (
            component.model_name == "voigtmodel"
            and allow_voigt
            or component.model_name == "pseudovoigtmodel"
            and allow_pseudovoigt
        ):
            expected = {"ampl", "pos", "width", "ratio"}
        elif component.model_name in ("gaussianmodel", "lorentzianmodel"):
            expected = {"ampl", "pos", "width"}
        else:
            shapes = (
                "Gaussian/Lorentzian/pseudo-Voigt/Voigt"
                if allow_voigt
                else "Gaussian/Lorentzian/pseudo-Voigt"
                if allow_pseudovoigt
                else "Gaussian/Lorentzian"
            )
            raise ValueError(f"Migration only accepts {shapes} shapes")
        if set(component.params) != expected:
            raise ValueError(
                f"Migration shape requires exactly {', '.join(sorted(expected))}"
            )
    if allow_voigt and not any(c.model_name == "voigtmodel" for c in spec.components):
        raise ValueError("Voigt migration requires a Voigt component")
    if (
        allow_pseudovoigt
        and not allow_voigt
        and not any(c.model_name == "pseudovoigtmodel" for c in spec.components)
    ):
        raise ValueError("Pseudo-Voigt migration requires a pseudo-Voigt component")
    plan = _compile_parameter_plan(spec)
    if plan.fallback:
        raise ValueError(
            f"Migration expression is not qualified: {plan.fallback_reason}"
        )
    for component in spec.components:
        _positive_width(component.params["width"], spec.common_params)
        if component.model_name == "voigtmodel":
            _voigt_ratio(component.params["ratio"], spec.common_params)
        elif component.model_name == "pseudovoigtmodel":
            _bounded_ratio(component.params["ratio"], spec.common_params)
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
    functions = []
    for index, component in enumerate(spec.components):
        prefix = f"p{index}_"
        if component.model_name == "voigtmodel":
            lorentz = _voigt_ratio(component.params["ratio"], spec.common_params)
            part = Model(
                _MigrationVoigtKernel("voigt", tuple(x), rtol, atol, lorentz),
                prefix=prefix,
            )
            model = part if model is None else model + part
            density = f"migrationvoigtdensity{index}"
            functions.append(
                _PrivateExpressionFunction(density, 2, _VoigtCenterDensity())
            )
            sigma = (
                "0" if lorentz else f"{prefix}ratio*{prefix}width/{_GAUSSIAN_SCALE!r}"
            )
            gamma = f"(1-{prefix}ratio)*{prefix}width/2"
            expr = {
                "area": f"{prefix}ampl*{delta!r}",
                "center": f"{prefix}pos",
                "sigma": sigma,
                "gamma": gamma,
                "gaussian_fwhm": f"{prefix}sigma*{_FWHM_PER_SIGMA!r}",
                "lorentzian_fwhm": f"{prefix}gamma*2",
                "height": f"{prefix}area*{density}({prefix}sigma,{prefix}gamma)",
            }
            quantities.update(
                {prefix + key: Parameter(expr=value) for key, value in expr.items()}
            )
            continue
        if component.model_name == "pseudovoigtmodel":
            part = Model(
                _MigrationPseudoVoigtKernel("pseudovoigt", tuple(x), rtol, atol),
                prefix=prefix,
            )
            model = part if model is None else model + part
            sigma, gamma = f"{prefix}width/{_GAUSSIAN_SCALE!r}", f"{prefix}width/2"
            gn = _ContinuousPeak("gaussian", "area", "sigma")._normalization
            ln = _ContinuousPeak("lorentzian", "area", "gamma")._normalization
            expr = {
                "area": f"{prefix}ampl*{delta!r}",
                "center": f"{prefix}pos",
                "gaussian_fraction": f"{prefix}ratio",
                "gaussian_area": f"{prefix}area*{prefix}ratio",
                "lorentzian_area": f"{prefix}area*(1-{prefix}ratio)",
                "gaussian_sigma": sigma,
                "lorentzian_gamma": gamma,
                "gaussian_fwhm": f"({sigma})*{_FWHM_PER_SIGMA!r}",
                "lorentzian_fwhm": f"{prefix}width",
                "height": f"{prefix}gaussian_area*{gn!r}/({sigma})+{prefix}lorentzian_area*{ln!r}/({gamma})",
            }
            quantities.update(
                {prefix + key: Parameter(expr=value) for key, value in expr.items()}
            )
            continue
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
    model = _with_computed_quantities(
        model, quantities, expression_functions=tuple(functions)
    )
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

    ready = (
        _compile_parameter_plan(
            resolved, expression_functions=model._expression_functions
        ).resolve(resolved)
        if functions
        else prepare_model(resolved)
    )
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
    """Keep the original private Gauss/Lorentz-only admission contract."""
    return _migrate_profiles(
        False,
        script,
        grid,
        source_version=source_version,
        rtol=rtol,
        atol=atol,
        amplitude_mode=amplitude_mode,
        autobase=autobase,
        autoampl=autoampl,
        constraints=constraints,
        usermodels=usermodels,
    )


def _migrate_pseudovoigt(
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
    """Propose a guarded historical pseudo-Voigt recomposition, optionally with G/L."""
    return _migrate_profiles(
        True,
        script,
        grid,
        source_version=source_version,
        rtol=rtol,
        atol=atol,
        amplitude_mode=amplitude_mode,
        autobase=autobase,
        autoampl=autoampl,
        constraints=constraints,
        usermodels=usermodels,
    )


def _migrate_voigt(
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
    """Propose a guarded historical Voigt convolution, optionally with G/L/PV."""
    return _migrate_profiles(
        True,
        script,
        grid,
        source_version=source_version,
        rtol=rtol,
        atol=atol,
        amplitude_mode=amplitude_mode,
        autobase=autobase,
        autoampl=autoampl,
        constraints=constraints,
        usermodels=usermodels,
        allow_voigt=True,
    )
