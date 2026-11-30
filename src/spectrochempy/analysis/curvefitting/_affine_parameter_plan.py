"""
Private M4c point/interval qualification over the existing M4b/M1 evaluator.

Declarations give both a unit and a role; neither names nor Pint's parsing of
compound Celsius units infer a physical role. This sidecar is not public syntax.
Point minus point is an interval, point plus/minus interval is a point, and
interval plus point is a point. Adding points, subtracting a point from an
interval, negating/scaling points, and applying functions to points are outside
this conservative bank. Absolute-temperature laws need their own model contract.

Values and bounds are converted to canonical magnitudes before M4b evaluation;
linked outputs are converted back, with offsets only for points. Role analysis
uses the actual expanded M1 expressions, including their textual precedence.
Copies preserve original declarations/configuration independently of results.
No Optimize/Parameter, legacy fallback, ND, M3, or kinetics entry selects this.

This is float64 qualification, not arbitrary precision or interval arithmetic.
Large point origins and nearly equal points can lose small displacements during
normalization/subtraction. No precision guarantee is inherited from the separate
M2 centered solver-coordinate machinery. Nonfinite conversions and nonzero
multiplicative terms underflowing to zero are refused, without clipping.
"""

import ast
import copy
import math
from dataclasses import dataclass

from pint.facets.nonmultiplicative.definitions import OffsetConverter

from spectrochempy.analysis.curvefitting._parameter_plan import _compile_parameter_plan
from spectrochempy.analysis.curvefitting._parameter_space import (
    _scalar_definition_signature,
)
from spectrochempy.analysis.curvefitting._unit_parameter_plan import (
    _compile_unit_parameter_plan,
)
from spectrochempy.analysis.curvefitting._unit_parameter_plan import _multiplicative
from spectrochempy.analysis.curvefitting._unit_parameter_plan import _parameter
from spectrochempy.analysis.curvefitting._unit_parameter_plan import _scaled
from spectrochempy.analysis.curvefitting._unit_parameter_plan import _UnitParameterPlan
from spectrochempy.core.units import ur


@dataclass(frozen=True)
class _AffineDeclaration:
    unit: object
    role: str


def _shifted(value, offset):
    try:
        result = math.fsum((float(value), offset))
    except (OverflowError, ValueError) as error:
        raise ValueError("Affine conversion outside qualified float64 range") from error
    if not math.isfinite(result):
        raise ValueError("Affine conversion outside qualified float64 range")
    return result


@dataclass(frozen=True)
class _AffineConversion:
    unit: object
    canonical: object
    role: str
    factor: float
    offset: float

    def to_base(self, value):
        return _shifted(_scaled(value, self.factor), self.offset)

    def from_base(self, value):
        return _scaled(_shifted(value, -self.offset), 1 / self.factor)


def _contains_delta_unit(unit):
    pending, visited = list(unit._units), set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        if name.startswith("delta_"):
            return True
        definition = ur._units[name]
        if definition.converter.is_multiplicative:
            pending.extend(
                key
                for key in definition.reference
                if key not in visited and not key.startswith("[")
            )
    return False


def _conversion(declaration):
    if (
        not isinstance(declaration, _AffineDeclaration)
        or declaration.role not in ("point", "interval")
        or declaration.unit is None
    ):
        raise ValueError("Every affine declaration requires an explicit unit and role")
    raw = declaration.unit
    if hasattr(raw, "_REGISTRY") and raw._REGISTRY is not ur:
        raise ValueError("Units must belong to the SpectroChemPy registry")
    unit = ur.Unit(raw)
    if declaration.role == "point" and _contains_delta_unit(unit):
        raise ValueError("Explicit delta units cannot declare points")
    try:
        _multiplicative(unit)
    except ValueError as error:
        entries = list(unit._units.items())
        if (
            declaration.role != "point"
            or len(entries) != 1
            or entries[0][1] != 1
            or not isinstance(ur._units[entries[0][0]].converter, OffsetConverter)
        ):
            raise ValueError(
                "Only bare affine point units or multiplicative intervals are qualified"
            ) from error
        _multiplicative(ur.Unit(ur._units[entries[0][0]].reference))
    factor, canonical = ur.get_base_units(unit)
    factor = float(factor)
    offset = float(ur.Quantity(0, unit).to(canonical).magnitude)
    if (
        not math.isfinite(factor)
        or factor <= 0
        or not math.isfinite(1 / factor)
        or not math.isfinite(offset)
    ):
        raise ValueError("Affine unit conversion outside qualified float64 range")
    return _AffineConversion(unit, canonical, declaration.role, factor, offset)


def _expression_role(node, roles):
    if isinstance(node, ast.Expression):
        return _expression_role(node.body, roles)
    if isinstance(node, ast.Name):
        return roles[node.id]
    if isinstance(node, ast.Constant):
        return "interval"
    if isinstance(node, ast.UnaryOp):
        role = _expression_role(node.operand, roles)
        if role == "point" and isinstance(node.op, ast.USub):
            raise ValueError("Negation of points is not qualified")
        return role
    if isinstance(node, ast.Call):
        if _expression_role(node.args[0], roles) == "point":
            raise ValueError("Functions of points are not qualified")
        return "interval"
    left = _expression_role(node.left, roles)
    right = _expression_role(node.right, roles)
    if isinstance(node.op, ast.Add):
        if left == right == "point":
            raise ValueError("Addition of two points is not qualified")
        return "point" if "point" in (left, right) else "interval"
    if isinstance(node.op, ast.Sub):
        if left == "interval" and right == "point":
            raise ValueError("Subtracting a point from an interval is not qualified")
        return "point" if left == "point" and right == "interval" else "interval"
    if "point" in (left, right):
        raise ValueError("Products, ratios and powers of points are not qualified")
    return "interval"


def _configuration(spec, sources):
    return tuple(
        (p.vary, tuple(p.bounds))
        for _, _, identifier, *_ in sources
        for p in [_parameter(spec, identifier)]
    )


def _canonical_spec(spec, conversions):
    canonical = copy.deepcopy(spec)
    for identifier, conversion in conversions:
        parameter = _parameter(canonical, identifier)
        if parameter.reference is None:
            parameter.value = conversion.to_base(parameter.value)
        parameter.bounds = tuple(
            None if bound is None else conversion.to_base(bound)
            for bound in parameter.bounds
        )
    return canonical


@dataclass(frozen=True)
class _AffineParameterPlan:
    unit_plan: _UnitParameterPlan
    conversions: tuple
    configuration: tuple

    def resolve(self, spec):
        if (
            _scalar_definition_signature(spec)
            != self.unit_plan.plan.definition_signature
        ):
            raise ValueError("Parameter definition changed since affine preparation")
        sources = self.unit_plan.plan.sources
        if _configuration(spec, sources) != self.configuration:
            raise ValueError("Parameter configuration changed since affine preparation")
        result = self.unit_plan.resolve(_canonical_spec(spec, self.conversions))
        for identifier, conversion in self.conversions:
            original = _parameter(spec, identifier)
            target = _parameter(result, identifier)
            target.value = (
                conversion.from_base(target.value)
                if original.reference is not None
                else original.value
            )
            target.bounds = tuple(original.bounds)
        return result


def _compile_affine_parameter_plan(spec, declarations):
    """Qualify complete explicit roles without changing M4b's multiplicative gate."""
    plan = _compile_parameter_plan(spec, math_functions=True)
    if plan.fallback:
        raise ValueError(f"Unqualified affine expression: {plan.fallback_reason}")
    if set(declarations) != {source[2] for source in plan.sources}:
        raise ValueError("Every parameter requires an explicit affine declaration")
    conversions = tuple(
        (identifier, _conversion(declarations[identifier]))
        for _, _, identifier, *_ in plan.sources
    )
    roles = {
        symbol: conversion.role
        for (_, symbol, *_), (_, conversion) in zip(
            plan.sources, conversions, strict=True
        )
    }
    targets = dict(roles)
    for step in plan.expressions:
        role = _expression_role(ast.parse(step.source, mode="eval"), roles)
        if role != targets[step.symbol]:
            raise ValueError(f"Expression role incompatible with target {step.name}")
        roles[step.symbol] = role
    canonical = _canonical_spec(spec, conversions)
    unit_plan = _compile_unit_parameter_plan(
        canonical, {identifier: c.canonical for identifier, c in conversions}
    )
    result = _AffineParameterPlan(
        unit_plan, conversions, _configuration(spec, plan.sources)
    )
    result.resolve(spec)
    return result
