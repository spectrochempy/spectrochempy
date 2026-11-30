"""
Private M4 qualification of explicit multiplicative units on the M1 plan.

Not connected to Optimize or Parameter. Missing units are unknown, literals
(including zero) are dimensionless, and affine/log units are excluded. These
are hypotheses for this qualification bank, not accepted public API rules.
All numeric evaluation remains in M1 after canonical-unit normalization. The
sidecar keys are canonical source identifiers ("common", name) or
("components", label, name), not a proposed public metadata syntax. Unit
analysis walks the *expanded* M1 expressions, preserving legacy declaration
order and textual precedence rather than silently replacing them by algebraic
substitution. Unqualified names, layouts and powers remain outside this bank.

Conversions use float64 magnitudes and reject nonfinite results or nonzero
magnitudes converted to zero. This is not interval arithmetic: intermediate
arithmetic underflow/cancellation retains Python float behavior. Unit factors
outside float64 range are refused even if a compensating magnitude might fit.
Derivatives are qualified by independent tests, not exposed as another result
surface or an uncertainty propagation engine. Missing metadata is refused,
not inferred. Point/interval roles and affine operations need a separate lot.
"""

import ast
import copy
import math
from dataclasses import dataclass

from spectrochempy.analysis.curvefitting._expression_functions import _FUNCTIONS
from spectrochempy.analysis.curvefitting._parameter_plan import _compile_parameter_plan
from spectrochempy.analysis.curvefitting._parameter_plan import _ParameterPlan
from spectrochempy.analysis.curvefitting._parameter_space import (
    _scalar_definition_signature,
)
from spectrochempy.core.units import ur


def _parameter(spec, identifier):
    if identifier[0] == "common":
        return spec.common_params[identifier[1]]
    return next(c for c in spec.components if c.label == identifier[1]).params[
        identifier[2]
    ]


def _multiplicative(unit):
    """Check source definitions: Pint's base-unit factor alone loses offsets."""
    pending, visited = list(unit._units), set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        definition = ur._units[name]
        if not definition.converter.is_multiplicative:
            raise ValueError("Only multiplicative units are qualified")
        pending.extend(
            key
            for key in definition.reference
            if key not in visited and not key.startswith("[")
        )


def _scaled(value, factor):
    result = float(value) * factor
    if not math.isfinite(result) or (value != 0 and result == 0):
        raise ValueError("Magnitude conversion outside qualified float64 range")
    return result


def _expression_unit(node, units):
    if isinstance(node, ast.Expression):
        return _expression_unit(node.body, units)
    if isinstance(node, ast.Name):
        return units[node.id]
    if isinstance(node, ast.Constant):
        return ur.dimensionless
    if isinstance(node, ast.UnaryOp):
        return _expression_unit(node.operand, units)
    if isinstance(node, ast.Call):
        function = next(f for f in _FUNCTIONS if f.symbol == node.func.id)
        return function.output_unit(_expression_unit(node.args[0], units))
    left = _expression_unit(node.left, units)
    right = _expression_unit(node.right, units)
    if isinstance(node.op, (ast.Add, ast.Sub)):
        if left.dimensionality != right.dimensionality:
            raise ValueError("Addition/subtraction requires compatible units")
        return left
    if isinstance(node.op, ast.Mult):
        return left * right
    if isinstance(node.op, ast.Div):
        return left / right
    if not right.dimensionless:
        raise ValueError("Power exponent must be dimensionless")
    if left.dimensionless:
        return ur.dimensionless
    exponent = node.right
    sign = 1
    if isinstance(exponent, ast.UnaryOp):
        sign = -1 if isinstance(exponent.op, ast.USub) else 1
        exponent = exponent.operand
    if not isinstance(exponent, ast.Constant) or not isinstance(exponent.value, int):
        raise ValueError("Dimensioned powers require a literal integer exponent")
    return left ** (sign * exponent.value)


@dataclass(frozen=True)
class _UnitParameterPlan:
    plan: _ParameterPlan
    declarations: tuple
    expression_factors: tuple
    configuration: tuple

    def resolve(self, spec):
        if _scalar_definition_signature(spec) != self.plan.definition_signature:
            raise ValueError("Parameter definition changed since unit preparation")
        if (
            tuple(
                (p.vary, tuple(p.bounds))
                for _, _, identifier, *_ in self.plan.sources
                for p in [_parameter(spec, identifier)]
            )
            != self.configuration
        ):
            raise ValueError("Parameter configuration changed since unit preparation")
        normalized = copy.deepcopy(spec)
        for identifier, _, factor in self.declarations:
            parameter = _parameter(normalized, identifier)
            if parameter.reference is None:
                parameter.value = _scaled(parameter.value, factor)
        result = self.plan.resolve(normalized)
        linked_factors = dict(self.expression_factors)
        for key, _, identifier, *_ in self.plan.sources:
            parameter = _parameter(result, identifier)
            original = _parameter(spec, identifier)
            parameter.value = (
                _scaled(parameter.value, linked_factors[key])
                if original.reference is not None
                else original.value
            )
            parameter.bounds = tuple(original.bounds)
        return result


def _compile_unit_parameter_plan(spec, units):
    """Snapshot a complete identifier-to-unit sidecar; refuse all fallback paths."""
    plan = _compile_parameter_plan(spec, math_functions=True)
    if plan.fallback:
        raise ValueError(f"Unqualified unit expression: {plan.fallback_reason}")
    identifiers = {source[2] for source in plan.sources}
    if set(units) != identifiers or any(unit is None for unit in units.values()):
        raise ValueError(
            "Every parameter requires an explicit unit; unknown is distinct"
        )
    declarations, symbol_units, configuration = [], {}, []
    for _, symbol, identifier, *_ in plan.sources:
        declared = units[identifier]
        if hasattr(declared, "_REGISTRY") and declared._REGISTRY is not ur:
            raise ValueError("Units must belong to the SpectroChemPy registry")
        unit = ur.Unit(declared)
        _multiplicative(unit)
        factor, canonical = ur.get_base_units(unit)
        factor = float(factor)
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("Unit conversion outside qualified float64 range")
        declarations.append((identifier, unit, factor))
        symbol_units[symbol] = canonical
        parameter = _parameter(spec, identifier)
        configuration.append((parameter.vary, tuple(parameter.bounds)))
    targets = dict(symbol_units)
    factors = []
    for step in plan.expressions:
        output = _expression_unit(ast.parse(step.source, mode="eval"), symbol_units)
        target = targets[step.symbol]
        if output.dimensionality != target.dimensionality:
            raise ValueError(f"Expression unit incompatible with target {step.name}")
        identifier = next(s[2] for s in plan.sources if s[0] == step.name)
        unit = next(unit for key, unit, _ in declarations if key == identifier)
        factor = float(ur.Quantity(1, output).to(unit).magnitude)
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("Result conversion outside qualified float64 range")
        factors.append((step.name, factor))
        symbol_units[step.symbol] = output
    prepared = _UnitParameterPlan(
        plan, tuple(declarations), tuple(factors), tuple(configuration)
    )
    prepared.resolve(spec)
    return prepared
