"""
Private qualification of model-owned, result-only scalar expressions.

Declarations use complete prefixed names and the canonical expression language.
Explicit private function contexts are copied with the model; they do not extend
the public Parameter language. Declarations are validated before fitting and lowered
into the same canonical COMMON parameters as ordinary Python inputs. Callable
signatures and the free covariance remain unchanged. The existing result and
M3 snapshot supply values, units and eligible local errors; there is no second
post-fit calculation dictionary.

Computed declarations cannot be overridden, fed back into a callable input, or
used to admit otherwise unused generic auxiliaries. Composition preserves these
roles and rejects name collisions. This module does not expose a public factory,
choose profile defaults, or change historical profile normalization. Inclusion
of these declarations in initial_params is an internal qualification choice,
not a contract for a future public profile constructor.
"""

from copy import deepcopy

from spectrochempy.analysis.curvefitting._expression_functions import (
    _snapshot_expression_functions,
)
from spectrochempy.analysis.curvefitting.model import Model
from spectrochempy.analysis.curvefitting.model import Parameter
from spectrochempy.analysis.curvefitting.model import Parameters
from spectrochempy.analysis.curvefitting.model import _expression_plan


def _closure(roots, dependencies):
    used = set(roots)
    pending = list(used)
    while pending:
        for name in dependencies.get(pending.pop(), ()):
            if name not in used:
                used.add(name)
                pending.append(name)
    return used


class _ComputedModel(Model):
    """Internal wrapper; computed declarations cannot become model inputs."""

    def __init__(self, source, quantities, *, expression_functions=()):
        if not isinstance(source, Model):
            raise TypeError("source must be a Model")
        self._source_model = deepcopy(
            source._source_model if isinstance(source, _ComputedModel) else source
        )
        self._parts = deepcopy(self._source_model._parts)
        self._unit_contracts = deepcopy(self._source_model._unit_contracts)
        self._computed_quantities = (
            source._computed_quantities.copy()
            if isinstance(source, _ComputedModel)
            else Parameters()
        )
        for name, declaration in quantities.items():
            if name in self._computed_quantities:
                raise ValueError(f"Computed quantity names collide: {name!r}")
            if not isinstance(declaration, Parameter) or declaration.expr is None:
                raise ValueError(f"Computed quantity {name!r} requires an expression")
            self._computed_quantities[name] = declaration
        self._expression_functions = _snapshot_expression_functions(
            (*getattr(source, "_expression_functions", ()), *expression_functions)
        )
        self._names()

    def _names(self):
        inputs = Model._names(self)
        collisions = set(inputs) & set(self._computed_quantities)
        if collisions:
            raise ValueError(f"Computed quantity names collide: {sorted(collisions)}")
        names = [*inputs, *self._computed_quantities]
        if set(names) & {f.name for f in self._expression_functions}:
            raise ValueError("Private function names collide with model parameters")
        return names

    def make_params(self, **values):
        overrides = set(values) & set(self._computed_quantities)
        if overrides:
            raise ValueError(
                f"Cannot override model-owned quantities: {sorted(overrides)}"
            )
        params = Model.make_params(self, **values)
        for name, declaration in self._computed_quantities.items():
            params[name] = declaration
        return params

    def _validate_computed_quantities(self, params):
        for name, declaration in self._computed_quantities.items():
            if vars(params[name]) != vars(declaration):
                raise ValueError(f"Cannot override model-owned quantity {name!r}")
        typed = self._unit_contracts is not None
        _, dependencies = _expression_plan(
            params,
            {name: name for name in params},
            typed=typed,
            expression_functions=self._expression_functions,
        )
        used = _closure(Model._names(self), dependencies)
        incoming = used & set(self._computed_quantities)
        if incoming:
            raise ValueError(
                f"Result-only quantities cannot feed model inputs: {sorted(incoming)}"
            )
        unused = set(params) - used - set(self._computed_quantities)
        if unused:
            raise ValueError(f"Unused auxiliary parameters: {sorted(unused)}")
        self._validate_profile_domains(params)

    def __add__(self, other):
        return _compose(self, other)

    def _validate_resolved_model(self, params, names, resolved):
        self._validate_profile_domains(params, names, resolved)

    def _validate_profile_domains(self, params, names=None, resolved=None):
        for function, prefix, defaults in self._parts:
            validate = getattr(function, "_validate_profile_parameters", None)
            if validate is not None:
                configured = {local: params[prefix + local] for local in defaults}
                initial = {
                    local: (
                        resolved.common_params[names[prefix + local]].value
                        if resolved is not None
                        else configured[local].value
                    )
                    for local in defaults
                    if resolved is not None or configured[local].expr is None
                }
                validate(configured, initial, prefix)

    def __radd__(self, other):
        return _compose(other, self)

    def _compose_with_left(self, other):
        return _compose(other, self)


def _compose(left, right):
    if not isinstance(left, Model) or not isinstance(right, Model):
        return NotImplemented
    source_left = left._source_model if isinstance(left, _ComputedModel) else left
    source_right = right._source_model if isinstance(right, _ComputedModel) else right
    result = source_left + source_right
    for model in (left, right):
        if isinstance(model, _ComputedModel):
            result = _ComputedModel(
                result,
                model._computed_quantities,
                expression_functions=model._expression_functions,
            )
    return result


def _with_computed_quantities(model, quantities, *, expression_functions=()):
    """Attach copied, fully named expressions for private fitting qualification."""
    return _ComputedModel(model, quantities, expression_functions=expression_functions)
