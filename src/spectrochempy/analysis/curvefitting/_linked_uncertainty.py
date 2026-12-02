"""
First-order qualification used by the Python 1D named result view.

This bank differentiates the existing compiled M1 expression steps, retaining
textual expansion and M4 multiplicative normalization. It neither recompiles
an expression language nor owns the public Optimize/FitResult dispatch. Columns are
physical free magnitudes in the plan's units, never raw solver coordinates.
The caller supplies an already eligible free covariance in that exact order
and those units; bounds, rank, convergence, degrees of freedom and weighting
remain the upstream estimator's responsibility. None remains unavailable.

The local differential covers arithmetic, fixed exponents and the qualified
M4 scalar functions, plus explicitly bound private functions with qualified
physical partial derivatives. Variable exponents and nonregular domains are refused.
Computed active subnormal values are refused: their rounded magnitudes can
corrupt later derivatives even if the covariance would be representable. Raw
subnormal inputs and exact unary/power identities are not such intermediates.
Fixed-only links and locally flat links may have zero rows mathematically;
these are linearized covariances, not experimental precision or qualified
confidence intervals. The result adapter decides which named errors to expose.

The covariance bank accepts positive-definite matrices or an exactly zero
matrix from an otherwise eligible fit. A singular nonzero source covariance
is outside this first bank. Roundoff-level asymmetry is averaged only after
normalizing to correlation coordinates (64*n float64 eps tolerance); no
negative eigenvalues are clipped. Cholesky transport preserves correlations
without another residual variance factor. Nonrepresentable intermediates are
refused conservatively. Scalar values retain the compiler's float arithmetic,
including constant folding and cancellation; this is not interval arithmetic,
arbitrary precision or a second-order claim.
"""

import math
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _vector
from spectrochempy.analysis.curvefitting._parameter_plan import _ParameterPlan
from spectrochempy.analysis.curvefitting._parameter_space import (
    _scalar_definition_signature,
)
from spectrochempy.analysis.curvefitting._unit_parameter_plan import _parameter
from spectrochempy.analysis.curvefitting._unit_parameter_plan import _UnitBackendPlan
from spectrochempy.analysis.curvefitting._unit_parameter_plan import _UnitParameterPlan


class _LinkedUncertaintyError(ValueError):
    """Expected local refusal, distinct from an invalid plan or binding."""

    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _frozen(array):
    result = np.array(array, dtype=float, copy=True)
    if not np.isfinite(result).all():
        raise _LinkedUncertaintyError(
            "numeric_range", "Linked differential outside qualified float64 range"
        )
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class _Differential:
    value: float
    gradient: np.ndarray
    active: bool = False
    calculated: bool = False

    def __post_init__(self):
        object.__setattr__(self, "value", _scalar(self.value, 1.0))
        if (
            self.active
            and self.calculated
            and 0 < abs(self.value) < np.finfo(float).tiny
        ):
            raise _LinkedUncertaintyError(
                "numeric_range",
                "Subnormal computed values are outside the differential bank",
            )
        object.__setattr__(self, "gradient", _frozen(self.gradient))

    def _other(self, other):
        return (
            other
            if isinstance(other, _Differential)
            else _Differential(other, np.zeros_like(self.gradient))
        )

    def __add__(self, other):
        other = self._other(other)
        return _Differential(
            self.value + other.value,
            self.gradient + other.gradient,
            self.active or other.active,
            calculated=True,
        )

    __radd__ = __add__

    def __neg__(self):
        return _Differential(-self.value, -self.gradient, self.active, self.calculated)

    def __pos__(self):
        return self

    def __sub__(self, other):
        return self + -self._other(other)

    def __rsub__(self, other):
        return self._other(other) + -self

    def __mul__(self, other):
        other = self._other(other)
        value = self.value * other.value
        if self.value != 0 and other.value != 0 and value == 0:
            raise _LinkedUncertaintyError(
                "numeric_range", "Linked value underflow outside qualified range"
            )
        return _Differential(
            value,
            self.gradient * other.value + other.gradient * self.value,
            self.active or other.active,
            calculated=True,
        )

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._other(other)
        value = self.value / other.value
        if self.value != 0 and value == 0:
            raise _LinkedUncertaintyError(
                "numeric_range", "Linked value underflow outside qualified range"
            )
        return _Differential(
            value,
            (self.gradient - value * other.gradient) / other.value,
            self.active or other.active,
            calculated=True,
        )

    def __rtruediv__(self, other):
        return self._other(other) / self

    def __pow__(self, other):
        other = self._other(other)
        if other.active:
            raise _LinkedUncertaintyError(
                "unsupported_relation",
                "Variable exponents are outside the linked differential bank",
            )
        exponent = other.value
        if self.value <= 0 and not exponent.is_integer():
            raise _LinkedUncertaintyError(
                "nonregular_relation",
                "Noninteger powers require a positive base for differentiation",
            )
        value = self.value**exponent
        if self.value != 0 and value == 0:
            raise _LinkedUncertaintyError(
                "numeric_range", "Linked value underflow outside qualified range"
            )
        if exponent == 1:
            return self
        if not self.active or exponent == 0:
            gradient = np.zeros_like(self.gradient)
        elif self.value == 0:
            gradient = self.gradient if exponent == 1 else np.zeros_like(self.gradient)
        else:
            gradient = (np.float64(value) / self.value * exponent) * self.gradient
        return _Differential(value, gradient, self.active, calculated=True)

    def __rpow__(self, other):
        return self._other(other) ** self


def _function(function):
    def evaluate(*arguments):
        if function.arity != 1:
            duals = [a for a in arguments if isinstance(a, _Differential)]
            if not duals:
                return function(*arguments)
            values = [a.value if isinstance(a, _Differential) else a for a in arguments]
            value = function(*values)
            active = any(a.active for a in duals)
            gradient = np.zeros_like(duals[0].gradient)
            if active:
                partials = function.gradient(*values)
                for argument, partial in zip(arguments, partials, strict=True):
                    if isinstance(argument, _Differential) and argument.active:
                        term = argument.gradient * partial
                        if np.any(
                            (argument.gradient != 0) & (partial != 0) & (term == 0)
                        ):
                            raise _LinkedUncertaintyError(
                                "numeric_range",
                                "Function derivative product outside range",
                            )
                        gradient = gradient + term
            return _Differential(value, gradient, active, calculated=True)
        argument = arguments[0]
        if not isinstance(argument, _Differential):
            return function(argument)
        if (function.name == "sqrt" and argument.value < 0) or (
            function.name == "log" and argument.value <= 0
        ):
            raise _LinkedUncertaintyError(
                "nonregular_relation",
                "Function argument outside its differentiation domain",
            )
        value = function(argument.value)
        if argument.active and function.name == "sqrt" and value == 0:
            raise _LinkedUncertaintyError(
                "nonregular_relation", "sqrt derivative is nonregular at zero"
            )
        gradient = (
            argument.gradient * function.derivative(argument.value)
            if argument.active
            else np.zeros_like(argument.gradient)
        )
        return _Differential(value, gradient, argument.active, calculated=True)

    return evaluate


@dataclass(frozen=True)
class _LinkedParameterMap:
    identifiers: tuple
    free_identifiers: tuple
    values: np.ndarray
    jacobian: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "values", _frozen(self.values))
        object.__setattr__(self, "jacobian", _frozen(self.jacobian))

    def propagate(self, covariance):
        """Transport an eligible physical free covariance, without reweighting."""
        if covariance is None:
            return None
        size = len(self.free_identifiers)
        if not size:
            raise ValueError("No free covariance exists for an all-fixed definition")
        if np.ma.isMaskedArray(covariance) or hasattr(covariance, "units"):
            raise ValueError("Covariance requires unmasked numerical magnitudes")
        if isinstance(covariance, np.ndarray):
            if covariance.shape != (size, size):
                raise ValueError(
                    "Covariance must match the physical free parameter order"
                )
            array = _vector(covariance.ravel(), 1.0).reshape(size, size)
        elif (
            isinstance(covariance, Sequence)
            and not isinstance(covariance, (str, bytes))
            and len(covariance) == size
        ):
            array = np.stack([_vector(row, 1.0) for row in covariance])
            if array.shape != (size, size):
                raise ValueError(
                    "Covariance must match the physical free parameter order"
                )
        else:
            raise ValueError("Covariance must match the physical free parameter order")
        if not np.any(array):
            return _frozen(np.zeros((len(self.identifiers),) * 2))
        diagonal = np.diag(array)
        if np.any(diagonal <= 0):
            if not np.array_equal(array, array.T):
                raise ValueError("Source covariance must be symmetric")
            raise _LinkedUncertaintyError(
                "source_outside_bank",
                "Source covariance must be positive definite or exactly zero",
            )
        scales = np.sqrt(diagonal)
        tolerance = 64 * size * np.finfo(float).eps
        if not np.array_equal(array, array.T):
            for i in range(size):
                for j in range(i + 1, size):
                    if array[i, j] == array[j, i]:
                        continue
                    try:
                        left = float(array[i, j]) / float(scales[i]) / float(scales[j])
                        right = float(array[j, i]) / float(scales[j]) / float(scales[i])
                    except OverflowError as error:
                        raise ValueError(
                            "Source covariance must be symmetric"
                        ) from error
                    if (
                        not math.isfinite(left)
                        or not math.isfinite(right)
                        or abs(left - right) > tolerance
                    ):
                        raise ValueError("Source covariance must be symmetric")
        with np.errstate(over="raise", under="raise", invalid="raise", divide="raise"):
            try:
                correlation = array / scales[:, None] / scales[None, :]
                if np.any((array != 0) & (correlation == 0)):
                    raise _LinkedUncertaintyError(
                        "numeric_range",
                        "Covariance normalization outside qualified range",
                    )
                if not np.allclose(correlation, correlation.T, rtol=0, atol=tolerance):
                    raise ValueError("Source covariance must be symmetric")
                factor = np.linalg.cholesky(correlation / 2 + correlation.T / 2)
                scaled = self.jacobian * scales
                if np.any((self.jacobian != 0) & (scaled == 0)):
                    raise _LinkedUncertaintyError(
                        "numeric_range",
                        "Linked covariance scaling outside qualified range",
                    )
                image = scaled @ factor
                covariance = image @ image.T
                if np.any(np.any(image != 0, axis=1) & (np.diag(covariance) == 0)):
                    raise _LinkedUncertaintyError(
                        "numeric_range",
                        "Linked variance underflow outside qualified range",
                    )
            except np.linalg.LinAlgError as error:
                raise _LinkedUncertaintyError(
                    "source_outside_bank",
                    "Source covariance is outside the positive-definite bank",
                ) from error
            except FloatingPointError as error:
                raise _LinkedUncertaintyError(
                    "numeric_range",
                    "Linked covariance outside the positive-definite float64 bank",
                ) from error
        return _frozen(covariance)


def _validate_linked_plan(plan, definition):
    """Validate declaration identity before any expected numerical refusal."""
    if isinstance(plan, _UnitBackendPlan):
        plan = plan.unit_plan
    unit_plan = plan if isinstance(plan, _UnitParameterPlan) else None
    plan = unit_plan.plan if unit_plan is not None else plan
    if not isinstance(plan, _ParameterPlan) or plan.fallback:
        raise ValueError("Linked differentials require a qualified canonical plan")
    if _scalar_definition_signature(definition) != plan.definition_signature:
        raise ValueError("Parameter definition changed since differential preparation")
    for _, _, identifier, _, vary, bounds, linked in plan.sources:
        parameter = _parameter(definition, identifier)
        if (
            parameter.vary != vary
            or tuple(parameter.bounds) != bounds
            or (linked and vary)
        ):
            raise ValueError("Parameter configuration is outside the differential bank")
    return plan, unit_plan


def _prepare_linked_parameter_map(plan, definition, targets, *, reported_values=None):
    """Differentiate explicit linked targets in canonical physical magnitudes."""
    plan, unit_plan = _validate_linked_plan(plan, definition)
    resolved = (
        (unit_plan or plan).resolve(definition) if reported_values is None else None
    )
    targets = tuple(targets)
    linked = {source[2]: source for source in plan.sources if source[-1]}
    if (
        not targets
        or len(set(targets)) != len(targets)
        or any(t not in linked for t in targets)
    ):
        raise ValueError("Targets must be distinct canonical linked identifiers")
    if reported_values is not None and (
        not isinstance(reported_values, Mapping)
        or not set(targets) <= set(reported_values)
    ):
        raise ValueError("Reported values must cover the selected canonical targets")
    free = tuple(p.identifier for p in plan.parameters if not p.fixed)
    columns = {identifier: index for index, identifier in enumerate(free)}
    factors = (
        {identifier: factor for identifier, _, factor in unit_plan.declarations}
        if unit_plan
        else {}
    )
    output_factors = dict(unit_plan.expression_factors) if unit_plan else {}
    namespace = {f.symbol: _function(f) for f in plan.functions}
    steps = {step.symbol: step for step in plan.expressions}
    needed = {linked[identifier][1] for identifier in targets}
    pending = list(needed)
    while pending:
        for symbol in set(steps[pending.pop()].code.co_names) & steps.keys() - needed:
            needed.add(symbol)
            pending.append(symbol)
    inputs = {name for symbol in needed for name in steps[symbol].code.co_names}
    for _, symbol, identifier, *_, reference in plan.sources:
        if not reference and symbol in inputs:
            value = _scalar(
                _parameter(definition, identifier).value, factors.get(identifier, 1.0)
            )
            gradient = np.zeros(len(free))
            if identifier in columns:
                gradient[columns[identifier]] = factors.get(identifier, 1.0)
            namespace[symbol] = _Differential(
                value,
                gradient,
                identifier in columns,
                calculated=factors.get(identifier, 1.0) != 1,
            )
    for step in plan.expressions:
        if step.symbol not in needed:
            continue
        try:
            with np.errstate(
                over="raise", under="raise", invalid="raise", divide="raise"
            ):
                value = eval(step.code, {"__builtins__": {}}, namespace)  # noqa: S307
                namespace[step.symbol] = (
                    value
                    if isinstance(value, _Differential)
                    else _Differential(value, np.zeros(len(free)))
                )
        except (ValueError, ArithmeticError, TypeError) as error:
            status = (
                error.status
                if isinstance(error, _LinkedUncertaintyError)
                else "numeric_range"
            )
            raise _LinkedUncertaintyError(
                status, f"Unqualified linked differential for {step.name!r}: {error}"
            ) from error
    values, gradients = [], []
    for identifier in targets:
        key, symbol, *_ = linked[identifier]
        dual = namespace[symbol]
        factor = output_factors.get(key, 1.0)
        values.append(
            _parameter(resolved, identifier).value
            if reported_values is None
            else _scalar(reported_values[identifier], 1.0)
        )
        with np.errstate(over="raise", invalid="raise"):
            gradient = dual.gradient * factor
        if np.any((dual.gradient != 0) & (gradient == 0)):
            raise _LinkedUncertaintyError(
                "numeric_range",
                f"Linked derivative conversion outside range for {key!r}",
            )
        gradients.append(gradient)
    return _LinkedParameterMap(targets, free, values, gradients)
