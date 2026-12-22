"""Scalar functions for explicit typed models and private unit qualification."""

import ast
import io
import math
import re
import tokenize
from copy import deepcopy
from dataclasses import dataclass
from dataclasses import replace

from spectrochempy.analysis.curvefitting._model_evaluation import (
    _UnrepresentableTrialError,
)


@dataclass(frozen=True)
class _ExpressionFunction:
    name: str
    symbol: str

    @property
    def arity(self):
        return 1

    def __call__(self, value):
        value = float(value)
        if not math.isfinite(value):
            raise _UnrepresentableTrialError(
                f"{self.name} requires a finite real argument"
            )
        try:
            result = getattr(math, self.name)(value)
        except OverflowError as error:
            raise _UnrepresentableTrialError(
                f"{self.name} argument outside qualified domain"
            ) from error
        except ValueError as error:
            raise ValueError(
                f"{self.name} argument outside qualified domain"
            ) from error
        if not math.isfinite(result) or (self.name == "exp" and result == 0):
            raise _UnrepresentableTrialError(
                f"{self.name} result outside qualified range"
            )
        return result

    def derivative(self, value):
        """Local magnitude reference only; does not propagate fit uncertainties."""
        value = float(value)
        result = self(value)
        if self.name == "sqrt":
            if result == 0:
                raise ValueError("sqrt derivative is nonregular at zero")
            derivative = 0.5 / result
        elif self.name == "log":
            derivative = 1.0 / value
        else:
            derivative = result
        if not math.isfinite(derivative):
            raise ValueError(f"{self.name} derivative outside qualified range")
        return derivative

    def output_unit(self, unit):
        if self.name == "sqrt":
            return unit**0.5
        if not unit.dimensionless:
            raise ValueError(
                f"{self.name} requires an explicitly dimensionless argument"
            )
        return unit**0

    def gradient(self, value):
        return (self.derivative(value),)


@dataclass(frozen=True)
class _PrivateExpressionFunction:
    """
    Declare a qualified pure scalar function, copied and bound per plan.

    ``function`` owns value, physical gradient and output-unit qualification.
    This protocol carries existing private qualifications; it is not a public
    registration mechanism or a qualification of arbitrary Python callables.
    """

    name: str
    arity: int
    function: object
    symbol: str = ""

    def __call__(self, *values):
        if len(values) != self.arity:
            raise ValueError(f"{self.name} requires {self.arity} arguments")
        value = float(self.function(*values))
        if not math.isfinite(value):
            raise ValueError(f"{self.name} result outside qualified range")
        return value

    def gradient(self, *values):
        gradient = tuple(float(v) for v in self.function.gradient(*values))
        if len(gradient) != self.arity or not all(math.isfinite(v) for v in gradient):
            raise ValueError(f"{self.name} gradient outside qualified range")
        return gradient

    def output_unit(self, *units):
        return self.function.output_unit(*units)

    def derivative(self, value):
        return self.gradient(value)[0]


_FUNCTIONS = tuple(
    _ExpressionFunction(name, f"F{index}")
    for index, name in enumerate(("exp", "log", "sqrt"))
)


def _snapshot_expression_functions(functions):
    """Bind private names without mutating or shadowing the public registry."""
    prepared, names = [], {f.name for f in _FUNCTIONS}
    for index, function in enumerate(functions):
        if not isinstance(function, _PrivateExpressionFunction):
            raise TypeError("Private functions require explicit declarations")
        if (
            not isinstance(function.name, str)
            or re.fullmatch(r"[a-z][a-z0-9]*", function.name) is None
            or function.name in names
            or not isinstance(function.arity, int)
            or isinstance(function.arity, bool)
            or function.arity < 1
            or not callable(function.function)
            or not callable(getattr(function.function, "gradient", None))
            or not callable(getattr(function.function, "output_unit", None))
        ):
            raise ValueError(
                "Invalid, duplicate or reserved private function declaration"
            )
        names.add(function.name)
        prepared.append(replace(deepcopy(function), symbol=f"FP{index}"))
    return tuple(prepared)


def _normalize_functions(source, functions=_FUNCTIONS):
    """Bind call positions while preserving textual parentheses and precedence."""
    try:
        tree = ast.parse(source, mode="eval")
        functions = {function.name: function for function in functions}
        positions = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and not all(
                c.islower() or c.isdigit() for c in node.id
            ):
                raise ValueError("Unqualified input identifier")
            if isinstance(node, ast.Call):
                if (
                    not isinstance(node.func, ast.Name)
                    or node.func.id not in functions
                    or len(node.args) != functions[node.func.id].arity
                    or node.keywords
                ):
                    raise ValueError("Unqualified function call")
                positions[(node.func.lineno, node.func.col_offset)] = functions[
                    node.func.id
                ].symbol
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        return tokenize.untokenize(
            token._replace(string=positions.get(token.start, token.string))
            for token in tokens
        )
    except (SyntaxError, tokenize.TokenError) as error:
        raise ValueError("Unqualified expression syntax") from error
