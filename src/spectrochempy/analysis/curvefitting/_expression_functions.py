"""Candidate scalar functions for private M4 qualification, never public dispatch."""

import ast
import io
import math
import tokenize
from dataclasses import dataclass


@dataclass(frozen=True)
class _ExpressionFunction:
    name: str
    symbol: str

    def __call__(self, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{self.name} requires a finite real argument")
        try:
            result = getattr(math, self.name)(value)
        except (ValueError, OverflowError) as error:
            raise ValueError(
                f"{self.name} argument outside qualified domain"
            ) from error
        if not math.isfinite(result) or (self.name == "exp" and result == 0):
            raise ValueError(f"{self.name} result outside qualified range")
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


_FUNCTIONS = tuple(
    _ExpressionFunction(name, f"F{index}")
    for index, name in enumerate(("exp", "log", "sqrt"))
)


def _normalize_functions(source):
    """Bind call positions while preserving textual parentheses and precedence."""
    try:
        tree = ast.parse(source, mode="eval")
        functions = {function.name: function.symbol for function in _FUNCTIONS}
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
                    or len(node.args) != 1
                    or node.keywords
                ):
                    raise ValueError("Unqualified function call")
                positions[(node.func.lineno, node.func.col_offset)] = functions[
                    node.func.id
                ]
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        return tokenize.untokenize(
            token._replace(string=positions.get(token.start, token.string))
            for token in tokens
        )
    except (SyntaxError, tokenize.TokenError) as error:
        raise ValueError("Unqualified expression syntax") from error
