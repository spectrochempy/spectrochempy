"""Explicit versioned continuous scripts feeding the existing Python model graph."""

import ast
import re
from copy import deepcopy

from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._continuous_spec import (
    _lower_continuous_profiles,
)
from spectrochempy.analysis.curvefitting._modelspec import _ComponentSpec
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec

_SHAPES = {
    "GaussianModel": "gaussianmodel",
    "LorentzianModel": "lorentzianmodel",
    "PseudoVoigtModel": "pseudovoigtmodel",
    "VoigtModel": "voigtmodel",
    "LinearModel": "linearmodel",
    "ConstantModel": "constantmodel",
    "PolynomialModel": "polynomialmodel",
    "SigmoidModel": "sigmoidmodel",
}
_NAMES = re.compile(r"[a-z][a-z0-9_]*\Z")
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


class _ContinuousScriptError(ValueError):
    def __init__(self, number, text, message):
        self.line, self.text, self.message = number, text, message
        super().__init__(f"Line {number}: {message}\n  {text}")


def _script_conventions(text):
    if not isinstance(text, str):
        raise ValueError("A fitting script must be text")
    if "conventions" not in text.lower():
        return None, text
    significant = [
        (i, s.strip())
        for i, s in enumerate(text.splitlines(), 1)
        if s.strip() and not s.lstrip().startswith("#")
    ]
    markers = [
        (i, s) for i, s in significant if re.match(r"conventions(?:\s*:|\s*$)", s, re.I)
    ]
    if not markers:
        return None, text
    number, line = markers[0]
    if len(markers) != 1 or significant[0] != markers[0]:
        raise _ContinuousScriptError(
            number, line, "CONVENTIONS must appear once, before all declarations"
        )
    parts = line.split(":")
    if len(parts) != 2 or parts[1].strip() not in ("continuous-1", "legacy-1"):
        raise _ContinuousScriptError(
            number, line, "Unknown or missing script conventions version"
        )
    lines = text.splitlines(keepends=True)
    lines[number - 1] = "\n"
    return parts[1].strip(), "".join(lines)


def _number(text):
    if not _NUMBER.fullmatch(text):
        raise ValueError("Expected a finite real literal, not an expression")
    if re.fullmatch(r"[+-]?[0-9]+", text):
        _scalar(int(text), 1.0)
        return float(text)
    value = float(text)
    if value == 0 and any(digit in "123456789" for digit in re.split("[eE]", text)[0]):
        raise ValueError("Literal underflows the qualified float64 range")
    return _scalar(value, 1.0)


def _script_expression(text, owner):
    if len(text) > 4096:
        raise ValueError(f"Expression for {owner!r} is too long")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, RecursionError) as error:
        raise ValueError(f"Invalid expression for {owner!r}") from error
    allowed = (
        ast.Expression,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.UAdd,
        ast.USub,
    )
    if any(not isinstance(node, allowed) for node in ast.walk(tree)):
        raise ValueError(
            f"Expression for {owner!r} accepts arithmetic only; calls, attributes and indexing are not permitted"
        )
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            try:
                _number(ast.get_source_segment(text, node))
            except ValueError as error:
                raise ValueError(f"Expression for {owner!r}: {error}") from error


def _parse_continuous_script(text):
    kind, body = _script_conventions(text)
    if kind != "continuous-1":
        raise ValueError("Continuous scripts require CONVENTIONS: continuous-1")
    source = _FitModelSpec()
    current, destination = None, None
    locations, labels = {}, set()
    common_seen = False
    for number, raw in enumerate(body.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            if ":" not in line:
                raise ValueError("Expected a colon")
            key, value = (s.strip() for s in line.split(":", 1))
            if key.lower() == "common":
                if value or common_seen:
                    raise ValueError("COMMON must be unique and have no value")
                common_seen = True
                current, destination = None, source.common_params
            elif key.lower() == "model":
                if not _NAMES.fullmatch(value) or value in labels:
                    raise ValueError(
                        "MODEL requires a distinct lowercase Python identifier"
                    )
                labels.add(value)
                current = _ComponentSpec(value)
                source.components.append(current)
                destination = current.params
                locations[value] = (number, raw)
            elif key.lower() == "shape":
                if current is None or current.model_name or value not in _SHAPES:
                    raise ValueError(
                        "Each MODEL requires one supported public Model shape name"
                    )
                current.model_name = _SHAPES[value]
            else:
                if destination is None or key[:1] not in ("$", "*", ">"):
                    raise ValueError(
                        "Parameters require COMMON or MODEL and a $, * or > prefix"
                    )
                name = key[1:].strip()
                if not _NAMES.fullmatch(name) or name in destination:
                    raise ValueError(
                        "Parameter names must be distinct lowercase Python identifiers"
                    )
                if key[0] == ">":
                    if not value:
                        raise ValueError("A linked parameter requires an expression")
                    owner = name if current is None else current.label + "_" + name
                    _script_expression(value, owner)
                    parameter = _ParamSpec(name, vary=False, reference=value)
                else:
                    parts = [s.strip() for s in value.split(",")]
                    if len(parts) not in (1, 3):
                        raise ValueError("Expected value or value, min, max")
                    bounds = (
                        (None, None)
                        if len(parts) == 1
                        else tuple(
                            None if s.lower() == "none" else _number(s)
                            for s in parts[1:]
                        )
                    )
                    parameter = _ParamSpec(
                        name, _number(parts[0]), key[0] == "$", bounds
                    )
                destination[name] = parameter
                full = name if current is None else current.label + "_" + name
                locations[full] = (number, raw)
        except ValueError as error:
            raise _ContinuousScriptError(number, raw, str(error)) from error
    try:
        _lower_continuous_profiles(source)
    except (ValueError, TypeError, RecursionError) as error:
        detail = (
            "Declaration graph exceeds the supported nesting depth"
            if isinstance(error, RecursionError)
            else str(error)
        )
        context = "; ".join(
            f"{name} at line {loc[0]}" for name, loc in locations.items()
        )
        parameters = list(source.common_params.items()) + [
            (c.label + "_" + name, spec)
            for c in source.components
            for name, spec in c.params.items()
        ]
        quoted = re.findall(r"'([a-z][a-z0-9_]*)'", str(error))
        owners = [name for name, spec in parameters if name in quoted]
        if not owners:
            owners = [
                name
                for name, spec in parameters
                if spec.reference
                and any(
                    re.search(r"\b" + re.escape(target) + r"\b", spec.reference)
                    for target in quoted
                )
            ]
        if not owners:
            owners = [
                name
                for name, spec in parameters
                if spec.reference
                and re.search(r"[\[\]'<>=&|]|[a-z][a-z0-9_]*\s*[.(]", spec.reference)
            ]
        number, raw = (
            locations[owners[0]] if owners else next(iter(locations.values()), (1, ""))
        )
        raise _ContinuousScriptError(number, raw, f"{detail} ({context})") from error
    return source


def _render_continuous_script(source, values):
    source = deepcopy(source)
    lines = ["CONVENTIONS: continuous-1"]

    def parameters(params, prefix=""):
        for name, spec in params.items():
            if spec.reference is not None:
                lines.append(f"    > {name}: {spec.reference}")
            else:
                value = values[prefix + name] if spec.vary else spec.value
                literal = repr(_scalar(value, 1.0))
                bounds = [
                    "none" if b is None else repr(_scalar(b, 1.0)) for b in spec.bounds
                ]
                lines.append(
                    f"    {'$' if spec.vary else '*'} {name}: {literal}, {bounds[0]}, {bounds[1]}"
                )

    if source.common_params:
        lines.append("COMMON:")
        parameters(source.common_params)
    shapes = {v: k for k, v in _SHAPES.items()}
    for component in source.components:
        lines.extend(
            [f"MODEL: {component.label}", f"shape: {shapes[component.model_name]}"]
        )
        parameters(component.params, component.label + "_")
    return "\n".join(lines) + "\n"
