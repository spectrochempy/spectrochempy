"""Composable Python declarations for the canonical one-dimensional fitting path."""

import ast
import inspect
import operator
import re
from collections.abc import MutableMapping
from copy import deepcopy
from numbers import Real

import numpy as np

from spectrochempy.analysis.curvefitting._callable_spec import _callable_models_spec
from spectrochempy.analysis.curvefitting._callable_units import _factor
from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._callable_units import _unit
from spectrochempy.analysis.curvefitting._expression_functions import _FUNCTIONS
from spectrochempy.analysis.curvefitting._model_evaluation import _call_model_function
from spectrochempy.analysis.curvefitting._model_evaluation import (
    _UnrepresentableTrialError,
)
from spectrochempy.analysis.curvefitting._model_units import _diagnostic_reference
from spectrochempy.analysis.curvefitting._model_units import _magnitude
from spectrochempy.analysis.curvefitting._model_units import _model_contract
from spectrochempy.analysis.curvefitting._model_units import _parameter_unit_maps
from spectrochempy.analysis.curvefitting._models import gaussianmodel
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec
from spectrochempy.analysis.curvefitting._modelspec import prepare_model
from spectrochempy.analysis.curvefitting._parameter_plan import _compile_parameter_plan
from spectrochempy.analysis.curvefitting._unit_parameter_plan import (
    _compile_unit_parameter_plan,
)

__all__ = ["Model", "LinearModel", "Parameter", "Parameters"]

_UNSET = object()
_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
_OPERATORS = {
    ast.Add: ("+", operator.add),
    ast.Sub: ("-", operator.sub),
    ast.Mult: ("*", operator.mul),
    ast.Div: ("/", operator.truediv),
    ast.Pow: ("**", operator.pow),
}


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real scalar magnitude")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


class Parameter:
    """
    Initial scalar configuration, separate from fitted values and uncertainties.

    Parameters
    ----------
    value : float or Quantity, optional
        Initial physical magnitude.
    min, max : float or Quantity or None, optional
        Inclusive physical bounds. None means unbounded.
    vary : bool, optional
        Whether the parameter is estimated. An expression implies False.
    expr : str or None, optional
        Arithmetic expression using full parameter names. Typed models also
        accept the qualified one-argument exp, log and sqrt functions.
    scale : {'lin', 'log'}, optional
        Estimation coordinate. Values and bounds remain physical magnitudes.
    log_reference : float or Quantity or None, optional
        Explicit positive reference in the same magnitude unit for log scale.
        Log declarations require a positive value and strictly positive min.
        A compatible SCP quantity is accepted when unit is declared.
    unit : str or Unit or None, optional
        Declared magnitude unit, read-only after construction. None is unknown.
        Values and bounds may be compatible scalar SCP quantities in typed mode.
    backend_unit : str or Unit or None, optional
        Explicit compatible calculation unit, required by typed models, including
        fixed and linked declarations. It does not reinterpret declared values.
    diagnostic_reference : Quantity or None, optional
        Positive scalar SCP quantity required for every free typed parameter.
        Used for diagnostic probes and covariance qualification, independently
        of log_reference. Fixed and linked parameters cannot declare it.
    """

    def __init__(
        self,
        value=0.0,
        *,
        min=None,
        max=None,
        vary=True,
        expr=None,
        scale="lin",
        log_reference=None,
        unit=None,
        backend_unit=None,
        diagnostic_reference=None,
    ):
        self._unit = None if unit is None else _unit(unit)
        self._backend_unit = backend_unit
        self._diagnostic_reference = diagnostic_reference
        self.value, self.min, self.max = value, min, max
        self.vary, self.expr = vary, expr
        self.scale, self.log_reference = scale, log_reference
        if expr is not None:
            self.vary = False
        self._validate()

    @property
    def unit(self):
        """Declared magnitude unit, or None for unknown; replace to change unit."""
        return getattr(self, "_unit", None)

    @property
    def backend_unit(self):
        """Explicit calculation unit; changing it preserves declared magnitudes."""
        return getattr(self, "_backend_unit", None)

    @property
    def diagnostic_reference(self):
        """Independent physical reference, distinct from the M2 log reference."""
        return deepcopy(getattr(self, "_diagnostic_reference", None))

    def _validate(self):
        unit = self.unit
        reference = getattr(self, "_diagnostic_reference", None)
        if unit is None:
            if self.backend_unit is not None or reference is not None:
                raise ValueError(
                    "backend_unit and diagnostic_reference require an explicit unit"
                )
            real = _real
        else:
            if self.backend_unit is not None:
                self._backend_unit = _unit(self.backend_unit)
                _factor(unit, self.backend_unit)
            self._diagnostic_reference = _diagnostic_reference(reference, unit)

            def real(value, name):
                return _magnitude(value, unit, name)

        self.scale = getattr(self, "scale", "lin")
        self.log_reference = getattr(self, "log_reference", None)
        if self.scale not in ("lin", "log"):
            raise ValueError("scale must be 'lin' or 'log'")
        if self.log_reference is not None:
            self.log_reference = real(self.log_reference, "log_reference")
        self.value = real(self.value, "value")
        self.min = None if self.min is None else real(self.min, "min")
        self.max = None if self.max is None else real(self.max, "max")
        if not isinstance(self.vary, (bool, np.bool_)):
            raise ValueError("vary must be boolean")
        if not self.vary and getattr(self, "_diagnostic_reference", None) is not None:
            raise ValueError(
                "Fixed and linked parameters cannot have diagnostic_reference"
            )
        if self.min is not None and self.max is not None and self.min >= self.max:
            raise ValueError(
                "min must be strictly smaller than max; use vary=False to fix"
            )
        if self.expr is not None:
            if not isinstance(self.expr, str) or not self.expr.strip():
                raise ValueError("expr must be a nonempty expression or None")
            if self.vary or self.min is not None or self.max is not None:
                raise ValueError("Expression parameters cannot vary or have bounds")
        elif (self.min is not None and self.value < self.min) or (
            self.max is not None and self.value > self.max
        ):
            raise ValueError("Initial value lies outside its bounds")
        if self.expr is not None and (
            self.scale != "lin" or self.log_reference is not None
        ):
            raise ValueError(
                "Expression parameters cannot declare independent coordinates"
            )
        if self.scale == "log":
            if self.log_reference is None or self.log_reference <= 0:
                raise ValueError(
                    "Log scale requires an explicit positive log_reference"
                )
            if self.value <= 0 or self.min is None or self.min <= 0:
                raise ValueError("Log scale requires a positive value and min > 0")
        elif self.log_reference is not None:
            raise ValueError("log_reference requires scale='log'")

    def set(
        self,
        *,
        value=_UNSET,
        min=_UNSET,
        max=_UNSET,
        vary=_UNSET,
        expr=_UNSET,
        scale=_UNSET,
        log_reference=_UNSET,
        backend_unit=_UNSET,
        diagnostic_reference=_UNSET,
    ):
        """
        Update initial configuration atomically and return this parameter.

        ``expr=None`` removes a link and makes the parameter free unless vary
        is supplied. An expression replaces independent bounds on the target.
        Log scale requires an explicit positive reference and positive domain.
        A link removes independent coordinates; selecting lin removes the reference
        unless a contradictory explicit reference is supplied.
        backend_unit changes calculation units without changing declared
        magnitudes. Fixing/linking clears diagnostic_reference unless supplied
        explicitly. To change unit, replace the complete declaration instead.
        """
        candidate = deepcopy(self)
        for name, supplied in (
            ("value", value),
            ("min", min),
            ("max", max),
            ("vary", vary),
            ("expr", expr),
            ("scale", scale),
            ("log_reference", log_reference),
            ("_backend_unit", backend_unit),
            ("_diagnostic_reference", diagnostic_reference),
        ):
            if supplied is not _UNSET:
                setattr(candidate, name, supplied)
        if expr is not _UNSET and vary is _UNSET:
            candidate.vary = expr is None
        if expr is not _UNSET and expr is not None:
            if min is _UNSET:
                candidate.min = None
            if max is _UNSET:
                candidate.max = None
            if scale is _UNSET:
                candidate.scale = "lin"
            if log_reference is _UNSET:
                candidate.log_reference = None
        if scale == "lin" and log_reference is _UNSET:
            candidate.log_reference = None
        if not candidate.vary and diagnostic_reference is _UNSET:
            candidate._diagnostic_reference = None
        candidate._validate()
        self.__dict__.update(candidate.__dict__)
        return self


class Parameters(MutableMapping):
    """
    Owned mapping of named initial Parameter configurations.

    Assignment copies a Parameter; reusing an object never creates a tie.
    Use ``expr`` to declare a relationship explicitly. Values are numerical
    magnitudes. Explicit units require a complete typed Model contract; without
    one the historical numerical-only interface remains unchanged. Log
    declarations require an explicit positive reference and the native 1D policy.
    """

    def __init__(self):
        self._data = {}

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        if not isinstance(key, str) or _NAME.fullmatch(key) is None:
            raise ValueError("Parameter names must be lowercase Python identifiers")
        if not isinstance(value, Parameter):
            raise TypeError("Parameters entries must be Parameter objects")
        owned = deepcopy(value)
        owned._validate()
        self._data[key] = owned

    def __delitem__(self, key):
        del self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def add(self, name, value=0.0, **options):
        """Add an independent or auxiliary parameter, rejecting duplicate names."""
        if name in self:
            raise ValueError(f"Duplicate parameter {name!r}")
        self[name] = Parameter(value, **options)
        return self[name]

    def copy(self):
        """Return an independent configuration copy."""
        return deepcopy(self)


class Model:
    """
    Wrap a scalar 1D function for Optimize and additive composition.

    Parameters
    ----------
    function : callable
        Receives a numerical coordinate vector followed by scalar positional
        parameters. Return a real vector on that grid, without normalization
        by Optimize. Parameter names must be lowercase Python identifiers;
        keyword-only and variadic arguments are rejected. Finite scalar defaults
        supply initial values; required parameters need make_params overrides.
    prefix : str, optional
        Empty, or a lowercase identifier ending in an underscore. Public names
        are prefix + function argument name. Each component needs a unique prefix.
    input_units : mapping or None, optional
        Explicit units of every original function argument, including the axis.
        Together with output_unit selects multiplicative typed 1D fitting.
        The function still receives numerical arrays and scalar magnitudes,
        with numerical scalar defaults in these units.
    output_unit : str or Unit or None, optional
        Unit of the returned numerical vector. Typed datasets must explicitly
        declare compatible axis and observation units. No unit is inferred.
    """

    def __init__(self, function, *, prefix="", input_units=None, output_unit=None):
        if not callable(function):
            raise TypeError("function must be callable")
        if not isinstance(prefix, str) or (
            prefix and (_NAME.fullmatch(prefix) is None or not prefix.endswith("_"))
        ):
            raise ValueError(
                "prefix must be empty or a lowercase identifier ending in '_'"
            )
        signature = list(inspect.signature(function).parameters.values())
        allowed = (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        if len(signature) < 2 or any(p.kind not in allowed for p in signature):
            raise ValueError(
                "A Model requires an axis and scalar positional parameters"
            )
        if any(_NAME.fullmatch(p.name) is None for p in signature[1:]):
            raise ValueError(
                "Function parameter names must be lowercase Python identifiers"
            )
        contract = _model_contract(function, input_units, output_unit)
        self._unit_contracts = None if contract is None else {prefix: contract}
        inputs = {} if contract is None else dict(contract[0])
        defaults = {}
        for p in signature[1:]:
            if contract is not None and p.default is not inspect.Parameter.empty:
                _scalar(p.default, 1.0)
            defaults[p.name] = (
                None
                if p.default is inspect.Parameter.empty
                else Parameter(p.default, unit=inputs.get(p.name))
            )
        self._parts = [(function, prefix, defaults)]

    def __add__(self, other):
        if not isinstance(other, Model):
            return NotImplemented
        compose_with_left = getattr(other, "_compose_with_left", None)
        if compose_with_left is not None:
            return compose_with_left(self)
        result = deepcopy(self)
        result._parts += deepcopy(other._parts)
        result._names()
        own, incoming = (
            getattr(self, "_unit_contracts", None),
            getattr(other, "_unit_contracts", None),
        )
        if (own is None) != (incoming is None):
            raise ValueError("Cannot compose typed and untyped models")
        if own is not None:
            result._unit_contracts.update(deepcopy(incoming))
        return result

    def _names(self):
        prefixes = [prefix for _, prefix, _ in self._parts]
        if len(prefixes) != len(set(prefixes)):
            raise ValueError("Component prefixes must be unique; no implicit sharing")
        names = [
            prefix + name for _, prefix, defaults in self._parts for name in defaults
        ]
        if len(names) != len(set(names)):
            raise ValueError("Component parameter names collide")
        return names

    def make_params(self, **values):
        """Create independent parameters; overrides accept scalars or Parameter objects."""
        self._names()
        unknown = set(values) - set(self._names())
        if unknown:
            raise ValueError(f"Unknown model parameters: {sorted(unknown)}")
        params = Parameters()
        for _, prefix, defaults in self._parts:
            for local, default in defaults.items():
                name = prefix + local
                definition = values.get(name, default)
                if definition is None:
                    raise ValueError(f"Parameter {name!r} requires an initial value")
                if isinstance(definition, Parameter):
                    if (
                        getattr(self, "_unit_contracts", None) is not None
                        and definition.unit is None
                    ):
                        raise ValueError(
                            f"Typed parameter override {name!r} requires an explicit unit"
                        )
                    params[name] = definition
                else:
                    configured = (
                        deepcopy(default)
                        if default is not None
                        else Parameter(
                            unit=None
                            if getattr(self, "_unit_contracts", None) is None
                            else dict(self._unit_contracts[prefix][0])[local]
                        )
                    )
                    params[name] = configured.set(value=definition)
        return params


def _gaussian(x, amplitude=1.0, center=0.0, width=1.0):
    if width <= 0:
        raise ValueError("Gaussian width must be strictly positive")
    return gaussianmodel().f(x, amplitude, center, width)


def _linear(x, slope=0.0, intercept=0.0):
    return slope * x + intercept


class _LinearFunction:
    def __init__(self, origin):
        self.origin = origin

    def __call__(self, x, slope=0.0, intercept=0.0):
        return slope * (x - self.origin) + intercept


class LinearModel(Model):
    """
    Additive slope*(x-origin) + intercept on coordinate magnitudes.

    The default origin is zero. This is an
    explicitly fitted component, without automatic intensity rescaling or
    baseline subtraction. Intercept uses intensity magnitudes, slope uses
    intensity per coordinate magnitude.
    """

    def __init__(self, *, prefix="", origin=0, axis_unit=None, signal_unit=None):
        if (axis_unit is None) != (signal_unit is None):
            raise ValueError("Typed models require explicit axis_unit and signal_unit")
        origin = (
            _real(origin, "origin")
            if axis_unit is None
            else _magnitude(origin, _unit(axis_unit), "origin")
        )

        options = {}
        if axis_unit is not None:
            axis, signal = _unit(axis_unit), _unit(signal_unit)
            options = {
                "input_units": {"x": axis, "slope": signal / axis, "intercept": signal},
                "output_unit": signal,
            }
        super().__init__(_LinearFunction(origin), prefix=prefix, **options)


def _expression_plan(params, names, *, typed=False, expression_functions=()):
    functions = {
        f.name: f for f in (*(_FUNCTIONS if typed else ()), *expression_functions)
    }
    if set(params) & {f.name for f in expression_functions}:
        raise ValueError("Private function names collide with parameter names")
    trees, dependencies = {}, {}
    for name, param in params.items():
        param._validate()
        if param.expr is None:
            continue
        if len(param.expr) > 4096:
            raise ValueError(f"Expression for {name!r} is too long")
        try:
            tree = ast.parse(param.expr, mode="eval").body
        except SyntaxError as error:
            raise ValueError(f"Invalid expression for {name!r}") from error
        trees[name] = tree
        dependencies[name] = set()

        def render(node, owner=name):
            if isinstance(node, ast.Name):
                if node.id not in params:
                    raise ValueError(f"Unknown expression target {node.id!r}")
                dependencies[owner].add(node.id)
                return f"({names[node.id]})"
            if isinstance(node, ast.Constant):
                if typed:
                    _magnitude(node.value, None, "Expression constant")
                    if isinstance(node.value, int):
                        return f"({node.value})"
                return f"({_real(node.value, 'Expression constant')!r})"
            if isinstance(node, ast.Call) and (
                isinstance(node.func, ast.Name)
                and node.func.id in functions
                and len(node.args) == functions[node.func.id].arity
                and not node.keywords
            ):
                return f"{node.func.id}({','.join(render(arg) for arg in node.args)})"
            if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
                return f"({render(node.left)} {_OPERATORS[type(node.op)][0]} {render(node.right)})"
            if isinstance(node, ast.UnaryOp) and isinstance(
                node.op, (ast.UAdd, ast.USub)
            ):
                return f"({'+' if isinstance(node.op, ast.UAdd) else '-'}{render(node.operand)})"
            raise ValueError(
                "Typed expressions accept names, numbers, +, -, *, /, **, parentheses "
                "and one-argument exp, log, sqrt calls"
                if typed
                else "Expressions accept names, numbers, +, -, *, /, ** and parentheses only"
            )

        if sum(1 for _ in ast.walk(tree)) > 128:
            raise ValueError(f"Expression for {name!r} is too complex")
        trees[name] = render(tree)
    done, active = set(), set()

    def visit(name):
        if name in active:
            raise ValueError(f"Cyclic parameter expression involving {name!r}")
        if name not in done:
            active.add(name)
            for dependency in dependencies.get(name, ()):
                visit(dependency)
            active.remove(name)
            done.add(name)

    for name in params:
        visit(name)
    return trees, dependencies


def _prepare_public_model(model, params):
    model = deepcopy(model)
    if params is None:
        params = model.make_params()
    if not isinstance(params, Parameters):
        raise TypeError("params must be a Parameters object")
    params = params.copy()
    missing = set(model._names()) - set(params)
    if missing:
        raise ValueError(f"Missing model parameters: {sorted(missing)}")
    validate_quantities = getattr(model, "_validate_computed_quantities", None)
    if validate_quantities is not None:
        validate_quantities(params)
    names = {}
    for index, name in enumerate(sorted(params)):
        digits = []
        number = index
        for _ in range(6):
            digits.append(chr(ord("a") + number % 26))
            number //= 26
        names[name] = "param" + "".join(reversed(digits))
    typed = getattr(model, "_unit_contracts", None) is not None
    unit_maps = _parameter_unit_maps(model, params, names)
    expression_functions = getattr(model, "_expression_functions", ())
    expressions, dependencies = _expression_plan(
        params, names, typed=typed, expression_functions=expression_functions
    )
    used = set(model._names())
    pending = list(used)
    while pending:
        for name in dependencies.get(pending.pop(), set()) - used:
            used.add(name)
            pending.append(name)
    if set(params) - used:
        raise ValueError(f"Unused auxiliary parameters: {sorted(set(params) - used)}")
    common = {
        names[name]: _ParamSpec(
            names[name], p.value, p.vary, (p.min, p.max), expressions.get(name)
        )
        for name, p in params.items()
    }
    functions, definitions = {}, {}
    for index, (function, prefix, defaults) in enumerate(model._parts):
        local_names = list(defaults)

        def adapter(x, *values, function=function):
            values = np.asarray(_call_model_function(function, x, *values))
            if (
                values.shape != x.shape
                or not np.issubdtype(values.dtype, np.number)
                or not np.isrealobj(values)
            ):
                raise ValueError(
                    "Model functions must return a finite real vector on the coordinate grid"
                )
            if not np.all(np.isfinite(values)):
                raise _UnrepresentableTrialError(
                    "Model functions must return a finite real vector on the coordinate grid"
                )
            return values

        arguments = [f"a{i}" for i in range(len(local_names))]
        adapter.__signature__ = inspect.Signature(
            [
                inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for n in ["x", *arguments]
            ]
        )
        label = f"component{index}"
        functions[label] = adapter
        definitions[label] = {
            argument: _ParamSpec(argument, vary=False, reference=names[prefix + name])
            for argument, name in zip(arguments, local_names, strict=True)
        }
    spec, registry = _callable_models_spec(functions, definitions, common_params=common)
    for entry in registry.values():
        entry._handles_model_callback = True
    try:
        resolved = (
            (
                _compile_parameter_plan(
                    spec, expression_functions=expression_functions
                ).resolve(spec)
                if expression_functions
                else prepare_model(spec)
            )
            if unit_maps is None
            else _compile_unit_parameter_plan(
                spec, unit_maps[0], expression_functions=expression_functions
            ).resolve(spec)
        )
        for name, p in resolved.common_params.items():
            _real(p.value, f"Initial expression {name}")
        validate_resolved = getattr(model, "_validate_resolved_model", None)
        if validate_resolved is not None:
            validate_resolved(params, names, resolved)
        for function, prefix, _ in model._parts:
            if function is _gaussian:
                width = params[prefix + "width"]
                if resolved.common_params[names[prefix + "width"]].value <= 0:
                    raise ValueError("Gaussian width must be strictly positive")
                if width.vary and (width.min is None or width.min <= 0):
                    raise ValueError("A varying Gaussian width requires min > 0")
    except (ArithmeticError, TypeError) as error:
        raise ValueError("Invalid initial parameter expression") from error
    return model, params, names, spec, registry
