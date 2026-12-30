"""NDMath class - Mathematical operations for N-dimensional arrays."""

# Standard library imports
import builtins
import copy as cpy
import functools
import inspect
import operator
import re
import sys
from collections.abc import Callable
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from fractions import Fraction
from typing import Any
from typing import TypeVar

# Third-party imports
import numpy as np

# Local imports
from spectrochempy.core.dataset.basearrays.ndarray import NDArray
from spectrochempy.core.units import DimensionalityError
from spectrochempy.core.units import Quantity
from spectrochempy.core.units import ur
from spectrochempy.utils._logging import error_
from spectrochempy.utils.constants import NOMASK
from spectrochempy.utils.constants import TYPE_COMPLEX
from spectrochempy.utils.exceptions import CoordinatesMismatchError
from spectrochempy.utils.objects import OrderedSet
from spectrochempy.utils.print import _local_numpyprintoptions

__all__ = []
__dataset_methods__ = []

_COORDINATE_LENGTH_SCALES = {
    "meter": 1,
    "centimeter": 100,
    "millimeter": 1000,
    "micrometer": 10**6,
    "nanometer": 10**9,
}
_COORDINATE_UNIT_SCALES = {
    **{
        ur.Unit(name): ("length", Fraction(1, scale))
        for name, scale in _COORDINATE_LENGTH_SCALES.items()
    },
    **{
        ur.Unit(name) ** -1: ("wavenumber", Fraction(scale))
        for name, scale in _COORDINATE_LENGTH_SCALES.items()
    },
    **{
        ur.Unit(name): ("time", Fraction(1, scale))
        for name, scale in (
            ("second", 1),
            ("millisecond", 1000),
            ("microsecond", 10**6),
            ("nanosecond", 10**9),
        )
    },
}
_COORDINATE_TOLERANCE = Fraction(3, 2000)

# Type variables
ArrayLike = np.ndarray | NDArray
DType = TypeVar("DType", bound=np.dtype[Any])

# Keyword arguments accepted but ignored by reduction methods. They belong to
# the numpy reduction protocol (``numpy.all``, ``numpy.sum``, ... forward them
# to the underlying ``.all()``/``.sum()`` methods) and are not supported by the
# spectrochempy reductions, which return new objects.
_NUMPY_REDUCTION_KWARGS = frozenset(
    {"keepdims", "out", "initial", "where", "returned"},
)

# --- M1 / M2 family classification ------------------------------------------
# M1: multi-axis reductions — accept tuple/list selectors.
# M2: single-axis reductions — reject tuple/list selectors.
# Derived from the accepted RFC (dimension-selection-policy-rfc.md).
_M1_METHODS = frozenset(
    {
        "mean",
        "sum",
        "std",
        "var",
        "ptp",
        "amax",
        "amin",
        "all",
        "any",
        "average",
    }
)
_M2_METHODS = frozenset(
    {
        "argmax",
        "argmin",
        "cumsum",
        "coordmax",
        "coordmin",
    }
)

_STRUCTURED_REDUCTION_METHODS = frozenset({"mean", "std", "sum", "var"})
_REDUCTION_HISTORY_LABELS = {
    "rms": "Root mean square",
    "mean": "Mean",
    "std": "Standard deviation",
    "sum": "Sum",
    "var": "Variance",
}


def _reduce_method(method: Callable) -> Callable:
    # Decorator that sets the reduce flag to true for _from_numpy decorator.
    # Must be placed above this decorator.
    # Example:
    #    @_reduce_method
    #    @_from_numpy_method
    #    def somefunction(...):
    method.reduce = True
    return method


def _construct_spacing_samples(cls, values, dtype, **kwargs):
    from spectrochempy.core.dataset.coord import Coord  # noqa: PLC0415

    if issubclass(cls, Coord) and dtype is not None and np.dtype(dtype).kind in "iu":
        coord = cls(values, dtype=dtype, **kwargs)
        coord._dtype = None
        return coord
    return cls(values, **kwargs)


class _from_numpy_method:
    # Decorator that wraps numpy methods for NDArray classes.
    # Assumes signature starts with (cls, ...).
    # Second positional arg can be 'dataset' to indicate method applies to dataset.

    reduce = False

    def __init__(self, method: Callable):
        self.method = method

    def __get__(self, instance: Any, cls: type) -> Callable:
        @functools.wraps(self.method)
        def func(*args: Any, **kwargs: Any) -> Any:
            # Delayed import to avoid circular reference
            from spectrochempy.core.dataset.basearrays.ndarray import NDArray
            from spectrochempy.core.dataset.coord import Coord
            from spectrochempy.core.dataset.coord import _require_real_values
            from spectrochempy.core.dataset.nddataset import NDDataset

            method = self.method.__name__
            pars = inspect.signature(self.method).parameters

            args = list(args)
            klass = NDDataset  # by default
            new = klass()

            if "dataset" not in pars:
                if instance is not None:
                    klass = type(instance)
                elif issubclass(cls, NDDataset | Coord):
                    klass = cls
                else:
                    # Probably a call from the API !
                    # We return a NDDataset class constructor
                    klass = NDDataset
            elif instance is not None:
                # the call is made as an attributes of the instance
                # instance.method(...)
                new = instance.copy()
                args.insert(0, new)
            else:
                dataset = cpy.copy(args[0])
                try:
                    # call as a classmethod
                    # class.method(dataset, ...)
                    new = cls(dataset)
                except TypeError:
                    if issubclass(cls, NDMath):
                        # Probably a call from the API !
                        # scp.method(dataset, ...)
                        new = dataset
                        if not isinstance(new, NDArray):
                            # we have only an array-like dataset
                            # make a NDDataset object from it
                            new = NDDataset(dataset)

            argpos = []
            dim_pos = None

            for par in pars.values():
                if par.name in [
                    "self",
                    "cls",
                    "kwargs",
                ]:  # or (par.name == 'dataset' and instance is not None):
                    continue
                if par.name == "dim" and par.default is None:
                    dim_pos = len(argpos)
                value = args.pop(0) if args else kwargs.pop(par.name, par.default)
                if issubclass(klass, Coord) and par.name in {
                    "start",
                    "stop",
                    "step",
                    "base",
                }:
                    # NumPy factories may cast these values before building the Coord.
                    _require_real_values(value)
                argpos.append(value)

            # in principle args should be void at this point
            assert not args  # noqa: S101

            # -----------------------------
            # Creation from scratch methods
            # -----------------------------
            if "dataset" not in pars:
                # separate object keyword from other specific to the function
                kw = {}
                keys = klass()._attributes_()
                if issubclass(klass, Coord):
                    keys = [*keys, "rounding"]
                for k in list(kwargs.keys())[:]:
                    if k not in keys:
                        kw[k] = kwargs[k]
                        del kwargs[k]
                kwargs["kw"] = kw
                # now call the np function and make the object
                new = self.method(klass, *argpos, **kwargs)
                if new._implements("NDDataset"):
                    new.history = f"Created using method : {method}"  # (args:{argpos},
                    # kwargs:{kwargs})'
                return new

            # -----------------------------
            # Create from an existing array
            # ------------------------------
            # For methods declaring a `dim` selector (default None), `axis`
            # and `dims` keywords are aliases of `dim`. Only one effective
            # (non-None) selector is allowed, and unknown keywords raise
            # instead of being silently stored as attributes.
            if dim_pos is not None:
                for keyword in ("axis", "dims"):
                    if keyword in kwargs:
                        selector = kwargs.pop(keyword)
                        if argpos[dim_pos] is not None and selector is not None:
                            raise TypeError(
                                f"{method}() got conflicting dimension selectors: "
                                f"`{keyword}` cannot be used together with `dim` "
                                f"(got `dim={argpos[dim_pos]!r}` and "
                                f"`{keyword}={selector!r}`). Use only one of "
                                "`dim`, `dims` or `axis`.",
                            )
                        if selector is not None:
                            argpos[dim_pos] = selector
                unknown = [
                    k
                    for k in kwargs
                    if k not in new._attributes_() and k not in _NUMPY_REDUCTION_KWARGS
                ]
                if unknown:
                    raise TypeError(
                        f"{method}() got an unexpected keyword argument {unknown[0]!r}",
                    )

                # --- Single-axis rejection (M2 family) -----------------------
                # M2 methods (argmax, argmin, cumsum, coordmax, coordmin) are
                # intrinsically one-dimensional and must not accept tuple/list
                # selectors.  M1 methods (mean, sum, etc.) accept them.
                method_name = method.split(".")[-1]  # e.g. "mean" from "NDMath.mean"
                if method_name in _M2_METHODS:
                    sel = argpos[dim_pos]
                    if sel is not None and isinstance(sel, (list, tuple)):
                        raise TypeError(
                            f"{method}() accepts only a single dimension "
                            f"selector. Tuple/list selectors are not "
                            f"supported. Got {sel!r}.",
                        )

                # M1 methods may receive tuple/list selectors.  Flag the
                # copy so that get_axis allows multi-axis resolution.
                if method_name in _M1_METHODS:
                    new._allow_multiple_dim = True

            # Replace some attribute according to the kwargs
            for k, v in list(kwargs.items())[:]:
                if k != "units":
                    setattr(new, k, v)
                    del kwargs[k]
                else:
                    new.ito(v, force=True)
                    del kwargs[k]

            # Be sure that the dataset passed to the numpy function are a numpy
            # (masked) array
            if isinstance(argpos[0], NDDataset | Coord):
                # argpos[0] = argpos[0].real.masked_data
                argpos[0] = argpos[0].masked_data

            # Check for plugin-provided override for this numpy method
            from spectrochempy.plugins import manager as manager_module  # noqa: PLC0415

            handler = manager_module.plugin_manager.registry.get_handler(
                f"ndmath.numpy_method.{method}"
            )
            if handler is not None:
                result = handler(new, *argpos, **kwargs)
                if result is not None:
                    return result

            # case of creation like method
            # ...........................

            if not self.reduce:  # _like' in method:
                new = self.method(new, *argpos)
                if new._implements("NDDataset"):
                    new.history = f"Created using method : {method}"  # (args:{argpos},
                    # kwargs:{kw})'
                return new

            # reduce methods
            # .................

            # apply the numpy operator on the masked data
            new = self.method(new, *argpos)

            if not isinstance(new, NDDataset | Coord):
                # if a numpy array or a scalar is returned after reduction
                return new

            # # particular case of functions that returns Dataset with no coordinates
            # if dim is None and method in ['sum', 'trapz', 'prod', 'mean', 'var', 'std']:
            #     # delete all coordinates
            #     new._coordset = None

            if method not in _STRUCTURED_REDUCTION_METHODS:
                new.history = f"Dataset resulting from application of `{method}` method"
            return new

        return func


def _reduce_dims(cls, dim, keepdims=False):
    dims = cls.dims
    new_coordset = None
    if hasattr(cls, "coordset"):
        coordset = cls.coordset
        if dim is not None:
            # Normalise to a list so that multi-axis selectors are handled
            # uniformly — each dimension is reduced individually.
            dim_list = dim if isinstance(dim, list) else [dim]
            if coordset is not None:
                # Reduce each dimension individually through the coordset
                # lifecycle (keeps keepdims semantics correct per-dim).
                cs = coordset
                for d in dim_list:
                    cs = cs._reduce_dim(d, keepdims=keepdims)
                new_coordset = cs
                if not keepdims:
                    for d in dim_list:
                        dims.remove(d)
            elif not keepdims:
                for d in dim_list:
                    dims.remove(d)
        else:
            # dim being None we eventually remove the coordset
            new_coordset = None

    return dims, new_coordset


def _append_reduction_history(
    dataset,
    *,
    operation,
    requested_dim,
    resolved_dim,
    source_dims,
    keepdims,
    dtype=None,
    ddof=None,
):
    """Append one structured entry for a successful dataset reduction."""
    requested_dims = (
        None
        if requested_dim is None
        else list(requested_dim)
        if isinstance(requested_dim, list | tuple)
        else [requested_dim]
    )
    resolved_dims = (
        source_dims
        if resolved_dim is None
        else list(resolved_dim)
        if isinstance(resolved_dim, list | tuple)
        else [resolved_dim]
    )
    all_dimensions = len(resolved_dims) == len(source_dims) and set(
        resolved_dims
    ) == set(source_dims)

    label = _REDUCTION_HISTORY_LABELS[operation]
    if all_dimensions:
        message = f"{label} computed over all dimensions"
    elif len(resolved_dims) == 1:
        message = f"{label} computed along {resolved_dims[0]}"
    else:
        message = (
            f"{label} computed along {', '.join(resolved_dims[:-1])} and "
            f"{resolved_dims[-1]}"
        )

    parameters = {
        "requested_dims": requested_dims,
        "resolved_dims": resolved_dims,
        "all_dimensions": all_dimensions,
        "keepdims": keepdims,
    }
    if dtype is not None:
        parameters["dtype"] = str(np.dtype(dtype))
    if ddof is not None:
        parameters["ddof"] = ddof

    dataset._append_history_entry(
        operation=operation,
        parameters=parameters,
        message=message,
    )


def _get_name(x):
    with _local_numpyprintoptions():
        return str(x.name if hasattr(x, "name") else x)


def _history_operand(value, role):
    """Describe one arithmetic operand without retaining the live object."""
    if hasattr(value, "_implements") and value._implements("NDDataset"):
        title = getattr(value, "_title", None)
        return {
            "role": role,
            "kind": "NDDataset",
            "name": value.name or None,
            "title": None if title == "<untitled>" else title,
            "shape": list(value.shape),
        }
    if np.isscalar(value):
        scalar = value.item() if isinstance(value, np.generic) else value
        if isinstance(scalar, str | int | float | bool) or scalar is None:
            return {"role": role, "kind": "scalar", "value": scalar}
        return {
            "role": role,
            "kind": "scalar",
            "description": f"{type(scalar).__name__} value not stored",
        }
    return {
        "role": role,
        "kind": type(value).__name__,
        "description": f"{type(value).__name__} operand not stored",
    }


# --------------------------------------------------------------------------------------
# Arithmetic title semantics
#
# Single shared rule engine implementing the accepted arithmetic-title-semantics
# policy (families T1/T1b/T2/T3/T4/T5):
#   - T1/T1b identity-preserving operations keep the source title verbatim;
#   - T2/T3 unary transforms compose ``opname(source)``;
#   - T4 dataset<->scalar additive and dimensionless-scaling operations keep the
#     source title verbatim; ``ds ** p`` composes ``power(source, canon(p))``;
#   - T5 dataset-dataset additive keeps identical titles and composes different
#     ones; product/ratio always compose ``opname(left, right)``;
#   - scalar operands entering a composition use the canonical scalar formatter;
#   - composed titles longer than the limit collapse to an absent title;
#   - any operation (or operand) outside the normed table yields an absent
#     title: nothing is ever preserved or fabricated silently.
# Operators and ufuncs share this engine so both paths produce identical titles.
# The engine applies to NDDataset/NDArray results only; Coord title semantics
# are governed elsewhere (CoordSet display default) and are left untouched.
# --------------------------------------------------------------------------------------

# Max length (in Unicode code points) of a composed title (policy section 6).
_TITLE_LIMIT = 120

# T1/T1b: identity-preserving operations -- title preserved verbatim.
_TITLE_PRESERVE = frozenset(
    {
        "negative",
        "absolute",
        "abs",
        "fabs",
        "positive",
        "rint",
        "floor",
        "ceil",
        "trunc",
        "fix",
    }
)

# T2/T3: domain-changing unary transforms -- compose ``opname(source)``.
_TITLE_COMPOSE_UNARY = frozenset(
    {
        "square",
        "sqrt",
        "reciprocal",
        "log",
        "log2",
        "log10",
        "log1p",
        "exp",
        "exp2",
        "expm1",
        "sin",
        "cos",
        "tan",
        "arcsin",
        "arccos",
        "arctan",
        "sinh",
        "cosh",
        "tanh",
        "arcsinh",
        "arccosh",
        "arctanh",
    }
)

# T5 additive family (units-compatible operations behaving like add):
# identical operand titles preserved, different ones composed, a scalar
# operand keeps the dataset context verbatim (T4). Normed to add/subtract.
_TITLE_ADDITIVE = frozenset({"add", "subtract"})

# T5 product/ratio family: compose ``opname(left, right)`` between datasets;
# a scalar operand rescales and keeps the dataset context verbatim (T4).
# Normed to multiply/divide only.
_TITLE_RATIO = frozenset({"multiply", "divide"})

# ``power`` composes ``power(left, right)`` with both operands (T4/T5).
_TITLE_POWER = "power"

# Operator-name -> normalized ufunc-name mapping so that operators and ufuncs
# produce the identical composed title (``ds ** 2`` == ``np.power(ds, 2)``).
# ``np.true_divide`` and ``np.divide`` share the ufunc name ``divide``;
# ``np.mod`` and ``np.remainder`` share the ufunc name ``remainder``.
# In-place operators map to their plain canonical names (``iadd`` -> ``add``).
_CANONICAL_OP_NAME = {
    "add": "add",
    "sub": "subtract",
    "mul": "multiply",
    "truediv": "divide",
    "floordiv": "floor_divide",
    "mod": "remainder",
    "pow": "power",
    "iadd": "add",
    "isub": "subtract",
    "imul": "multiply",
    "itruediv": "divide",
    "ifloordiv": "floor_divide",
    "ipow": "power",
    "neg": "negative",
    "pos": "positive",
    "abs": "absolute",
}


def _preserves_uniform_coord(coord, fname, operands, data):
    """Recognize scalar affine operations on an unchanged generated grid."""
    name = _CANONICAL_OP_NAME.get(fname, fname)
    if name not in {"negative", "positive"}:
        if name not in {"add", "subtract", "multiply", "divide"}:
            return False
        if operands[0] is coord:
            other = operands[1]
        elif name != "divide":
            other = operands[0]
        else:
            return False  # scalar / coordinate is nonlinear
        magnitude = other.magnitude if isinstance(other, Quantity) else other
        # Elementwise sums and differences of two uniform axes are affine.
        if np.ndim(magnitude) != 0 and not (
            name in {"add", "subtract"}
            and isinstance(other, type(coord))
            and other.shape == coord.shape
            and other._has_uniform_grid()
        ):
            return False

    # A shift or scale can exceed the resolution of the output dtype.
    return (
        coord._has_uniform_grid()
        and data.dtype.kind in "iuf"
        and np.all(np.isfinite(data))
        and (
            np.all(data[1:] > data[:-1])
            or np.all(data[1:] < data[:-1])
            or np.all(data == data[0])
        )
    )


def _has_stale_integer_grid(operands):
    return builtins.any(
        getattr(operand, "_integer_float_grid", None) is not None
        and not operand._has_integer_float_grid()
        for operand in operands
    )


def _narrow_integer_coord_result(values, source_dtype):
    low, high = builtins.min(values), builtins.max(values)
    source_limits = np.iinfo(source_dtype)
    if source_limits.min <= low <= high <= source_limits.max:
        return values.astype(source_dtype)
    signed = np.iinfo(np.int64)
    if signed.min <= low <= high <= signed.max:
        return values.astype(np.int64)
    if 0 <= low <= high <= np.iinfo(np.uint64).max:
        return values.astype(np.uint64)
    return values.astype(float)


def _is_real_scalar(value):
    return isinstance(value, (int, float, np.integer, np.floating)) or (
        isinstance(value, np.ndarray) and value.ndim == 0 and value.dtype.kind in "iuf"
    )


def _reflect_integer_coord_subtraction(returntype, coord, scalar):
    return (
        returntype == "Coord"
        and coord.dtype is not None
        and (
            coord.dtype.kind == "u"
            or (coord.dtype.kind == "i" and coord._dtype is None)
        )
        and _is_real_scalar(scalar)
    )


class _PreserveTitle:
    """Sentinel returned by the title engine for "keep the source title verbatim"."""


_TITLE_PRESERVE_SENTINEL = _PreserveTitle()


def _canonical_scalar(value):
    """
    Canonical rendering of a scalar operand for composed titles (policy 5.5).

    Returns ``None`` for scalar types that are out of norm for title composition.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, complex):
        if value.imag == 0:
            value = value.real
        else:
            return repr(value)
    if isinstance(value, float) and np.isfinite(value) and value.is_integer():
        value = int(value)
    if isinstance(value, (int, float, complex)):
        return repr(value)
    return None


def _title_token(operand):
    """
    Token describing how an operand enters title composition.

    Always a ``(kind, payload)`` tuple: ``("title", title)``,
    ``("scalar", rendered)`` for canonical scalars, and ``("untitled", None)`` /
    ``("value", None)`` when the operand carries no composed-able title.

    Absence is the stored state (``_title`` falsy or the ``"<untitled>"``
    display default), not the display value returned by the ``title`` property.
    """
    if hasattr(operand, "_title"):
        title = operand._title
        if not title or title == "<untitled>":
            return ("untitled", None)
        return ("title", title)
    rendered = _canonical_scalar(operand)
    if rendered is None:
        return ("value", None)
    return ("scalar", rendered)


def _title_grown(title):
    """Apply the stateless growth rule: collapse to an absent title beyond the limit."""
    if len(title) > _TITLE_LIMIT:
        return None
    return title


def _title_additive(fname, tokens):
    if len(tokens) < 2:
        return None
    left, right = tokens
    # T4: additive with a canonical scalar operand offsets/rescales the
    # quantity and keeps the dataset context verbatim. Non-canonizable array
    # operands ("value") are classified the same way: they contribute no
    # quantity identity, so the titled operand's context is kept. This is an
    # explicit out-of-RFC-scope classification (see PR #1534), matching the
    # historical copy-first behavior; it is never applied to unlisted ops.
    if left[0] == "title" and right[0] in ("scalar", "value"):
        return _TITLE_PRESERVE_SENTINEL
    if right[0] == "title" and left[0] in ("scalar", "value"):
        return _TITLE_PRESERVE_SENTINEL
    # T5: dataset-dataset additive.
    if left[0] != "title" or right[0] != "title":
        return None
    if left[1] == right[1]:
        return _TITLE_PRESERVE_SENTINEL  # identical titles -> rescaling
    return _title_grown(f"{fname}({left[1]}, {right[1]})")


def _title_ratio(fname, tokens, reflected):
    if len(tokens) < 2:
        return None
    left, right = tokens
    if reflected:
        # Reflected division (``s / ds``): compose with the scalar first.
        if left[0] == "scalar" and right[0] == "title":
            return _title_grown(f"{fname}({left[1]}, {right[1]})")
        if left[0] == "title" and right[0] == "scalar":
            return _title_grown(f"{fname}({left[1]}, {right[1]})")
        return None
    # T4: ratio with a canonical scalar rescales. Non-canonizable array
    # operands ("value") are classified the same way (see _title_additive).
    if left[0] == "title" and right[0] in ("scalar", "value"):
        return _TITLE_PRESERVE_SENTINEL
    if right[0] == "title" and left[0] in ("scalar", "value"):
        return _TITLE_PRESERVE_SENTINEL
    # T5: dataset-dataset ratio always composes.
    if left[0] != "title" or right[0] != "title":
        return None
    return _title_grown(f"{fname}({left[1]}, {right[1]})")


def _title_for(fname, operands, reflected=False):
    """
    Compute the result title of an arithmetic operation.

    Returns the new title, ``None`` when the result title is absent, or the
    ``_TITLE_PRESERVE_SENTINEL`` when the source title must be kept verbatim.
    Operations outside the normed table yield an absent title (``None``):
    nothing is preserved or fabricated silently.
    """
    fname = _CANONICAL_OP_NAME.get(fname, fname)

    if fname in _TITLE_PRESERVE:
        return _TITLE_PRESERVE_SENTINEL

    tokens = [_title_token(op) for op in operands]

    # T2/T3: unary composition ``opname(source)``.
    if fname in _TITLE_COMPOSE_UNARY:
        if tokens and tokens[0][0] == "title":
            return _title_grown(f"{fname}({tokens[0][1]})")
        return None

    # T4/T5: ``power(left, right)`` with both operands.
    if fname == _TITLE_POWER:
        if (
            len(tokens) >= 2
            and tokens[0][0] in ("title", "scalar")
            and tokens[1][0] in ("title", "scalar")
        ):
            return _title_grown(f"power({tokens[0][1]}, {tokens[1][1]})")
        return None

    if fname in _TITLE_ADDITIVE:
        return _title_additive(fname, tokens)

    if fname in _TITLE_RATIO:
        return _title_ratio(fname, tokens, reflected)

    # Unlisted operation: absent title (no silent preservation, no fabrication).
    return None


def _extract_ufuncs(strg):
    ufuncs = {}
    regex = r"^([a-z,0-9,_]*)\((x.*)\[.*]\)\W*(.*\.)$"
    matches = re.finditer(regex, strg, re.MULTILINE)

    for match in matches:
        func = match.group(1)
        args = match.group(2)
        desc = match.group(3)

        ufuncs[func] = f"({args.strip()}) -> {desc.strip()}"

    return ufuncs


DIMENSIONLESS = ur("dimensionless").units
UNITLESS = None
TYPEPRIORITY = {"Coord": 2, "NDDataset": 3}

UNARY_STR = """
abs(x [, out, where, casting, order, …])         Calculate the absolute value element-wise (alias of absolute).
absolute(x [, out, where, casting, order, …])    Calculate the absolute value element-wise.
fabs(x [, out, where, casting, order, …])        Compute the absolute values element-wise.
rint(x [, out, where, casting, order, …])        Round elements of the array to the nearest integer.
floor(x [, out, where, casting, order, …])    Return the floor of the input, element-wise.
ceil(x [, out, where, casting, order, …])    Return the ceiling of the input, element-wise.
trunc(x [, out, where, casting, order, …])    Return the truncated value of the input, element-wise.
negative(x [, out, where, casting, order, …])    Numerical negative, element-wise.

around(x [, decimals, out])                Evenly round to the given number of decimals.
round(x [, decimals, out])                Round an array to the given number of decimals.
rint(x [, out, where, casting, order, …])  Round elements of the array to the nearest integer.
fix(x[, out])                              Round to nearest integer towards zero.

exp(x [, out, where, casting, order, …])     Calculate the exponential of all elements in the input array.
exp2(x [, out, where, casting, order, …])    Calculate 2**p for all p in the input array.
log(x [, out, where, casting, order, …])     Natural logarithm, element-wise.
log2(x [, out, where, casting, order, …])    Base-2 logarithm of x.
log10(x [, out, where, casting, order, …])    Return the base 10 logarithm of the input array, element-wise.
expm1(x [, out, where, casting, order, …])    Calculate exp(x - 1) for all elements in the array.
log1p(x [, out, where, casting, order, …])    Return the natural logarithm of one plus the input array, element-wise.

sqrt(x [, out, where, casting, order, …])      Return the non-negative square-root of an array, element-wise.
square(x [, out, where, casting, order, …])    Return the element-wise square of the input.
cbrt(x [, out, where, casting, order, …])      Return the cube-root of an array, element-wise.
reciprocal(x [, out, where, casting, …])       Return the reciprocal of the argument, element-wise.

sin(x [, out, where, casting, order, …])       Trigonometric sine, element-wise.
cos(x [, out, where, casting, order, …])       Cosine element-wise.
tan(x [, out, where, casting, order, …])       Compute tangent element-wise.
arcsin(x [, out, where, casting, order, …])    Inverse sine, element-wise.
arccos(x [, out, where, casting, order, …])    Trigonometric inverse cosine, element-wise.
arctan(x [, out, where, casting, order, …])    Trigonometric inverse tangent, element-wise.

sinh(x [, out, where, casting, order, …])       Hyperbolic sine, element-wise.
cosh(x [, out, where, casting, order, …])       Hyperbolic cosine, element-wise.
tanh(x [, out, where, casting, order, …])       Compute hyperbolic tangent element-wise.
arcsinh(x [, out, where, casting, order, …])    Inverse hyperbolic sine element-wise.
arccosh(x [, out, where, casting, order, …])    Inverse hyperbolic cosine, element-wise.
arctanh(x [, out, where, casting, order, …])    Inverse hyperbolic tangent element-wise.

degrees(x [, out, where, casting, order, …])     Convert angles from radians to degrees.
radians(x [, out, where, casting, order, …])     Convert angles from degrees to radians.
deg2rad(x [, out, where, casting, order, …])     Convert angles from degrees to radians.
rad2deg(x [, out, where, casting, order, …])     Convert angles from radians to degrees.

sign(x [, out, where, casting, order, …])       Returns an element-wise indication of the sign of a number.

isfinite(x [, out, where, casting, order, …])   Test element-wise for finiteness (not infinity or not Not a Number).
isinf(x [, out, where, casting, order, …])      Test element-wise for positive or negative infinity.
isnan(x [, out, where, casting, order, …])      Test element-wise for NaN and return result as a boolean array.

logical_not(x [, out, where, casting, …])       Compute the truth value of NOT x element-wise.

signbit(x, [, out, where, casting, order, …])   Returns element-wise True where signbit is set (less than zero).
"""


def _unary_ufuncs():
    return _extract_ufuncs(UNARY_STR)


BINARY_STR = """

multiply(x1, x2 [, out, where, casting, …])    Multiply arguments element-wise.
divide(x1, x2 [, out, where, casting, …])    Returns a true division of the inputs, element-wise.

maximum(x1, x2 [, out, where, casting, …])    Element-wise maximum of array elements.
minimum(x1, x2 [, out, where, casting, …])    Element-wise minimum of array elements.
fmax(x1, x2 [, out, where, casting, …])    Element-wise maximum of array elements.
fmin(x1, x2 [, out, where, casting, …])    Element-wise minimum of array elements.

add(x1, x2 [, out, where, casting, order, …])    Add arguments element-wise.
subtract(x1, x2 [, out, where, casting, …])    Subtract arguments, element-wise.

copysign(x1, x2 [, out, where, casting, …])    Change the sign of x1 to that of x2, element-wise.
"""


def _binary_ufuncs():
    return _extract_ufuncs(BINARY_STR)


COMP_STR = """
# Comparison functions

greater(x1, x2 [, out, where, casting, …])         Return the truth value of (x1 > x2) element-wise.
greater_equal(x1, x2 [, out, where, …])            Return the truth value of (x1 >= x2) element-wise.
less(x1, x2 [, out, where, casting, …])            Return the truth value of (x1 < x2) element-wise.
less_equal(x1, x2 [, out, where, casting, …])      Return the truth value of (x1 =< x2) element-wise.
not_equal(x1, x2 [, out, where, casting, …])       Return (x1 != x2) element-wise.
equal(x1, x2 [, out, where, casting, …])           Return (x1 == x2) element-wise.
"""


def _comp_ufuncs():
    return _extract_ufuncs(COMP_STR)


LOGICAL_BINARY_STR = """
# logical binary operators
"""

# Current coordinate alignment policy used by NDMath._op().
# ``"spectroscopic-last-dim"`` means:
# - 1-D operands are compared on their last (x) dimension only.
# - Multi-D operands are compared on every dimension.
# - Scalar-like operands (squeeze_ndim == 0) skip comparison.
# - Tolerance is 3 decimal places, data-only.
_COORDINATE_POLICY: str = "spectroscopic-last-dim"


@dataclass(frozen=True)
class _BroadcastGeometry:
    """Private result geometry for positional NDDataset broadcasting."""

    shape: tuple[int, ...]
    dims: tuple[str, ...]
    coordset: Any
    last_axis_expanded: bool


class _ExecutionPlan:
    """Named numeric execution branches for NDMath operations."""

    REAL = "real"

    @staticmethod
    def execute(branch: str, f: Callable, d: np.ndarray, args: list) -> np.ndarray:
        """Run *f* on data *d* using the named execution *branch*."""
        from spectrochempy.plugins import manager as manager_module  # noqa: PLC0415

        handler = manager_module.plugin_manager.registry.get_handler("ndmath.execute")
        if handler is not None:
            result = handler(branch, f, d, args)
            if result is not None:
                return result

        # Only REAL execution is built into core;
        # Other branches are plugin-provided via handlers.
        return f(d, *args)

    @staticmethod
    def select(
        fname: str,
        data: np.ndarray,
        args: list,
    ) -> str:
        """Return the branch name appropriate for the current operands."""
        from spectrochempy.plugins import manager as manager_module  # noqa: PLC0415

        handler = manager_module.plugin_manager.registry.get_handler(
            "ndmath.execution_branch"
        )
        if handler is not None:
            result = handler(fname, data, args)
            if result is not None:
                return result

        # Default: standard real/complex execution.
        return _ExecutionPlan.REAL


class NDMath:
    """
    Provides the math and some other array manipulation functionalities to  `NDArray` or  `Coord` .

    Below is a list of mathematical functions (numpy) implemented (or
    planned for implementation).

    **Ufuncs**

    These functions should work like for numpy-ndarray, except that they
    may be units-aware.

    For instance, `ds`  being a `NDDataset` , just call the np functions like
    this. Most of the time it returns a new NDDataset, while in some cases
    noted below, one get a `~numpy.ndarray` .

    >>> ds = scp.NDDataset([1., 2., 3.])
    >>> np.sin(ds)
    NDDataset: [float64] unitless (size: 3)

    In this particular case (*i.e.*, `np.sin` ufuncs) , the `ds` units must be
    `unitless` , `dimensionless` or angle-units : `radians` or `degrees` ,
    or an exception will be raised.

    Examples
    --------
    >>> nd1 = scp.read('wodger.spg')
    >>> nd1
    NDDataset: [float64] a.u. (shape: (y:2, x:5549))
    >>> nd1.data
    array([[   2.005,    2.003, ...,    1.826,    1.831],
           [   1.983,    1.984, ...,    1.698,    1.704]])
    >>> nd2 = np.negative(nd1)
    >>> nd2
    NDDataset: [float64] a.u. (shape: (y:2, x:5549))
    >>> nd2.data
    array([[  -2.005,   -2.003, ...,   -1.826,   -1.831],
           [  -1.983,   -1.984, ...,   -1.698,   -1.704]])

    """

    __radian = "radian"
    __degree = "degree"
    __require_units = {
        "cumprod": DIMENSIONLESS,
        "arccos": DIMENSIONLESS,
        "arcsin": DIMENSIONLESS,
        "arctan": DIMENSIONLESS,
        "arccosh": DIMENSIONLESS,
        "arcsinh": DIMENSIONLESS,
        "arctanh": DIMENSIONLESS,
        "exp": DIMENSIONLESS,
        "expm1": DIMENSIONLESS,
        "exp2": DIMENSIONLESS,
        "log": DIMENSIONLESS,
        "log10": DIMENSIONLESS,
        "log1p": DIMENSIONLESS,
        "log2": DIMENSIONLESS,
        "sin": __radian,
        "cos": __radian,
        "tan": __radian,
        "sinh": __radian,
        "cosh": __radian,
        "tanh": __radian,
        "radians": __degree,
        "degrees": __radian,
        "deg2rad": __degree,
        "rad2deg": __radian,
        "logaddexp": DIMENSIONLESS,
        "logaddexp2": DIMENSIONLESS,
    }
    __compatible_units = [
        "add",
        "sub",
        "iadd",
        "isub",
        "maximum",
        "minimum",
        "fmin",
        "fmax",
        "lt",
        "le",
        "ge",
        "gt",
    ]
    __complex_funcs = ["real", "imag", "absolute", "abs"]
    __remove_units = [
        "logical_not",
        "isfinite",
        "isinf",
        "isnan",
        "isnat",
        "isneginf",
        "isposinf",
        "iscomplex",
        "signbit",
        "sign",
    ]
    # the following methods are to give NDArray based class
    # a behavior similar to np.ndarray regarding the ufuncs

    @property
    def __array_struct__(self):
        if hasattr(self.umasked_data, "mask"):
            self._mask = self.umasked_data.mask
        return self.data.__array_struct__

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        # Only __call__ is supported; reject ufunc methods such as
        # reduce, accumulate, outer, at with a clear message.
        if method != "__call__":
            return NotImplemented

        fname = ufunc.__name__

        # set history string
        history = f"Ufunc {fname} applied."

        if fname in ["sign", "logical_not", "isnan", "isfinite", "isinf", "signbit"]:
            return (getattr(np, fname))(inputs[0].masked_data)

        # case of a dataset
        data, units, mask, returntype, reflected, geometry = self._op(
            ufunc, inputs, isufunc=True
        )

        # The title is computed by the shared arithmetic-title-semantics engine
        # (`_title_for`), identical for the operator and the ufunc paths.
        return self._op_result(
            data,
            units,
            mask,
            history,
            returntype,
            fname=fname,
            operands=inputs,
            reflected=reflected,
            geometry=geometry,
        )

    # ----------------------------------------------------------------------------------
    # public methods
    # ----------------------------------------------------------------------------------
    @_from_numpy_method
    def absolute(cls, dataset, dtype=None):
        r"""
        Calculate the absolute value of the given NDDataset element-wise.

        `abs` is a shorthand for this function. For complex input, a + ib, the absolute
        value is
        :math:`\sqrt{ a^2 + b^2}` .

        Parameters
        ----------
        dataset : `NDDataset` or :term:`array-like`
            Input array or object that can be converted to an array.
        dtype : dtype
            The type of the output array. If dtype is not given, infer the data type
            from the other input arguments.

        Returns
        -------
        `~spectrochempy.core.dataset.nddataset.NDDataset`
            The absolute value of each element in dataset.

        """
        if not cls.has_complex_dims:
            data = np.ma.fabs(
                dataset,
                dtype=dtype,
            )  # not a complex, return fabs should be faster

        else:
            data = np.ma.abs(dataset)
            if dtype is not None:
                data = data.astype(dtype, copy=False)

        if data.data.dtype != cls._dtype:
            cls._dtype = (
                None
                if data.data.dtype == np.float64
                or data.data.dtype in TYPE_COMPLEX
                or data.data.dtype.kind == "c"
                else data.data.dtype
            )
        cls._data = data.data
        cls._mask = data.mask

        return cls

    abs = absolute
    abs.__doc__ = (
        "Calculate the absolute value element-wise.\n\nEquivalent to absolute."
    )

    @_from_numpy_method
    def conjugate(cls, dataset, dim="x"):
        """
        Conjugate of the NDDataset in the specified dimension.

        Parameters
        ----------
        dataset : array_like
            Input array or object that can be converted to an array.
        dim : int, str, optional, default=(0,)
            Dimension names or indexes along which the method should be applied.

        Returns
        -------
        conjugated
            Same object or a copy depending on the `inplace` flag.

        See Also
        --------
        conj, real, imag, RR, RI, IR, II, part, set_complex, is_complex

        """
        axis, dim = cls.get_axis(dim, allows_none=True)

        dataset = np.ma.conjugate(dataset)

        cls._data = dataset.data
        cls._mask = dataset.mask

        return cls

    conj = conjugate
    conj.__doc__ = (
        "Conjugate of the NDDataset in the specified dimension."
        "\n\nEquivalent to conjugate."
    )

    @_from_numpy_method
    def around(cls, dataset, decimals=0):
        """
        Evenly round to the given number of decimals.

        Parameters
        ----------
        dataset : `NDDataset`
            Input dataset.
        decimals : int, optional
            Number of decimal places to round to (default: 0).  If
            decimals is negative, it specifies the number of positions to
            the left of the decimal point.

        Returns
        -------
        rounded_array
            NDDataset containing the rounded values.
            The real and imaginary parts of complex numbers are rounded
            separately.
            The result of rounding a float is a float.
            If the dataset contains masked data, the mask remain unchanged.

        See Also
        --------
        numpy.round, around, spectrochempy.round, spectrochempy.around: Equivalent
        methods.
        ceil, fix, floor, rint, trunc

        """
        m = np.ma.round(dataset, decimals)
        if hasattr(m, "mask"):
            cls._data = m.data
            cls._mask = m.mask
        else:
            cls._data = m

        return cls

    round = around
    round.__doc__ = (
        "Evenly round to the given number of decimals.\n\nEquivalent to around."
    )
    round_ = around
    round_.__doc__ = (
        "Evenly round to the given number of decimals.\n\nEquivalent to around."
    )

    @_reduce_method
    @_from_numpy_method
    def all(cls, dataset, dim=None, keepdims=False):
        """
        Test whether all array elements along a given axis evaluate to True.

        Parameters
        ----------
        dataset : array_like
            Input array or object that can be converted to an array.
        dim : None or int or str, optional
            Axis or axes along which a logical AND reduction is performed.
            The default (`axis=None` ) is to perform a logical AND over all
            the dimensions of the input array. `axis` may be negative, in
            which case it counts from the last to the first axis.
        keepdims : bool, optional
            If this is set to True, the axes which are reduced are left
            in the result as dimensions with size one. With this option,
            the result will broadcast correctly against the input array.
            If the default value is passed, then `keepdims` will not be
            passed through to the `all` method of sub-classes of
            `~numpy.ndarray` , however any non-default value will be.  If the
            sub-class' method does not implement `keepdims` any
            exceptions will be raised.

        Returns
        -------
        all
            A new boolean or array is returned unless `out` is specified,
            in which case a reference to `out` is returned.

        See Also
        --------
        any : Test whether any element along a given axis evaluates to True.

        Notes
        -----
        Not a Number (NaN), positive infinity and negative infinity
        evaluate to `True` because these are not equal to zero.

        """
        axis, dim = cls.get_axis(dim, allows_none=True)
        return np.all(dataset, axis, keepdims=keepdims)

    @_reduce_method
    @_from_numpy_method
    def amax(cls, dataset, dim=None, keepdims=False, **kwargs):
        """
        Return the maximum of the dataset or maxima along given dimensions.

        Parameters
        ----------
        dataset : array_like
            Input array or object that can be converted to an array.
        dim : None or int or dimension name or tuple of int or dimensions, optional
            Dimension or dimensions along which to operate.  By default, flattened input
            is used.
            If this is a tuple, the maximum is selected over multiple dimensions,
            instead of a single dimension or all the dimensions as before.
        keepdims : bool, optional
            If this is set to True, the axes which are reduced are left
            in the result as dimensions with size one. With this option,
            the result will broadcast correctly against the input array.

        Returns
        -------
        amax
            Maximum of the data. If `dim` is None, the result is a scalar value.
            If `dim` is given, the result is an array of dimension `ndim - 1` .

        See Also
        --------
        amin : The minimum value of a dataset along a given dimension, propagating NaNs.
        minimum : Element-wise minimum of two datasets, propagating any NaNs.
        maximum : Element-wise maximum of two datasets, propagating any NaNs.
        fmax : Element-wise maximum of two datasets, ignoring any NaNs.
        fmin : Element-wise minimum of two datasets, ignoring any NaNs.
        argmax : Return the indices or coordinates of the maximum values.
        argmin : Return the indices or coordinates of the minimum values.

        Notes
        -----
        For dataset with complex type, the default is the
        value with the maximum real part.

        """
        axis, dim = cls.get_axis(dim, allows_none=True)
        m = np.ma.max(dataset, axis=axis, keepdims=keepdims)

        if np.isscalar(m) or (m.size == 1 and not keepdims):
            if not np.isscalar(m):
                m = m[()]
            if cls.units is not None:
                return Quantity(m, cls.units)
            return m

        dims = cls.dims
        if dim is not None:
            dims, coordset = _reduce_dims(cls, dim, keepdims)
        if hasattr(m, "mask"):
            cls._data = m.data
            cls._mask = m.mask
        else:
            cls._data = m

        if dim is not None and hasattr(cls, "coordset"):
            cls._coordset = coordset
        elif dim is None and getattr(cls, "coordset", None) is not None:
            coordset = cls.coordset
            # find the coordinates
            idx = np.ma.argmax(dataset)
            c = list(np.unravel_index(idx, dataset.shape))

            coord = {}
            for i, item in enumerate(c[::-1]):
                dim = dims[-(i + 1)]
                id = coordset.names.index(dim)
                coord[dim] = coordset.coords[id][item]
            cls.set_coordset(coord)

        cls.dims = dims
        return cls

    max = amax

    @_reduce_method
    @_from_numpy_method
    def amin(cls, dataset, dim=None, keepdims=False, **kwargs):
        """
        Return the maximum of the dataset or maxima along given dimensions.

        Parameters
        ----------
        dataset : array_like
            Input array or object that can be converted to an array.
        dim : None or int or dimension name or tuple of int or dimensions, optional
            Dimension or dimensions along which to operate.  By default, flattened input
            is used.
            If this is a tuple, the minimum is selected over multiple dimensions,
            instead of a single dimension or all the dimensions as before.
        keepdims : bool, optional
            If this is set to True, the dimensions which are reduced are left
            in the result as dimensions with size one. With this option,
            the result will broadcast correctly against the input array.

        Returns
        -------
        amin
            Minimum of the data. If `dim` is None, the result is a scalar value.
            If `dim` is given, the result is an array of dimension `ndim - 1` .

        See Also
        --------
        amax : The maximum value of a dataset along a given dimension, propagating NaNs.
        minimum : Element-wise minimum of two datasets, propagating any NaNs.
        maximum : Element-wise maximum of two datasets, propagating any NaNs.
        fmax : Element-wise maximum of two datasets, ignoring any NaNs.
        fmin : Element-wise minimum of two datasets, ignoring any NaNs.
        argmax : Return the indices or coordinates of the maximum values.
        argmin : Return the indices or coordinates of the minimum values.

        """
        axis, dim = cls.get_axis(dim, allows_none=True)
        m = np.ma.min(dataset, axis=axis, keepdims=keepdims)

        if np.isscalar(m) or (m.size == 1 and not keepdims):
            if not np.isscalar(m):
                m = m[()]
            if cls.units is not None:
                return Quantity(m, cls.units)
            return m

        dims = cls.dims
        if dim is not None:
            dims, coordset = _reduce_dims(cls, dim, keepdims)
        if hasattr(m, "mask"):
            cls._data = m.data
            cls._mask = m.mask
        else:
            cls._data = m

        if dim is not None and hasattr(cls, "coordset"):
            cls._coordset = coordset
        elif dim is None and getattr(cls, "coordset", None) is not None:
            coordset = cls.coordset
            # find the coordinates
            idx = np.ma.argmin(dataset)
            c = list(np.unravel_index(idx, dataset.shape))

            coord = {}
            for i, item in enumerate(c[::-1]):
                dim = dims[-(i + 1)]
                id = coordset.names.index(dim)
                coord[dim] = coordset.coords[id][item]
            cls.set_coordset(coord)

        cls.dims = dims
        return cls

    min = amin

    @_reduce_method
    @_from_numpy_method
    def any(cls, dataset, dim=None, keepdims=False):
        """
        Test whether any array element along a given axis evaluates to True.

        Returns single boolean unless `dim` is not `None`

        Parameters
        ----------
        dataset : array_like
            Input array or object that can be converted to an array.
        dim : None or int or tuple of ints, optional
            Axis or axes along which a logical OR reduction is performed.
            The default (`axis=None` ) is to perform a logical OR over all
            the dimensions of the input array. `axis` may be negative, in
            which case it counts from the last to the first axis.
        keepdims : bool, optional
            If this is set to True, the axes which are reduced are left
            in the result as dimensions with size one. With this option,
            the result will broadcast correctly against the input array.
            If the default value is passed, then `keepdims` will not be
            passed through to the `any` method of sub-classes of
            `~numpy.ndarray` , however any non-default value will be.  If the
            sub-class' method does not implement `keepdims` any
            exceptions will be raised.

        Returns
        -------
        any
            A new boolean or `~numpy.ndarray` is returned.

        See Also
        --------
        all : Test whether all array elements along a given axis evaluate to True.

        """
        axis, dim = cls.get_axis(dim, allows_none=True)
        return np.any(dataset, axis, keepdims=keepdims)

    @_from_numpy_method
    def arange(cls, start=0, stop=None, step=None, dtype=None, **kwargs):
        """
        Return evenly spaced values within a given interval.

        Values are generated within the half-open interval [start, stop).

        Parameters
        ----------
        start : number, optional
            Start of interval. The interval includes this value. The default start value
            is 0.
        stop : number
            End of interval. The interval does not include this value, except in some
            cases
            where step is not an integer and floating point round-off affects the length
            of out.
            It might be prefereble to use inspace in such case.
        step : number, optional
            Spacing between values. For any output out, this is the distance between
            two adjacent values,
            out[i+1] - out[i]. The default step size is 1. If step is specified as a
            position argument,
            start must also be given.
        dtype : dtype
            The type of the output array. If dtype is not given, infer the data type
            from the other input arguments.
        **kwargs
            Keywords argument used when creating the returned object, such as units,
            name, title, ...

        Returns
        -------
        arange
            Array of evenly spaced values.

        See Also
        --------
        linspace : Evenly spaced numbers with careful handling of endpoints.

        Examples
        --------
        >>> scp.arange(1, 20.0001, 1, units='s', name='mycoord')
        NDDataset: [float64] s (size: 20)

        """
        return cls(np.arange(start, stop, step, dtype), **kwargs)

    @_reduce_method
    @_from_numpy_method
    def argmax(cls, dataset, dim=None):
        """Indexes of maximum of data along axis."""
        axis, dim = cls.get_axis(dim, allows_none=True)
        idx = np.ma.argmax(dataset, axis)
        if cls.ndim > 1 and axis is None:
            idx = np.unravel_index(idx, cls.shape)
        return idx

    @_reduce_method
    @_from_numpy_method
    def argmin(cls, dataset, dim=None):
        """Indexes of minimum of data along axis."""
        axis, dim = cls.get_axis(dim, allows_none=True)
        idx = np.ma.argmin(dataset, axis)
        if cls.ndim > 1 and axis is None:
            idx = np.unravel_index(idx, cls.shape)
        return idx

    @_reduce_method
    @_from_numpy_method
    def average(cls, dataset, dim=None, weights=None, keepdims=False):
        """
        Compute the weighted average along the specified axis.

        Parameters
        ----------
        dataset : array_like
            Array containing data to be averaged.
        dim : None, int, str, or tuple of int or str, optional
            Dimension or dimensions along which to average. By default, the
            flattened input is used. A tuple averages over multiple dimensions.
        weights : array_like, optional
            An array of weights associated with the values in `dataset`. Each value
            contributes to the average according to its associated weight.
            The weights array can either be 1-D (in which case its length must be
            the size of `dataset` along the given axis) or of the same shape as
            `dataset` .
            If `weights=None` , then all data in `dataset` are assumed to have a
            weight equal to one.  The 1-D calculation is::

                avg = sum(a * weights) / sum(weights)

            The only constraint on `weights` is that `sum(weights)` must not be 0.

        Returns
        -------
        NDDataset, Quantity, or scalar
            Weighted average along the selected dimension or dimensions. A full
            reduction returns a scalar or a quantity when units are defined.

        Raises
        ------
        ZeroDivisionError
            When all weights along axis are zero. See `numpy.ma.average` for a
            version robust to this type of error.
        TypeError
            When the length of 1D `weights` is not the same as the shape of `a`
            along axis.

        See Also
        --------
        mean : Compute the arithmetic mean along the specified axis.

        Examples
        --------
        >>> nd = scp.read('irdata/nh4y-activation.spg')
        >>> nd
        NDDataset: [float64] a.u. (shape: (y:55, x:5549))
        >>> scp.average(nd)
        <Quantity(1.25085858, 'absorbance')>
        >>> m = scp.average(nd, dim='y')
        >>> m
        NDDataset: [float64] a.u. (size: 5549)
        >>> m.x
        Coord: [float64] cm⁻¹ (size: 5549)
        >>> m = scp.average(nd, dim='y', weights=scp.arange(55))
        >>> m.data
        array([   1.789,    1.789, ...,    1.222,     1.22])

        """
        axis, dim = cls.get_axis(dim, allows_none=True)
        m, sumweight = np.ma.average(
            dataset,
            axis=axis,
            weights=weights,
            returned=True,
            keepdims=keepdims,
        )

        if np.isscalar(m):
            return Quantity(m, cls.units) if cls.units is not None else m

        dims, coordset = _reduce_dims(cls, dim, keepdims)
        if hasattr(m, "mask"):
            cls._data = m.data
            cls._mask = m.mask
        else:
            cls._data = m
        cls.dims = dims
        cls._coordset = coordset

        return cls

    @_from_numpy_method
    def clip(cls, dataset, a_min=None, a_max=None, **kwargs):
        """
        Clip (limit) the values in a dataset.

        Given an interval, values outside the interval are clipped to
        the interval edges.  For example, if an interval of `[0, 1]`
        is specified, values smaller than 0 become 0, and values larger
        than 1 become 1.

        No check is performed to ensure `a_min < a_max` .

        Parameters
        ----------
        dataset : array_like
            Input array or object that can be converted to an array.
        a_min : scalar or array_like or None
            Minimum value. If None, clipping is not performed on lower
            interval edge. Not more than one of `a_min` and `a_max` may be
            None.
        a_max : scalar or array_like or None
            Maximum value. If None, clipping is not performed on upper
            interval edge. Not more than one of `a_min` and `a_max` may be
            None. If `a_min` or `a_max` are array_like, then the three
            arrays will be broadcasted to match their shapes.

        Returns
        -------
        clip
            An array with the elements of `a` , but where values
            < `a_min` are replaced with `a_min` , and those > `a_max`
            with `a_max` .

        """
        # if len(args) > 2 or len(args) == 0:
        #     raise ValueError('Clip requires at least one argument or at most two
        #     arguments')
        # amax = kwargs.pop('a_max', args[0] if len(args) == 1 else args[1])
        # amin = kwargs.pop('a_min', self.min() if len(args) == 1 else args[0])
        # amin, amax = np.minimum(amin, amax), max(amin, amax)
        # if self.has_units:
        #     if not isinstance(amin, Quantity):
        #         amin = amin * self.units
        #     if not isinstance(amax, Quantity):
        #         amax = amax * self.units
        # res = self._method('clip', a_min=amin, a_max=amax, **kwargs)
        # res.history = f'Clipped with limits between {amin} and {amax}'
        # return res

        m = np.ma.clip(dataset, a_min, a_max)
        if hasattr(m, "mask"):
            cls._data = m.data
            cls._mask = m.mask
        else:
            cls._data = m
        return cls

    @_reduce_method
    @_from_numpy_method
    def coordmax(cls, dataset, dim=None):
        """Find coordinates of the maximum of data along axis."""
        if not cls._implements("NDDataset") or cls.coordset is None:
            raise Exception(
                "Method `coordmax` apply only on NDDataset and if it has defined "
                "coordinates",
            )

        axis, dim = cls.get_axis(dim, allows_none=True)

        idx = np.ma.argmax(dataset, fill_value=-1e30)
        cmax = list(np.unravel_index(idx, dataset.shape))

        dims = cls.dims
        coordset = cls.coordset.copy()

        coord = {}
        for i, item in enumerate(cmax[::-1]):
            _dim = dims[-(i + 1)]
            coord[_dim] = coordset[_dim][item].default.values

        if cls._squeeze_ndim == 1:
            dim = dims[-1]

        if dim is not None:
            return coord[dim]

        return coord

    @_reduce_method
    @_from_numpy_method
    def coordmin(cls, dataset, dim=None):
        """Find oordinates of the mainimum of data along axis."""
        if not cls._implements("NDDataset") or cls.coordset is None:
            raise Exception(
                "Method `coordmin` apply only on NDDataset and if it has defined "
                "coordinates",
            )

        axis, dim = cls.get_axis(dim, allows_none=True)

        idx = np.ma.argmin(dataset, fill_value=-1e30)
        cmax = list(np.unravel_index(idx, cls.shape))

        dims = cls.dims
        coordset = cls.coordset

        coord = {}
        for i, item in enumerate(cmax[::-1]):
            _dim = dims[-(i + 1)]
            coord[_dim] = coordset[_dim][item].default.values

        if cls._squeeze_ndim == 1:
            dim = dims[-1]

        if dim is not None:
            return coord[dim]

        return coord

    @_from_numpy_method
    def cumsum(cls, dataset, dim=None, dtype=None):
        """
        Return the cumulative sum of the elements along a given axis.

        Parameters
        ----------
        dataset : array_like
            Calculate the cumulative sum of these values.
        dim : None or int or dimension name , optional
            Dimension or dimensions along which to operate.  By default, flattened
            input is used.
        dtype : dtype, optional
            Type to use in computing the standard deviation. For arrays of
            integer type the default is float64, for arrays of float types it is
            the same as the array type.

        Returns
        -------
        sum
            A new array containing the cumulative sum.

        See Also
        --------
        sum : Sum array elements.
        trapezoid : Integration of array values using the composite trapezoidal rule.
        diff :  Calculate the n-th discrete difference along given axis.

        Examples
        --------
        >>> nd = scp.read('irdata/nh4y-activation.spg')
        >>> nd
        NDDataset: [float64] a.u. (shape: (y:55, x:5549))
        >>> scp.sum(nd)
        <Quantity(381755.783, 'absorbance')>
        >>> scp.sum(nd, keepdims=True)
        NDDataset: [float64] a.u. (shape: (y:1, x:1))
        >>> m = scp.sum(nd, dim='y')
        >>> m
        NDDataset: [float64] a.u. (size: 5549)
        >>> m.data
        array([   100.7,    100.7, ...,       74,    73.98])

        """
        axis, dim = cls.get_axis(dim, allows_none=True)
        data = np.ma.cumsum(dataset, axis=axis, dtype=dtype)
        if cls._dtype is not None and data.data.dtype != cls._dtype:
            cls._dtype = (
                None
                if data.data.dtype == np.float64 or data.data.dtype in TYPE_COMPLEX
                else data.data.dtype
            )
        cls._data = data.data
        cls._mask = data.mask
        return cls

    @_from_numpy_method
    def diag(cls, dataset, offset=0, **kwargs):
        """
        Extract a diagonal or construct a diagonal array.

        See the more detailed documentation for `numpy.diagonal` if you use this
        function to extract a diagonal and wish to write to the resulting array;
        whether it returns a copy or a view depends on what version of numpy you
        are using.

        Parameters
        ----------
        dataset : array_like
            If `dataset` is a 2-D array, return a copy of its `k`-th diagonal.
            If `dataset` is a 1-D array, return a 2-D array with `v` on the `k`-th.
            diagonal.
        offset : int, optional
            Diagonal in question. The default is 0. Use offset>0 for diagonals above
            the main diagonal, and offset<0 for
            diagonals below the main diagonal.

        Returns
        -------
        diag
            The extracted diagonal or constructed diagonal array.

        """
        new = cls

        if new.ndim == 1:
            # construct a diagonal array
            # --------------------------
            data = np.diag(new.data)

            mask = NOMASK
            if new.is_masked:
                size = new.size
                m = np.repeat(new.mask, size).reshape(size, size)
                mask = m | m.T

            coordset = None
            if new.coordset is not None:
                coordset = (new.coordset[0], new.coordset[0])

            dims = ["y"] + new.dims

            new.data = data
            new.mask = mask
            new._dims = dims
            if coordset is not None:
                new.set_coordset(coordset)
            return new

        if new.ndim == 2:
            # extract a diagonal
            # ------------------
            return new.diagonal(offset=offset, **kwargs)

        raise ValueError("Input must be 1- or 2-d.")

    @_reduce_method
    @_from_numpy_method
    def diagonal(cls, dataset, offset=0, dim="x", dtype=None, **kwargs):
        """
        Return the diagonal of a 2D array.

        As we reduce a 2D to a 1D we must specified which is the dimension for the
        coordinates to keep!.

        Parameters
        ----------
        dataset : `NDDataset` or array-like
            Object from which to extract the diagonal.
        offset : int, optional
            Offset of the diagonal from the main diagonal.  Can be positive or
            negative.  Defaults to main diagonal (0).
        dim : str, optional
            Dimension to keep for coordinates. By default it is the last (-1, `x` or
            another name if the default
            dimension name has been modified).
        dtype : dtype, optional
            The type of the returned array.
        **kwargs
            Additional keyword parameters to be passed to the NDDataset constructor.

        Returns
        -------
        diagonal
            The diagonal of the input array.

        See Also
        --------
        diag : Extract a diagonal or construct a diagonal array.

        Examples
        --------
        >>> nd = scp.full((2, 2), 0.5, units='s', title='initial')
        >>> nd
        NDDataset: [float64] s (shape: (y:2, x:2))
        >>> nd.diagonal(title='diag')
        NDDataset: [float64] s (size: 2)

        """
        axis, dim = cls.get_axis(dim)
        if hasattr(dataset, "mask"):
            data = np.ma.diagonal(dataset, offset=offset)
            cls._data = data
            cls._mask = data.mask
        else:
            cls._data = np.diagonal(dataset, offset=offset)

        if dtype is not None:
            cls._set_data(cls.data.astype(dtype))

        # set the new coordinates
        if hasattr(cls, "coordset") and cls.coordset is not None:
            idx = cls._coordset.names.index(dim)
            cls.set_coordset({dim: cls._coordset.coords[idx][: cls.size]})
            cls.dims = [dim]

        return cls

    @_from_numpy_method
    def empty(cls, shape, dtype=None, **kwargs):
        """
        Return a new `NDDataset` of given shape and type, without initializing entries.

        Parameters
        ----------
        shape : int or tuple of int
            Shape of the empty array.
        dtype : data-type, optional
            Desired output data-type.
        **kwargs
            Optional keyword parameters (see Other Parameters).

        Returns
        -------
        empty
            Array of uninitialized (arbitrary) data of the given shape, dtype, and
            order.  Object arrays will be initialized to None.

        Other Parameters
        ----------------
        units : str or ur instance
            Units of the returned object. If not provided, try to copy from the input
            object.
        coordset : list or Coordset object
            Coordinates for the returned object. If not provided, try to copy from the
            input object.

        See Also
        --------
        zeros_like : Return an array of zeros with shape and type of input.
        ones_like : Return an array of ones with shape and type of input.
        empty_like : Return an empty array with shape and type of input.
        full_like : Fill an array with shape and type of input.
        zeros : Return a new array setting values to zero.
        ones : Return a new array setting values to 1.
        full : Fill a new array.

        Notes
        -----
        `empty` , unlike `zeros` , does not set the array values to zero,
        and may therefore be marginally faster.  On the other hand, it requires
        the user to manually set all the values in the array, and should be
        used with caution.

        Examples
        --------
        >>> scp.empty([2, 2], dtype=int, units='s')
        NDDataset: [int64] s (shape: (y:2, x:2))

        """
        return cls(np.empty(shape, dtype), dtype=dtype, **kwargs)

    @_from_numpy_method
    def empty_like(cls, dataset, dtype=None, **kwargs):
        """
        Return a new uninitialized `NDDataset` .

        The returned `NDDataset` have the same shape and type as a given array. Units,
        coordset, ... can be added in
        kwargs.

        Parameters
        ----------
        dataset : `NDDataset` or array-like
            Object from which to copy the array structure.
        dtype : data-type, optional
            Overrides the data type of the result.
        **kwargs
            Optional keyword parameters (see Other Parameters).

        Returns
        -------
        emptylike
            Array of `fill_value` with the same shape and type as `dataset` .

        Other Parameters
        ----------------
        units : str or ur instance
            Units of the returned object. If not provided, try to copy from the input
            object.
        coordset : list or Coordset object
            Coordinates for the returned object. If not provided, try to copy from the
            input object.

        See Also
        --------
        full_like : Return an array with a given fill value with shape and type of the
        input.
        ones_like : Return an array of ones with shape and type of input.
        zeros_like : Return an array of zeros with shape and type of input.
        empty : Return a new uninitialized array.
        ones : Return a new array setting values to one.
        zeros : Return a new array setting values to zero.
        full : Fill a new array.

        Notes
        -----
        This function does *not* initialize the returned array; to do that use
        for instance `zeros_like` , `ones_like` or `full_like` instead.  It may be
        marginally faster than the functions that do set the array values.

        """
        data = np.empty_like(dataset, dtype)
        cls._dtype = None if dtype is None and data.dtype == np.float64 else data.dtype
        cls._data = data

        return cls

    @_from_numpy_method
    def eye(cls, N, M=None, k=0, dtype=float, **kwargs):
        """
        Return a 2-D array with ones on the diagonal and zeros elsewhere.

        Parameters
        ----------
        N : int
            Number of rows in the output.
        M : int, optional
            Number of columns in the output. If None, defaults to `N` .
        k : int, optional
            Index of the diagonal: 0 (the default) refers to the main diagonal,
            a positive value refers to an upper diagonal, and a negative value
            to a lower diagonal.
        dtype : data-type, optional
            Data-type of the returned array.
        **kwargs
            Other parameters to be passed to the object constructor (units, coordset,
            mask ...).

        Returns
        -------
        eye
            NDDataset of shape (N,M)
            An array where all elements are equal to zero, except for the `k`-th
            diagonal, whose values are equal to one.

        See Also
        --------
        identity : Equivalent function with k=0.
        diag : Diagonal 2-D NDDataset from a 1-D array specified by the user.

        Examples
        --------
        >>> scp.eye(2, dtype=int)
        NDDataset: [float64] unitless (shape: (y:2, x:2))
        >>> scp.eye(3, k=1, units='km').values
        <Quantity([[       0        1        0]
         [       0        0        1]
         [       0        0        0]], 'kilometer')>

        """
        return cls(np.eye(N, M, k, dtype), **kwargs)

    @_from_numpy_method
    def fromfunction(
        cls,
        function,
        shape=None,
        dtype=float,
        units=None,
        coordset=None,
        **kwargs,
    ):
        """
        Construct a nddataset by executing a function over each coordinate.

        The resulting array therefore has a value `fn(x, y, z)` at coordinate
        `(x, y, z)` .

        Parameters
        ----------
        function : callable
            The function is called with N parameters, where N is the rank of
            `shape` or from the provided `CoordSet` .
        shape : (N,) tuple of ints, optional
            Shape of the output array, which also determines the shape of
            the coordinate arrays passed to `function` . It is optional only if
            `CoordSet` is None.
        dtype : data-type, optional
            Data-type of the coordinate arrays passed to `function` .
            By default, `dtype` is float.
        units : str, optional
            Dataset units.
            When None, units will be determined from the function results.
        coordset : `CoordSet` instance, optional
            If provided, this determine the shape and coordinates of each dimension of
            the returned `NDDataset` . If shape is also passed it will be ignored.
        **kwargs
            Other kwargs are passed to the final object constructor.

        Returns
        -------
        fromfunction
            The result of the call to `function` is passed back directly.
            Therefore the shape of `fromfunction` is completely determined by
            `function` .

        See Also
        --------
        fromiter : Make a dataset from an iterable.

        Examples
        --------
        Create a 1D NDDataset from a function

        >>> func1 = lambda t, v: v * t
        >>> time = scp.Coord.arange(0, 60, 10, units='min')
        >>> d = scp.fromfunction(func1, v=scp.Quantity(134, 'km/hour'), coordset=scp.CoordSet(t=time))
        >>> d.dims
        ['t']
        >>> d
        NDDataset: [float64] km (size: 6)

        """
        from spectrochempy.core.dataset.coordset import CoordSet

        if coordset is not None:
            if not isinstance(coordset, CoordSet):
                coordset = CoordSet(*coordset)
            shape = coordset.sizes

        idx = np.indices(shape)

        args = [0] * len(shape)
        if coordset is not None:
            for i, co in enumerate(coordset):
                args[i] = co.data[idx[i]]
                if units is None and co.has_units:
                    args[i] = Quantity(args[i], co.units)

        kw = kwargs.pop("kw", {})
        data = function(*args, **kw)

        data = data.T
        dims = coordset.names[::-1]
        new = cls(data, coordset=coordset, dims=dims, units=units, **kwargs)
        new.ito_reduced_units()
        return new

    @_from_numpy_method
    def fromiter(cls, iterable, dtype=np.float64, count=-1, **kwargs):
        """
        Create a new 1-dimensional array from an iterable object.

        Parameters
        ----------
        iterable : iterable object
            An iterable object providing data for the array.
        dtype : data-type
            The data-type of the returned array.
        count : `int`, optional
            The number of items to read from iterable. The default is -1, which means
            all data is read.
        **kwargs
            Other kwargs are passed to the final object constructor.

        Returns
        -------
        fromiter
            The output nddataset.

        See Also
        --------
        fromfunction : Construct a nddataset by executing a function over each coordinate.

        Notes
        -----
            Specify count to improve performance. It allows fromiter to pre-allocate the
             output array, instead of resizing it on demand.

        Examples
        --------
        >>> iterable = (x * x for x in range(5))
        >>> d = scp.fromiter(iterable, float, units='km')
        >>> d
        NDDataset: [float64] km (size: 5)
        >>> d.data
        array([       0,        1,        4,        9,       16])

        """
        from spectrochempy.core.dataset.coord import Coord  # noqa: PLC0415
        from spectrochempy.core.dataset.coord import (
            _require_real_values,  # noqa: PLC0415
        )

        if issubclass(cls, Coord):

            def checked_items(items):
                for item in items:
                    _require_real_values(item)
                    yield item

            iterable = checked_items(iterable)
        return cls(np.fromiter(iterable, dtype=dtype, count=count), **kwargs)

    @_from_numpy_method
    def full(cls, shape, fill_value=0.0, dtype=None, **kwargs):
        """
        Return a new `NDDataset` of given shape and type, filled with `fill_value` .

        Parameters
        ----------
        shape : int or sequence of ints
            Shape of the new array, e.g., `(2, 3)` or `2` .
        fill_value : scalar
            Fill value.
        dtype : data-type, optional
            The desired data-type for the array, e.g., `np.int8` .  Default is
            fill_value.dtype.
        **kwargs
            Optional keyword parameters (see Other Parameters).

        Returns
        -------
        full
            Array of `fill_value` .

        Other Parameters
        ----------------
        units : str or ur instance
            Units of the returned object. If not provided, try to copy from the input
            object.
        coordset : list or Coordset object
            Coordinates for the returned object. If not provided, try to copy from the
            input object.

        See Also
        --------
        zeros_like : Return an array of zeros with shape and type of input.
        ones_like : Return an array of ones with shape and type of input.
        empty_like : Return an empty array with shape and type of input.
        full_like : Fill an array with shape and type of input.
        zeros : Return a new array setting values to zero.
        ones : Return a new array setting values to one.
        empty : Return a new uninitialized array.

        Examples
        --------
        >>> scp.full((2, ), np.inf)
        NDDataset: [float64] unitless (size: 2)
        >>> scp.NDDataset.full((2, 2), 10, dtype=np.int)
        NDDataset: [int64] unitless (shape: (y:2, x:2))

        """
        return cls(np.full(shape, fill_value, dtype), dtype=dtype, **kwargs)

    @_from_numpy_method
    def full_like(cls, dataset, fill_value=0.0, dtype=None, **kwargs):
        """
        Return a `NDDataset` of fill_value.

        The returned `NDDataset` have the same shape and type as a given array. Units,
        coordset, ... can be added in
        kwargs

        Parameters
        ----------
        dataset : `NDDataset` or array-like
            Object from which to copy the array structure.
        fill_value : scalar
            Fill value.
        dtype : data-type, optional
            Overrides the data type of the result.
        **kwargs
            Optional keyword parameters (see Other Parameters).

        Returns
        -------
        fulllike
            Array of `fill_value` with the same shape and type as `dataset` .

        Other Parameters
        ----------------
        units : str or ur instance
            Units of the returned object. If not provided, try to copy from the input
            object.
        coordset : list or Coordset object
            Coordinates for the returned object. If not provided, try to copy from the
            input object.

        See Also
        --------
        zeros_like : Return an array of zeros with shape and type of input.
        ones_like : Return an array of ones with shape and type of input.
        empty_like : Return an empty array with shape and type of input.
        zeros : Return a new array setting values to zero.
        ones : Return a new array setting values to one.
        empty : Return a new uninitialized array.
        full : Fill a new array.

        Examples
        --------
        3 possible ways to call this method

        1) from the API

        >>> x = scp.arange(6, dtype=int)
        >>> scp.full_like(x, 1)
        NDDataset: [float64] unitless (size: 6)

        2) as a classmethod

        >>> x = scp.arange(6, dtype=int)
        >>> scp.NDDataset.full_like(x, 1)
        NDDataset: [float64] unitless (size: 6)

        3) as an instance method

        >>> scp.NDDataset(x).full_like(1, units='km')
        NDDataset: [float64] km (size: 6)

        """
        data = np.full_like(dataset, fill_value, dtype)
        cls._dtype = None if dtype is None and data.dtype == np.float64 else data.dtype
        cls._data = data

        return cls

    @_from_numpy_method
    def geomspace(cls, start, stop, num=50, endpoint=True, dtype=None, **kwargs):
        """
        Return numbers spaced evenly on a log scale (a geometric progression).

        This is similar to `logspace` , but with endpoints specified directly.
        Each output sample is a constant multiple of the previous.

        Parameters
        ----------
        start : number
            The starting value of the sequence.
        stop : number
            The final value of the sequence, unless `endpoint` is False.
            In that case, `num + 1` values are spaced over the
            interval in log-space, of which all but the last (a sequence of
            length `num` ) are returned.
        num : int, optional
            Number of samples to generate.  Default is 50.
        endpoint : bool, optional
            If true, `stop` is the last sample. Otherwise, it is not included.
            Default is True.
        dtype : dtype
            The type of the output array.  If `dtype` is not given, infer the data
            type from the other input arguments.
        **kwargs
            Keywords argument used when creating the returned object, such as units,
            name, title, ...

        Returns
        -------
        geomspace
            `num` samples, equally spaced on a log scale.

        See Also
        --------
        logspace : Similar to geomspace, but with endpoints specified using log
                   and base.
        linspace : Similar to geomspace, but with arithmetic instead of geometric
                   progression.
        arange : Similar to linspace, with the step size specified instead of the
                 number of samples.

        """
        values = np.geomspace(start, stop, num, endpoint, dtype)
        return _construct_spacing_samples(cls, values, dtype, **kwargs)

    @_from_numpy_method
    def identity(cls, n, dtype=None, **kwargs):
        """
        Return the identity `NDDataset` of a given shape.

        The identity array is a square array with ones on
        the main diagonal.

        Parameters
        ----------
        n : int
            Number of rows (and columns) in `n` x `n` output.
        dtype : data-type, optional
            Data-type of the output.  Defaults to `float` .
        **kwargs
            Other parameters to be passed to the object constructor (units, coordset,
            mask ...).

        Returns
        -------
        identity
            `n` x `n` array with its main diagonal set to one,
            and all other elements 0.

        See Also
        --------
        eye : Almost equivalent function.
        diag : Diagonal 2-D array from a 1-D array specified by the user.

        Examples
        --------
        >>> scp.identity(3).data
        array([[       1,        0,        0],
               [       0,        1,        0],
               [       0,        0,        1]])

        """
        return cls(np.identity(n, dtype), **kwargs)

    @_from_numpy_method
    def linspace(
        cls,
        start,
        stop,
        num=50,
        endpoint=True,
        retstep=False,
        dtype=None,
        **kwargs,
    ):
        """
        Return evenly spaced numbers over a specified interval.

        Returns num evenly spaced samples, calculated over the interval [start, stop].
        The endpoint of the interval
        can optionally be excluded.

        Parameters
        ----------
        start : array_like
            The starting value of the sequence.
        stop : array_like
            The end value of the sequence, unless endpoint is set to False.
            In that case, the sequence consists of all but the last of num + 1 evenly
            spaced samples, so that stop is
            excluded. Note that the step size changes when endpoint is False.
        num : int, optional
            Number of samples to generate. Default is 50. Must be non-negative.
        endpoint : bool, optional
            If True, stop is the last sample. Otherwise, it is not included. Default is
            True.
        retstep : bool, optional
            If True, return (samples, step), where step is the spacing between samples.
        dtype : dtype, optional
            The type of the array. If dtype is not given, infer the data type from the
            other input arguments.
        **kwargs
            Keywords argument used when creating the returned object, such as units,

            name, title, ...

        Returns
        -------
        linspace : ndarray
            There are num equally spaced samples in the closed interval [start, stop]
            or the half-open interval
            [start, stop) (depending on whether endpoint is True or False).
        step : float, optional
            Only returned if retstep is True
            Size of spacing between samples.

        """
        from spectrochempy.core.dataset.coord import Coord  # noqa: PLC0415

        values = np.linspace(start, stop, num, endpoint, retstep, dtype)
        result = _construct_spacing_samples(cls, values, dtype, **kwargs)
        if (
            isinstance(result, Coord)
            and not result._rounding
            and not result.linear
            and values.dtype.kind == "f"
            and values.shape[0] == result.size
            and result.size > 1
            and np.all(np.isfinite(values))
            and np.all(values[1:] != values[:-1])
        ):
            # Fine time grids at large offsets can have visibly unequal stored
            # differences even though their samples came directly from linspace.
            result._remember_uniform_grid()
            result._linear = True
        return result

    @_from_numpy_method
    def logspace(
        cls,
        start,
        stop,
        num=50,
        endpoint=True,
        base=10.0,
        dtype=None,
        **kwargs,
    ):
        """
        Return numbers spaced evenly on a log scale.

        In linear space, the sequence starts at `base ** start`
        (`base` to the power of `start` ) and ends with `base ** stop`
        (see `endpoint` below).

        Parameters
        ----------
        start : array_like
            `base ** start` is the starting value of the sequence.
        stop : array_like
            `base ** stop` is the final value of the sequence, unless `endpoint`
            is False.  In that case, `num + 1` values are spaced over the
            interval in log-space, of which all but the last (a sequence of
            length `num` ) are returned.
        num : int, optional
            Number of samples to generate.  Default is 50.
        endpoint : bool, optional
            If true, `stop` is the last sample. Otherwise, it is not included.
            Default is True.
        base : float, optional
            The base of the log space. The step size between the elements in
            `ln(samples) / ln(base)` (or `log_base(samples)` ) is uniform.
            Default is 10.0.
        dtype : dtype
            The type of the output array.  If `dtype` is not given, infer the data
            type from the other input arguments.
        **kwargs
            Keywords argument used when creating the returned object, such as units,
            name, title, ...

        Returns
        -------
        logspace
            `num` samples, equally spaced on a log scale.

        See Also
        --------
        arange : Similar to linspace, with the step size specified instead of the
                 number of samples. Note that, when used with a float endpoint, the
                 endpoint may or may not be included.
        linspace : Similar to logspace, but with the samples uniformly distributed
                   in linear space, instead of log space.
        geomspace : Similar to logspace, but with endpoints specified directly.

        """
        values = np.logspace(start, stop, num, endpoint, base, dtype)
        return _construct_spacing_samples(cls, values, dtype, **kwargs)

    @_reduce_method
    @_from_numpy_method
    def mean(cls, dataset, dim=None, dtype=None, keepdims=False):
        """
        Compute the arithmetic mean along the specified axis.

        Returns the average of the array elements.  The average is taken over
        the flattened array by default, otherwise over the specified axis.

        Parameters
        ----------
        dataset : array_like
            Array containing numbers whose mean is desired.
        dim : None or int or dimension name, optional
            Dimension or dimensions along which to operate.
        dtype : data-type, optional
            Type to use in computing the mean.  For integer inputs, the default
            is `float64`; for floating point inputs, it is the same as the
            input dtype.
        keepdims : bool, optional
            If this is set to True, the dimensions which are reduced are left
            in the result as dimensions with size one. With this option,
            the result will broadcast correctly against the input array.

        Returns
        -------
        mean
            A new array containing the mean values.

        See Also
        --------
        average : Weighted average.
        std : Standard deviation values along axis.
        var : Variance values along axis.

        Notes
        -----
        The arithmetic mean is the sum of the elements along the axis divided
        by the number of elements.

        Examples
        --------
        >>> nd = scp.read('irdata/nh4y-activation.spg')
        >>> nd
        NDDataset: [float64] a.u. (shape: (y:55, x:5549))
        >>> scp.mean(nd)
        <Quantity(1.25085858, 'absorbance')>
        >>> scp.mean(nd, keepdims=True)
        NDDataset: [float64] a.u. (shape: (y:1, x:1))
        >>> m = scp.mean(nd, dim='y')
        >>> m
        NDDataset: [float64] a.u. (size: 5549)
        >>> m.x
        Coord: [float64] cm⁻¹ (size: 5549)

        """
        requested_dim = dim
        source_dims = list(cls.dims)
        axis, dim = cls.get_axis(dim, allows_none=True)
        m = np.ma.mean(dataset, axis=axis, dtype=dtype, keepdims=keepdims)

        if np.isscalar(m):
            return Quantity(m, cls.units) if cls.units is not None else m

        dims, coordset = _reduce_dims(cls, dim, keepdims)
        cls._data = m.data
        cls._mask = m.mask
        cls.dims = dims
        cls._coordset = coordset

        if cls._implements("NDDataset"):
            _append_reduction_history(
                cls,
                operation="mean",
                requested_dim=requested_dim,
                resolved_dim=dim,
                source_dims=source_dims,
                keepdims=keepdims,
                dtype=dtype,
            )

        return cls

    def rms(dataset, dim=None, keepdims=False, *, axis=None, dims=None):
        """
        Compute the root mean square magnitude.

        Parameters
        ----------
        dataset : array_like or Quantity
            Real or complex input. Masked samples are excluded.
        dim : int, str, sequence, or None, optional
            Dimensions to reduce. By default, reduce over all dimensions.
        keepdims : bool, optional
            Keep reduced dimensions with size one.
        axis, dims : optional
            Aliases for `dim`. Supply only one dimension selector.

        Returns
        -------
        float, Quantity, or NDDataset
            Square root of the mean squared magnitude, in the input units.
            An entirely masked slice produces a masked result. Unmasked NaNs
            propagate, and a slice with infinity and no NaNs returns infinity.
            Empty slices return NaN.

        """
        from spectrochempy.core.dataset.nddataset import NDDataset  # noqa: PLC0415

        selectors = [selector for selector in (dim, axis, dims) if selector is not None]
        if len(selectors) > 1:
            raise TypeError("rms() accepts only one of dim, dims or axis")
        requested_dim = selectors[0] if selectors else None
        if not isinstance(dataset, NDArray):
            quantity = isinstance(dataset, Quantity)
            units = dataset.units if quantity else None
            array = np.ma.asarray(dataset.magnitude if quantity else dataset)
            dataset = NDDataset(array, dtype=array.dtype, units=units)
        masked = (
            np.ma.asarray(dataset.masked_data)
            if dataset.data is not None
            else np.ma.array([])
        )
        geometry = dataset if masked.size else NDDataset(np.empty((1,) * masked.ndim))
        source_dims = list(geometry.dims)
        axis, dim = geometry.get_axis(
            requested_dim, allows_none=True, allow_multiple=True
        )
        values = np.asarray(
            masked.filled(0), dtype=np.result_type(masked.dtype, np.float64)
        )
        components = np.maximum(np.abs(values.real), np.abs(values.imag))
        scale = np.max(components, axis=axis, keepdims=True, initial=0)
        finite = np.isfinite(scale)
        nonzero = finite & (scale > 0)
        real = np.divide(
            values.real, scale, out=np.zeros_like(values.real), where=nonzero
        )
        square = real**2
        if np.iscomplexobj(values):
            imag = np.divide(
                values.imag, scale, out=np.zeros_like(values.imag), where=nonzero
            )
            square += imag**2
        if not keepdims:
            scale = np.squeeze(scale, axis=axis)
            finite = np.isfinite(scale)
        mean_square = (
            np.ma.mean(
                np.ma.array(square, mask=np.ma.getmask(masked)),
                axis=axis,
                keepdims=keepdims,
            )
            if masked.size
            else np.full(scale.shape, np.nan, dtype=scale.dtype)
        )
        with np.errstate(over="ignore"):
            magnitude = np.sqrt(np.ma.getdata(mean_square)) * np.where(finite, scale, 0)
        result = np.where(finite, magnitude, scale)

        if result.ndim == 0:
            if np.ma.is_masked(mean_square):
                return np.ma.masked
            value = result[()]
            return (
                Quantity(value, dataset.units) if dataset.units is not None else value
            )

        dims, coordset = _reduce_dims(geometry, dim, keepdims)
        with np.errstate(over="ignore", under="ignore"):
            reduced = dataset.copy(deep=False)
        reduced._dtype = result.dtype
        reduced._data = result
        reduced._mask = np.ma.getmask(mean_square)
        if result.size:
            reduced.dims = dims
        reduced._coordset = coordset
        if reduced._implements("NDDataset"):
            _append_reduction_history(
                reduced,
                operation="rms",
                requested_dim=requested_dim,
                resolved_dim=dim,
                source_dims=source_dims,
                keepdims=keepdims,
            )
        return reduced

    @_from_numpy_method
    def ones(cls, shape, dtype=None, **kwargs):
        """
        Return a new `NDDataset` of given shape and type, filled with ones.

        Parameters
        ----------
        shape : int or sequence of ints
            Shape of the new array, e.g., `(2, 3)` or `2` .
        dtype : data-type, optional
            The desired data-type for the array, e.g., `numpy.int8` .  Default is
        **kwargs
            Optional keyword parameters (see Other Parameters).

        Returns
        -------
        ones
            Array of `ones` .

        Other Parameters
        ----------------
        units : str or ur instance
            Units of the returned object. If not provided, try to copy from the input
            object.
        coordset : list or Coordset object
            Coordinates for the returned object. If not provided, try to copy from the
            input object.

        See Also
        --------
        zeros_like : Return an array of zeros with shape and type of input.
        ones_like : Return an array of ones with shape and type of input.
        empty_like : Return an empty array with shape and type of input.
        full_like : Fill an array with shape and type of input.
        zeros : Return a new array setting values to zero.
        empty : Return a new uninitialized array.
        full : Fill a new array.

        Examples
        --------
        >>> nd = scp.ones(5, units='km')
        >>> nd
        NDDataset: [float64] km (size: 5)
        >>> nd.values
        <Quantity([       1        1        1        1        1], 'kilometer')>
        >>> nd = scp.ones((5,), dtype=np.int, mask=[True, False, False, False, True])
        >>> nd
        NDDataset: [int64] unitless (size: 5)
        >>> nd.values
        masked_array(data=[  --,        1,        1,        1,   --],
                     mask=[  True,   False,   False,   False,   True],
               fill_value=999999)
        >>> nd = scp.ones((5,), dtype=np.int, mask=[True, False, False, False, True], units='joule')
        >>> nd
        NDDataset: [int64] J (size: 5)
        >>> nd.values
        <Quantity([  --        1        1        1   --], 'joule')>
        >>> scp.ones((2, 2)).values
        array([[       1,        1],
               [       1,        1]])

        """
        return cls(np.ones(shape), dtype=dtype, **kwargs)

    @_from_numpy_method
    def ones_like(cls, dataset, dtype=None, **kwargs):
        """
        Return `NDDataset` of ones.

        The returned `NDDataset` have the same shape and type as a given array. Units,
        coordset, ... can be added in
        kwargs.

        Parameters
        ----------
        dataset : `NDDataset` or array-like
            Object from which to copy the array structure.
        dtype : data-type, optional
            Overrides the data type of the result.
        **kwargs
            Optional keyword parameters (see Other Parameters).

        Returns
        -------
        oneslike
            Array of `1` with the same shape and type as `dataset` .

        Other Parameters
        ----------------
        units : str or ur instance
            Units of the returned object. If not provided, try to copy from the input
            object.
        coordset : list or Coordset object
            Coordinates for the returned object. If not provided, try to copy from the
            input object.

        See Also
        --------
        full_like : Return an array with a given fill value with shape and type of the
        input.
        zeros_like : Return an array of zeros with shape and type of input.
        empty_like : Return an empty array with shape and type of input.
        zeros : Return a new array setting values to zero.
        ones : Return a new array setting values to one.
        empty : Return a new uninitialized array.
        full : Fill a new array.

        Examples
        --------
        >>> x = scp.arange(6)
        >>> x = x.reshape((2, 3))
        >>> x = scp.NDDataset(x, units='s')
        >>> x
        NDDataset: [float64] s (shape: (y:2, x:3))
        >>> scp.ones_like(x, dtype=float, units='J')
        NDDataset: [float64] J (shape: (y:2, x:3))

        """
        data = np.ones_like(dataset, dtype)
        cls._dtype = None if dtype is None and data.dtype == np.float64 else data.dtype
        cls._data = data

        return cls

    def pipe(self, func, *args, **kwargs):
        r"""
        Apply func(self, \*args, \*\*kwargs).

        Parameters
        ----------
        func : function
            Function to apply to the `NDDataset`.
            \*args, and \*\*kwargs are passed into `func`.
            Alternatively a `(callable, data_keyword)` tuple where
            `data_keyword` is a string indicating the keyword of
            `callable` that expects the array object.
        *args
            Positional arguments passed into `func`.
        **kwargs
            Keyword arguments passed into `func`.

        Returns
        -------
        pipe
           The return type of `func`.

        Notes
        -----
        Use `pipe` when chaining together functions that expect
        a `NDDataset`.

        """
        if isinstance(func, tuple):
            func, target = func
            if target in kwargs:
                error_(
                    Exception,
                    f"{target} is both the pipe target and a keyword argument. "
                    f"Operation not applied!",
                )
                return self
            kwargs[target] = self
            return func(*args, **kwargs)

        return func(self, *args, **kwargs)

    @_reduce_method
    @_from_numpy_method
    def ptp(cls, dataset, dim=None, keepdims=False):
        """
        Range of values (maximum - minimum) along a dimension.

        The name of the function comes from the acronym for 'peak to peak' .

        Parameters
        ----------
        dim : None or int or dimension name, optional
            Dimension along which to find the peaks.
            If None, the operation is made on the first dimension.
        keepdims : bool, optional
            If this is set to True, the dimensions which are reduced are left
            in the result as dimensions with size one. With this option,
            the result will broadcast correctly against the input dataset.

        Returns
        -------
        ptp
            A new dataset holding the result.

        """
        axis, dim = cls.get_axis(dim, allows_none=True)
        m = np.ma.ptp(dataset, axis=axis, keepdims=keepdims)

        if np.isscalar(m):
            return Quantity(m, cls.units) if cls.units is not None else m

        dims, coordset = _reduce_dims(cls, dim, keepdims)
        cls._data = m.data
        cls._mask = m.mask
        cls.dims = dims
        cls._coordset = coordset

        return cls

    @_from_numpy_method
    def random(cls, size=None, dtype=None, seed=None, **kwargs):
        r"""
        Return random floats in the half-open interval [0.0, 1.0).

        Results are from the "continuous uniform" distribution over the stated interval.

        .. note::
            To sample :math:`\\mathrm{Uniform}[a, b)` with :math:`b > a`, multiply the
            output of random by (b-a) and
            add a, i.e.: :math:`(b - a) * \mathrm{random}() + a`.

        Parameters
        ----------
        size : int or tuple of ints, optional
            Output shape. If the given shape is, e.g., (m, n, k), then m * n * k samples
            are drawn.
            Default is None, in which case a single value is returned.
        dtype : dtype, optional
            Desired dtype of the result, only float64 and float32 are supported.
            The default value is np.float64.
        seed : int or SeedSequence or Generator, optional
            Seed for the random number generator.  Passed to
            `numpy.random.default_rng`.  Default is `None`, which produces
            non-reproducible output.
        **kwargs
            Keywords argument used when creating the returned object, such as units,
            name, title, etc...

        Returns
        -------
        random
            Array of random floats of shape size (unless size=None, in which case a
            single float is returned).

        """
        from numpy.random import default_rng

        rng = default_rng(seed)

        return cls(rng.random(size, dtype), **kwargs)

    @_from_numpy_method
    def normal(cls, loc=0.0, scale=1.0, size=None, dtype=None, seed=None, **kwargs):
        r"""
        Return samples from a normal (Gaussian) distribution.

        Parameters
        ----------
        loc : float, optional
            Mean of the distribution.
        scale : float, optional
            Standard deviation of the distribution. Must be non-negative.
        size : int or tuple of ints, optional
            Output shape. Default is None, in which case a single value is returned.
        dtype : dtype, optional
            Desired dtype of the result. The default is ``np.float64``.
        seed : int or SeedSequence or Generator, optional
            Seed for the random number generator.  Passed to
            `numpy.random.default_rng`.  Default is `None`, which produces
            non-reproducible output.
        **kwargs
            Keyword arguments used when creating the returned object, such as units,
            name, title, etc.

        Returns
        -------
        normal
            Samples drawn from the normal distribution.
        """
        from numpy.random import default_rng

        rng = default_rng(seed)
        data = rng.normal(loc=loc, scale=scale, size=size)

        if dtype is not None:
            data = np.asarray(data, dtype=dtype)

        return cls(data, **kwargs)

    @_reduce_method
    @_from_numpy_method
    def std(cls, dataset, dim=None, dtype=None, ddof=0, keepdims=False):
        """
        Compute the standard deviation along the specified axis.

        Returns the standard deviation, a measure of the spread of a distribution,
        of the array elements. The standard deviation is computed for the
        flattened array by default, otherwise over the specified axis.

        Parameters
        ----------
        dataset : array_like
            Calculate the standard deviation of these values.
        dim : None or int or dimension name , optional
            Dimension or dimensions along which to operate.  By default, flattened input
            is used.
        dtype : dtype, optional
            Type to use in computing the standard deviation. For arrays of
            integer type the default is float64, for arrays of float types it is
            the same as the array type.
        ddof : int, optional
            Means Delta Degrees of Freedom.  The divisor used in calculations
            is `N - ddof` , where `N` represents the number of elements.
            By default `ddof` is zero.
        keepdims : bool, optional
            If this is set to True, the dimensions which are reduced are left
            in the result as dimensions with size one. With this option,
            the result will broadcast correctly against the input array.

        Returns
        -------
        std
            A new array containing the standard deviation.

        See Also
        --------
        var : Variance values along axis.
        mean : Compute the arithmetic mean along the specified axis.

        Notes
        -----
        The standard deviation is the square root of the average of the squared
        deviations from the mean, i.e., `std = sqrt(mean(abs(x - x.mean())**2))` .

        The average squared deviation is normally calculated as
        `x.sum() / N` , where `N = len(x)` .  If, however, `ddof` is specified,
        the divisor `N - ddof` is used instead. In standard statistical
        practice, `ddof=1` provides an unbiased estimator of the variance
        of the infinite population. `ddof=0` provides a maximum likelihood
        estimate of the variance for normally distributed variables. The
        standard deviation computed in this function is the square root of
        the estimated variance, so even with `ddof=1` , it will not be an
        unbiased estimate of the standard deviation per se.

        Note that, for complex numbers, `std` takes the absolute
        value before squaring, so that the result is always real and nonnegative.
        For floating-point input, the *std* is computed using the same
        precision the input has. Depending on the input data, this can cause
        the results to be inaccurate, especially for float32 (see example below).
        Specifying a higher-accuracy accumulator using the `dtype` keyword can
        alleviate this issue.

        Examples
        --------
        >>> nd = scp.read('irdata/nh4y-activation.spg')
        >>> nd
        NDDataset: [float64] a.u. (shape: (y:55, x:5549))
        >>> scp.std(nd)
        <Quantity(0.807972021, 'absorbance')>
        >>> scp.std(nd, keepdims=True)
        NDDataset: [float64] a.u. (shape: (y:1, x:1))
        >>> m = scp.std(nd, dim='y')
        >>> m
        NDDataset: [float64] a.u. (size: 5549)
        >>> m.data
        array([ 0.08521,  0.08543, ...,    0.251,   0.2537])

        """
        requested_dim = dim
        source_dims = list(cls.dims)
        axis, dim = cls.get_axis(dim, allows_none=True)
        m = np.ma.std(dataset, axis=axis, dtype=dtype, ddof=ddof, keepdims=keepdims)

        if np.isscalar(m):
            return Quantity(m, cls.units) if cls.units is not None else m

        dims, coordset = _reduce_dims(cls, dim, keepdims)
        if cls._dtype is not None and cls._dtype.kind == "c" and m.dtype.kind != "c":
            cls._dtype = None if m.dtype == np.float64 else m.dtype
        cls._data = m.data
        cls._mask = m.mask
        cls.dims = dims
        cls._coordset = coordset

        if cls._implements("NDDataset"):
            _append_reduction_history(
                cls,
                operation="std",
                requested_dim=requested_dim,
                resolved_dim=dim,
                source_dims=source_dims,
                keepdims=keepdims,
                dtype=dtype,
                ddof=ddof,
            )

        return cls

    @_reduce_method
    @_from_numpy_method
    def sum(cls, dataset, dim=None, dtype=None, keepdims=False):
        """
        Sum of array elements over a given axis.

        Parameters
        ----------
        dataset : array_like
            Calculate the sum of these values.
        dim : None or int or dimension name , optional
            Dimension or dimensions along which to operate.  By default, flattened input
             is used.
        dtype : dtype, optional
            Type to use in computing the standard deviation. For arrays of
            integer type the default is float64, for arrays of float types it is
            the same as the array type.
        keepdims : bool, optional
            If this is set to True, the dimensions which are reduced are left
            in the result as dimensions with size one. With this option,
            the result will broadcast correctly against the input array.

        Returns
        -------
        sum
            A new array containing the sum.

        See Also
        --------
        mean : Compute the arithmetic mean along the specified axis.
        trapz : Integration of array values using the composite trapezoidal rule.

        Examples
        --------
        >>> nd = scp.read('irdata/nh4y-activation.spg')
        >>> nd
        NDDataset: [float64] a.u. (shape: (y:55, x:5549))
        >>> scp.sum(nd)
        <Quantity(381755.783, 'absorbance')>
        >>> scp.sum(nd, keepdims=True)
        NDDataset: [float64] a.u. (shape: (y:1, x:1))
        >>> m = scp.sum(nd, dim='y')
        >>> m
        NDDataset: [float64] a.u. (size: 5549)
        >>> m.data
        array([   100.7,    100.7, ...,       74,    73.98])

        """
        requested_dim = dim
        source_dims = list(cls.dims)
        axis, dim = cls.get_axis(dim, allows_none=True)
        m = np.ma.sum(dataset, axis=axis, dtype=dtype, keepdims=keepdims)

        if np.isscalar(m):
            return Quantity(m, cls.units) if cls.units is not None else m

        dims, coordset = _reduce_dims(cls, dim, keepdims)
        cls._data = m.data
        cls._mask = m.mask
        cls.dims = dims
        cls._coordset = coordset

        if cls._implements("NDDataset"):
            _append_reduction_history(
                cls,
                operation="sum",
                requested_dim=requested_dim,
                resolved_dim=dim,
                source_dims=source_dims,
                keepdims=keepdims,
                dtype=dtype,
            )

        return cls

    @_reduce_method
    @_from_numpy_method
    def var(cls, dataset, dim=None, dtype=None, ddof=0, keepdims=False):
        """
        Compute the variance along the specified axis.

        Returns the variance of the array elements, a measure of the spread of a
        distribution.  The variance is computed for the flattened array by
        default, otherwise over the specified axis.

        Parameters
        ----------
        dataset : array_like
            Array containing numbers whose variance is desired.
        dim : None or int or dimension name , optional
            Dimension or dimensions along which to operate.  By default, flattened
            input is used.
        dtype : dtype, optional
            Type to use in computing the standard deviation. For arrays of
            integer type the default is float64, for arrays of float types it is
            the same as the array type.
        ddof : int, optional
            Means Delta Degrees of Freedom.  The divisor used in calculations
            is `N - ddof` , where `N` represents the number of elements.
            By default `ddof` is zero.
        keepdims : bool, optional
            If this is set to True, the dimensions which are reduced are left
            in the result as dimensions with size one. With this option,
            the result will broadcast correctly against the input array.

        Returns
        -------
        var
            A new array containing the standard deviation.

        See Also
        --------
        std : Standard deviation values along axis.
        mean : Compute the arithmetic mean along the specified axis.

        Notes
        -----
        The variance is the average of the squared deviations from the mean,
        i.e.,  `var = mean(abs(x - x.mean())**2)` .

        The mean is normally calculated as `x.sum() / N` , where `N = len(x)` .
        If, however, `ddof` is specified, the divisor `N - ddof` is used
        instead.  In standard statistical practice, `ddof=1` provides an
        unbiased estimator of the variance of a hypothetical infinite population.
        `ddof=0` provides a maximum likelihood estimate of the variance for
        normally distributed variables.

        Note that for complex numbers, the absolute value is taken before
        squaring, so that the result is always real and nonnegative.

        For floating-point input, the variance is computed using the same
        precision the input has.  Depending on the input data, this can cause
        the results to be inaccurate, especially for `float32` (see example
        below).  Specifying a higher-accuracy accumulator using the `dtype`
        keyword can alleviate this issue.

        Examples
        --------
        >>> nd = scp.read('irdata/nh4y-activation.spg')
        >>> nd
        NDDataset: [float64] a.u. (shape: (y:55, x:5549))
        >>> scp.var(nd)
        <Quantity(0.652818786, 'absorbance ** 2')>
        >>> scp.var(nd, keepdims=True)
        NDDataset: [float64] a.u. ** 2 (shape: (y:1, x:1))
        >>> m = scp.var(nd, dim='y')
        >>> m
        NDDataset: [float64] a.u. ** 2 (size: 5549)
        >>> m.data
        array([0.007262, 0.007299, ...,  0.06298,  0.06438])

        """
        requested_dim = dim
        source_dims = list(cls.dims)
        axis, dim = cls.get_axis(dim, allows_none=True)
        m = np.ma.var(dataset, axis=axis, dtype=dtype, ddof=ddof, keepdims=keepdims)

        if np.isscalar(m):
            return Quantity(m, cls.units**2) if cls.units is not None else m

        dims, coordset = _reduce_dims(cls, dim, keepdims)
        if cls._dtype is not None and cls._dtype.kind == "c" and m.dtype.kind != "c":
            cls._dtype = None if m.dtype == np.float64 else m.dtype
        cls._data = m.data
        cls._mask = m.mask
        cls.dims = dims
        cls._coordset = coordset
        if cls.units is not None:
            cls._units = cls.units**2

        if cls._implements("NDDataset"):
            _append_reduction_history(
                cls,
                operation="var",
                requested_dim=requested_dim,
                resolved_dim=dim,
                source_dims=source_dims,
                keepdims=keepdims,
                dtype=dtype,
                ddof=ddof,
            )

        return cls

    @_from_numpy_method
    def zeros(cls, shape, dtype=None, **kwargs):
        """
        Return a new `NDDataset` of given shape and type, filled with zeros.

        Parameters
        ----------
        shape : int or sequence of ints
            Shape of the new array, e.g., `(2, 3)` or `2` .
        dtype : data-type, optional
            The desired data-type for the array, e.g., `numpy.int8` .  Default is
            `numpy.float64` .
        **kwargs
            Optional keyword parameters (see Other Parameters).

        Returns
        -------
        zeros
            Array of zeros.

        Other Parameters
        ----------------
        units : str or ur instance
            Units of the returned object. If not provided, try to copy from the input
            object.
        coordset : list or Coordset object
            Coordinates for the returned object. If not provided, try to copy from the
            input object.

        See Also
        --------
        zeros_like : Return an array of zeros with shape and type of input.
        ones_like : Return an array of ones with shape and type of input.
        empty_like : Return an empty array with shape and type of input.
        full_like : Fill an array with shape and type of input.
        ones : Return a new array setting values to 1.
        empty : Return a new uninitialized array.
        full : Fill a new array.

        Examples
        --------
        >>> nd = scp.NDDataset.zeros(6)
        >>> nd
        NDDataset: [float64] unitless (size: 6)
        >>> nd = scp.zeros((5, ))
        >>> nd
        NDDataset: [float64] unitless (size: 5)
        >>> nd.values
        array([       0,        0,        0,        0,        0])
        >>> nd = scp.zeros((5, 10), dtype=np.int, units='absorbance')
        >>> nd
        NDDataset: [int64] a.u. (shape: (y:5, x:10))

        """
        return cls(np.zeros(shape), dtype=dtype, **kwargs)

    @_from_numpy_method
    def zeros_like(cls, dataset, dtype=None, **kwargs):
        """
        Return a `NDDataset` of zeros.

        The returned `NDDataset` have the same shape and type as a given array. Units,
        coordset, ... can be added in kwargs.

        Parameters
        ----------
        dataset : `NDDataset` or array-like
            Object from which to copy the array structure.
        dtype : data-type, optional
            Overrides the data type of the result.
        **kwargs
            Optional keyword parameters (see Other Parameters).


        Returns
        -------
        zeorslike
            Array of `fill_value` with the same shape and type as `dataset` .

        Other Parameters
        ----------------
        units : str or ur instance
            Units of the returned object. If not provided, try to copy from the input
            object.
        coordset : list or Coordset object
            Coordinates for the returned object. If not provided, try to copy from the
            input object.

        See Also
        --------
        full_like : Return an array with a fill value with shape and type of the input.
        ones_like : Return an array of ones with shape and type of input.
        empty_like : Return an empty array with shape and type of input.
        zeros : Return a new array setting values to zero.
        ones : Return a new array setting values to one.
        empty : Return a new uninitialized array.
        full : Fill a new array.

        Examples
        --------
        >>> x = scp.arange(6)
        >>> x = x.reshape((2, 3))
        >>> nd = scp.NDDataset(x, units='s')
        >>> nd
        NDDataset: [float64] s (shape: (y:2, x:3))
        >>> nd.values
         <Quantity([[       0        1        2]
         [       3        4        5]], 'second')>
        >>> nd = scp.zeros_like(nd)
        >>> nd
        NDDataset: [float64] s (shape: (y:2, x:3))
        >>> nd.values
            <Quantity([[       0        0        0]
         [       0        0        0]], 'second')>

        """
        data = np.zeros_like(dataset, dtype)
        cls._dtype = None if dtype is None and data.dtype == np.float64 else data.dtype
        cls._data = data

        return cls

    # ------------------------------------------------------------------------
    # private methods
    # ------------------------------------------------------------------------
    def _preprocess_op_inputs(self, fname, inputs, reflected=False):
        inputs = list(inputs)  # work with a list of objs not tuples
        # print(fname)

        # By default the type of the result is set regarding the first obj in inputs
        # (except for some ufuncs that can return numpy arrays or masked numpy arrays
        # but sometimes we have something such as 2 * nd where nd is a NDDataset: In
        # this case we expect a dataset.

        # For binary function, we also determine if the function needs object with
        # compatible units.
        # If the object are not compatible then we raise an error

        is_masked = False
        objtypes = []
        objunits = OrderedSet()
        returntype = None

        compatible_units = fname in self.__compatible_units

        for _i, obj in enumerate(inputs):
            # type
            objtype = type(obj).__name__
            objtypes.append(objtype)

            # units
            if hasattr(obj, "units"):
                objunits.add(ur.get_dimensionality(obj.units))
                if len(objunits) > 1 and compatible_units:
                    objunits = list(objunits)
                    message = f", Units must be compatible for the `{fname}` operator"
                    if (
                        fname in {"add", "iadd", "subtract", "sub", "isub"}
                        and len(inputs) == 2
                        and type(inputs[0]).__name__ == "NDDataset"
                        and type(inputs[1]).__name__ == "NDDataset"
                        and (inputs[0].units is None) != (inputs[1].units is None)
                    ):
                        unitful = (
                            inputs[0] if inputs[0].units is not None else inputs[1]
                        )
                        unit = f"{unitful.units:~}"
                        with_units = "left" if inputs[0].units is not None else "right"
                        without_units = "right" if with_units == "left" else "left"
                        message += (
                            f". The {with_units} dataset has units {unit}; the "
                            f"{without_units} dataset has no units. If its values "
                            f"are already in {unit}, assign those units to it. "
                            f"To remove the {with_units} dataset's units without "
                            "converting its values, set its `units` to None."
                        )
                    raise DimensionalityError(*objunits[::-1], extra_msg=message)

            # returntype
            if objtype == "NDDataset":
                returntype = "NDDataset"
            elif objtype == "Coord" and returntype != "NDDataset":
                returntype = "Coord"
            else:
                # only the three above type have math capabilities in spectrochempy.
                pass

            # Do we have to deal with mask?
            if hasattr(obj, "mask") and np.any(obj.mask):
                is_masked = True

        # it may be necessary to change the object order regarding the types
        if returntype in ["NDDataset", "Coord"] and objtypes[0] != returntype:
            inputs.reverse()
            objtypes.reverse()

            if fname in ["mul", "multiply", "add", "iadd"]:
                pass
            elif fname in ["truediv", "divide", "true_divide"]:
                reflected = True
            elif fname in ["isub", "sub", "subtract"]:
                if _reflect_integer_coord_subtraction(returntype, *inputs):
                    reflected = True
                else:
                    fname = "add"
                    inputs[0] = np.negative(inputs[0])
            else:
                raise NotImplementedError

        return fname, inputs, objtypes, returntype, is_masked, reflected

    # ------------------------------------------------------------------
    # Helper: prepare probe quantities for unit calculations
    # ------------------------------------------------------------------

    @staticmethod
    def _axis_coordinate(dataset, axis: int):
        """Return an axis coordinate/group, including empty coordinates."""
        coordset = dataset._coordset
        if coordset is None:
            return None
        dim = dataset.dims[axis]
        if dim not in coordset.names and dim not in coordset.references:
            return None
        try:
            return coordset[dim]
        except (KeyError, TypeError):
            return None

    @staticmethod
    def _prepare_broadcast_geometry(obj, other, *, inplace=False):
        """Plan positional result geometry for two NDDataset operands."""
        from spectrochempy.core.dataset.coordset import CoordSet  # noqa: PLC0415

        try:
            shape = np.broadcast_shapes(obj.shape, other.shape)
        except ValueError as err:
            raise ArithmeticError(
                "operands could not be broadcast together with shapes "
                f"{obj.shape} {other.shape}"
            ) from err

        if inplace and shape != obj.shape:
            raise ArithmeticError(
                "non-broadcastable output operand with shape "
                f"{obj.shape} doesn't match the broadcast shape {shape}"
            )

        ndim = len(shape)
        offsets = (ndim - obj.ndim, ndim - other.ndim)
        selected_dims = []
        selected_coords = []
        selected_sources = []
        selected_source_dims = []
        expanded_axes = []

        for result_axis, result_size in enumerate(shape):
            axes = []
            for operand, offset in ((obj, offsets[0]), (other, offsets[1])):
                operand_axis = result_axis - offset
                if operand_axis < 0:
                    axes.append(None)
                    continue
                axes.append(
                    (
                        operand,
                        operand_axis,
                        operand.shape[operand_axis],
                        operand.dims[operand_axis],
                        NDMath._axis_coordinate(operand, operand_axis),
                    )
                )

            left, right = axes
            non_singletons = [
                axis for axis in axes if axis is not None and axis[2] != 1
            ]
            if len(non_singletons) == 1:
                provider = non_singletons[0]
            elif len(non_singletons) == 2:
                provider = left
            else:
                provider = left if left is not None else right

            selected_dims.append(provider[3])
            selected_coords.append(provider[4])
            selected_sources.append(provider[0])
            selected_source_dims.append(provider[3])

            expanded = False
            for axis in axes:
                if axis is None:
                    continue
                if axis[2] == 1 and result_size != 1:
                    expanded = True
            expanded_axes.append(expanded)

        duplicates = sorted(
            {dim for dim in selected_dims if selected_dims.count(dim) > 1}
        )
        if duplicates:
            details = ", ".join(
                f"{name!r} on axes "
                + "/".join(
                    str(index)
                    for index, selected in enumerate(selected_dims)
                    if selected == name
                )
                for name in duplicates
            )
            raise ValueError(
                "Broadcast result dimension names must be unique; "
                f"collision for {details}. Rename an operand dimension explicitly."
            )

        # Keeping a complete source CoordSet is important for reference topology.
        if tuple(selected_dims) == tuple(obj.dims) and builtins.all(
            source is obj for source in selected_sources
        ):
            coordset = cpy.deepcopy(obj._coordset)
        elif builtins.all(coord is None for coord in selected_coords):
            coordset = None
        else:
            coordinates = {}
            selected_axes = list(
                zip(selected_sources, selected_source_dims, strict=True)
            )
            for dim, coord, source, source_dim in zip(
                selected_dims,
                selected_coords,
                selected_sources,
                selected_source_dims,
                strict=True,
            ):
                reference = (
                    source._coordset.references.get(source_dim)
                    if source._coordset is not None
                    else None
                )
                reference_is_selected = reference is not None and builtins.any(
                    selected_source is source and selected_dim == reference
                    for selected_source, selected_dim in selected_axes
                )
                if reference_is_selected:
                    coordinates[dim] = reference
                else:
                    coordinates[dim] = cpy.deepcopy(coord)
            coordset = CoordSet(**coordinates)

        return _BroadcastGeometry(
            shape=shape,
            dims=tuple(selected_dims),
            coordset=coordset,
            last_axis_expanded=expanded_axes[-1] if expanded_axes else False,
        )

    def _prepare_operation_quantities(
        self,
        obj,
        other,
        d,
        fname,
        compatible_units,
        is_masked,
        is_dataset,
        objtype,
        othertype,
        broadcast_geometry=None,
    ):
        """
        Prepare operand magnitudes and matching probe quantities.

        Parameters
        ----------
        obj : NDArray
            First operand.
        other : NDArray or scalar or None
            Second operand (``None`` for unary).
        d : np.ndarray
            Raw data from *obj* (already unmasked if needed).
        fname : str
            Normalised function name.
        compatible_units : bool
            Whether the operation requires compatible units.
        is_masked : bool
            Whether any operand has a mask.
        is_dataset : bool
            Whether *obj* is an NDDataset.
        objtype : str
            Type name of *obj*.
        othertype : str or None
            Type name of *other* (``None`` if unary).

        Returns
        -------
        d : np.ndarray
            First operand magnitudes in the units required by the operation.
        q : Quantity or scalar
            Probe quantity for unit calculation.
        otherqs : list
            Probe quantities for *other* operands.
        args : list
            Operand data arrays (unmasked where necessary).
        """
        from spectrochempy.core.units import Quantity  # noqa: PLC0415

        if {objtype, othertype} == {"NDDataset", "Coord"}:
            raise TypeError(
                "Arithmetic between NDDataset and Coord is not supported. "
                "Coord represents an axis, not signal data. Use a 1D "
                "NDDataset for correction vectors or signal-like operands."
            )

        required_units = self.__require_units.get(fname)

        def prepare_operand(data, units):
            if required_units is not None and units is not None:
                if not units.dimensionless:
                    requirement = (
                        "DIMENSIONLESS input"
                        if required_units == DIMENSIONLESS
                        else f"`{required_units}` units"
                    )
                    raise DimensionalityError(
                        units,
                        required_units,
                        extra_msg=f"\nFunction `{fname}` requires {requirement}",
                    )
                if units != required_units:
                    data = Quantity(data, units).to(required_units).magnitude
                    units = required_units

            magnitude = data
            if hasattr(magnitude, "dtype"):
                if magnitude.dtype in TYPE_COMPLEX or magnitude.dtype.kind == "c":
                    magnitude = magnitude.real
                magnitude = magnitude.max()
            if units is not None:
                magnitude = Quantity(magnitude, units)
                magnitude = (
                    magnitude.values if hasattr(magnitude, "values") else magnitude
                )
            return data, magnitude

        d, q = prepare_operand(d, getattr(obj, "units", None))

        args: list = []
        otherqs: list = []

        if other is not None:
            # Adapt other's units when compatible
            if (
                othertype in ["NDDataset", "Coord", "Quantity"]
                and not other.unitless
                and hasattr(obj, "units")
                and compatible_units
            ):
                other.ito(obj.units)

            # Coordinate compatibility check
            NDMath._check_coordinate_compatibility(
                obj,
                other,
                is_dataset,
                objtype,
                othertype,
                broadcast_geometry,
            )

            # Extract raw data from other
            if othertype in ["NDDataset", "Coord"]:
                arg = other.data
            else:
                arg = other.m if isinstance(other, Quantity) else other

            arg, otherq = prepare_operand(arg, getattr(other, "units", None))
            args.append(arg)
            otherqs.append(otherq)

        return d, q, otherqs, args

    # ------------------------------------------------------------------
    # Helper: coordinate compatibility check
    # ------------------------------------------------------------------

    @staticmethod
    def _check_coordinate_compatibility(
        obj,
        other,
        is_dataset: bool,
        objtype: str,
        othertype: str,
        broadcast_geometry=None,
    ) -> None:
        """
        Check coordinate compatibility under the ``spectroscopic-last-dim`` policy.

        Raises :exc:`~spectrochempy.utils.exceptions.CoordinatesMismatchError`
        when coordinates are incompatible.

        Notes
        -----
        The policy checks only the last dimension of the operands. A last
        axis that expands during broadcasting is skipped. Scalar-like operands
        are still checked when both last axes carry numeric grids in different
        units.
        """
        from spectrochempy.utils.testing import (
            assert_coord_almost_equal,  # noqa: PLC0415
        )

        if not (is_dataset and othertype == "NDDataset"):
            return
        if broadcast_geometry is not None and broadcast_geometry.last_axis_expanded:
            return
        obc = obj.coordset
        otc = other.coordset
        if not (obj.dims and other.dims) or obc is None or otc is None:
            return

        xobc = NDMath._axis_coordinate(obj, -1)
        xotc = NDMath._axis_coordinate(other, -1)
        if xobc is None or xotc is None:
            return

        if (
            isinstance(xobc, str)
            or isinstance(xotc, str)
            or (xobc._implements("CoordSet") or xotc._implements("CoordSet"))
        ):
            left_axis_units = NDMath._axis_coordinate_units(obc, xobc)
            right_axis_units = NDMath._axis_coordinate_units(otc, xotc)
            if left_axis_units is None or right_axis_units is None:
                resolved_axis_units = left_axis_units or right_axis_units
                if resolved_axis_units is not None:
                    _, populated_units = resolved_axis_units
                    if populated_units:
                        raise CoordinatesMismatchError(
                            xobc,
                            xotc,
                            "Cannot compare a last-axis reference without a resolved "
                            "coordinate against a grid with units.",
                        )
                return

            left_active, left_units = left_axis_units
            right_active, right_units = right_axis_units
            active_units_differ = (
                left_active is not None
                and right_active is not None
                and left_active != right_active
            )
            if active_units_differ or (
                left_units
                and right_units
                and left_units != right_units
                and len(set(left_units + right_units)) > 1
            ):
                raise CoordinatesMismatchError(
                    xobc,
                    xotc,
                    "Automatic conversion of grouped or referenced last-axis "
                    "coordinates is unsupported. Convert coordinates explicitly to common units.",
                )
        elif (
            xobc.has_data
            and xotc.has_data
            and xobc.units is not None
            and xotc.units is not None
            and xobc.units != xotc.units
        ):
            NDMath._check_mixed_coordinate_units(xobc, xotc)
            return

        if (
            other._coordset == obj._coordset
            or other._squeeze_ndim == 0
            or (obc.is_empty and otc.is_empty)
        ):
            return

        try:
            if (
                xobc._implements("Coord")
                and xotc._implements("Coord")
                and xobc.data is not None
                and xotc.data is not None
                and xobc.units is not None
                and xobc.units == xotc.units
            ):
                np.testing.assert_array_almost_equal(
                    xobc.data,
                    xotc.data,
                    decimal=3,
                )
            else:
                assert_coord_almost_equal(
                    xobc,
                    xotc,
                    decimal=3,
                    data_only=True,
                )
        except TypeError:
            if not (xobc.is_empty or xotc.is_empty):
                raise CoordinatesMismatchError(xobc.data, xotc.data) from None
        except AssertionError as err:
            raise CoordinatesMismatchError(
                None if xobc.is_empty else xobc.data,
                None if xotc.is_empty else xotc.data,
            ) from err

    @staticmethod
    def _axis_coordinate_units(coordset, axis) -> tuple | None:
        """Return the active unit and all populated units of an axis."""
        visited = set()
        while isinstance(axis, str):
            if axis in visited or (
                axis not in coordset.names and axis not in coordset.references
            ):
                return None
            visited.add(axis)
            try:
                axis = coordset[axis]
            except KeyError:
                return None
        coords = axis.coords if axis._implements("CoordSet") else (axis,)
        active = axis.default
        active_units = active.units if active is not None and active.has_data else None
        return active_units, tuple(
            coord.units for coord in coords if coord.has_data and coord.has_units
        )

    @staticmethod
    def _check_mixed_coordinate_units(left, right) -> None:
        """Check the absolute tolerance in both units using exact rational values."""
        units = f"Last-axis units '{left.units}' and '{right.units}'"
        convert_explicitly = (
            "Convert coordinates explicitly to common units before arithmetic."
        )
        left_unit = _COORDINATE_UNIT_SCALES.get(left.units)
        right_unit = _COORDINATE_UNIT_SCALES.get(right.units)
        if left_unit is None or right_unit is None:
            raise CoordinatesMismatchError(
                left._data,
                right._data,
                f"{units} are unsupported for automatic conversion. {convert_explicitly}",
            )
        left_family, left_scale = left_unit
        right_family, right_scale = right_unit
        reciprocal = {left_family, right_family} == {"length", "wavenumber"}
        if left_family != right_family and not reciprocal:
            raise CoordinatesMismatchError(
                left._data,
                right._data,
                f"{units} are incompatible for automatic conversion. {convert_explicitly}",
            )

        for coord in (left, right):
            if (
                coord.dtype.kind not in "iuf"
                or coord.dtype.itemsize > 8
                or coord.dtype.type is np.longdouble is not np.float64
            ):
                raise CoordinatesMismatchError(
                    left._data,
                    right._data,
                    "Automatic coordinate conversion requires real numeric NumPy "
                    f"dtypes up to 64 bits. {convert_explicitly}",
                )
            if coord.dtype.kind in "iu" and np.any(
                (coord._data > 2**53) | (coord._data < -(2**53))
            ):
                raise CoordinatesMismatchError(
                    left._data,
                    right._data,
                    "Integer coordinate exceeds the exact float64 integer range. "
                    f"{convert_explicitly}",
                )

        with np.errstate(over="ignore", invalid="ignore"):
            left_values = left.data.astype(np.float64, copy=False)
            right_values = right.data.astype(np.float64, copy=False)
        if not (np.all(np.isfinite(left_values)) and np.all(np.isfinite(right_values))):
            raise CoordinatesMismatchError(
                left_values,
                right_values,
                "Automatic conversion requires finite coordinates. "
                f"{convert_explicitly}",
            )
        if reciprocal and (np.any(left_values <= 0) or np.any(right_values <= 0)):
            raise CoordinatesMismatchError(
                left_values,
                right_values,
                "Reciprocal conversion requires positive coordinates. "
                f"{convert_explicitly}",
            )
        if (
            left_values.shape != right_values.shape
            or not NDMath._coordinate_grids_match(
                left_values,
                right_values,
                left_scale,
                right_scale,
                reciprocal=reciprocal,
            )
        ):
            raise CoordinatesMismatchError(
                left_values,
                right_values,
                f"{units} describe different grids. {convert_explicitly}",
            )

    @staticmethod
    def _coordinate_grids_match(left, right, left_scale, right_scale, *, reciprocal):
        """Cross-multiply integer ratios to avoid rounding at the tolerance boundary."""
        if reciprocal:
            product = 1 / (left_scale * right_scale)
            product_num, product_den = product.as_integer_ratio()
            tolerance_num, tolerance_den = _COORDINATE_TOLERANCE.as_integer_ratio()
            for a, b in zip(left, right, strict=True):
                a_num, a_den = a.as_integer_ratio()
                b_num, b_den = b.as_integer_ratio()
                error = builtins.abs(
                    a_num * b_num * product_den - product_num * a_den * b_den
                )
                magnitude = builtins.min(a_num * b_den, b_num * a_den)
                if tolerance_den * error >= tolerance_num * product_den * magnitude:
                    return False
            return True

        scale = left_scale / right_scale
        bound = _COORDINATE_TOLERANCE * builtins.min(1, scale)
        left_multiplier = scale.numerator * bound.denominator
        right_multiplier = scale.denominator * bound.denominator
        max_multiplier = scale.denominator * bound.numerator
        for a, b in zip(left, right, strict=True):
            a_num, a_den = a.as_integer_ratio()
            b_num, b_den = b.as_integer_ratio()
            error = builtins.abs(
                right_multiplier * b_num * a_den - left_multiplier * a_num * b_den
            )
            if error >= max_multiplier * a_den * b_den:
                return False
        return True

    # ------------------------------------------------------------------
    # Helper: resolve operation units
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_operation_units(
        fname: str,
        f: Callable,
        q,
        otherqs: list,
        remove_units: bool,
        compatible_units: bool,
        reflected: bool = False,
    ):
        """
        Compute the resulting units for an operation.

        Parameters
        ----------
        fname : str
            Operation name.
        f : Callable
            The original function.
        q : Quantity
            Probe quantity for the first operand.
        otherqs : list of Quantity
            Probe quantities for other operands (mutated in place).
        remove_units : bool
            Whether to strip units from the result.
        compatible_units : bool
            Whether the operation requires compatible units.

        Returns
        -------
        str or None
            Resolved unit string, or UNITLESS (None) if units are stripped.
        """

        units = UNITLESS

        if not remove_units:
            for i, otherq in enumerate(otherqs[:]):
                if hasattr(otherq, "units"):
                    otherqm = otherq.m.data if np.ma.isMaskedArray(otherq) else otherq.m
                    otherqs[i] = otherqm * otherq.units
                elif hasattr(q, "units") and (
                    fname in {"add", "sub", "iadd", "isub", "and", "xor", "or"}
                    or (reflected and fname == "subtract")
                ):
                    otherqs[i] = otherq * q.units

            f_u = f
            if compatible_units:
                f_u = np.add

            try:
                if reflected:
                    res = f_u(*otherqs, q) if otherqs else f_u(q)
                else:
                    res = f_u(q, *otherqs)
            except Exception as e:
                if not otherqs:
                    res = q
                else:
                    raise e

            if hasattr(res, "units"):
                units = res.units

        return units

    # ------------------------------------------------------------------
    # Helper: execute operation on magnitudes
    # ------------------------------------------------------------------

    @staticmethod
    def _execute_operation(
        f: Callable,
        fname: str,
        d: np.ndarray,
        args: list,
        isufunc: bool,
        reflected: bool = False,
        promote_inplace: bool = True,
    ) -> np.ndarray:
        """
        Execute *f* on data *d* and operand *args*.

        When *reflected* is True the operation is ``scalar / data`` instead of
        ``data / scalar``.

        Returns the result data array (may be masked).
        """

        from warnings import catch_warnings  # noqa: PLC0415
        from warnings import warn  # noqa: PLC0415

        import numpy as np  # noqa: PLC0415

        if isufunc:
            operands = (*args[:1], d, *args[1:]) if reflected else (d, *args)

            with catch_warnings(record=True) as ws:
                # ufunc-specific preprocessing
                if fname == "log1p":
                    fname = "log"
                    d = d + 1.0
                    operands = (d, *args)
                if fname in ["arccos", "arcsin", "arctanh"]:
                    if np.any(np.abs(d) > 1):
                        d = d.astype(np.complex128)
                        operands = (
                            (*args[:1], d, *args[1:]) if reflected else (d, *args)
                        )
                elif fname in ["sqrt"] and np.any(d < 0):
                    d = d.astype(np.complex128)
                    operands = (*args[:1], d, *args[1:]) if reflected else (d, *args)

                if fname == "sqrt":
                    data = d ** (1.0 / 2.0)
                elif fname == "cbrt":
                    data = np.sign(d) * np.abs(d) ** (1.0 / 3.0)
                else:
                    data = getattr(np, fname)(*operands)

                # Warning-based fallback to complex
                if ws and "invalid value encountered in " in ws[-1].message.args[0]:
                    if reflected:
                        data = getattr(np, fname)(
                            *args[:1], d.astype(np.complex128), *args[1:]
                        )
                    else:
                        data = getattr(np, fname)(d.astype(np.complex128), *args)

            # Emit the recorded warning outside the recording context so it
            # reaches the caller: domain errors on visible values leave visible
            # inf/nan (or complex promotion) instead of raising. This applies
            # uniformly to division by zero, overflow and invalid value.
            if ws:
                warn(ws[-1].message.args[0], category=ws[-1].category, stacklevel=2)
        else:
            branch = _ExecutionPlan.select(fname, d, args)
            promote = (
                promote_inplace
                and branch == _ExecutionPlan.REAL
                and not reflected
                and d.dtype.kind in "biufc"
            )
            divide_integer_inplace = (
                promote and fname == "itruediv" and d.dtype.kind in "biu"
            )
            if divide_integer_inplace:
                f = operator.truediv
            elif promote and fname in {
                "iadd",
                "isub",
                "imul",
                "itruediv",
                "ifloordiv",
                "imod",
                "ipow",
            }:
                with suppress(TypeError, ValueError):
                    norm_args = [
                        np.asarray(arg)
                        if not isinstance(
                            arg,
                            (int, float, complex, bool, np.generic, np.ndarray),
                        )
                        else arg
                        for arg in args
                    ]
                    target = np.result_type(d, *norm_args)
                    if target != d.dtype:
                        d = d.astype(target)
            try:
                if reflected:
                    data = _ExecutionPlan.execute(branch, f, args[0], [d])
                else:
                    data = _ExecutionPlan.execute(branch, f, d, args)
                if divide_integer_inplace and data.shape != d.shape:
                    raise ValueError(
                        f"non-broadcastable output operand with shape {d.shape} "
                        f"doesn't match the broadcast shape {data.shape}"
                    )
            except Exception as e:
                raise ArithmeticError(e.args[0]) from e

        return data

    @staticmethod
    def _explicit_operation_mask(
        is_masked: bool,
        obj,
        objtype: str,
        other,
        othertype: str | None,
    ) -> np.ndarray:
        """
        Return the explicit result mask for an arithmetic operation.

        The result mask is the union of the broadcast explicit masks of the
        NDDataset operands (a single masked source is preserved exactly).
        ``numpy.ma`` domain masks are never included. Returns ``NOMASK`` when
        no operand carries an explicit mask.
        """
        if not is_masked:
            return NOMASK

        masks: list = []
        for operand, otype in ((obj, objtype), (other, othertype)):
            if operand is None:
                continue
            if otype == "MaskedConstant":
                m = True
            elif otype in ("NDDataset", "Coord"):
                m = operand.mask
                if m is NOMASK or m is None:
                    continue
            elif isinstance(operand, np.ma.MaskedArray):
                m = operand.mask
            else:
                continue
            m = np.asarray(m, dtype=bool)
            if m.ndim == 0:
                if not bool(m):
                    continue
            elif not np.any(m):
                continue
            masks.append(m)

        if not masks:
            return NOMASK

        result = masks[0]
        for m in masks[1:]:
            result = result | m
        return result

    @staticmethod
    def _apply_explicit_mask(
        data: np.ndarray,
        d: np.ndarray,
        is_masked: bool,
        obj,
        objtype: str,
        other,
        othertype: str | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Restrict *data* to the explicit operand masks and return ``(data, mask)``.

        Any mask produced by ``numpy.ma`` domain rules is discarded; the
        operand input data *d* is restored at explicitly masked positions.
        """
        if isinstance(data, np.ma.MaskedArray):
            data = data._data

        mask = NDMath._explicit_operation_mask(
            is_masked, obj, objtype, other, othertype
        )

        if mask is NOMASK or not np.any(mask):
            return data, NOMASK

        mask = np.broadcast_to(np.asarray(mask, dtype=bool), data.shape).copy()
        if np.any(mask):
            source = np.broadcast_to(d, data.shape)
            if np.can_cast(source.dtype, data.dtype, casting="same_kind"):
                np.copyto(data, source, where=mask)

        return data, mask

    def _op(
        self,
        f: Callable,
        inputs: Sequence[ArrayLike],
        isufunc: bool = False,
        reflected: bool = False,
        inplace: bool = False,
    ) -> tuple[np.ndarray, str | None, np.ndarray, str | None, bool, Any]:
        # Achieve an operation f on the objs

        fname = f.__name__

        compatible_units = fname in self.__compatible_units
        remove_units = fname in self.__remove_units

        (
            fname,
            inputs,
            objtypes,
            returntype,
            is_masked,
            reflected,
        ) = self._preprocess_op_inputs(fname, inputs, reflected)

        # Now we can proceed

        # Out-of-place operations only read the first operand in the
        # preparation/execution/mask helpers below, so its defensive copy can
        # be skipped. In-place operations dispatch to mutating functions
        # (e.g. ``operator.iadd``) that modify the first operand's data
        # buffer directly; there the defensive copy is kept so the observable
        # behavior is unchanged: caller buffers (including arrays the dataset
        # was built from) are not mutated before the final assignments, a
        # non-writable buffer stays usable, and a failure after the numerical
        # step cannot leave the source partially mutated.
        source = inputs.pop(0)
        obj = cpy.copy(source) if inplace else source
        objtype = objtypes.pop(0)

        other = None
        othertype = None
        if inputs:
            other = cpy.copy(inputs.pop(0))
            othertype = objtypes.pop(0)

        # Is our first object a NDdataset
        # ------------------------------------------------------------------------------
        is_dataset = objtype == "NDDataset"

        broadcast_geometry = None
        if is_dataset and othertype == "NDDataset":
            broadcast_geometry = self._prepare_broadcast_geometry(
                obj, other, inplace=inplace
            )

        d = obj.data

        # Prepare probe quantities and operand data
        d, q, otherqs, args = self._prepare_operation_quantities(
            obj,
            other,
            d,
            fname,
            compatible_units,
            is_masked,
            is_dataset,
            objtype,
            othertype,
            broadcast_geometry,
        )

        integral_affine_operand = (
            _CANONICAL_OP_NAME.get(fname, fname) in {"add", "subtract", "multiply"}
            and len(args) == 1
            and (
                isinstance(args[0], (int, np.integer))
                or (
                    isinstance(args[0], np.ndarray)
                    and args[0].ndim == 0
                    and args[0].dtype.kind in "iu"
                )
            )
        )
        widen_integer_coord = (
            objtype == "Coord"
            and d.dtype.kind in "iu"
            and (
                source._dtype is None
                or (d.dtype.kind == "u" and reflected and not inplace)
            )
            and d.size > 0
            and (integral_affine_operand or fname in {"neg", "negative"})
        )
        if widen_integer_coord:
            source_dtype = d.dtype
            d = d.astype(object)
            q = Quantity(1, q.units) if isinstance(q, Quantity) else 1
            otherqs = [
                Quantity(1, probe.units) if isinstance(probe, Quantity) else 1
                for probe in otherqs
            ]
            if integral_affine_operand:
                args = [int(args[0])]

        # Resolve operation units
        units = self._resolve_operation_units(
            fname, f, q, otherqs, remove_units, compatible_units, reflected
        )

        # perform operation on magnitudes
        promote_inplace = not (
            objtype == "Coord" and getattr(obj, "_keep_integer_storage", False)
        )
        data = self._execute_operation(
            f, fname, d, args, isufunc, reflected, promote_inplace=promote_inplace
        )
        if widen_integer_coord:
            data = _narrow_integer_coord_result(data, source_dtype)

        # restrict the result mask to the explicit operand masks
        data, mask = self._apply_explicit_mask(
            data, d, is_masked, obj, objtype, other, othertype
        )

        # return calculated data, units and mask
        return data, units, mask, returntype, reflected, broadcast_geometry

    @staticmethod
    def _unary_op(f):
        @functools.wraps(f)
        def func(self):
            fname = f.__name__
            if hasattr(self, "history"):
                history = f"Unary operation {fname} applied"
            else:
                history = None

            data, units, mask, returntype, reflected, geometry = self._op(f, [self])
            return self._op_result(
                data,
                units,
                mask,
                history,
                returntype,
                fname=fname,
                operands=[self],
                reflected=reflected,
                geometry=geometry,
            )

        return func

    @staticmethod
    def _check_order(fname, inputs):
        objtypes = []
        returntype = None
        reflected = False
        for _i, obj in enumerate(inputs):
            # type
            objtype = type(obj).__name__
            objtypes.append(objtype)
            if objtype == "NDDataset":
                returntype = "NDDataset"
            elif objtype == "Coord" and returntype != "NDDataset":
                returntype = "Coord"
            else:
                # only the three above type have math capabilities in spectrochempy.
                pass

        # it may be necessary to change the object order regarding the types
        if returntype in ["NDDataset", "Coord"] and objtypes[0] != returntype:
            inputs.reverse()
            objtypes.reverse()

            if fname in ["mul", "add", "iadd"]:
                pass
            elif fname in ["truediv", "divide", "true_divide"]:
                reflected = True
            elif fname in ["isub", "sub", "subtract"]:
                if _reflect_integer_coord_subtraction(returntype, *inputs):
                    reflected = True
                else:
                    fname = "add"
                    inputs[0] = np.negative(inputs[0])
            elif fname in ["pow"]:
                fname = "exp"
                # rebind (not in-place ``*=``) so the source operand is never
                # mutated: ``2 ** ds`` must not alter ``ds``.
                inputs[0] = inputs[0] * np.log(inputs[1])
                inputs = inputs[:1]
            else:
                raise NotImplementedError

        f = getattr(np, fname) if fname in ["exp"] else getattr(operator, fname)
        return f, inputs, reflected

    @staticmethod
    def _binary_op(f, reflexive=False):
        @functools.wraps(f)
        def func(self, other):
            fname = f.__name__
            # Keep the operands in mathematical order for the title engine;
            # `_check_order` may reorder them in place for computation.
            operands = [self, other] if not reflexive else [other, self]
            history_entry = None
            if fname in {"add", "sub"} and self._implements("NDDataset"):
                right = operands[1]
                history_entry = {
                    "operation": "add" if fname == "add" else "subtract",
                    "parameters": {
                        "sources": [
                            _history_operand(operands[0], "left"),
                            _history_operand(right, "right"),
                        ]
                    },
                }
            fm, objs, reflected = self._check_order(fname, list(operands))

            if hasattr(self, "history"):
                if fname == "sub":
                    history = (
                        f"Subtracted `{_get_name(operands[1])}` from "
                        f"`{_get_name(operands[0])}`"
                    )
                else:
                    history = (
                        f"Binary operation {fm.__name__} with "
                        f"`{_get_name(objs[-1])}` has been performed"
                    )
            else:
                history = None
            if history_entry is not None:
                history_entry["message"] = history.strip()

            data, units, mask, returntype, reflected, geometry = self._op(
                fm, objs, reflected=reflected
            )
            return self._op_result(
                data,
                units,
                mask,
                history,
                returntype,
                fname=fname,
                operands=operands,
                reflected=reflected,
                geometry=geometry,
                history_entry=history_entry,
            )

        return func

    @staticmethod
    def _inplace_binary_op(f):
        @functools.wraps(f)
        def func(self, other):
            fname = f.__name__
            if hasattr(self, "history"):
                history = f"Inplace binary op: {fname}  with `{_get_name(other)}` "
            else:
                history = None
            objs = [self, other]
            fm, objs, reflected = self._check_order(fname, objs)

            data, units, mask, returntype, reflected, _geometry = self._op(
                fm, objs, reflected=reflected, inplace=True
            )

            # Apply the shared arithmetic title engine in place: same canonical
            # names as the plain operators (``iadd`` -> ``add``, ``ipow`` ->
            # ``power``, ...) so ``ds **= 2`` behaves like ``ds = ds ** 2``.
            title = _TITLE_PRESERVE_SENTINEL
            if returntype != "Coord":
                title = _title_for(fname, [self, other], reflected)

            uniform = returntype == "Coord" and _preserves_uniform_coord(
                self, fname, [self, other], data
            )
            refresh_integer_grid = (
                returntype == "Coord" and not _has_stale_integer_grid((self, other))
            )
            self._apply_inplace_result(data, units, mask, title, history)
            if uniform:
                self._remember_uniform_grid()
            if returntype == "Coord" and self._data.dtype.kind not in "iu":
                self._keep_integer_storage = False
            if refresh_integer_grid:
                self._update_integer_float_grid_after_math((self, other))

            return self

        return func

    def _apply_inplace_result(self, data, units, mask, title, history):
        """
        Apply a fully prepared in-place result as one trait transaction.

        The rollback covers trait replacements made by this operation.  It does
        not undo arbitrary in-place mutations performed by custom observers on
        mutable objects referenced by other traits.
        """
        previous_trait_values = self._trait_values.copy()

        try:
            with self.hold_trait_notifications():
                self._data = data
                self._units = units
                self._mask = mask
                if title is not _TITLE_PRESERVE_SENTINEL:
                    self._title = title
                if history is not None and hasattr(self, "history"):
                    # The public history setter appends in place.  Replace the
                    # list first so the rollback snapshot remains untouched.
                    self._history = list(self._history)
                    self.history = history
        except Exception:
            # Traitlets rolls back cross-validation failures, but notification
            # callbacks can also fail after several held traits were assigned.
            # Restore the trait references replaced by this operation.  This is
            # intentionally shallow: side effects performed inside custom
            # observers on other mutable trait values are outside the rollback
            # guarantee.
            self._trait_values.clear()
            self._trait_values.update(previous_trait_values)
            raise

    def _op_result(
        self,
        data,
        units=None,
        mask=None,
        history=None,
        returntype=None,
        fname=None,
        operands=None,
        reflected=False,
        geometry=None,
        history_entry=None,
    ):
        # make a new NDArray resulting of some operation

        new = self.copy()
        if returntype == "NDDataset" and not new._implements("NDDataset"):
            from spectrochempy.core.dataset.nddataset import NDDataset

            new = NDDataset(new)

        if isinstance(data, np.ndarray) and data.dtype != new._dtype:
            if (
                data.dtype in TYPE_COMPLEX
                or data.dtype == np.float64
                or data.dtype == np.bool_
            ):
                new._dtype = None
            elif new._dtype is not None or (
                data.dtype.kind in "biufc"
                and np.result_type(np.float64, data.dtype) != np.float64
            ):
                new._dtype = data.dtype
        new._data = cpy.deepcopy(data)
        if returntype == "Coord":
            if new._data.dtype.kind not in "iu":
                new._keep_integer_storage = False
            if _preserves_uniform_coord(self, fname, operands, data):
                new._remember_uniform_grid()
            if not _has_stale_integer_grid(operands):
                new._update_integer_float_grid_after_math(operands)

        if geometry is not None:
            new._dims = list(geometry.dims)
            new._coordset = cpy.deepcopy(geometry.coordset)

        # update the attributes
        new._units = cpy.copy(units)
        if mask is not None and np.any(mask != NOMASK):
            new._mask = cpy.copy(mask)
        if history_entry is not None and hasattr(new, "_append_history_entry"):
            new._append_history_entry(**history_entry)
        elif history is not None and hasattr(new, "history"):
            new.history = history.strip()

        # apply the arithmetic title semantics (shared engine for operators and
        # ufuncs); the title is set to the composed form or to an absent state.
        # Store the raw value because the ``title`` setter ignores falsy values,
        # and an absent title is represented as ``_title = None``.
        # Coord results are excluded: their title semantics are governed
        # elsewhere (CoordSet display default), not by this policy.
        if fname is not None and operands and returntype != "Coord":
            title = _title_for(fname, operands, reflected)
            if title is not _TITLE_PRESERVE_SENTINEL:
                new._title = title

        # case when we want to return a simple masked ndarray
        if returntype == "masked_array":
            return new.masked_data

        return new


# --------------------------------------------------------------------------------------
# ARITHMETIC ON NDArray
# --------------------------------------------------------------------------------------
# unary operators
UNARY_OPS = ["neg", "pos", "abs"]

# binary operators
CMP_BINARY_OPS = ["lt", "le", "ge", "gt"]
NUM_BINARY_OPS = ["add", "sub", "and", "xor", "or", "mul", "truediv", "floordiv", "pow"]


def _op_str(name):
    return f"__{name}__"


def _get_op(name):
    return getattr(operator, _op_str(name))


thismodule = sys.modules[__name__]


def _set_operators(cls, priority=50):
    cls.__array_priority__ = priority

    # unary ops
    for name in UNARY_OPS:
        setattr(cls, _op_str(name), cls._unary_op(_get_op(name)))

    for name in CMP_BINARY_OPS + NUM_BINARY_OPS:
        setattr(cls, _op_str(name), cls._binary_op(_get_op(name)))

    for name in NUM_BINARY_OPS:
        # only numeric operations have in-place and reflexive variants
        setattr(cls, _op_str("r" + name), cls._binary_op(_get_op(name), reflexive=True))

        setattr(cls, _op_str("i" + name), cls._inplace_binary_op(_get_op("i" + name)))


# --------------------------------------------------------------------------------------
# Add module functions from NDMath
# --------------------------------------------------------------------------------------
# make some NDMath operation accessible from the spectrochempy API
def _update_api_funclist(obj):
    # Automatically create a list of all math function to be published as API functions
    funcs = []
    for item in inspect.getmembers(obj):
        _name, _type = item
        if not _name.startswith("_"):
            funcs.append(_name)
    return funcs


api_funcs = _update_api_funclist(NDMath)
# print(api_funcs)

for funcname in api_funcs:
    setattr(thismodule, funcname, getattr(NDMath, funcname))
    thismodule.__all__.append(funcname)


def exp(x, *args, **kwargs):
    """Calculate the exponential of all elements in the input array."""
    return np.exp(x, *args, **kwargs)


def log(x, *args, **kwargs):
    """Calculate the natural logarithm element-wise."""
    return np.log(x, *args, **kwargs)


def log10(x, *args, **kwargs):
    """Return the base-10 logarithm of the input array element-wise."""
    return np.log10(x, *args, **kwargs)


def sin(x, *args, **kwargs):
    """Calculate the trigonometric sine element-wise."""
    return np.sin(x, *args, **kwargs)


def cos(x, *args, **kwargs):
    """Calculate the trigonometric cosine element-wise."""
    return np.cos(x, *args, **kwargs)


for funcname in ["exp", "log", "log10", "sin", "cos"]:
    thismodule.__all__.append(funcname)
