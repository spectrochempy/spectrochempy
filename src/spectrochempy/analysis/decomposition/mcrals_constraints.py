# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""
Public MCRALS constraint classes.

This module defines the **public constraint API** for :class:`MCRALS`.

Each class represents a single piece of scientific prior knowledge about
the concentration (``"C"``) or spectral (``"St"``) profiles that
``MCRALS`` estimates. The classes are *declarative*: they describe
**what is known**, not **how** the knowledge is incorporated into the
ALS optimisation.  The enforcement engine is the internal constraint
pipeline in :mod:`spectrochempy.analysis.decomposition.mcrals`.

The conversion pipeline is::

    public Constraint objects
            |
            v
    _public_to_internal()        (in MCRALS)
            |
            v
    internal _Constraint objects  (enforced during ALS iterations)

The canonical profile identifiers are ``"C"`` (concentrations) and
``"St"`` (spectra).  Each constraint validates its ``profile`` argument
against this set.

Example::

    from spectrochempy.analysis.constraints import Closure, Monotonic, NonNegative

    constraints = [
        NonNegative("C"),
        Closure("C"),
        Monotonic("C", "increasing", components=[0]),
    ]

Not all constraints are connected to the engine yet.  The following are
enforced during :meth:`MCRALS.fit`:

- :class:`NonNegative` — ``"C"`` and ``"St"``
- :class:`Closure` — ``"C"`` only
- :class:`Unimodal` — ``"C"`` and ``"St"``
- :class:`Monotonic` — ``"C"`` only
- :class:`ComponentPresence` — ``"C"`` in vertically augmented data
- :class:`Trilinear` — ``"C"`` in vertically augmented data
- :class:`ModelProfile` — ``"C"`` and ``"St"``

The remaining constraint classes (:class:`ZeroRegion`, :class:`Selectivity`,
:class:`FixedValues`, :class:`ReferenceProfile`) are validated at
construction time but raise :class:`NotImplementedError` if passed to
:meth:`MCRALS.fit`.
"""

# DEVNOTE:
# API methods accessible as  scp.method or scp.class must be defined in __all__
# Configurable class (requires a configuration file) must be declared in
# __configurables__. None of the constraint classes are configurable.

__all__ = [
    "Constraint",
    "NonNegative",
    "Closure",
    "Unimodal",
    "Monotonic",
    "ZeroRegion",
    "Selectivity",
    "FixedValues",
    "ReferenceProfile",
    "ComponentPresence",
    "Trilinear",
    "ModelProfile",
]

import numpy as np

# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

#: Canonical profile identifiers accepted by every constraint.
_PROFILES = ("C", "St")

#: Admissible monotonic directions.
_DIRECTIONS = ("increasing", "decreasing")

#: Admissible unimodal modalities. ``"strict"`` enforces a single
#: maximum, while ``"smooth"`` allows a flat-topped region.
_UNIMODAL_MODS = ("strict", "smooth")


def _validate_profile(profile):
    """
    Validate the ``profile`` argument.

    Parameters
    ----------
    profile : str
        Canonical profile identifier. Must be ``"C"`` (concentrations) or
        ``"St"`` (spectra).

    Raises
    ------
    TypeError
        If ``profile`` is not a string.
    ValueError
        If ``profile`` is not one of the canonical identifiers.

    Returns
    -------
    str
        The validated profile identifier.
    """
    if not isinstance(profile, str):
        raise TypeError(f"profile must be a string, got {type(profile).__name__!r}.")
    if profile not in _PROFILES:
        raise ValueError(f"profile must be one of {_PROFILES!r}, got {profile!r}.")
    return profile


def _validate_components(components, *, name="components", allow_none=True):
    """
    Validate a component-selection list.

    A component selection is either ``None`` (meaning "all components",
    the default for most constraints) or a list of non-negative integer
    indices. Indices may be in any order and need not be contiguous.

    Parameters
    ----------
    components : None or list[int]
        Component selection.
    name : str, optional
        Argument name used in error messages.
    allow_none : bool, optional
        If ``True`` (default), ``None`` is accepted and means "all".

    Raises
    ------
    TypeError
        If the selection is not a list or contains non-integer entries.
    ValueError
        If the list is empty or contains negative indices.

    Returns
    -------
    list[int] or None
        The validated selection as a list of ints, or ``None``.
    """
    if components is None:
        if not allow_none:
            raise ValueError(f"{name} must be a non-empty list of integers.")
        return None
    if isinstance(components, (int,)):
        raise TypeError(
            f"{name} must be a list of integers, got a single int. "
            f"Use [{components}] to select a single component."
        )
    if not isinstance(components, (list, tuple)):
        raise TypeError(
            f"{name} must be a list of integers, got {type(components).__name__!r}."
        )
    out = []
    for idx in components:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TypeError(
                f"{name} entries must be integers, got "
                f"{type(idx).__name__!r} ({idx!r})."
            )
        if idx < 0:
            raise ValueError(f"{name} entries must be non-negative, got {idx!r}.")
        out.append(idx)
    if not out:
        raise ValueError(f"{name} must not be empty.")
    return out


def _validate_component(component, *, name="component"):
    """
    Validate a single component index.

    Parameters
    ----------
    component : int
        Non-negative integer index.
    name : str, optional
        Argument name used in error messages.

    Raises
    ------
    TypeError
        If ``component`` is not an integer.
    ValueError
        If ``component`` is negative.

    Returns
    -------
    int
        The validated component index.
    """
    if isinstance(component, bool) or not isinstance(component, int):
        raise TypeError(f"{name} must be an integer, got {type(component).__name__!r}.")
    if component < 0:
        raise ValueError(f"{name} must be non-negative, got {component!r}.")
    return component


def _validate_tolerance(tolerance, *, name="tolerance"):
    """
    Validate a tolerance parameter.

    Tolerances are expected to be real numbers ``>= 1.0``. This mirrors
    the historical ``monoIncTol`` / ``monoDecTol`` semantics where a
    value of ``1.0`` makes the constraint a strict bound and a value
    above ``1.0`` allows small local violations.

    Parameters
    ----------
    tolerance : float
        Tolerance value.
    name : str, optional
        Argument name used in error messages.

    Raises
    ------
    TypeError
        If ``tolerance`` is not a real number.
    ValueError
        If ``tolerance`` is less than ``1.0``.

    Returns
    -------
    float
        The validated tolerance as a float.
    """
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise TypeError(
            f"{name} must be a real number, got {type(tolerance).__name__!r}."
        )
    tol = float(tolerance)
    if tol < 1.0:
        raise ValueError(f"{name} must be >= 1.0 to remain admissible, got {tol!r}.")
    return tol


def _validate_closure_method(method, *, name="method"):
    """
    Validate a closure enforcement method.

    Parameters
    ----------
    method : str
        Either ``"scaling"`` or ``"constantSum"``.
    name : str, optional
        Argument name used in error messages.

    Raises
    ------
    TypeError
        If ``method`` is not a string.
    ValueError
        If ``method`` is not one of the admissible values.

    Returns
    -------
    str
        The validated method.
    """
    if not isinstance(method, str):
        raise TypeError(f"{name} must be a string, got {type(method).__name__!r}.")
    _CLOSURE_METHODS = ("scaling", "constantSum")
    if method not in _CLOSURE_METHODS:
        raise ValueError(f"{name} must be one of {_CLOSURE_METHODS!r}, got {method!r}.")
    return method


def _validate_target(target, *, name="target"):
    """
    Validate a closure target.

    The target is either:

    * a positive scalar number that the selected components should sum to
      at every row (e.g. ``1.0`` for unit-sum closure), or
    * an array-like of per-row target values.

    A zero scalar target would imply all selected components are
    identically zero, which is not a meaningful closure and is rejected.
    Array-like targets are validated only for being an admissible
    array-like — shape and positivity checks are deferred to the
    enforcement engine.

    Parameters
    ----------
    target : float or array-like
        Closure target.  A scalar must be strictly positive.  An
        array-like is passed through without copying or shape validation.
    name : str, optional
        Argument name used in error messages.

    Raises
    ------
    TypeError
        If ``target`` is a boolean, a string, ``None``, or another
        non-numeric, non-iterable object.
    ValueError
        If ``target`` is a scalar that is not strictly positive.

    Returns
    -------
    float or object
        The validated target.  Scalars are returned as ``float``;
        array-likes are returned unchanged (no copy).
    """
    if isinstance(target, bool):
        raise TypeError(f"{name} must be a numeric scalar or array-like, got bool.")
    # Scalar case: must be a positive number.
    if isinstance(target, (int, float)):
        t = float(target)
        if t <= 0.0:
            raise ValueError(f"{name} must be strictly positive, got {t!r}.")
        return t
    # Array-like case: delegate to the generic array-like validator.
    # None, strings, and scalars are already rejected above.
    return _validate_array_like(target, name=name)


def _values_equal(a, b, *, name="value"):
    """
    Compare two array-like values, handling numpy arrays correctly.

    Scalars and plain Python lists/tuples are compared with ``==``.
    Numpy arrays are compared via :func:`numpy.array_equal`.

    Parameters
    ----------
    a : object
    b : object
    name : str, optional
        Name used only for consistency with the signature convention.

    Returns
    -------
    bool
    """
    a_is_ndarray = isinstance(a, np.ndarray)
    b_is_ndarray = isinstance(b, np.ndarray)
    if a_is_ndarray and b_is_ndarray:
        return bool(np.array_equal(a, b))
    if a_is_ndarray != b_is_ndarray:
        return False
    return a == b


def _targets_equal(a, b):
    """
    Compare two closure-target values, handling array-likes correctly.

    Scalars are compared with ``==``.  Array-likes are compared via
    :func:`numpy.array_equal` so that element-wise comparison yields a
    single boolean (rather than a per-element array that would confuse
    tuple comparison in the base-class ``__eq__``).

    Parameters
    ----------
    a : float or array-like
    b : float or array-like

    Returns
    -------
    bool
    """
    a_is_scalar = isinstance(a, (int, float))
    b_is_scalar = isinstance(b, (int, float))
    if a_is_scalar and b_is_scalar:
        return a == b
    if a_is_scalar != b_is_scalar:
        return False
    # Both are array-like.
    try:
        return bool(np.array_equal(a, b))
    except Exception:  # noqa: BLE001
        return False


def _validate_region(region, *, name="region"):
    """
    Validate a region (index range) selection.

    A region is a 2-tuple ``(start, stop)`` of non-negative integers
    with ``stop > start``. It denotes the contiguous range of indices
    (e.g. wavelengths or observations) over which the constraint
    applies.

    Parameters
    ----------
    region : tuple[int, int]
        ``(start, stop)`` of the region, half-open.
    name : str, optional
        Argument name used in error messages.

    Raises
    ------
    TypeError
        If ``region`` is not a sequence or contains non-integer entries.
    ValueError
        If the region does not have exactly two non-negative entries
        with ``stop > start``.

    Returns
    -------
    tuple[int, int]
        The validated ``(start, stop)`` pair.
    """
    if region is None:
        raise ValueError(f"{name} must be a (start, stop) pair, got None.")
    if isinstance(region, (list, tuple)):
        if len(region) != 2:
            raise ValueError(
                f"{name} must have exactly two entries (start, stop), "
                f"got {len(region)}."
            )
        out = []
        for v in region:
            if isinstance(v, bool) or not isinstance(v, int):
                raise TypeError(
                    f"{name} entries must be integers, got "
                    f"{type(v).__name__!r} ({v!r})."
                )
            out.append(v)
        start, stop = out
        if start < 0:
            raise ValueError(f"{name} start must be non-negative, got {start!r}.")
        if stop <= start:
            raise ValueError(
                f"{name} stop must be greater than start, got ({start!r}, {stop!r})."
            )
        return start, stop
    raise TypeError(
        f"{name} must be a list or tuple of two integers, got "
        f"{type(region).__name__!r}."
    )


def _validate_unimodal_mod(mod, *, name="mod"):
    """
    Validate the unimodal modality.

    Parameters
    ----------
    mod : str
        Either ``"strict"`` (single maximum) or ``"smooth"`` (allows a
        flat-topped region).
    name : str, optional
        Argument name used in error messages.

    Raises
    ------
    TypeError
        If ``mod`` is not a string.
    ValueError
        If ``mod`` is not one of the admissible values.

    Returns
    -------
    str
        The validated modality.
    """
    if not isinstance(mod, str):
        raise TypeError(f"{name} must be a string, got {type(mod).__name__!r}.")
    if mod not in _UNIMODAL_MODS:
        raise ValueError(f"{name} must be one of {_UNIMODAL_MODS!r}, got {mod!r}.")
    return mod


def _validate_direction(direction, *, name="direction"):
    """
    Validate the monotonicity direction.

    Parameters
    ----------
    direction : str
        Either ``"increasing"`` or ``"decreasing"``.
    name : str, optional
        Argument name used in error messages.

    Raises
    ------
    TypeError
        If ``direction`` is not a string.
    ValueError
        If ``direction`` is not one of the admissible values.

    Returns
    -------
    str
        The validated direction.
    """
    if not isinstance(direction, str):
        raise TypeError(f"{name} must be a string, got {type(direction).__name__!r}.")
    if direction not in _DIRECTIONS:
        raise ValueError(f"{name} must be one of {_DIRECTIONS!r}, got {direction!r}.")
    return direction


def _validate_blocks(blocks, *, name="blocks"):
    """
    Validate a block-selection list for augmented data.

    A block selection is either ``None`` (meaning "all blocks", the
    default) or a list of non-negative integer indices.

    Parameters
    ----------
    blocks : None or list[int]
        Block selection.
    name : str, optional
        Argument name used in error messages.

    Raises
    ------
    TypeError
        If the selection is not a list or contains non-integer entries.
    ValueError
        If the list is empty or contains negative indices.

    Returns
    -------
    list[int] or None
        The validated selection as a list of ints, or ``None``.
    """
    if blocks is None:
        return None
    if isinstance(blocks, (int,)):
        raise TypeError(
            f"{name} must be a list of integers, got a single int. "
            f"Use [{blocks}] to select a single block."
        )
    if not isinstance(blocks, (list, tuple)):
        raise TypeError(
            f"{name} must be a list of integers, got {type(blocks).__name__!r}."
        )
    out = []
    for idx in blocks:
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TypeError(
                f"{name} entries must be integers, got "
                f"{type(idx).__name__!r} ({idx!r})."
            )
        if idx < 0:
            raise ValueError(f"{name} entries must be non-negative, got {idx!r}.")
        out.append(idx)
    if not out:
        raise ValueError(f"{name} must not be empty.")
    return out


def _validate_array_like(values, *, name):
    """
    Validate that an object can be interpreted as an array-like.

    Accepted inputs are any object that carries profile-shaped numeric
    data without being a scalar. The following are accepted in
    particular:

    - ``numpy.ndarray``
    - ``spectrochempy.NDDataset``
    - ``spectrochempy.Coord``
    - ``list``
    - ``tuple``
    - any other object exposing ``__iter__`` (a generator is consumed
      only far enough to be recognised as iterable — see Notes).

    No copy is made and no particular numeric container is enforced.
    Shape compatibility with the constrained profile subset is
    validated lazily, at enforcement time, by the ALS engine; the
    skeleton API does not know the number of components or the data
    shape and so deliberately does not check it here.

    Parameters
    ----------
    values : object
        Candidate array-like.
    name : str
        Argument name used in error messages.

    Raises
    ------
    TypeError
        If ``values`` is ``None``, a scalar (``bool`` / ``int`` /
        ``float``), or not iterable.

    Returns
    -------
    object
        The passed object, unchanged. No copy is made; the enforcement
        engine will later perform any necessary conversion.

    Notes
    -----
    Strings are rejected even though they are technically iterable,
    because they are a common mistake (e.g. passing a column name
    instead of the data) and never a meaningful profile.
    """
    if values is None:
        raise TypeError(f"{name} must be an array-like, got None.")
    if isinstance(values, str):
        raise TypeError(f"{name} must be an array-like of numbers, got a string.")
    if isinstance(values, (bool, int, float)):
        raise TypeError(
            f"{name} must be an array-like, got a scalar ({type(values).__name__!r})."
        )
    # Explicit allow-list of the common array-likes consumed by users.
    # NDDataset / Coord are imported lazily to avoid a hard dependency
    # cycle at module import time.
    try:
        from spectrochempy.core.dataset.nddataset import Coord
        from spectrochempy.core.dataset.nddataset import NDDataset

        if isinstance(values, (Coord, NDDataset)):
            return values
    except ImportError:  # pragma: no cover - core is always importable
        pass
    if isinstance(values, (list, tuple, np.ndarray)):
        return values
    # Fall back to a generic iterable check: any object exposing
    # ``__iter__`` (e.g. a generator, a pandas Series, a range) is
    # accepted. Iterating just to check would be wasteful, so we rely
    # on ``__iter__`` presence rather than calling ``iter(values)``.
    if hasattr(values, "__iter__"):
        return values
    raise TypeError(
        f"{name} must be an array-like (list, tuple, numpy array, "
        f"NDDataset, Coord, or any iterable of numbers), got "
        f"{type(values).__name__!r}."
    )


def _validate_callable(model, *, name="model"):
    """
    Validate that an object is callable.

    Parameters
    ----------
    model : object
        Candidate callable.
    name : str, optional
        Argument name used in error messages.

    Raises
    ------
    TypeError
        If ``model`` is not callable.

    Returns
    -------
    object
        The passed callable.
    """
    if not callable(model):
        raise TypeError(f"{name} must be callable, got {type(model).__name__!r}.")
    return model


# --------------------------------------------------------------------------------------
# Base class
# --------------------------------------------------------------------------------------


class Constraint:
    """
    Abstract base class for MCRALS constraints.

    A constraint represents a single piece of scientific prior knowledge
    about the concentration (``"C"``) or spectral (``"St"``) profiles
    estimated by :class:`spectrochempy.MCRALS`.

    Every public constraint subclasses this base and accepts ``profile``
    as its first positional argument. The base class validates the
    profile identifier and provides a uniform ``repr`` and equality
    protocol so that constraints can be compared and inspected
    consistently.

    This base is **not** itself instantiable as a usable constraint: it
    carries no scientific meaning. Subclass it to define a new
    constraint family; do not subclass ``Constraint`` directly when
    defining a new scientific concept — pick or introduce a dedicated
    subclass instead.

    Parameters
    ----------
    profile : str
        Canonical profile identifier. Must be ``"C"`` (concentrations)
        or ``"St"`` (spectra).

    Raises
    ------
    TypeError
        If ``profile`` is not a string.
    ValueError
        If ``profile`` is not one of the canonical identifiers.

    Notes
    -----
    Constraint objects store and validate the user's settings.
    During fitting, the ALS engine applies the constraints it supports.

    See Also
    --------
    NonNegative : Non-negativity constraint.
    Closure : Closure (constant sum) constraint.
    Unimodal : Unimodality constraint.
    Monotonic : Monotonicity constraint.
    """

    def __init__(self, profile, blocks=None):
        self._profile = _validate_profile(profile)
        self._blocks = _validate_blocks(blocks)

    # -- properties ------------------------------------------------------
    @property
    def profile(self):
        """str: Canonical profile identifier (``"C"`` or ``"St"``)."""
        return self._profile

    @property
    def blocks(self):
        """list[int] or None: Block indices for augmented data (``None`` means all blocks)."""
        return self._blocks

    # -- representation --------------------------------------------------
    def _repr_params(self):
        """
        Return a list of ``(name, value)`` pairs for ``__repr__``.

        Subclasses override this to expose their *public* parameters
        (never leading underscores). The base implementation exposes
        only ``profile``.
        """
        params = [("profile", self._profile)]
        if self._blocks is not None:
            params.append(("blocks", self._blocks))
        return params

    def __repr__(self):
        params = ", ".join(f"{name}={value!r}" for name, value in self._repr_params())
        return f"{type(self).__name__}({params})"

    # -- equality --------------------------------------------------------
    def __eq__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        return self._public_state() == other._public_state()

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result

    # __eq__ is defined, so __hash__ defaults to None (unhashable). This
    # is intentional: constraint objects hold mutable collections and are
    # not meant to participate in dicts/sets at the skeleton stage.

    def _public_state(self):
        """
        Return a tuple of the public parameter values, in canonical order.

        Used by ``__eq__``. The default returns the values from
        ``_repr_params`` in the same order. Subclasses with non-hashable
        parameters (numpy arrays) should override this if they need a
        comparison that acknowledges array shape but not exact float
        equality (the default implementation below handles arrays via
        ``numpy.array_equal`` through ``__eq__`` on the underlying
        object — which is fine for the skeleton).
        """
        return tuple(value for _, value in self._repr_params())

    # -- introspection ---------------------------------------------------
    @property
    def name(self):
        """str: Short human-readable name of the constraint family."""
        return type(self).__name__


# --------------------------------------------------------------------------------------
# Projection constraints
# --------------------------------------------------------------------------------------


class NonNegative(Constraint):
    """
    Non-negativity constraint.

    States that the selected components of a profile must remain
    non-negative. This is the most common MCR-ALS constraint for both
    concentrations (positive absorptivities / amounts) and spectra
    (positive absorptivities).

    Parameters
    ----------
    profile : str
        ``"C"`` (concentrations) or ``"St"`` (spectra).
    components : list[int], optional
        Component indices to which the constraint applies. ``None``
        (default) means "all components".

    Examples
    --------
    >>> from spectrochempy.analysis.constraints import NonNegative
    >>> NonNegative("C")
    NonNegative(profile='C', components=None)
    >>> NonNegative("St", components=[0, 2])
    NonNegative(profile='St', components=[0, 2])
    """

    def __init__(self, profile, components=None, blocks=None):
        super().__init__(profile, blocks=blocks)
        self._components = _validate_components(components)

    def _repr_params(self):
        params = [("profile", self._profile), ("components", self._components)]
        if self._blocks is not None:
            params.append(("blocks", self._blocks))
        return params

    @property
    def components(self):
        """list[int] or None: Component selection (``None`` means "all")."""
        return self._components


class Closure(Constraint):
    """
    Closure (constant sum) constraint.

    Fit the sum of the selected components to a target, typically a total
    concentration of one per observation.

    Parameters
    ----------
    profile : str
        Use ``"C"`` for fitting. The constructor also accepts ``"St"``,
        but ``MCRALS.fit`` supports this constraint only on concentrations.
    components : list[int], optional
        Component indices included in the closure. ``None`` (default)
        means "all components".
    target : float or array-like, optional
        Target sum for the selected components.  A scalar is applied
        to every row; for a single dataset, an array-like supplies one target
        per original input row, including fully masked observations. Targets
        for fully masked rows are excluded from fitting together with those
        rows. For augmented data, array targets retain their block-local
        interpretation.
        Default is ``1.0``.
    method : str, optional
        With ``"scaling"`` (default), fit one multiplier per selected component
        by least squares across observations. Individual row sums can differ
        from their targets. With ``"constantSum"``, multiply the selected
        components in each row by the target divided by their sum. For a
        nonzero sum this enforces the target while preserving the proportions
        within the row, as in the equality closure of MCR-ALS 2.0. A zero
        sum stays zero.

    Examples
    --------
    >>> from spectrochempy.analysis.constraints import Closure
    >>> Closure("C")
    Closure(profile='C', components=None, target=1.0)
    >>> Closure("C", components=[0, 1], target=100.0)
    Closure(profile='C', components=[0, 1], target=100.0)
    >>> import numpy as np
    >>> Closure("C", target=np.array([1.0, 1.0, 1.0]))
    Closure(profile='C', components=None, target=array([1., 1., 1.]))
    """

    def __init__(
        self, profile, components=None, target=1.0, method="scaling", blocks=None
    ):
        super().__init__(profile, blocks=blocks)
        self._components = _validate_components(components)
        self._target = _validate_target(target)
        self._method = _validate_closure_method(method)

    def _repr_params(self):
        params = [
            ("profile", self._profile),
            ("components", self._components),
            ("target", self._target),
        ]
        if self._method != "scaling":
            params.append(("method", self._method))
        if self._blocks is not None:
            params.append(("blocks", self._blocks))
        return params

    @property
    def components(self):
        """list[int] or None: Components in the closure (``None`` = all)."""
        return self._components

    @property
    def target(self):
        """Float or array-like: Target sum for the selected components."""
        return self._target

    @property
    def method(self):
        """str: Closure enforcement method (``'scaling'`` or ``'constantSum'``)."""
        return self._method

    # -- equality --------------------------------------------------------
    # Override base-class ``__eq__`` so that array-valued targets are
    # compared element-wise via ``np.array_equal`` rather than through
    # the default tuple-element comparison (which would fail when one
    # element is a numpy array).

    def __eq__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        if self._profile != other._profile:
            return False
        if self._components != other._components:
            return False
        if self._method != other._method:
            return False
        return _targets_equal(self._target, other._target)

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result


class Unimodal(Constraint):
    """
    Unimodality constraint.

    Use when a selected concentration or spectral profile is expected to have
    one peak along the constrained axis.

    Parameters
    ----------
    profile : str
        ``"C"`` (concentrations) or ``"St"`` (spectra).
    components : list[int], optional
        Component indices to which the constraint applies. ``None``
        (default) means "all components".
    tolerance : float, optional
        Must be at least ``1.0``. Moving outwards from the maximum on each side,
        a point is corrected if it exceeds the preceding value times
        ``tolerance``.
        With ``1.0``, any outward increase triggers a correction. With the
        default ``1.1``, successive small increases can accumulate because the
        comparison uses the preceding point. The MCR-ALS 2.0 toolbox instead
        compares with the lowest value encountered on that side.
    mod : str, optional
        How to correct a violation. ``"strict"`` (default) copies the preceding
        value. ``"smooth"`` averages the two values and revisits the profile.

    Examples
    --------
    >>> from spectrochempy.analysis.constraints import Unimodal
    >>> Unimodal("C")
    Unimodal(profile='C', components=None, mod='strict')
    >>> Unimodal("St", components=[0], mod="smooth")
    Unimodal(profile='St', components=[0], mod='smooth')
    >>> Unimodal("C", tolerance=1.0)
    Unimodal(profile='C', components=None, tolerance=1.0, mod='strict')
    """

    def __init__(
        self, profile, components=None, tolerance=1.1, mod="strict", blocks=None
    ):
        super().__init__(profile, blocks=blocks)
        self._components = _validate_components(components)
        self._tolerance = _validate_tolerance(tolerance)
        self._mod = _validate_unimodal_mod(mod)

    def _repr_params(self):
        params = [
            ("profile", self._profile),
            ("components", self._components),
            ("mod", self._mod),
        ]
        if self._tolerance != 1.1:
            params.insert(2, ("tolerance", self._tolerance))
        if self._blocks is not None:
            params.append(("blocks", self._blocks))
        return params

    @property
    def components(self):
        """list[int] or None: Component selection (``None`` means "all")."""
        return self._components

    @property
    def tolerance(self):
        """float: Admissibility tolerance (``>= 1.0``, default ``1.1``)."""
        return self._tolerance

    @property
    def mod(self):
        """str: Unimodal modality (``"strict"`` or ``"smooth"``)."""
        return self._mod


class Monotonic(Constraint):
    """
    Monotonicity constraint.

    States that each selected component must be monotonically increasing
    or decreasing along the constrained axis (typically the
    observation/time axis for concentrations).

    Parameters
    ----------
    profile : str
        Use ``"C"`` for fitting. The constructor also accepts ``"St"``,
        but ``MCRALS.fit`` supports this constraint only on concentrations.
    direction : str
        Either ``"increasing"`` or ``"decreasing"``.
    components : list[int], optional
        Component indices to which the constraint applies. ``None``
        (default) means "all components".
    tolerance : float, optional
        Admissibility tolerance. Must be ``>= 1.0``. ``1.0`` makes the
        constraint strict; values above ``1.0`` allow small local
        violations (mirrors the historical ``monoIncTol`` / ``monoDecTol``
        semantics). Default is ``1.1``.

    Examples
    --------
    >>> from spectrochempy.analysis.constraints import Monotonic
    >>> Monotonic("C", "increasing")
    Monotonic(profile='C', direction='increasing', components=None, tolerance=1.1)
    >>> Monotonic("C", "decreasing", components=[0], tolerance=1.0)
    Monotonic(profile='C', direction='decreasing', components=[0], tolerance=1.0)
    """

    def __init__(
        self,
        profile,
        direction,
        components=None,
        tolerance=1.1,
        blocks=None,
    ):
        super().__init__(profile, blocks=blocks)
        self._direction = _validate_direction(direction)
        self._components = _validate_components(components)
        self._tolerance = _validate_tolerance(tolerance)

    def _repr_params(self):
        params = [
            ("profile", self._profile),
            ("direction", self._direction),
            ("components", self._components),
            ("tolerance", self._tolerance),
        ]
        if self._blocks is not None:
            params.append(("blocks", self._blocks))
        return params

    @property
    def direction(self):
        """str: Monotonicity direction (``"increasing"`` or ``"decreasing"``)."""
        return self._direction

    @property
    def components(self):
        """list[int] or None: Component selection (``None`` means "all")."""
        return self._components

    @property
    def tolerance(self):
        """float: Admissibility tolerance (``>= 1.0``)."""
        return self._tolerance


class ZeroRegion(Constraint):
    """
    Zero-region constraint.

    States that the selected components must be exactly zero on a given
    contiguous region of the constrained axis (e.g. a component known to
    be absent before a given observation index or outside a given
    spectral window).

    The constructor validates this specification. Passing it to
    ``MCRALS.fit`` raises ``NotImplementedError``.

    Parameters
    ----------
    profile : str
        ``"C"`` (concentrations) or ``"St"`` (spectra).
    region : tuple[int, int]
        ``(start, stop)`` of the half-open region over which the
        selected components must be zero. ``stop`` must be strictly
        greater than ``start``.
    components : list[int], optional
        Component indices to which the constraint applies. ``None``
        (default) means "all components".

    Examples
    --------
    >>> from spectrochempy.analysis.constraints import ZeroRegion
    >>> ZeroRegion("C", region=(0, 5))
    ZeroRegion(profile='C', region=(0, 5), components=None)
    >>> ZeroRegion("St", region=(40, 60), components=[1])
    ZeroRegion(profile='St', region=(40, 60), components=[1])
    """

    def __init__(self, profile, region, components=None, blocks=None):
        super().__init__(profile, blocks=blocks)
        self._region = _validate_region(region)
        self._components = _validate_components(components)

    def _repr_params(self):
        params = [
            ("profile", self._profile),
            ("region", self._region),
            ("components", self._components),
        ]
        if self._blocks is not None:
            params.append(("blocks", self._blocks))
        return params

    @property
    def region(self):
        """tuple[int, int]: Half-open ``(start, stop)`` region."""
        return self._region

    @property
    def components(self):
        """list[int] or None: Component selection (``None`` means "all")."""
        return self._components


class Selectivity(Constraint):
    """
    Selectivity constraint.

    States that each selected component is the only one present on a
    given region of the constrained axis. This encodes the
    *unimodality-of-presence* assumption used in many hard-modeling
    workflows (e.g. one species dominates a portion of the elution
    window).

    The constructor validates this specification. Passing it to
    ``MCRALS.fit`` raises ``NotImplementedError``.

    Parameters
    ----------
    profile : str
        ``"C"`` (concentrations) or ``"St"`` (spectra).
    region : tuple[int, int]
        ``(start, stop)`` of the half-open region on which the
        constraint applies. ``stop`` must be strictly greater than
        ``start``.
    component : int
        Index of the single component that must be the *sole* component
        on the region.

    Examples
    --------
    >>> from spectrochempy.analysis.constraints import Selectivity
    >>> Selectivity("C", region=(0, 5), component=0)
    Selectivity(profile='C', region=(0, 5), component=0)
    """

    def __init__(self, profile, region, component, blocks=None):
        super().__init__(profile, blocks=blocks)
        self._region = _validate_region(region)
        self._component = _validate_component(component)

    def _repr_params(self):
        params = [
            ("profile", self._profile),
            ("region", self._region),
            ("component", self._component),
        ]
        if self._blocks is not None:
            params.append(("blocks", self._blocks))
        return params

    @property
    def region(self):
        """tuple[int, int]: Half-open ``(start, stop)`` region."""
        return self._region

    @property
    def component(self):
        """int: Index of the sole component present on the region."""
        return self._component


# --------------------------------------------------------------------------------------
# Reference constraints
# --------------------------------------------------------------------------------------


class FixedValues(Constraint):
    """
    Fixed-values constraint.

    States that selected components of a profile must take pre-specified
    fixed values (e.g. a measured spectrum known to be noise-free, or a
    known concentration profile on a subset of observations).

    The constructor validates this specification. Passing it to
    ``MCRALS.fit`` raises ``NotImplementedError``.

    Parameters
    ----------
    profile : str
        ``"C"`` (concentrations) or ``"St"`` (spectra).
    values : array-like
        The fixed values for the selected components.
    components : list[int], optional
        Component indices to which the fixed values apply. ``None``
        (default) means "all components".

    Examples
    --------
    >>> from spectrochempy.analysis.constraints import FixedValues
    >>> FixedValues("St", values=[[0.1, 0.2], [0.3, 0.4]])
    FixedValues(profile='St', values=[[0.1, 0.2], [0.3, 0.4]], components=None)
    """

    def __init__(self, profile, values, components=None, blocks=None):
        super().__init__(profile, blocks=blocks)
        self._values = _validate_array_like(values, name="values")
        self._components = _validate_components(components)

    def _repr_params(self):
        params = [
            ("profile", self._profile),
            ("values", self._values),
            ("components", self._components),
        ]
        if self._blocks is not None:
            params.append(("blocks", self._blocks))
        return params

    @property
    def values(self):
        """array-like: The fixed values to impose."""
        return self._values

    @property
    def components(self):
        """list[int] or None: Component selection (``None`` means "all")."""
        return self._components

    # -- equality --------------------------------------------------------
    def __eq__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        if self._profile != other._profile:
            return False
        if self._components != other._components:
            return False
        if not _values_equal(self._values, other._values, name="values"):
            return False
        return True

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result


class ReferenceProfile(Constraint):
    """
    Reference-profile constraint.

    States that a selected component profile must remain close to
    a known reference (e.g. a measured kinetic trace for concentrations,
    or a pure-component spectrum measured independently).

    The constructor validates this specification. Passing it to
    ``MCRALS.fit`` raises ``NotImplementedError``.

    Parameters
    ----------
    profile : str
        Must be ``"C"`` (concentrations) or ``"St"`` (spectra).
    component : int
        Index of the component the reference applies to.
    data : array-like
        The reference profile, as a 1-D array-like.

    Examples
    --------
    >>> from spectrochempy.analysis.constraints import ReferenceProfile
    >>> ReferenceProfile("C", component=0, data=[0.1, 0.2, 0.7, 0.5])
    ReferenceProfile(profile='C', component=0, data=[0.1, 0.2, 0.7, 0.5])
    >>> ReferenceProfile("St", component=1, data=[0.1, 0.9, 0.5, 0.2])
    ReferenceProfile(profile='St', component=1, data=[0.1, 0.9, 0.5, 0.2])
    """

    def __init__(self, profile, component, data, blocks=None):
        super().__init__(profile, blocks=blocks)
        self._component = _validate_component(component)
        self._data = _validate_array_like(data, name="data")

    def _repr_params(self):
        params = [
            ("profile", self._profile),
            ("component", self._component),
            ("data", self._data),
        ]
        if self._blocks is not None:
            params.append(("blocks", self._blocks))
        return params

    @property
    def component(self):
        """int: Index of the component the reference applies to."""
        return self._component

    @property
    def data(self):
        """array-like: The reference profile (1-D)."""
        return self._data

    # -- equality --------------------------------------------------------
    def __eq__(self, other):
        if type(self) is not type(other):
            return NotImplemented
        if self._profile != other._profile:
            return False
        if self._component != other._component:
            return False
        if not _values_equal(self._data, other._data, name="data"):
            return False
        return True

    def __ne__(self, other):
        result = self.__eq__(other)
        if result is NotImplemented:
            return result
        return not result


# --------------------------------------------------------------------------------------
# Augmented data constraints
# --------------------------------------------------------------------------------------


class ComponentPresence(Constraint):
    """
    Component presence/absence constraint for augmented (multiset) data.

    Specifies which components are present in each concentration block
    when fitting vertically augmented datasets. A ``False`` entry forces
    the corresponding concentration profile to be exactly zero in that
    block.

    The ``presence`` matrix has shape ``(n_blocks, n_components)`` where
    ``presence[b, j]`` is ``True`` if component ``j`` is present in
    block ``b`` and ``False`` if it is absent (forced to zero).

    This constraint requires augmented data and is applied late in the
    concentration constraint pipeline so that earlier constraints (e.g.
    non-negativity, unimodality) do not reintroduce values in absent
    blocks.

    Parameters
    ----------
    profile : str
        Must be ``"C"`` (concentrations). Only concentration profiles
        are supported.
    presence : list[list[bool]]
        Matrix of shape ``(n_blocks, n_components)``. Each entry is
        ``True`` (component present) or ``False`` (component absent).

    Examples
    --------
    >>> from spectrochempy.analysis.constraints import ComponentPresence
    >>> ComponentPresence("C", presence=[[True, True, False],
    ...                                  [True, False, True]])
    ComponentPresence(profile='C', presence=[[True, True, False], [True, False, True]])
    """

    def __init__(self, profile, presence):
        super().__init__(profile)
        if profile != "C":
            raise ValueError(
                f"ComponentPresence only supports profile='C', got {profile!r}."
            )
        self._validate_presence(presence)
        self._presence = presence

    def _validate_presence(self, presence):
        if not isinstance(presence, (list, tuple)):
            raise TypeError(
                f"presence must be a list of lists of booleans, "
                f"got {type(presence).__name__!r}."
            )
        if not presence:
            raise ValueError("presence must not be empty.")
        n_cols = None
        for i, row in enumerate(presence):
            if not isinstance(row, (list, tuple)):
                raise TypeError(
                    f"presence[{i}] must be a list or tuple, "
                    f"got {type(row).__name__!r}."
                )
            if n_cols is None:
                n_cols = len(row)
            elif len(row) != n_cols:
                raise ValueError(
                    f"All rows of presence must have the same length. "
                    f"Row 0 has {n_cols} entries but row {i} has {len(row)}."
                )
            for j, val in enumerate(row):
                if not isinstance(val, (bool, np.bool_)):
                    raise TypeError(
                        f"presence[{i}][{j}] must be a boolean, "
                        f"got {type(val).__name__!r}."
                    )

    def _repr_params(self):
        return [
            ("profile", self._profile),
            ("presence", self._presence),
        ]

    @property
    def presence(self):
        """list[list[bool]]: Component presence matrix ``(n_blocks, n_components)``."""
        return self._presence


class Trilinear(Constraint):
    """
    Trilinearity constraint for augmented (multiset) data.

    Enforces that selected concentration profiles across blocks share a
    common shape, up to a per-block amplitude. For each selected component,
    the profiles from all selected blocks are assembled into a matrix of
    shape ``(n_points, n_blocks)``, factorised via SVD, and projected onto
    the best rank-1 reconstruction.

    With ``offset=True``, each block's profile may also differ from the
    common shape by an additive constant, one per block and component.
    The profiles matrix is then projected onto the best approximation of
    the form ``g @ m.T + 1 @ c.T`` (common shape ``g``, amplitudes ``m``,
    offsets ``c``): its column means plus the best rank-1 approximation of
    the column-centred matrix.

    This constraint operates across blocks (``is_block_local = False``)
    and handles block selection internally.

    .. note::
        Currently only ``profile="C"`` and ``synchronization="none"`` are
        supported.

    Parameters
    ----------
    profile : str
        Must be ``"C"`` (concentrations).
    components : list[int], optional
        Component indices to which the constraint applies. ``None``
        (default) means "all components".
    blocks : list[int], optional
        Block indices to include in the trilinear projection. At least
        two blocks are required. ``None`` (default) means "all blocks".
    synchronization : str, optional
        Synchronization method. Only ``"none"`` (default) is currently
        implemented.
    offset : bool, optional
        If ``True``, allow one additive constant per block and component
        in the concentration profiles, so that each block's profile is
        ``m_k * g + c_k``. Default is ``False`` (strict trilinearity).

    Notes
    -----
    With ``offset=True``, a constant profile cannot be separated from the
    offsets: the common shape ``g`` has zero mean and the constant part of
    each block's profile is carried by its offset ``c_k``. In the data, the
    offset of block ``k`` for a component is ``c_k`` times that component's
    spectrum. This is useful, for instance, when the data of each block are
    differences to a reference spectrum and the amplitude of the response
    drifts from block to block: the drift then adds a constant per block to
    the difference profiles, which strict trilinearity cannot represent.

    Examples
    --------
    >>> from spectrochempy.analysis.constraints import Trilinear
    >>> Trilinear("C")
    Trilinear(profile='C', components=None, blocks=None, synchronization='none', offset=False)
    >>> Trilinear("C", components=[0, 1], blocks=[0, 1])
    Trilinear(profile='C', components=[0, 1], blocks=[0, 1], synchronization='none', offset=False)
    >>> Trilinear("C", offset=True)
    Trilinear(profile='C', components=None, blocks=None, synchronization='none', offset=True)
    """

    def __init__(
        self,
        profile,
        components=None,
        blocks=None,
        synchronization="none",
        offset=False,
    ):
        super().__init__(profile, blocks=blocks)
        if profile != "C":
            raise ValueError(f"Trilinear only supports profile='C', got {profile!r}.")
        self._components = _validate_components(components)
        self._synchronization = _validate_synchronization(synchronization)
        if not isinstance(offset, (bool, np.bool_)):
            raise TypeError(f"offset must be a boolean, got {type(offset).__name__!r}.")
        self._offset = bool(offset)

    def _repr_params(self):
        return [
            ("profile", self._profile),
            ("components", self._components),
            ("blocks", self._blocks),
            ("synchronization", self._synchronization),
            ("offset", self._offset),
        ]

    @property
    def components(self):
        """list[int] or None: Component selection (``None`` means "all")."""
        return self._components

    @property
    def synchronization(self):
        """str: Synchronization method (currently only ``"none"``)."""
        return self._synchronization

    @property
    def offset(self):
        """bool: Whether one additive offset per block and component is allowed."""
        return self._offset


def _validate_synchronization(synchronization, *, name="synchronization"):
    """Validate the synchronization parameter for Trilinear."""
    if not isinstance(synchronization, str):
        raise TypeError(
            f"{name} must be a string, got {type(synchronization).__name__!r}."
        )
    _SYNC_MODES = ("none",)
    if synchronization not in _SYNC_MODES:
        raise NotImplementedError(
            f"synchronization={synchronization!r} is not implemented. "
            f"Only {_SYNC_MODES!r} is supported."
        )
    return synchronization


# --------------------------------------------------------------------------------------
# Profile generators (model-based constraints)
# --------------------------------------------------------------------------------------


def _validate_model_args(args, *, name="model_args"):
    """
    Validate that an object is a tuple or list of positional arguments.

    Parameters
    ----------
    args : tuple or list or None
        Positional arguments for the model.
    name : str, optional
        Argument name used in error messages.

    Raises
    ------
    TypeError
        If ``args`` is not a tuple or list.
    """
    if args is None:
        return ()
    if not isinstance(args, (tuple, list)):
        raise TypeError(f"{name} must be a tuple or list, got {type(args).__name__!r}.")
    return tuple(args)


def _validate_model_kwargs(kwargs, *, name="model_kwargs"):
    """
    Validate that an object is a mapping (dict-like) or ``None``.

    Parameters
    ----------
    kwargs : dict or None
        Keyword arguments for the model.
    name : str, optional
        Argument name used in error messages.

    Raises
    ------
    TypeError
        If ``kwargs`` is not a mapping and not ``None``.
    """
    if kwargs is None:
        return {}
    if not isinstance(kwargs, dict):
        raise TypeError(
            f"{name} must be a dict or None, got {type(kwargs).__name__!r}."
        )
    return kwargs


def _validate_mapping(mapping, *, name="mapping", components=None):
    """
    Validate a profile-mapping argument.

    A mapping is either ``None`` (meaning identity: model output columns
    or rows correspond in order to the selected components) or a sequence
    with one entry per component.  Each entry is either ``None``
    (meaning the component keeps its ALS estimate and is not replaced by
    any model output) or a non-negative integer index into the model output.

    The mapping is expressed *from ALS components to model outputs*:
    ``mapping[i]`` selects which model output column/row is assigned to
    the ALS component at ``components[i]``.

    Duplicate indices are allowed: multiple ALS components may reference
    the same model output column/row.

    Parameters
    ----------
    mapping : None, list, or tuple
        The mapping to validate.  ``None`` means identity.
    name : str, optional
        Argument name used in error messages.
    components : list or None, optional
        The component list for length validation.  When provided and
        ``mapping`` is not ``None``, the lengths must match.

    Raises
    ------
    TypeError
        If ``mapping`` is not ``None``, a list, or a tuple.
    ValueError
        If any entry is negative, if the sequence is empty, or if
        ``components`` is provided and the lengths differ.

    Returns
    -------
    list or None
        The validated mapping as a list with integer-or-``None`` entries.
    """
    if mapping is None:
        return None
    if not isinstance(mapping, (list, tuple)):
        raise TypeError(
            f"{name} must be a list or None, got {type(mapping).__name__!r}."
        )
    if not mapping:
        raise ValueError(f"{name} must not be empty.")
    if components is not None and len(mapping) != len(components):
        raise ValueError(
            f"{name} has length {len(mapping)} but got {len(components)} "
            f"components. The lengths must match."
        )
    out = []
    for i, entry in enumerate(mapping):
        if entry is not None:
            if isinstance(entry, bool) or not isinstance(entry, int):
                raise TypeError(
                    f"{name}[{i}] must be an integer or None, got "
                    f"{type(entry).__name__!r} ({entry!r})."
                )
            if entry < 0:
                raise ValueError(f"{name}[{i}] must be non-negative, got {entry!r}.")
            out.append(entry)
        else:
            out.append(None)
    return out


class ModelProfile(Constraint):
    """
    Profile generator constraint.

    States that a profile must lie in the family of profiles generated
    by a user-supplied model. The model is a callable fitted at each ALS
    iteration on the current least-squares profile and used to regenerate
    the constrained profile. This generalises the historical ``getConc``
    and ``getSpec`` mechanisms of :class:`MCRALS`.

    .. rubric:: What the model step fits

    The model is fitted to the current profile of its side, not to ``X``.
    Besides ``model_args`` and ``model_kwargs``, it receives only this
    profile: the least-squares profile after the constraints already applied
    on that side. These are usually the ones listed before it, but with
    augmented data MCR-ALS moves ``ComponentPresence`` ahead of
    ``Trilinear``, which changes the order for a model listed between them.
    Parameters adjusted by the model, for instance by
    :meth:`~spectrochempy.ActionMassKinetics.fit_to_concentrations`,
    therefore do not in general minimize the lack of fit of ``X``. They can
    differ from a direct least-squares fit of the model to ``X``, as the
    :doc:`kinetic MCR guide </userguide/analysis/mcr_kinetics>` shows.

    Check the parameters of an iterative model with a tighter inner tolerance
    before interpreting them. With a loose tolerance, an inner search can
    return its starting parameters. A model whose output depends only on its
    fitted parameters, such as the kinetic model of the METING9 example in the
    :doc:`kinetic MCR guide </userguide/analysis/mcr_kinetics>`, then returns
    the same profiles; a model whose output also depends on the current
    profile, for instance by adding a fixed offset to it, can still change
    them. When such an unchanged output sets all profiles of its side,
    as in that example, the whole fit can stop changing. The residual change
    and the profile change are then exactly zero, and
    :class:`~spectrochempy.MCRALS` stops as converged if
    ``tol_residual_change`` or ``tol_profile_change`` is enabled. Once the
    inner tolerance is tight, also tighten ``tol_residual_change``: the
    parameters can keep changing slowly.

    A model can return its fitted parameters as a third value, as
    ``fit_to_concentrations`` does. Read them in
    :attr:`~spectrochempy.MCRALS.extraOutputGetConc` or
    :attr:`~spectrochempy.MCRALS.extraOutputGetSpec`, which keep this value
    for the returned iteration when the model returns a fresh value at each
    call, without reusing any object it contains. Objects that the model
    updates in place, such as the parameter dictionary in ``model_args`` and
    the :class:`~spectrochempy.ActionMassKinetics` object, hold the last
    iteration performed instead. The two can differ when MCR-ALS stops without
    converging and returns an earlier iteration.
    New arguments returned as a second value are used for the next iteration,
    but are not written back to ``model_args``.

    .. rubric:: Mapping semantics

    The optional ``mapping`` parameter controls how model output
    columns (for ``profile="C"``) or rows (for ``profile="St"``) are
    assigned to ALS components.

    The direction is **from ALS components to model outputs**:

        components=[c0, c1, c2]
          mapping=[m0,  m1,  m2]

    means::

        ALS component c0  <-  model output m0
        ALS component c1  <-  model output m1
        ALS component c2  <-  model output m2

    A ``None`` entry leaves the component unchanged (the ALS estimate
    is kept).  If ``mapping`` is ``None`` (the default), model outputs
    are assigned in order: component ``c_i`` receives model output ``i``.

    The ``mapping`` parameter is primarily intended for models whose
    output ordering differs from the ALS component ordering, or when
    only a subset of ALS components is generated by the model.

    Duplicate indices are allowed — multiple components can reference
    the same model output column/row.

    Parameters
    ----------
    profile : str
        Must be ``"C"`` (concentrations) or ``"St"`` (spectra).
    components : list[int], optional
        Component indices to which the model applies. ``None`` (default)
        means "all components".
    model : callable
        A callable that, given the current ALS profile for the selected
        side (``"C"`` or ``"St"``), returns the model-constrained profile.
        Validation is limited to checking that it is callable; signature
        enforcement is deferred to the enforcement engine.
    model_args : tuple or list, optional
        Extra positional arguments passed to the model after the current
        ALS profile.  Defaults to ``()``.
    model_kwargs : dict or None, optional
        Extra keyword arguments passed to the model.  Defaults to ``None``.
    mapping : list or None, optional
        Mapping from ALS components to model output columns/rows.
        ``mapping[i]`` selects which column (for ``profile="C"``) or
        row (for ``profile="St"``) of the model output is assigned to
        ``components[i]``.  ``None`` entries keep the ALS estimate.
        ``None`` (the default) means identity: components receive model
        outputs in order.  Duplicate indices are allowed.
    blocks : list[int], optional
        Indices of the blocks to which the model applies when the data are
        augmented (a list of datasets passed to ``MCRALS.fit``). For
        ``profile="C"``, the model is called separately for each selected
        block, receives the profiles of that block and returns them.
        ``None`` (default) means all blocks. Selecting blocks for
        non-augmented data raises a ``ValueError`` in ``fit``. For
        ``profile="St"``, blocks select the column blocks of horizontally
        augmented data. With vertical augmentation, ``St`` is common to all
        blocks: the indices are only checked against the number of blocks, and
        the model is called once with the whole ``St``.

    Examples
    --------
    >>> from spectrochempy.analysis.constraints import ModelProfile
    >>> def my_model(C):
    ...     return C
    >>> ModelProfile("C", components=[0, 1], model=my_model)
    ModelProfile(profile='C', components=[0, 1], model=<function my_model at ...>)
    >>> ModelProfile("St", components=[0], model=my_model)
    ModelProfile(profile='St', components=[0], model=<function my_model at ...>)

    With a swap mapping::

        # Model returns [col_for_1, col_for_0]; swap them back.
        ModelProfile(
            "C",
            components=[0, 1],
            mapping=[1, 0],
            model=my_model,
        )
        # ALS component 0  <-  model output 1
        # ALS component 1  <-  model output 0

    With ``None`` entries::

        ModelProfile(
            "C",
            components=[0, 1, 2],
            mapping=[2, None, 0],
            model=my_model,
        )
        # ALS component 0  <-  model output 2
        # ALS component 1  <-  unchanged (keeps ALS estimate)
        # ALS component 2  <-  model output 0
    """

    def __init__(
        self,
        profile,
        components=None,
        model=None,
        model_args=None,
        model_kwargs=None,
        mapping=None,
        blocks=None,
    ):
        super().__init__(profile, blocks=blocks)
        self._components = _validate_components(components)
        self._model = _validate_callable(model)
        self._model_args = _validate_model_args(model_args)
        self._model_kwargs = _validate_model_kwargs(model_kwargs)
        self._mapping = _validate_mapping(mapping, components=self._components)

    def _repr_params(self):
        params = [
            ("profile", self._profile),
            ("components", self._components),
            ("model", self._model),
        ]
        # Only include model_args / model_kwargs in repr when they differ
        # from the default so the repr stays concise for simple cases.
        if self._model_args:
            params.append(("model_args", self._model_args))
        if self._model_kwargs:
            params.append(("model_kwargs", self._model_kwargs))
        if self._mapping is not None:
            params.append(("mapping", self._mapping))
        if self._blocks is not None:
            params.append(("blocks", self._blocks))
        return params

    @property
    def components(self):
        """list[int] or None: Component selection (``None`` means "all")."""
        return self._components

    @property
    def model(self):
        """callable: Model callable used to regenerate the constrained profile."""
        return self._model

    @property
    def model_args(self):
        """tuple: Extra positional arguments for the model."""
        return self._model_args

    @property
    def model_kwargs(self):
        """dict: Extra keyword arguments for the model."""
        return self._model_kwargs

    @property
    def mapping(self):
        """List or None: Profile mapping from ALS components to model output columns/rows."""
        return self._mapping
