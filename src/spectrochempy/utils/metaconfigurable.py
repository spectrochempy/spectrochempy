# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Implements the base class for all configurables."""

import threading
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import numpy as np
import pint
import traitlets as tr
from matplotlib import cycler
from traitlets.config import Config
from traitlets.config.configurable import Configurable
from traitlets.config.loader import LazyConfigValue

from spectrochempy.utils._logging import warning_
from spectrochempy.utils.jsonutils import is_quantity_payload
from spectrochempy.utils.jsonutils import json_decoder
from spectrochempy.utils.jsonutils import json_encoder
from spectrochempy.utils.objects import Adict


def _contains_quantity(value, seen=None):
    if not isinstance(value, dict | list | tuple):
        return isinstance(value, pint.Quantity)
    if seen is None:
        seen = set()
    if id(value) in seen:
        return False
    seen.add(id(value))
    items = value.values() if isinstance(value, dict) else value
    return any(_contains_quantity(item, seen) for item in items)


class MetaConfigurable(Configurable):
    """
    A subclass of Configurable that stores configuration changes in a json file.

    Saving the configuration changes allows to retrieve them between different
    executions of the main application.

    Quantities use the native numeric JSON representation, independently of
    their display format. Unit definitions must exist in the target registry.
    Legacy scalar strings are restored only for strictly Quantity-typed traits.
    """

    name = tr.Unicode(allow_none=True, help="Object name")
    _warning_lock = threading.Lock()
    _warned_persistence_failures: set[tuple[str, str, str, str]] = set()
    _pending_persistence = None

    @staticmethod
    def _encode_quantities(value):
        """Encode quantities without changing the existing rules for other types."""
        if isinstance(value, pint.Quantity):
            magnitude, units = value.to_tuple()
            numpy_scalar = isinstance(magnitude, np.generic)
            if numpy_scalar:
                magnitude = np.asarray(magnitude)
            if isinstance(magnitude, np.ndarray) and magnitude.dtype.fields is not None:
                raise TypeError(
                    "Structured dtypes cannot be saved in Quantity settings."
                )
            mask = None
            if magnitude is np.ma.masked:
                magnitude = np.ma.MaskedArray(magnitude, copy=True)
            if np.ma.isMaskedArray(magnitude):
                mask = {
                    "values": np.ma.getmaskarray(magnitude),
                    "fill_value": np.asarray(magnitude.fill_value),
                    "hard": magnitude.hardmask,
                }
                magnitude = magnitude.data
            encoded = {
                "__class__": "QUANTITY",
                "tuple": json_encoder(
                    (magnitude, units), encoding="base64", _root=False
                ),
            }
            if numpy_scalar:
                encoded["numpy_scalar"] = True
            if mask is not None:
                encoded["mask"] = json_encoder(mask, encoding="base64", _root=False)
            return encoded
        if isinstance(value, dict):
            return {k: MetaConfigurable._encode_quantities(v) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [MetaConfigurable._encode_quantities(v) for v in value]
        return value

    @staticmethod
    def _has_quantity_payload(value, parents=frozenset()):
        """Recognize explicit native Quantity markers inside configuration values."""
        if id(value) in parents:
            return False
        parents = parents | {id(value)}
        if isinstance(value, dict):
            if is_quantity_payload(value):
                return True
            return any(
                MetaConfigurable._has_quantity_payload(v, parents)
                for v in value.values()
            )
        if isinstance(value, list | tuple):
            return any(
                MetaConfigurable._has_quantity_payload(v, parents) for v in value
            )
        return False

    def _restore_quantities(self, value, trait=None, parents=frozenset()):
        """Restore marked quantities and explicitly typed legacy scalar strings."""
        if id(value) in parents:
            return value
        quantity_class = None
        candidates = trait.trait_types if isinstance(trait, tr.Union) else (trait,)
        if isinstance(trait, tr.Union) and MetaConfigurable._has_quantity_payload(
            value
        ):
            if isinstance(value, list | tuple):
                containers = [
                    t for t in candidates if isinstance(t, tr.List | tr.Tuple)
                ]
            elif isinstance(value, dict) and not is_quantity_payload(value):
                containers = [t for t in candidates if isinstance(t, tr.Dict)]
            else:
                containers = []
            if containers:
                matches = []
                registry_error = None
                for container in containers:
                    try:
                        restored = self._restore_quantities(value, container, parents)
                    except pint.UndefinedUnitError as exc:
                        registry_error = exc
                        continue
                    try:
                        container._validate(self, restored)
                    except tr.TraitError:
                        continue
                    matches.append(restored)
                if not matches:
                    for candidate in candidates:
                        if candidate in containers:
                            continue
                        restored = self._restore_quantities(value, candidate, parents)
                        try:
                            candidate._validate(self, restored)
                        except tr.TraitError:
                            continue
                        return restored
                    if registry_error is not None:
                        raise registry_error
                    raise tr.TraitError(
                        "No Union branch accepts this Quantity container."
                    )
                if matches and all(
                    self._config_values_equal(matches[0], other)
                    for other in matches[1:]
                ):
                    return matches[0]
                raise ValueError(
                    "Cannot select a Quantity registry from an ambiguous container Union."
                )
        quantity_classes = []
        for candidate in candidates:
            if (
                isinstance(candidate, tr.Instance)
                and isinstance(candidate.klass, type)
                and issubclass(candidate.klass, pint.Quantity)
            ):
                quantity_classes.append(candidate.klass)
        if quantity_classes:
            quantity_class = quantity_classes[0]
        legacy_scalar = (
            isinstance(value, str)
            and isinstance(trait, tr.Instance)
            and quantity_class is not None
        )
        if (legacy_scalar or is_quantity_payload(value)) and (
            quantity_class is None or not hasattr(quantity_class, "_REGISTRY")
        ):
            from spectrochempy.core.units import Quantity  # noqa: PLC0415

            quantity_class = Quantity
        if legacy_scalar:
            if value.lstrip().startswith("["):
                raise ValueError(
                    "Legacy vector Quantity strings cannot be restored losslessly."
                )
            return quantity_class(value)
        if isinstance(value, dict):
            if is_quantity_payload(value):
                if len(set(quantity_classes)) > 1:
                    raise ValueError(
                        "Cannot select a Quantity registry from an ambiguous Union."
                    )
                magnitude, units = json_decoder(value["tuple"])
                if value.get("numpy_scalar"):
                    magnitude = magnitude[()]
                if "mask" in value:
                    mask = json_decoder(value["mask"])
                    magnitude = np.ma.array(
                        magnitude,
                        mask=mask["values"],
                        fill_value=mask["fill_value"],
                        hard_mask=mask["hard"],
                    )
                return quantity_class.from_tuple((magnitude, units))
            child = getattr(trait, "_value_trait", None)
            per_key = getattr(trait, "_per_key_traits", None) or {}
            restored = {
                k: self._restore_quantities(
                    v, per_key.get(k, child), parents | {id(value)}
                )
                for k, v in value.items()
            }
            if all(restored[k] is v for k, v in value.items()):
                return value
            return restored
        if isinstance(value, list | tuple):
            children = getattr(trait, "_traits", None)
            child = getattr(trait, "_trait", None)
            restored = [
                self._restore_quantities(
                    v,
                    children[i] if children and i < len(children) else child,
                    parents | {id(value)},
                )
                for i, v in enumerate(value)
            ]
            if all(a is b for a, b in zip(value, restored, strict=True)):
                return value
            if isinstance(value, tuple) and hasattr(value, "_fields"):
                return value._make(restored)
            return type(value)(restored)
        return value

    @staticmethod
    def _config_values_equal(left, right):
        """Compare configuration values without losing Quantity type, units or shape."""
        if left is right:
            return True
        if isinstance(left, pint.Quantity) or isinstance(right, pint.Quantity):
            if not isinstance(left, pint.Quantity) or not isinstance(
                right, pint.Quantity
            ):
                return False
            if left._REGISTRY is not right._REGISTRY or left.units != right.units:
                return False
            a, b = left.magnitude, right.magnitude
            if type(a) is not type(b) or np.asarray(a).dtype != np.asarray(b).dtype:
                return False
            if np.ma.isMaskedArray(a) or np.ma.isMaskedArray(b):
                if not (np.ma.isMaskedArray(a) and np.ma.isMaskedArray(b)):
                    return False
                if a is np.ma.masked or b is np.ma.masked:
                    return a is b
                if not (
                    np.array_equal(np.ma.getmaskarray(a), np.ma.getmaskarray(b))
                    and np.array_equal(a.fill_value, b.fill_value)
                    and a.hardmask == b.hardmask
                ):
                    return False
                a, b = a.data, b.data
            a, b = np.asarray(a), np.asarray(b)
            if a.dtype.kind in "fc":
                return a.shape == b.shape and a.tobytes() == b.tobytes()
            return np.array_equal(a, b)
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            return np.array_equal(left, right)
        if isinstance(left, list | tuple) and isinstance(right, list | tuple):
            if isinstance(left, list) != isinstance(right, list) or len(left) != len(
                right
            ):
                return False
            return all(
                MetaConfigurable._config_values_equal(a, b)
                for a, b in zip(left, right, strict=True)
            )
        if isinstance(left, dict) and isinstance(right, dict):
            return left.keys() == right.keys() and all(
                MetaConfigurable._config_values_equal(left[k], right[k]) for k in left
            )
        return bool(left == right)

    def _notify_silent_quantity_change(self, name, old):
        """Notify when traitlets' physical equality hides a change of representation."""
        trait = self._traits.get(name)
        if trait is None or not trait.metadata.get("config"):
            return
        if old is tr.Undefined:
            old = trait.default_value
        new = self._trait_values.get(name, tr.Undefined)
        if new is old or not (_contains_quantity(new) or _contains_quantity(old)):
            return
        try:
            silent = bool(old == new)
        except Exception:
            # Traitlets sends its normal notification when equality raises.
            return
        if silent and not self._config_values_equal(old, new):
            self._notify_trait(name, old, new)

    def __setattr__(self, name, value):
        old = self.__dict__.get("_trait_values", {}).get(name, tr.Undefined)
        super().__setattr__(name, value)
        if "cfg" in self.__dict__:
            self._notify_silent_quantity_change(name, old)

    def set_trait(self, name, value):
        old = self._trait_values.get(name, tr.Undefined)
        super().set_trait(name, value)
        if "cfg" in self.__dict__:
            self._notify_silent_quantity_change(name, old)

    def _load_config(self, cfg, section_names=None, traits=None):
        """Restore Quantity payloads before traitlets enforces strict types."""
        traits = self.traits(config=True) if traits is None else traits
        values = deepcopy(self._find_my_config(cfg))
        for key in values:
            if key in traits:
                values[key] = self._restore_quantities(values[key], traits[key])
        restored = Config({self.__class__.__name__: values})
        super()._load_config(restored, section_names=section_names, traits=traits)

    def __init__(self, **kwargs):
        # keep only the current config section
        reset = kwargs.pop("reset", False)
        parent = kwargs.get("parent")
        parent_config = parent.config
        config = Config()
        if self.name in parent_config and not reset:
            config = Config({self.name: parent_config[self.name]})
        # call the superclass __init__ is required
        super().__init__(parent=parent, config=config)
        # get the config manager
        self.cfg = self.parent.config_manager

    @tr.default("name")
    def _name_default(self):
        # this ensures a name has been defined for the subclassed model estimators
        return self.__class__.__name__

    def to_dict(self):
        """
        Return config value in a dict form.

        Returns
        -------
        `dict`
            A regular dictionary.

        """
        d = {}
        for k, v in self.traits(config=True).items():
            d[k] = v.default_value
        return d

    def trait_defaults(self, *names, **metadata):
        # override traitlets trait default to take into account changes in the config
        # file
        defaults = super().trait_defaults(*names, **metadata)
        # modify with the loaded external config
        if not names:  # full dictionary
            config = self.config[self.name]
            if "shape" in config and isinstance(config["shape"], LazyConfigValue):
                del config["shape"]  # remove the lazy configurable object
            defaults.update(
                {
                    k: self._restore_quantities(v, self.traits().get(k))
                    for k, v in config.items()
                }
            )
        return defaults

    def params(self, default=False):
        """
        Return current or default configuration values.

        Parameters
        ----------
        default : `bool`, optional, default: `False`
            If `default` is `True`, the default parameters are returned,
            else the current values.

        Returns
        -------
        `dict`
            Current or default configuration values.

        """
        d = Adict()
        if not default:
            d.update(self.trait_values(config=True))
        else:
            d.update(self.trait_defaults(config=True))
        return d

    def reset(self):
        """Reset configuration parameters to their default values."""
        # for this we need to remove the section corresponding
        # to the current configurable (i.e., self.name)
        if self.name in self.config:
            # remove this entry in config
            del self.config[self.name]
            # also delete the current JSON config file
            f = (Path(self.cfg.config_dir) / self.name).with_suffix(".json")
            f.unlink(missing_ok=True)

        # then set the default parameters
        for k, v in self.params(default=True).items():
            if not self._config_values_equal(getattr(self, k), v):
                setattr(self, k, v)

    @tr.observe(tr.All)
    def _anytrait_changed(self, change):
        # update configuration after any change

        if not hasattr(self, "cfg"):
            # not yet initialized
            return

        if change.name in self.trait_names(config=True):
            try:
                value = self._encode_quantities(change.new)
            except Exception as exc:
                if self._pending_persistence is not None:
                    self._pending_persistence.pop(change.name, None)
                self._warn_config_persistence_failure(change.name, exc)
                return

            # Serialization of callable functions
            # (avoid recursive functions, though!)
            # for this we use the dill library
            # (see
            # https://medium.com/@greyboi/
            # serialising-all-the-functions-in-python-cd880a63b591)
            if callable(value):
                import dill

                value = dill.dumps(value)
                # bytes are however not JSON serialisable: make an encoded string
                import base64

                value = base64.b64encode(value).decode()

            # replace other serializable value by an equivalent
            elif isinstance(value, type(cycler) | Path | pint.Quantity):
                value = str(value)
            elif isinstance(value, np.ndarray):
                # we need to transform it to a list of elements, bUT with python
                # built-in types, which is not the case e.g., for int64
                value = value.tolist()

            if isinstance(value, list | tuple):
                # replace other serializable value by an equivalent
                value = [str(v) if isinstance(v, Path) else v for v in value]
                value = [str(v) if isinstance(v, pint.Quantity) else v for v in value]
                value = [v.tolist() if isinstance(v, np.ndarray) else v for v in value]

            if self._pending_persistence is not None:
                self._pending_persistence[change.name] = value
                return

            self._persist({change.name: value})

    @contextmanager
    def _batched_persistence(self):
        """
        Save the configuration changes made inside the block in a single write.

        Nothing is saved if the block raises an exception.
        """
        if self._pending_persistence is not None:
            yield
            return
        self._pending_persistence = {}
        try:
            yield
        except BaseException:
            self._pending_persistence = None
            raise
        values = self._pending_persistence
        self._pending_persistence = None
        if values:
            self._persist(values)

    def _persist(self, values):
        try:
            from spectrochempy.application.config import TraitUpdates  # noqa: PLC0415

            self.cfg.update(self.name, TraitUpdates({self.__class__.__name__: values}))
        except Exception as e:
            self._warn_config_persistence_failure(", ".join(values), e)

    def _warn_config_persistence_failure(self, trait_name, exc):
        filename = Path(self.cfg.config_dir) / f"{self.name}.json"
        key = (self.__class__.__name__, str(filename), trait_name, repr(exc))
        with self._warning_lock:
            if key in self._warned_persistence_failures:
                return
            self._warned_persistence_failures.add(key)

        warning_(
            "Failed to persist SpectroChemPy configuration "
            f"for {self.__class__.__name__}.{trait_name} in {filename!s}: {exc}",
            UserWarning,
        )
