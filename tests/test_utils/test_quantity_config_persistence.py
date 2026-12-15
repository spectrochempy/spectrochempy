# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Exercise Quantity persistence through real JSON files and trait validation."""

from collections import defaultdict
from collections import namedtuple
from decimal import Decimal
from pathlib import Path

import numpy as np
import pint
import pytest
import traitlets as tr
from matplotlib import cycler
from traitlets.config import Config
from traitlets.config import Configurable
from traitlets.config.loader import JSONFileConfigLoader

import spectrochempy as scp
from spectrochempy.application.application import app
from spectrochempy.application.config import SpectroChemPyJSONConfigManager
from spectrochempy.extern.traittypes import Array
from spectrochempy.utils.baseconfigurable import BaseConfigurable
from spectrochempy.utils.metaconfigurable import MetaConfigurable


class StrictQuantity(MetaConfigurable):
    """Require a Quantity before any class-specific cross-validation."""

    delay = tr.Instance(scp.Quantity, allow_none=True).tag(config=True)


class QuantityContainers(MetaConfigurable):
    """Cover typed containers and untyped nested argument payloads."""

    values = tr.List(tr.Instance(scp.Quantity)).tag(config=True)
    pair = tr.Tuple(
        tr.Instance(scp.Quantity),
        tr.Instance(scp.Quantity),
        default_value=(scp.Quantity(0, "s"), scp.Quantity(0, "s")),
    ).tag(config=True)
    nested = tr.Any().tag(config=True)


class QuantityModel(BaseConfigurable):
    """Exercise the shared model constructor without depending on PSD changes."""

    delay = tr.Instance(scp.Quantity, allow_none=True).tag(config=True)


class CountingManager(SpectroChemPyJSONConfigManager):
    """Count writes while retaining actual JSON serialization and disk reads."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.writes = 0

    def update(self, *args, **kwargs):
        self.writes += 1
        return super().update(*args, **kwargs)


def make_parent(directory, section=None):
    """Use a fresh parent and loader to avoid testing an in-memory cache."""
    parent = Configurable()
    parent.config_manager = SpectroChemPyJSONConfigManager(config_dir=str(directory))
    if section is not None:
        parent.config = JSONFileConfigLoader(
            f"{section}.json", path=str(directory)
        ).load_config()
    return parent


@pytest.fixture
def model_config(tmp_path, monkeypatch):
    """Keep the shared application and user preferences out of these tests."""
    manager = SpectroChemPyJSONConfigManager(config_dir=str(tmp_path))
    monkeypatch.setattr(app, "config_manager", manager)
    monkeypatch.setattr(app, "config", Config())
    return manager


@pytest.mark.parametrize(
    "magnitude",
    [1.2345678901234567, np.uint64(2**63 + 1), np.float16(1.25), 1 + 2j],
)
def test_strict_quantity_scalar_roundtrip(tmp_path, magnitude):
    model = StrictQuantity(parent=make_parent(tmp_path))
    model.delay = scp.Quantity(magnitude, "s")

    restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))

    assert isinstance(restored.delay, scp.Quantity)
    assert restored.delay.units == model.delay.units
    assert restored.delay.magnitude == magnitude


@pytest.mark.parametrize(
    "magnitude",
    [np.array([1.2345678901234567, 2.345678901234567]), np.arange(1100)],
)
def test_quantity_vector_roundtrip(tmp_path, magnitude):
    model = StrictQuantity(parent=make_parent(tmp_path))
    model.delay = scp.Quantity(magnitude, "s")

    restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))

    assert restored.delay.units == model.delay.units
    np.testing.assert_array_equal(restored.delay.magnitude, magnitude)
    assert restored.delay.magnitude.dtype == magnitude.dtype


def test_quantity_persistence_ignores_display_precision(tmp_path, monkeypatch):
    monkeypatch.setattr(scp.ur.formatter, "default_format", ".2f~P")
    model = StrictQuantity(parent=make_parent(tmp_path))
    model.delay = scp.Quantity(1.1234567890123457, "s")

    restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))

    assert restored.delay.magnitude == model.delay.magnitude


@pytest.mark.parametrize("attribute", ["values", "pair", "nested"])
def test_quantity_container_roundtrip(tmp_path, attribute):
    quantity = scp.Quantity(1.2345678901234567, "s")
    payload = {
        "values": [quantity],
        "pair": (quantity, quantity),
        "nested": {"items": [[quantity]], "text": "4 s"},
    }[attribute]
    model = QuantityContainers(parent=make_parent(tmp_path))
    setattr(model, attribute, payload)

    restored = QuantityContainers(parent=make_parent(tmp_path, "QuantityContainers"))
    result = getattr(restored, attribute)
    item = result["items"][0][0] if attribute == "nested" else result[0]

    assert isinstance(item, scp.Quantity)
    assert item == quantity
    if attribute == "pair":
        assert isinstance(result, tuple)
    if attribute == "nested":
        assert result["text"] == "4 s"


@pytest.mark.parametrize("container", ["instance", "list", "tuple", "dict", "union"])
def test_declared_registry_and_custom_unit_roundtrip(tmp_path, container):
    registry = pint.UnitRegistry()
    registry.define("config_test_tick = 0.125 * second")
    quantity = registry.Quantity(1.2345678901234567, "config_test_tick")
    traits = {
        "instance": tr.Instance(registry.Quantity, allow_none=True),
        "list": tr.List(tr.Instance(registry.Quantity)),
        "tuple": tr.Tuple(
            tr.Instance(registry.Quantity), default_value=(registry.Quantity(0, "s"),)
        ),
        "dict": tr.Dict(value_trait=tr.Instance(registry.Quantity)),
        "union": tr.Union(
            (tr.Float(), tr.Instance(registry.Quantity), tr.Unicode()),
            default_value=0.0,
        ),
    }
    registry_config = type(
        "RegistryConfig",
        (MetaConfigurable,),
        {"value": traits[container].tag(config=True)},
    )
    payload = {
        "instance": quantity,
        "list": [quantity],
        "tuple": (quantity,),
        "dict": {"delay": quantity},
        "union": quantity,
    }[container]
    model = registry_config(parent=make_parent(tmp_path))
    model.value = payload

    restored = registry_config(parent=make_parent(tmp_path, "RegistryConfig"))
    result = restored.value
    if container in ("list", "tuple"):
        result = result[0]
    elif container == "dict":
        result = result["delay"]

    assert result._REGISTRY is registry
    assert result.magnitude == quantity.magnitude
    assert result.units == quantity.units


def test_generic_pint_quantity_restores_standard_units(tmp_path):
    class GenericQuantity(MetaConfigurable):
        value = tr.Instance(pint.Quantity, allow_none=True).tag(config=True)

    registry = pint.UnitRegistry()
    model = GenericQuantity(parent=make_parent(tmp_path))
    model.value = registry.Quantity(1.2345678901234567, "s")

    restored = GenericQuantity(parent=make_parent(tmp_path, "GenericQuantity"))

    assert isinstance(restored.value, pint.Quantity)
    assert restored.value.to("s").magnitude == model.value.magnitude


def test_unknown_private_unit_is_not_invented(tmp_path):
    class GenericQuantity(MetaConfigurable):
        value = tr.Instance(pint.Quantity, allow_none=True).tag(config=True)

    registry = pint.UnitRegistry()
    registry.define("private_config_tick = 0.125 * second")
    model = GenericQuantity(parent=make_parent(tmp_path))
    model.value = registry.Quantity(4, "private_config_tick")

    with pytest.raises(pint.UndefinedUnitError):
        GenericQuantity(parent=make_parent(tmp_path, "GenericQuantity"))


def test_legacy_scalar_strings_are_converted_only_for_strict_traits(tmp_path):
    manager = SpectroChemPyJSONConfigManager(config_dir=str(tmp_path))
    manager.set("StrictQuantity", {"StrictQuantity": {"delay": "4.0 s"}})
    restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))
    assert restored.delay == scp.Quantity(4, "s")

    restored.delay = scp.Quantity(5, "s")
    assert (
        StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity")).delay
        == restored.delay
    )

    model = QuantityContainers(parent=make_parent(tmp_path))
    model.update_config(
        Config({"QuantityContainers": {"values": ["4 s"], "nested": ["4 s"]}})
    )
    assert model.values == [scp.Quantity(4, "s")]
    assert model.nested == ["4 s"]


def test_ordinary_string_in_union_is_not_parsed(tmp_path):
    class TextOrQuantity(MetaConfigurable):
        value = tr.Union(
            (tr.Unicode(), tr.Instance(scp.Quantity)), default_value=""
        ).tag(config=True)

    model = TextOrQuantity(parent=make_parent(tmp_path))
    model.value = "4 s"

    restored = TextOrQuantity(parent=make_parent(tmp_path, "TextOrQuantity"))

    assert restored.value == "4 s"
    assert isinstance(restored.value, str)


def test_legacy_vector_display_string_is_rejected(tmp_path):
    manager = SpectroChemPyJSONConfigManager(config_dir=str(tmp_path))
    manager.set(
        "StrictQuantity", {"StrictQuantity": {"delay": "[1.123456789 2.987654321] s"}}
    )

    with pytest.raises(ValueError, match="losslessly"):
        StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))


@pytest.mark.parametrize("route", ["kwargs", "update_config", "warm_start"])
def test_baseconfigurable_restore_routes(model_config, tmp_path, monkeypatch, route):
    original = QuantityModel(delay=scp.Quantity(1.2345678901234567, "s"))
    config = JSONFileConfigLoader(
        "QuantityModel.json", path=str(tmp_path)
    ).load_config()
    if route == "kwargs":
        restored = QuantityModel(**config.QuantityModel)
    elif route == "update_config":
        restored = QuantityModel()
        restored.update_config(config)
    else:

        class WarmQuantityModel(QuantityModel):
            name = tr.Unicode("QuantityModel")
            _warm_start = tr.Bool(True)

        monkeypatch.setattr(app, "config", config)
        restored = WarmQuantityModel()

    assert restored.delay == original.delay
    restored.reset()
    assert restored.delay is None


def test_baseconfigurable_cold_start_ignores_saved_parameters(
    model_config, monkeypatch
):
    monkeypatch.setattr(app, "config", Config({"QuantityModel": {"delay": "4 s"}}))

    assert QuantityModel().delay is None
    assert QuantityModel(_warm_start=True).delay is None


def test_public_analysis_warm_start_restores_quantity_arguments(model_config):
    original = scp.MCRALS(max_iter=17, argsGetConc=(scp.Quantity(4, "s"),))
    config = Config(model_config.get("MCRALS"))
    app.update_config(config)

    restored = scp.MCRALS(warm_start=True)

    assert restored.max_iter == 17
    assert restored.argsGetConc == original.argsGetConc
    assert scp.MCRALS().max_iter == scp.MCRALS.class_traits()["max_iter"].default_value
    restored.reset()
    assert restored.argsGetConc == ()


def test_batched_quantity_persistence_is_atomic_at_the_write_boundary(tmp_path):
    parent = make_parent(tmp_path)
    manager = CountingManager(config_dir=str(tmp_path))
    parent.config_manager = manager
    model = QuantityContainers(parent=parent)

    with model._batched_persistence():
        model.values = [scp.Quantity(4, "s")]
        with model._batched_persistence():
            model.nested = {"vector": scp.Quantity([1.0, 2.0], "ms")}

    assert manager.writes == 1
    restored = QuantityContainers(parent=make_parent(tmp_path, "QuantityContainers"))
    assert restored.values == model.values
    np.testing.assert_array_equal(restored.nested["vector"].magnitude, [1.0, 2.0])

    with pytest.raises(RuntimeError, match="abort"), model._batched_persistence():
        model.values = [scp.Quantity(5, "s")]
        raise RuntimeError("abort")

    assert manager.writes == 1
    restored = QuantityContainers(parent=make_parent(tmp_path, "QuantityContainers"))
    assert restored.values == [scp.Quantity(4, "s")]


def test_unsupported_magnitude_warns_without_raising_or_overwriting(tmp_path):
    model = StrictQuantity(parent=make_parent(tmp_path))
    model.delay = scp.Quantity(4, "s")
    before = (tmp_path / "StrictQuantity.json").read_bytes()

    with pytest.warns(UserWarning, match="Failed to persist"):
        model.delay = scp.Quantity(Decimal("1.234567890123456789"), "s")

    assert model.delay.magnitude == Decimal("1.234567890123456789")
    assert (tmp_path / "StrictQuantity.json").read_bytes() == before


def test_other_serialized_types_keep_their_representations(tmp_path):
    class OtherTypes(MetaConfigurable):
        path = tr.Any().tag(config=True)
        array = Array().tag(config=True)
        items = tr.List().tag(config=True)
        pair = tr.Tuple(tr.Int(), tr.Int(), default_value=(0, 0)).tag(config=True)
        callback = tr.Any().tag(config=True)
        colors = tr.Any().tag(config=True)

    model = OtherTypes(parent=make_parent(tmp_path))
    model.path = Path("example") / "data"
    model.array = np.array([1.25, 2.5])
    model.items = [Path("example"), np.array([1, 2]), "4 s"]
    model.pair = (1, 2)
    model.callback = lambda value: value + 1
    model.colors = cycler(color=["red", "blue"])

    restored = OtherTypes(parent=make_parent(tmp_path, "OtherTypes"))

    assert restored.path == str(model.path)
    np.testing.assert_array_equal(restored.array, model.array)
    assert restored.items == ["example", [1, 2], "4 s"]
    assert restored.pair == (1, 2)
    assert isinstance(restored.callback, str)
    assert isinstance(restored.colors, str)


def test_baseconfigurable_vector_kwargs_roundtrip(model_config):
    quantity = scp.Quantity([1.25, 2.5], "s")
    original = QuantityModel(delay=quantity)
    restored = QuantityModel(**model_config.get("QuantityModel")["QuantityModel"])

    np.testing.assert_array_equal(original.delay.magnitude, quantity.magnitude)
    np.testing.assert_array_equal(restored.delay.magnitude, quantity.magnitude)


def test_baseconfigurable_can_replace_a_different_vector_default(model_config):
    class VectorDefault(QuantityModel):
        @tr.default("delay")
        def default_delay(self):
            return scp.Quantity([0.0, 0.0, 0.0], "s")

    quantity = scp.Quantity([1.25, 2.5], "s")
    model = VectorDefault(delay=quantity)
    restored = VectorDefault(**model_config.get("VectorDefault")["VectorDefault"])

    np.testing.assert_array_equal(model.delay.magnitude, quantity.magnitude)
    np.testing.assert_array_equal(restored.delay.magnitude, quantity.magnitude)


def test_scp_custom_unit_roundtrip(tmp_path):
    scp.ur.define("config_roundtrip_tick = 0.125 * second")
    model = StrictQuantity(parent=make_parent(tmp_path))
    model.delay = scp.Quantity(4, "config_roundtrip_tick")

    restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))

    assert restored.delay == model.delay
    assert restored.delay.units == model.delay.units


def test_legacy_typed_dictionary_uses_its_declared_registry(tmp_path):
    registry = pint.UnitRegistry()
    registry.define("legacy_config_tick = 0.125 * second")

    class TypedDictionary(MetaConfigurable):
        values = tr.Dict(value_trait=tr.Instance(registry.Quantity)).tag(config=True)

    manager = SpectroChemPyJSONConfigManager(config_dir=str(tmp_path))
    manager.set(
        "TypedDictionary",
        {"TypedDictionary": {"values": {"delay": "4 legacy_config_tick"}}},
    )

    restored = TypedDictionary(parent=make_parent(tmp_path, "TypedDictionary"))

    assert restored.values["delay"]._REGISTRY is registry
    assert restored.values["delay"] == registry.Quantity(4, "legacy_config_tick")


def test_quantity_kwargs_can_replace_an_array_default(model_config):
    class ArrayOrQuantity(BaseConfigurable):
        value = tr.Union((tr.Instance(scp.Quantity), Array())).tag(config=True)

        @tr.default("value")
        def default_value(self):
            return np.zeros(2)

    quantity = scp.Quantity([1.25, 2.5], "s")
    model = ArrayOrQuantity(value=quantity)

    assert isinstance(model.value, scp.Quantity)
    np.testing.assert_array_equal(model.value.magnitude, quantity.magnitude)


@pytest.mark.parametrize("shape", [(0, 2), (2, 0), (2, 0, 3)])
@pytest.mark.parametrize("dtype", ["float64", ">f8", "complex128"])
def test_empty_quantity_arrays_keep_their_full_shape(tmp_path, shape, dtype):
    magnitude = np.empty(shape, dtype=dtype)
    model = StrictQuantity(parent=make_parent(tmp_path))
    model.delay = scp.Quantity(magnitude, "s")

    restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))

    assert restored.delay.magnitude.shape == shape
    assert restored.delay.magnitude.dtype == magnitude.dtype


@pytest.mark.parametrize("container", ["list", "tuple", "dict"])
def test_union_of_typed_container_keeps_its_quantity_registry(tmp_path, container):
    registry = pint.UnitRegistry()
    registry.define("union_container_tick = 0.125 * second")
    quantity = registry.Quantity(4, "union_container_tick")
    traits = {
        "list": tr.List(tr.Instance(registry.Quantity)),
        "tuple": tr.Tuple(
            tr.Instance(registry.Quantity), default_value=(registry.Quantity(0, "s"),)
        ),
        "dict": tr.Dict(value_trait=tr.Instance(registry.Quantity)),
    }
    container_config = type(
        "ContainerUnion",
        (MetaConfigurable,),
        {
            "value": tr.Union((traits[container], tr.Unicode()), default_value="").tag(
                config=True
            )
        },
    )
    payload = {
        "list": [quantity],
        "tuple": (quantity,),
        "dict": {"delay": quantity, "__class__": registry.Quantity(0, "s")},
    }[container]
    model = container_config(parent=make_parent(tmp_path))
    model.value = payload

    restored = container_config(parent=make_parent(tmp_path, "ContainerUnion"))
    result = restored.value["delay"] if container == "dict" else restored.value[0]

    assert result._REGISTRY is registry
    assert result == quantity


@pytest.mark.parametrize("attribute", ["values", "pair", "nested"])
def test_baseconfigurable_nested_vectors_restore_and_reset(model_config, attribute):
    class VectorContainers(BaseConfigurable):
        values = tr.List(tr.Instance(scp.Quantity)).tag(config=True)
        pair = tr.Tuple(tr.Instance(scp.Quantity)).tag(config=True)
        nested = tr.Dict(value_trait=tr.Instance(scp.Quantity)).tag(config=True)

        @tr.default("values")
        def default_values(self):
            return [scp.Quantity([0.0, 0.0], "s")]

        @tr.default("pair")
        def default_pair(self):
            return (scp.Quantity([0.0, 0.0], "s"),)

        @tr.default("nested")
        def default_nested(self):
            return {"delay": scp.Quantity([0.0, 0.0], "s")}

    quantity = scp.Quantity([1.0, 2.0], "s")
    payload = {
        "values": [quantity],
        "pair": (quantity,),
        "nested": {"delay": quantity},
    }[attribute]
    original = VectorContainers(**{attribute: payload})
    restored = VectorContainers(
        **model_config.get("VectorContainers")["VectorContainers"]
    )
    result = getattr(restored, attribute)
    item = result["delay"] if attribute == "nested" else result[0]
    np.testing.assert_array_equal(item.magnitude, quantity.magnitude)

    original.reset()
    result = getattr(original, attribute)
    item = result["delay"] if attribute == "nested" else result[0]
    np.testing.assert_array_equal(item.magnitude, [0.0, 0.0])


def test_quantity_zero_replaces_a_unitless_zero_array(model_config):
    class ArrayOrQuantity(BaseConfigurable):
        value = tr.Union((tr.Instance(scp.Quantity), Array())).tag(config=True)

        @tr.default("value")
        def default_value(self):
            return np.zeros(2)

    model = ArrayOrQuantity(value=scp.Quantity([0.0, 0.0], "s"))

    assert isinstance(model.value, scp.Quantity)
    assert model.value.units == scp.ur.second


def test_requested_quantity_units_are_not_discarded(model_config):
    class UnitDefault(QuantityModel):
        @tr.default("delay")
        def default_delay(self):
            return scp.Quantity(1, "s")

    model = UnitDefault(delay=scp.Quantity(1000, "ms"))

    assert model.delay.units == scp.ur.millisecond
    assert model.delay.magnitude == 1000


@pytest.mark.parametrize("container", [False, True])
def test_ambiguous_registry_unions_are_not_guessed(tmp_path, container):
    first = pint.UnitRegistry()
    second = pint.UnitRegistry()
    first.define("ambiguous_tick = 1 * second")
    second.define("ambiguous_tick = 2 * second")
    alternatives = (tr.Instance(first.Quantity), tr.Instance(second.Quantity))
    if container:
        alternatives = tuple(tr.List(trait) for trait in alternatives)
    ambiguous_config = type(
        "AmbiguousUnion",
        (MetaConfigurable,),
        {"value": tr.Union(alternatives, allow_none=True).tag(config=True)},
    )
    quantity = second.Quantity(3, "ambiguous_tick")
    model = ambiguous_config(parent=make_parent(tmp_path))
    model.value = [quantity] if container else quantity

    with pytest.raises(ValueError, match="ambiguous"):
        ambiguous_config(parent=make_parent(tmp_path, "AmbiguousUnion"))


@pytest.mark.parametrize("value", ["4 absorbance", "4 a.u."])
def test_generic_legacy_quantity_uses_the_scp_fallback_registry(tmp_path, value):
    class GenericQuantity(MetaConfigurable):
        value = tr.Instance(pint.Quantity, allow_none=True).tag(config=True)

    manager = SpectroChemPyJSONConfigManager(config_dir=str(tmp_path))
    manager.set("GenericQuantity", {"GenericQuantity": {"value": value}})

    restored = GenericQuantity(parent=make_parent(tmp_path, "GenericQuantity"))

    assert restored.value == scp.Quantity(4, "absorbance")


@pytest.mark.parametrize("quantity", [False, True])
def test_namedtuple_arguments_are_preserved(model_config, quantity):
    arguments = namedtuple("Arguments", "offset scale")
    offset = scp.Quantity([1.0, 2.0], "s") if quantity else 1
    values = arguments(offset, 2)

    model = scp.MCRALS(argsGetConc=values)

    assert isinstance(model.argsGetConc, arguments)
    assert model.argsGetConc.scale == 2
    if quantity:
        np.testing.assert_array_equal(model.argsGetConc.offset.magnitude, [1.0, 2.0])
    else:
        assert model.argsGetConc.offset == 1


def test_unmodified_mapping_subclass_is_preserved(model_config):
    class MappingModel(BaseConfigurable):
        value = tr.Any().tag(config=True)

    value = defaultdict(int, {"alpha": 1})
    model = MappingModel(value=value)

    assert isinstance(model.value, defaultdict)
    assert model.value.default_factory is int
    assert model.value["missing"] == 0


def test_invalid_tuple_length_is_reported_by_traitlets(tmp_path):
    class PairConfig(MetaConfigurable):
        value = tr.Tuple(tr.Int(), tr.Int(), default_value=(0, 0)).tag(config=True)

    manager = SpectroChemPyJSONConfigManager(config_dir=str(tmp_path))
    manager.set("PairConfig", {"PairConfig": {"value": [1, 2, 3]}})

    with pytest.raises(tr.TraitError):
        PairConfig(parent=make_parent(tmp_path, "PairConfig"))


@pytest.mark.parametrize("recover", [False, True])
def test_failed_quantity_encoding_discards_a_stale_pending_value(tmp_path, recover):
    parent = make_parent(tmp_path)
    manager = CountingManager(config_dir=str(tmp_path))
    parent.config_manager = manager
    model = StrictQuantity(parent=parent)
    model.delay = scp.Quantity(4, "s")
    before = (tmp_path / "StrictQuantity.json").read_bytes()

    with model._batched_persistence():
        model.delay = scp.Quantity(5, "s")
        with pytest.warns(UserWarning, match="Failed to persist"):
            model.delay = scp.Quantity(Decimal("1.234567890123456789"), "s")
        if recover:
            model.delay = scp.Quantity(6, "s")

    restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))
    assert restored.delay == scp.Quantity(6 if recover else 4, "s")
    assert manager.writes == (2 if recover else 1)
    if not recover:
        assert (tmp_path / "StrictQuantity.json").read_bytes() == before


def test_failed_quantity_encoding_keeps_other_final_batch_values(tmp_path):
    class LabeledQuantity(StrictQuantity):
        label = tr.Unicode("").tag(config=True)

    parent = make_parent(tmp_path)
    manager = CountingManager(config_dir=str(tmp_path))
    parent.config_manager = manager
    model = LabeledQuantity(parent=parent)
    model.delay = scp.Quantity(4, "s")

    with model._batched_persistence():
        model.delay = scp.Quantity(5, "s")
        model.label = "final"
        with pytest.warns(UserWarning, match="Failed to persist"):
            model.delay = scp.Quantity(Decimal("1.234567890123456789"), "s")

    restored = LabeledQuantity(parent=make_parent(tmp_path, "LabeledQuantity"))
    assert restored.delay == scp.Quantity(4, "s")
    assert restored.label == "final"
    assert manager.writes == 2


def test_nested_quantity_replaces_mapping_and_can_be_replaced(tmp_path):
    model = QuantityContainers(parent=make_parent(tmp_path))
    model.nested = {"delay": {"previous": 1}}
    model.nested = {"delay": scp.Quantity(5, "s")}
    restored = QuantityContainers(parent=make_parent(tmp_path, "QuantityContainers"))
    assert restored.nested == model.nested
    restored.nested = {"delay": {"new": 2}}
    assert (
        QuantityContainers(parent=make_parent(tmp_path, "QuantityContainers")).nested
        == restored.nested
    )


@pytest.mark.parametrize(
    "setter", [setattr, lambda obj, name, val: obj.set_trait(name, val)]
)
def test_equivalent_unit_edit_is_saved(tmp_path, setter):
    model = StrictQuantity(parent=make_parent(tmp_path))
    model.delay = scp.Quantity(1, "s")
    setter(model, "delay", scp.Quantity(1000, "ms"))
    restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))
    assert restored.delay.units == scp.ur.ms
    assert restored.delay.magnitude == 1000


def test_masked_magnitude_roundtrip(tmp_path):
    model = StrictQuantity(parent=make_parent(tmp_path))
    array = np.ma.array([1.0, 2.0], mask=[False, True], fill_value=-99, hard_mask=True)
    model.delay = scp.Quantity(array, "s")
    restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity")).delay
    assert restored.units == scp.ur.s
    np.testing.assert_array_equal(restored.magnitude.data, array.data)
    np.testing.assert_array_equal(restored.magnitude.mask, array.mask)
    assert restored.magnitude.fill_value == -99
    assert restored.magnitude.hardmask


def test_quantity_edit_across_numeric_dtypes_preserves_large_integer(tmp_path):
    model = StrictQuantity(parent=make_parent(tmp_path))
    model.delay = scp.Quantity(np.array([2**53], dtype=np.float64), "s")
    target = np.array([2**53 + 1], dtype=np.int64)
    model.delay = scp.Quantity(target, "s")
    restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))
    assert restored.delay.magnitude.dtype == target.dtype
    np.testing.assert_array_equal(restored.delay.magnitude, target)


@pytest.mark.parametrize(
    "setter", [setattr, lambda obj, name, val: obj.set_trait(name, val)]
)
def test_first_equivalent_assignment_replaces_unread_default(tmp_path, setter):
    class UnitDefault(MetaConfigurable):
        delay = tr.Any(default_value=scp.Quantity(1, "s")).tag(config=True)

    model = UnitDefault(parent=make_parent(tmp_path))
    setter(model, "delay", scp.Quantity(1000, "ms"))
    assert (
        UnitDefault(parent=make_parent(tmp_path, "UnitDefault")).delay.units
        == scp.ur.ms
    )


def test_fully_masked_scalar_roundtrip(tmp_path):
    model = StrictQuantity(parent=make_parent(tmp_path))
    model.delay = scp.Quantity(1, "s")
    model.delay = scp.Quantity(np.ma.masked, "s")
    restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))
    assert np.ma.is_masked(restored.delay.magnitude)


@pytest.mark.parametrize("dtype", [np.longdouble, np.clongdouble])
def test_extended_precision_roundtrip(tmp_path, dtype):
    model = StrictQuantity(parent=make_parent(tmp_path))
    value = dtype(np.nextafter(np.longdouble(1), np.longdouble(2)))
    model.delay = scp.Quantity(value, "s")
    restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))
    assert np.asarray(restored.delay.magnitude).dtype == np.dtype(dtype)
    assert restored.delay.magnitude == value


def test_signed_zero_quantity_edit(tmp_path):
    model = StrictQuantity(parent=make_parent(tmp_path))
    model.delay = scp.Quantity(0.0, "s")
    model.delay = scp.Quantity(-0.0, "s")
    restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))
    assert np.signbit(restored.delay.magnitude)


def test_numpy_scalar_and_zero_dimensional_array_remain_distinct(tmp_path):
    model = StrictQuantity(parent=make_parent(tmp_path))
    for value in (np.float64(3), np.array(3.0), np.float64(3)):
        model.delay = scp.Quantity(value, "s")
        restored = StrictQuantity(parent=make_parent(tmp_path, "StrictQuantity"))
        assert type(restored.delay.magnitude) is type(value)
        assert restored.delay.magnitude == value


def test_replacing_dictionary_trait_removes_deleted_keys(tmp_path):
    model = QuantityContainers(parent=make_parent(tmp_path))
    model.values = [scp.Quantity(4, "s")]
    model.nested = {"delay": scp.Quantity(3, "s"), "gain": 2}
    for replacement in ({"gain": 3}, {}):
        model.nested = replacement
        restored = QuantityContainers(
            parent=make_parent(tmp_path, "QuantityContainers")
        )
        assert restored.nested == replacement
        assert restored.values == model.values


def test_existing_update_override_accepts_trait_assignments(tmp_path):
    class ExistingManager(SpectroChemPyJSONConfigManager):
        def update(self, section_name, new_data):
            return super().update(section_name, new_data)

    parent = make_parent(tmp_path)
    parent.config_manager = ExistingManager(config_dir=str(tmp_path))
    model = QuantityContainers(parent=parent)
    model.nested = "saved"
    assert (
        QuantityContainers(parent=make_parent(tmp_path, "QuantityContainers")).nested
        == "saved"
    )


def test_replacing_cyclic_config_can_persist_again(tmp_path):
    model = QuantityContainers(parent=make_parent(tmp_path))
    cyclic = []
    cyclic.append(cyclic)
    model.nested = cyclic
    model.nested = {"delay": scp.Quantity(4, "s")}
    restored = QuantityContainers(parent=make_parent(tmp_path, "QuantityContainers"))
    assert restored.nested == model.nested


def test_union_of_integer_and_quantity_lists(tmp_path):
    registry = pint.UnitRegistry()
    registry.define("private_tick = 2 * second")

    class MixedLists(MetaConfigurable):
        values = tr.Union(
            (tr.List(tr.Int()), tr.List(tr.Instance(registry.Quantity)))
        ).tag(config=True)

    model = MixedLists(parent=make_parent(tmp_path))
    model.values = [registry.Quantity(3, "private_tick")]
    restored = MixedLists(parent=make_parent(tmp_path, "MixedLists"))
    assert restored.values == model.values


def test_cyclic_constructor_argument(model_config):
    class CyclicArgument(QuantityModel):
        nested = tr.Any().tag(config=True)

    cyclic = []
    cyclic.append(cyclic)
    model = CyclicArgument(nested=cyclic)
    assert model.nested is cyclic


def test_equivalent_registry_container_union(tmp_path):
    class SequenceQuantity(MetaConfigurable):
        values = tr.Union(
            (tr.List(tr.Instance(scp.Quantity)), tr.Tuple(tr.Instance(scp.Quantity)))
        ).tag(config=True)

    model = SequenceQuantity(parent=make_parent(tmp_path))
    model.values = [scp.Quantity(3, "s")]
    restored = SequenceQuantity(parent=make_parent(tmp_path, "SequenceQuantity"))
    assert isinstance(restored.values, list)
    assert restored.values == model.values


def test_nullable_trait_assignment_restores_default_on_reload(tmp_path):
    class Nullable(MetaConfigurable):
        count = tr.Int(2, allow_none=True).tag(config=True)

    model = Nullable(parent=make_parent(tmp_path))
    model.count = 7
    model.count = None
    assert model.cfg.get("Nullable") == {}
    assert Nullable(parent=make_parent(tmp_path, "Nullable")).count == 2


def test_structured_magnitude_preserves_saved_quantity(tmp_path):
    model = StrictQuantity(parent=make_parent(tmp_path))
    model.delay = scp.Quantity(4, "s")
    with pytest.warns(UserWarning, match="Failed to persist"):
        model.delay = scp.Quantity(np.array([(3,)], dtype=[("x", "f8")]), "s")
    assert StrictQuantity(
        parent=make_parent(tmp_path, "StrictQuantity")
    ).delay == scp.Quantity(4, "s")


def test_any_union_fallback_accepts_quantity_list(tmp_path):
    class Fallback(MetaConfigurable):
        values = tr.Union((tr.List(tr.Int()), tr.List(tr.Unicode()), tr.Any())).tag(
            config=True
        )

    model = Fallback(parent=make_parent(tmp_path))
    model.values = [scp.Quantity(2, "s")]
    assert Fallback(parent=make_parent(tmp_path, "Fallback")).values == model.values
