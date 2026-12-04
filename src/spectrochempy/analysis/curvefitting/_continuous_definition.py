"""
Private declaration snapshots, unrelated to public scripts or file formats.

This explicit numerical qualification preserves initial declarations and inert
JSON provenance, not fitted values or a complete migration dossier. It does not
parse, select or version the historical DSL. The internal tag only prevents
accidentally loading unrelated documents. Units, options, datasets and results
are not inferred or serialized here. Owned quantities and function contexts are
rebuilt by the same model factories, never loaded as executable definitions.
"""

import json
from math import isfinite

from spectrochempy.analysis.curvefitting._callable_units import _scalar
from spectrochempy.analysis.curvefitting._continuous_spec import (
    _lower_continuous_profiles,
)
from spectrochempy.analysis.curvefitting._modelspec import _ComponentSpec
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec
from spectrochempy.analysis.curvefitting._modelspec import _ParamSpec

_TAG = "private-continuous-definition-1"


def _fields(value, expected, context):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"Invalid {context} fields")
    return value


def _json_value(value):
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float) and isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            _json_value(item)
        return
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        for item in value.values():
            _json_value(item)
        return
    raise ValueError("Provenance must contain finite JSON values with string keys")


def _parameter_data(name, parameter):
    if not isinstance(parameter, _ParamSpec):
        raise ValueError("Snapshots require canonical parameter declarations")
    _fields(
        vars(parameter), ("name", "value", "vary", "bounds", "reference"), "parameter"
    )
    if parameter.name != name or not isinstance(parameter.vary, bool):
        raise ValueError("Snapshots require matching names and boolean vary flags")
    if parameter.reference is not None and not isinstance(parameter.reference, str):
        raise ValueError("Snapshots require string references")
    if not isinstance(parameter.bounds, (tuple, list)) or len(parameter.bounds) != 2:
        raise ValueError("Snapshots require two bounds")
    return {
        "name": name,
        "value": _scalar(parameter.value, 1.0),
        "vary": parameter.vary,
        "bounds": [
            None if bound is None else _scalar(bound, 1.0) for bound in parameter.bounds
        ],
        "reference": parameter.reference,
    }


def _dump_continuous_definition(source, *, provenance=None):
    """Snapshot explicit continuous declarations as private, finite JSON text."""
    if not isinstance(source, _FitModelSpec):
        raise TypeError("Snapshots require a canonical declaration object")
    _fields(
        vars(source),
        ("components", "common_params", "constraints", "expvars", "expnumber"),
        "definition",
    )
    if not isinstance(source.expnumber, int) or isinstance(source.expnumber, bool):
        raise ValueError("Snapshots require an integer experiment count")
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError("Provenance must be a JSON object or None")
    _json_value(provenance)
    components = []
    for component in source.components:
        if not isinstance(component, _ComponentSpec):
            raise ValueError("Snapshots require canonical component declarations")
        _fields(vars(component), ("label", "model_name", "params"), "component")
        components.append(
            {
                "label": component.label,
                "model_name": component.model_name,
                "params": [
                    _parameter_data(name, parameter)
                    for name, parameter in component.params.items()
                ],
            }
        )
    common = [
        _parameter_data(name, parameter)
        for name, parameter in source.common_params.items()
    ]
    _lower_continuous_profiles(source)
    return json.dumps(
        {
            "kind": _TAG,
            "components": components,
            "common": common,
            "provenance": provenance,
        },
        ensure_ascii=False,
        allow_nan=False,
    )


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON field {name!r}")
        result[name] = value
    return result


def _parameter_specs(items):
    if not isinstance(items, list):
        raise ValueError("Snapshot parameters must be a list")
    result = {}
    for item in items:
        _fields(item, ("name", "value", "vary", "bounds", "reference"), "parameter")
        name = item["name"]
        if not isinstance(name, str) or name in result:
            raise ValueError("Snapshot parameter names must be distinct strings")
        if not isinstance(item["bounds"], list) or len(item["bounds"]) != 2:
            raise ValueError("Snapshots require two bounds")
        parameter = _ParamSpec(
            name, item["value"], item["vary"], tuple(item["bounds"]), item["reference"]
        )
        _parameter_data(name, parameter)
        result[name] = parameter
    return result


def _load_continuous_definition(text):
    """Rebuild a private model draft and detached provenance from a snapshot."""
    if not isinstance(text, str):
        raise TypeError("Private snapshots require JSON text")
    payload = json.loads(text, object_pairs_hook=_unique_object)
    _fields(payload, ("kind", "components", "common", "provenance"), "snapshot")
    if payload["kind"] != _TAG:
        raise ValueError("Unrecognized private continuous snapshot tag")
    provenance = payload["provenance"]
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError("Provenance must be a JSON object or None")
    _json_value(provenance)
    if not isinstance(payload["components"], list):
        raise ValueError("Snapshot components must be a list")
    components = []
    for component in payload["components"]:
        _fields(component, ("label", "model_name", "params"), "component")
        if not isinstance(component["label"], str) or not isinstance(
            component["model_name"], str
        ):
            raise ValueError(
                "Snapshot component labels and model names must be strings"
            )
        components.append(
            _ComponentSpec(
                component["label"],
                component["model_name"],
                _parameter_specs(component["params"]),
            )
        )
    source = _FitModelSpec(
        components, common_params=_parameter_specs(payload["common"])
    )
    return _lower_continuous_profiles(source), provenance
