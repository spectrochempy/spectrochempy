# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa
import base64
import json
import pickle
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from functools import partial
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from spectrochempy.utils.jsonutils import json_decoder, json_encoder
from spectrochempy.utils.exceptions import SpectroChemPyError


@pytest.mark.data
def test_json_encoder_decoder_no_encoding(IR_dataset_2D):
    """Test JSON encoding and decoding without encoding."""
    nd = IR_dataset_2D.copy()

    # make a json string to write (without encoding)
    js = json_encoder(nd, encoding=None)
    js_string = json.dumps(js, indent=2)
    print("no encoding", len(js_string))

    # load json from string
    jsd = json.loads(
        js_string,
        object_hook=partial(json_decoder, allow_unsafe_legacy=True),
    )

    assert np.all(np.array(js["data"]["tolist"]) == jsd["data"])


@pytest.mark.data
def test_json_encoder_decoder_base64(IR_dataset_2D):
    """Test JSON encoding and decoding with base64 encoding."""
    nd = IR_dataset_2D.copy()

    # encoding base 64
    js = json_encoder(nd, encoding="base64")
    assert js["__format__"] == "scp"
    assert js["__version__"] == 3
    assert js["data"]["encoding"] == "raw-base64"
    js_string = json.dumps(js, indent=2)
    print("base64", len(js_string))

    # load json from string
    jsd = json.loads(
        js_string,
        object_hook=json_decoder,
    )

    assert np.array_equal(jsd["data"], nd.data)


def test_simple_python_types():
    """Test encoding and decoding of simple Python types."""
    test_data = {
        "string": "test string",
        "integer": 42,
        "float": 3.14159,
        "boolean": True,
        "none": None,
        "list": [1, 2, 3, 4],
        "nested_dict": {"a": 1, "b": 2},
    }

    # Encode to JSON
    js = json_encoder(test_data)
    js_string = json.dumps(js)

    # Decode back
    decoded = json.loads(
        js_string,
        object_hook=partial(json_decoder, allow_unsafe_legacy=True),
    )

    # Verify all values match
    for key, value in test_data.items():
        assert decoded[key] == value


def test_numpy_arrays():
    """Test encoding and decoding different types of numpy arrays."""
    arrays = {
        "1d_int": np.array([1, 2, 3, 4, 5], dtype=np.int32),
        "2d_float": np.random.rand(3, 4),
        "boolean_array": np.array([True, False, True]),
        "empty_array": np.array([]),
    }

    for name, array in arrays.items():
        # Test without encoding
        js_no_encoding = json_encoder(array, encoding=None)
        js_string = json.dumps(js_no_encoding)
        decoded_no_encoding = json.loads(js_string, object_hook=json_decoder)
        assert np.array_equal(
            decoded_no_encoding, array
        ), f"Failed with no encoding for {name}"

        # Test with base64 encoding
        js_base64 = json_encoder(array, encoding="base64")
        assert js_base64["encoding"] == "raw-base64"
        js_string = json.dumps(js_base64)
        decoded_base64 = json.loads(js_string, object_hook=json_decoder)
        assert np.array_equal(
            decoded_base64, array
        ), f"Failed with base64 encoding for {name}"


def test_complex_numbers():
    """Test encoding and decoding of complex numbers."""
    # Test using NumPy complex array with base64 encoding to avoid complex number handling issue
    complex_array = np.array([1 + 2j, 3 - 4j, 5 + 0j])

    # Using base64 encoding avoids the tolist() operation that causes the error
    js = json_encoder(complex_array, encoding="base64")
    assert js["encoding"] == "raw-base64"
    js_string = json.dumps(js)
    decoded = json.loads(js_string, object_hook=json_decoder)
    assert np.array_equal(decoded, complex_array)

    # Test using NumPy complex scalar with base64 encoding
    complex_scalar = np.complex128(1 + 2j)

    js = json_encoder(complex_scalar, encoding="base64")
    assert js["encoding"] == "pair"
    js_string = json.dumps(js)
    decoded = json.loads(js_string, object_hook=json_decoder)
    assert decoded == complex_scalar


def test_complex_base64_requires_explicit_opt_in(monkeypatch):
    payload = json.dumps(
        {
            "__class__": "COMPLEX",
            "base64": base64.b64encode(pickle.dumps(np.complex128(1 + 2j))).decode(),
        }
    )

    def fail_pickle_loads(*args, **kwargs):
        raise AssertionError("pickle.loads must not run in safe mode")

    monkeypatch.setattr("spectrochempy.utils.jsonutils.pickle.loads", fail_pickle_loads)

    with pytest.raises(SpectroChemPyError, match="trusted legacy loading"):
        json.loads(payload, object_hook=json_decoder)


def test_python_complex():
    """Test encoding and decoding of Python's built-in complex type."""
    # Python's built-in complex type
    complex_scalar = 1 + 2j

    js = json_encoder(complex_scalar)
    js_string = json.dumps(js)
    decoded = json.loads(
        js_string,
        object_hook=partial(json_decoder, allow_unsafe_legacy=True),
    )
    assert decoded == complex_scalar

    # Test another complex number
    complex_scalar2 = 3.14 - 2.71j

    js = json_encoder(complex_scalar2)
    js_string = json.dumps(js)
    decoded = json.loads(js_string, object_hook=json_decoder)
    assert decoded == complex_scalar2


def test_nested_structures():
    """Test encoding and decoding of nested structures."""
    nested = {
        "level1": {
            "level2": {"array": np.random.rand(5), "value": 42},
            "list": [1, 2, np.array([3, 4, 5])],
        },
        "another_key": [{"key": np.random.rand(2, 2)}, "string"],
    }

    # Test with base64 encoding
    js = json_encoder(nested, encoding="base64")
    js_string = json.dumps(js)
    decoded = json.loads(js_string, object_hook=json_decoder)

    # Check structure was preserved
    assert "level1" in decoded
    assert "level2" in decoded["level1"]
    assert "array" in decoded["level1"]["level2"]
    assert decoded["level1"]["level2"]["value"] == 42
    assert len(decoded["level1"]["list"]) == 3
    assert isinstance(decoded["level1"]["list"][2], np.ndarray)
    assert np.array_equal(decoded["level1"]["list"][2], np.array([3, 4, 5]))
    assert len(decoded["another_key"]) == 2
    assert isinstance(decoded["another_key"][0]["key"], np.ndarray)
    assert decoded["another_key"][0]["key"].shape == (2, 2)
    assert decoded["another_key"][1] == "string"


@pytest.mark.data
def test_roundtrip_preservation(IR_dataset_2D):
    """Test that object properties are preserved during roundtrip conversion."""
    nd = IR_dataset_2D.copy()

    # Test both encoding methods
    for encoding in [None, "base64"]:
        js = json_encoder(nd, encoding=encoding)
        js_string = json.dumps(js)
        decoded = json.loads(
            js_string,
            object_hook=partial(json_decoder, allow_unsafe_legacy=False),
        )

        # Verify key attributes were preserved
        assert isinstance(decoded, dict)
        assert "data" in decoded
        assert decoded["data"].shape == nd.data.shape

        # If metadata was encoded, verify it's preserved
        if "meta" in js:
            assert "meta" in decoded


@pytest.mark.parametrize(
    "unit_str", ["absorbance", "centimeter^-1", "a.u.", "1 / second", "dimensionless"]
)
def test_json_decoder_unit_uses_application_registry(unit_str):
    # Issue #1951: decoded units must be built by SpectroChemPy's registry.
    from spectrochempy.core.units import ur

    decoded = json_decoder({"str": unit_str, "__class__": "UNIT"})

    assert type(decoded) is ur.Unit
    assert decoded == ur.Unit(unit_str)
    assert json_encoder(decoded) == json_encoder(ur.Unit(unit_str))


def test_json_decoder_rejects_base64_pickle_without_opt_in(monkeypatch):
    payload = json.dumps(
        {
            "__class__": "NUMPY_ARRAY",
            "base64": base64.b64encode(pickle.dumps(np.array([1, 2, 3]))).decode(),
        }
    )

    def fail_pickle_loads(*args, **kwargs):
        raise AssertionError("pickle.loads must not run in safe mode")

    monkeypatch.setattr("spectrochempy.utils.jsonutils.pickle.loads", fail_pickle_loads)

    with pytest.raises(SpectroChemPyError, match="trusted legacy loading"):
        json.loads(payload, object_hook=json_decoder)


def test_json_loads_rejects_legacy_payload_inside_safe_document():
    payload = json.dumps(
        {
            "__format__": "scp",
            "__version__": 2,
            "data": {
                "__class__": "NUMPY_ARRAY",
                "base64": base64.b64encode(pickle.dumps(np.array([1, 2, 3]))).decode(),
            },
        }
    )

    with pytest.raises(SpectroChemPyError, match="Malformed safe SCP/PSCP document"):
        from spectrochempy.utils.jsonutils import json_loads

        json_loads(payload, allow_unsafe_legacy=True)


def test_json_loads_rejects_object_dtype_safe_array():
    payload = json.dumps(
        {
            "__format__": "scp",
            "__version__": 2,
            "data": {
                "__class__": "NUMPY_ARRAY",
                "encoding": "raw-base64",
                "dtype": "object",
                "shape": [1],
                "order": "C",
                "base64": base64.b64encode(b"x").decode(),
            },
        }
    )

    with pytest.raises(SpectroChemPyError, match="object dtype is not supported"):
        from spectrochempy.utils.jsonutils import json_loads

        json_loads(payload)


def test_json_encoder_rejects_object_dtype_array_for_safe_write():
    with pytest.raises(SpectroChemPyError, match="object-dtype arrays"):
        json_encoder(np.array([{"unsafe": True}], dtype=object), encoding="base64")


def test_datetime_json_decoder_accepts_iso_offset():
    restored = json_decoder(
        {
            "__class__": "DATETIME",
            "isoformat": "2024-01-02T03:04:05.678901+02:00",
        }
    )

    expected = datetime(
        2024, 1, 2, 3, 4, 5, 678901, tzinfo=timezone(timedelta(hours=2))
    )
    assert restored == expected
    assert restored.tzinfo == expected.tzinfo


def test_datetime_json_decoder_accepts_legacy_encoding():
    restored = json_decoder(
        {"__class__": "DATETIME", "isoformat": "2024-01-02T03:04:05.678901UTC"}
    )

    assert restored == datetime(2024, 1, 2, 3, 4, 5, 678901)


@pytest.mark.parametrize(
    "tz",
    [
        None,
        timezone.utc,
        timezone(timedelta(hours=5, minutes=30)),
        timezone(timedelta(hours=-3, minutes=-30)),
        ZoneInfo("Europe/Paris"),
        ZoneInfo("America/New_York"),
    ],
)
@pytest.mark.parametrize("month", [1, 7])
@pytest.mark.parametrize("microsecond", [0, 678901])
def test_datetime_json_roundtrip_preserves_offset(tz, month, microsecond):
    value = datetime(2024, month, 2, 3, 4, 5, microsecond, tzinfo=tz)
    encoded = json_encoder(value)
    restored = json.loads(json.dumps(encoded), object_hook=json_decoder)

    assert encoded["isoformat"] == value.isoformat(timespec="microseconds")
    assert restored.replace(tzinfo=None) == value.replace(tzinfo=None)
    assert restored.utcoffset() == value.utcoffset()


@pytest.mark.parametrize("suffix", ["", "UTC", "GMT"])
def test_datetime_json_decoder_accepts_legacy_suffixes(suffix):
    restored = json_decoder(
        {"__class__": "DATETIME", "isoformat": f"2024-01-02T03:04:05.678901{suffix}"}
    )

    assert restored == datetime(2024, 1, 2, 3, 4, 5, 678901)
