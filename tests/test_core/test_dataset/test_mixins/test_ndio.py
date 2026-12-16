# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa

"""Tests for the ndplugin module"""

import base64
import copy
import json
import pickle
import time
import zipfile
from datetime import UTC
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from unittest.mock import patch

import numpy as np
import pytest
import spectrochempy as scp

from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.coordset import CoordSet
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.core.project.project import Project
from spectrochempy.utils.exceptions import SpectroChemPyError
from spectrochempy.utils.jsonutils import json_loads
from spectrochempy.utils.testing import assert_array_equal, assert_dataset_equal

# Basic
# --------------------------------------------------------------------------------------


def _rewrite_dataset_data_payload_as_legacy_pickle(filename):
    current = NDDataset.load(filename)

    with zipfile.ZipFile(filename, "r") as zipf:
        member = zipf.namelist()[0]
        js = json.loads(zipf.read(member).decode("utf-8"))

    js.pop("__format__", None)
    js.pop("__version__", None)
    js["data"] = {
        "__class__": "NUMPY_ARRAY",
        "base64": base64.b64encode(pickle.dumps(current.data)).decode(),
    }

    with zipfile.ZipFile(filename, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        zipf.writestr(member, json.dumps(js, indent=2))


def _rewrite_project_dataset_payload_as_legacy_pickle(filename):
    current = Project.load(filename)

    with zipfile.ZipFile(filename, "r") as zipf:
        member = zipf.namelist()[0]
        js = json.loads(zipf.read(member).decode("utf-8"))

    js.pop("__format__", None)
    js.pop("__version__", None)
    js["datasets"][0]["data"] = {
        "__class__": "NUMPY_ARRAY",
        "base64": base64.b64encode(
            pickle.dumps(np.array(current.datasets[0].data)),
        ).decode(),
    }

    with zipfile.ZipFile(filename, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        zipf.writestr(member, json.dumps(js, indent=2))


def _make_exact_history_entries():
    return [
        (
            datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC),
            "ENTRY_A: first line\nsecond line",
        ),
        (
            datetime(2024, 1, 2, 3, 5, 5, tzinfo=UTC),
            "ENTRY_B / punctuation?! µ identical payload",
        ),
        (
            datetime(2024, 1, 2, 3, 6, 5, tzinfo=UTC),
            "ENTRY_B / punctuation?! µ identical payload",
        ),
    ]


def _make_history_dataset(name="native_history"):
    ds = NDDataset(
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
        dims=["y", "x"],
        coordset=[
            Coord([0.0, 1.0], name="y", title="time", units="s"),
            Coord([10.0, 20.0, 30.0], name="x", title="wavenumber", units="cm^-1"),
        ],
        name=name,
        title="native history demo",
        description="native roundtrip",
        meta={"sample": "demo", "nested": {"state": "exact-history"}},
        mask=np.array([[False, True, False], [False, False, False]]),
    )
    return ds


def _assert_exact_history(restored, expected):
    assert restored.history == expected.history
    assert restored._history == expected._history


def _assert_preserved_dataset_roundtrip(restored, expected):
    assert_dataset_equal(restored, expected)
    _assert_exact_history(restored, expected)


def test_ndio_generic(ndataset_1d, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ir = ndataset_1d
    ir.name = "IR_1D"

    # save with a default filename derived from the dataset name
    f = ir.save_as(tmp_path / ir.name)
    assert ir.filename.name == f.name
    assert ir.directory == tmp_path

    # load back this  file : the full path f is given so no dialog is opened
    nd = NDDataset.load(f)
    assert_dataset_equal(nd, ir)

    # as it has been already saved,
    f = nd.save()
    assert nd.filename.name == "IR_1D.scp"

    # now save it with a new name
    f = ir.save_as(tmp_path / "essai")
    assert ir.filename.name == f.name

    # remove these files
    f.unlink()

    # save in a specified directory
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    ir.save_as(subdir / "essai")  # save essai.scp
    assert ir.directory == subdir
    assert ir.filename.name == "essai.scp"
    (subdir / ir.filename.name).unlink()

    # save in the current directory
    f = ir.save_as(tmp_path / "essai")

    # try to load without extension specification (will first assume it is scp)
    dl = NDDataset.load("essai")
    # assert dl.directory == cwd
    assert_array_equal(dl.data, ir.data)
    f.unlink()


def test_ndio_2D(ndataset_2d, tmp_path):
    # test with a 2D

    ir2 = ndataset_2d.copy()
    f = ir2.save_as(tmp_path / "essai2D", confirm=False)
    assert ir2.directory == tmp_path
    with pytest.raises(FileNotFoundError):
        NDDataset.load("essai2D")
    nd = NDDataset.load(tmp_path / "essai2D")
    assert nd.directory == tmp_path
    f.unlink()


def test_ndio_roundtrip_units_use_application_registry(tmp_path):
    # Issue #1951: units read back from .scp must be of the same class as units
    # created in memory, so that a Baseline-corrected reread dataset integrates.
    x = scp.Coord.linspace(1500.0, 1400.0, 201, title="wavenumbers", units="cm^-1")
    g = scp.gaussian(x, pos=1455.0, width=8.0, normalized=False)
    ds = NDDataset(
        [g.data, g.data],
        coordset=[Coord([0.0, 1.0], title="spectrum"), x],
        title="absorbance",
        units="absorbance",
    )
    filename = ds.save_as(tmp_path / "units_roundtrip.scp", confirm=False)
    reread = scp.read(filename)

    assert type(reread.units) is type(ds.units) is scp.ur.Unit
    assert type(reread.x.units) is type(ds.x.units) is scp.ur.Unit
    assert reread.units == ds.units
    assert reread.x.units == ds.x.units

    results = []
    for dataset in (ds, reread):
        blc = scp.Baseline(model="polynomial", order=1, include_limits=False)
        blc.ranges = [[1500.0, 1480.0], [1430.0, 1400.0]]
        blc.fit(dataset)
        corrected = blc.transform()
        assert type(corrected.units) is scp.ur.Unit
        results.append(scp.trapezoid(corrected))

    assert results[1].units == results[0].units
    assert type(results[1].units) is type(results[0].units)
    assert_array_equal(results[1].data, results[0].data)


@pytest.fixture
def imported_csv_dataset(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    csv = source / "spectrum.csv"
    csv.write_text("1,10\n2,20\n3,30\n", encoding="utf-8")
    return scp.read_csv(csv), csv


@pytest.mark.parametrize("directory_kind", ["current", "relative", "absolute"])
@pytest.mark.parametrize("filename_kind", ["relative", "nested", "absolute", "omitted"])
def test_save_as_explicit_directory(
    imported_csv_dataset, tmp_path, monkeypatch, directory_kind, filename_kind
):
    dataset, source = imported_csv_dataset
    original_bytes = source.read_bytes()
    destination = tmp_path / "destination"
    destination.mkdir()
    if directory_kind == "current":
        monkeypatch.chdir(destination)
        directory = "."
    else:
        monkeypatch.chdir(tmp_path)
        directory = "destination" if directory_kind == "relative" else destination
    filename = {
        "relative": "saved.scp",
        "nested": "nested/saved",
        "absolute": tmp_path / "absolute.scp",
        "omitted": "",
    }[filename_kind]
    expected = (
        tmp_path / "absolute.scp"
        if filename_kind == "absolute"
        else destination / (filename or dataset.name)
    ).with_suffix(".scp")
    expected.parent.mkdir(exist_ok=True)

    saved = dataset.save_as(filename, directory=directory, confirm=False)

    assert saved.resolve() == expected
    assert dataset.directory.resolve() == expected.parent
    assert dataset.name == expected.stem
    assert_dataset_equal(NDDataset.load(saved), dataset)
    assert source.read_bytes() == original_bytes
    assert list(source.parent.iterdir()) == [source]


def test_save_as_explicit_directory_with_read_only_source(
    imported_csv_dataset, tmp_path, monkeypatch
):
    dataset, source = imported_csv_dataset
    destination = tmp_path / "destination"
    destination.mkdir()
    monkeypatch.chdir(destination)
    mode = source.parent.stat().st_mode
    source.parent.chmod(0o555)
    try:
        saved = dataset.save_as("saved", directory=".", confirm=False)
        assert saved == destination / "saved.scp"
        assert_dataset_equal(NDDataset.load(saved), dataset)
        assert list(source.parent.iterdir()) == [source]
    finally:
        source.parent.chmod(mode)


def test_save_as_without_directory_keeps_source_directory(imported_csv_dataset):
    dataset, source = imported_csv_dataset
    saved = dataset.save_as("saved", confirm=False)
    assert saved == source.parent / "saved.scp"
    assert_dataset_equal(NDDataset.load(saved), dataset)


def test_save_as_explicit_directory_overwrites_target(
    imported_csv_dataset, tmp_path, monkeypatch
):
    dataset, source = imported_csv_dataset
    destination = tmp_path / "destination"
    destination.mkdir()
    monkeypatch.chdir(destination)
    target = destination / "saved.scp"
    target.write_bytes(b"existing target")

    saved = dataset.save_as("saved", directory=".", confirm=False)

    assert saved == target
    assert_dataset_equal(NDDataset.load(saved), dataset)
    assert list(source.parent.iterdir()) == [source]


def test_project_save_as_explicit_directory(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "destination"
    destination.mkdir()
    project = Project(name="source")
    project.add_dataset(NDDataset([1.0, 2.0], name="spectrum"))
    original = project.save_as(source / "original")
    original_bytes = original.read_bytes()

    saved = project.save_as("saved", directory=destination)

    assert saved == destination / "saved.pscp"
    assert original.read_bytes() == original_bytes
    restored = Project.load(saved)
    assert_dataset_equal(restored.spectrum, project.spectrum)


@pytest.mark.parametrize("explicit_directory", [False, True])
def test_save_as_failure_preserves_identity_and_target(tmp_path, explicit_directory):
    ds = NDDataset(np.arange(3.0), name="save_as_source")
    ds.filename = tmp_path / "initial.scp"
    target = tmp_path / "broken_save_as.scp"
    original_filename = ds.filename
    original_name = ds.name

    with patch.object(
        type(ds), "dump", side_effect=RuntimeError("forced dump failure")
    ):
        with pytest.raises(RuntimeError, match="forced dump failure"):
            ds.save_as(
                target.name if explicit_directory else target,
                directory=tmp_path if explicit_directory else None,
                confirm=False,
            )

    assert not target.exists()
    assert ds.filename == original_filename
    assert ds.name == original_name


def test_save_failure_preserves_identity_and_target(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ds = NDDataset(np.arange(3.0), name="save_source.raw")
    ds.filename = tmp_path / "initial.scp"
    target = tmp_path / "save_source.scp"
    original_filename = ds.filename
    original_name = ds.name

    with patch.object(
        type(ds), "dump", side_effect=RuntimeError("forced dump failure")
    ):
        with pytest.raises(RuntimeError, match="forced dump failure"):
            ds.save(confirm=False)

    assert not target.exists()
    assert ds.filename == original_filename
    assert ds.name == original_name


def test_native_save_surfaces_success_preserves_identity_semantics(
    tmp_path, monkeypatch
):
    save_as_ds = NDDataset(np.arange(3.0), name="save_as_source")
    save_as_target = tmp_path / "saved_as.scp"

    save_as_filename = save_as_ds.save_as(save_as_target, confirm=False)

    assert save_as_filename == save_as_target
    assert save_as_target.exists()
    assert save_as_ds.filename == save_as_target
    assert save_as_ds.name == "saved_as"

    monkeypatch.chdir(tmp_path)
    save_ds = NDDataset(np.arange(3.0), name="save_source.raw")

    save_filename = save_ds.save(confirm=False)

    assert save_filename.name == "save_source.scp"
    assert save_filename.exists()
    assert save_ds.filename == save_filename
    assert save_ds.name == "save_source"

    dump_ds = NDDataset(np.arange(3.0), name="dump_source")
    dump_target = tmp_path / "dumped.scp"

    dump_filename = dump_ds.dump(dump_target)

    assert dump_filename == dump_target
    assert dump_target.exists()
    assert dump_ds.filename == dump_target
    assert dump_ds.name == "dumped"


def test_filename_none_copy_and_deepcopy_preserve_explicit_none():
    ds = NDDataset([1.0, 2.0, 3.0], name="filename_none")
    ds.filename = None

    shallow = ds.copy()
    deep = copy.deepcopy(ds)

    assert ds.filename is None
    assert shallow.filename is None
    assert deep.filename is None


def test_filename_none_not_serialized_as_extra_schema_field(tmp_path):
    ds = NDDataset([1.0, 2.0, 3.0], name="schema_filename_none")
    ds.filename = None
    filename = ds.save_as(tmp_path / "schema_filename_none", confirm=False)

    with zipfile.ZipFile(filename, "r") as zipf:
        member = zipf.namelist()[0]
        js = json.loads(zipf.read(member).decode("utf-8"))

    assert "_filename_explicit_none" not in js
    assert "filename_explicit_none" not in js

    loaded = NDDataset.load(filename)
    assert loaded.filename == filename


def test_ndio_roundtrip_preserves_selected_non_first_default(tmp_path):
    ds = NDDataset([0.0, 1.0, 2.0])
    ds.x = CoordSet(Coord([10.0, 20.0, 30.0]), Coord([100.0, 200.0, 300.0]))
    ds.x.select(2)
    selected_data = ds.x.data.copy()
    filename = ds.save_as(tmp_path / "multicoord_default", confirm=False)

    loaded = NDDataset.load(filename)

    assert loaded.x.default == loaded.x["_2"]
    assert_array_equal(loaded.x.default.data, selected_data)
    assert_array_equal(loaded.x.data, selected_data)


def test_ndio_roundtrip_preserves_reference_lookup(tmp_path):
    c = Coord([100.0, 200.0, 300.0], name="x")
    ds = NDDataset([1.0, 2.0, 3.0], coordset=CoordSet(x=c, y="x"))
    filename = ds.save_as(tmp_path / "reference_coords", confirm=False)

    loaded = NDDataset.load(filename)

    assert loaded.coordset.references == ds.coordset.references
    assert loaded.coordset["y"] == "x"
    assert_array_equal(loaded.y.data, loaded.x.data)
    assert_array_equal(loaded.x.data, [100.0, 200.0, 300.0])


def test_ndio_load_without_default_field_keeps_legacy_behavior(tmp_path):
    ds = NDDataset([0.0, 1.0, 2.0])
    ds.x = CoordSet(Coord([10.0, 20.0, 30.0]), Coord([100.0, 200.0, 300.0]))
    ds.x.select(2)
    legacy_default_data = ds.x["_1"].data.copy()
    filename = ds.save_as(tmp_path / "legacy_default", confirm=False)

    with zipfile.ZipFile(filename, "r") as zipf:
        member = zipf.namelist()[0]
        js = json.loads(zipf.read(member).decode("utf-8"))

    js["coordset"]["coords"][0].pop("default_index", None)

    with zipfile.ZipFile(filename, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        zipf.writestr(member, json.dumps(js, indent=2))

    loaded = NDDataset.load(filename)

    assert loaded.x.default == loaded.x["_1"]
    assert_array_equal(loaded.x.data, legacy_default_data)


def test_ndio_load_ignores_legacy_roi_fields(tmp_path):
    ds = NDDataset([0.0, 1.0, 2.0], coordset=[Coord([10.0, 20.0, 30.0], title="x")])
    filename = ds.save_as(tmp_path / "legacy_roi", confirm=False)

    with zipfile.ZipFile(filename, "r") as zipf:
        member = zipf.namelist()[0]
        js = json.loads(zipf.read(member).decode("utf-8"))

    js["roi"] = [0.0, 1.0]
    js["coordset"]["coords"][0]["roi"] = [10.0, 20.0]

    with zipfile.ZipFile(filename, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        zipf.writestr(member, json.dumps(js, indent=2))

    loaded = NDDataset.load(filename)

    assert not hasattr(loaded, "roi")
    assert not hasattr(loaded.x, "roi")


def test_ndio_load_ignores_legacy_modeldata_field(tmp_path):
    ds = NDDataset([0.0, 1.0, 2.0])
    filename = ds.save_as(tmp_path / "legacy_modeldata", confirm=False)

    with zipfile.ZipFile(filename, "r") as zipf:
        member = zipf.namelist()[0]
        js = json.loads(zipf.read(member).decode("utf-8"))

    js["modeldata"] = [42.0, 42.0, 42.0]

    with zipfile.ZipFile(filename, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        zipf.writestr(member, json.dumps(js, indent=2))

    loaded = NDDataset.load(filename)


def test_ndio_load_requires_explicit_opt_in_for_legacy_scp(tmp_path, monkeypatch):
    ds = NDDataset([0.0, 1.0, 2.0], name="legacy_dataset")
    filename = ds.save_as(tmp_path / "legacy_dataset", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)

    def fail_pickle_loads(*args, **kwargs):
        raise AssertionError("pickle.loads must not run in safe mode")

    with monkeypatch.context() as m:
        m.setattr("spectrochempy.utils.jsonutils.pickle.loads", fail_pickle_loads)

        with pytest.raises(
            SpectroChemPyError,
            match="trusted legacy loading",
        ):
            NDDataset.load(filename)

    loaded = NDDataset.load(filename, allow_unsafe_legacy=True)
    assert_dataset_equal(loaded, ds)


def test_ndio_load_content_requires_explicit_opt_in(tmp_path):
    ds = NDDataset([0.0, 1.0, 2.0], name="legacy_content")
    filename = ds.save_as(tmp_path / "legacy_content", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)
    content = filename.read_bytes()

    with pytest.raises(
        SpectroChemPyError,
        match="allow_unsafe_legacy=True",
    ):
        NDDataset.load("legacy_content.scp", content=content)

    loaded = NDDataset.load(
        "legacy_content.scp",
        content=content,
        allow_unsafe_legacy=True,
    )
    assert_dataset_equal(loaded, ds)


@pytest.mark.parametrize("loader_name", ["load", "read"])
def test_native_load_aliases_require_explicit_opt_in(tmp_path, loader_name):
    ds = NDDataset([0.0, 1.0, 2.0], name="legacy_alias")
    filename = ds.save_as(tmp_path / "legacy_alias", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)
    loader = getattr(scp, loader_name)

    with pytest.raises(
        SpectroChemPyError,
        match="trusted legacy loading",
    ):
        loader(filename)

    loaded = loader(filename, allow_unsafe_legacy=True)
    assert_dataset_equal(loaded, ds)

    assert not hasattr(loaded, "modeldata")


def test_ndio_safe_roundtrip_uses_versioned_payload(tmp_path):
    ds = NDDataset(np.array([1.0, 2.0, 3.0]), name="safe_dataset")
    filename = ds.save_as(tmp_path / "safe_dataset", confirm=False)

    with zipfile.ZipFile(filename, "r") as zipf:
        member = zipf.namelist()[0]
        js = json.loads(zipf.read(member).decode("utf-8"))

    assert js["__format__"] == "scp"
    assert js["__version__"] == 3
    assert js["data"]["encoding"] == "raw-base64"

    loaded = NDDataset.load(filename)
    assert_dataset_equal(loaded, ds)


@pytest.mark.parametrize(
    "history_entries",
    [
        pytest.param([], id="empty"),
        pytest.param(_make_exact_history_entries()[:1], id="single"),
        pytest.param(_make_exact_history_entries(), id="multiple"),
    ],
)
def test_ndio_loads_roundtrip_preserves_exact_history_without_zip(history_entries):
    ds = _make_history_dataset()
    ds._history = list(history_entries)

    rebuilt = NDDataset.loads(json_loads(ds.dumps()))

    _assert_preserved_dataset_roundtrip(rebuilt, ds)


def test_ndio_loads_preserves_structure_that_rendered_text_cannot_reconstruct():
    ds = _make_history_dataset()
    ds._append_history_entry(
        date=datetime(2024, 1, 2, 3, 4, 5, tzinfo=UTC),
        operation="import",
        parameters={"reader": "demo"},
        message="ENTRY_A imported",
    )
    serialized_history = list(ds.history)

    rebuilt = NDDataset.loads(json_loads(ds.dumps()))
    setter_target = NDDataset()
    setter_target.history = serialized_history

    _assert_exact_history(rebuilt, ds)
    assert setter_target.history == ds.history
    assert setter_target._history != ds._history


def test_ndio_dump_load_preserves_exact_history_across_repeated_cycles(tmp_path):
    source = _make_history_dataset(name="history_cycles")
    source._history = _make_exact_history_entries()
    current = source

    for cycle in range(3):
        filename = current.save_as(tmp_path / f"history_cycle_{cycle}", confirm=False)
        current = NDDataset.load(filename)
        _assert_preserved_dataset_roundtrip(current, source)


def test_ndio_save_load_allows_normal_history_append_after_restore(
    tmp_path, monkeypatch
):
    source = _make_history_dataset(name="history_append")
    source._history = _make_exact_history_entries()[:2]
    restored = NDDataset.load(
        source.save_as(tmp_path / "history_append", confirm=False)
    )

    appended_at = datetime(2024, 1, 2, 4, 0, 0, tzinfo=UTC)
    monkeypatch.setattr(
        "spectrochempy.core.dataset.nddataset.utcnow", lambda: appended_at
    )
    restored.history = "ENTRY_C appended after load"

    reloaded = NDDataset.load(
        restored.save_as(tmp_path / "history_append_again", confirm=False)
    )

    assert reloaded._history[:2] == source._history
    assert reloaded._history[2] == {
        "date": appended_at,
        "operation": None,
        "parameters": {},
        "message": "ENTRY_C appended after load",
    }
    assert reloaded.history[-1].endswith("> ENTRY_C appended after load")


def test_native_public_scp_surfaces_preserve_exact_history(tmp_path):
    function_ds = _make_history_dataset(name="function_surface")
    function_ds._history = _make_exact_history_entries()
    function_filename = scp.write(
        function_ds,
        tmp_path / "function_surface.scp",
        overwrite=True,
    )
    function_loaded = scp.load(function_filename)
    _assert_preserved_dataset_roundtrip(function_loaded, function_ds)

    method_ds = _make_history_dataset(name="method_surface")
    method_ds._history = _make_exact_history_entries()
    method_filename = method_ds.write(tmp_path / "method_surface.scp", overwrite=True)
    method_loaded = scp.read(method_filename)
    _assert_preserved_dataset_roundtrip(method_loaded, method_ds)


def test_ndio_load_without_history_field_keeps_dataset_loadable(tmp_path):
    ds = _make_history_dataset(name="missing_history")
    ds._history = _make_exact_history_entries()
    filename = ds.save_as(tmp_path / "missing_history", confirm=False)

    with zipfile.ZipFile(filename, "r") as zipf:
        member = zipf.namelist()[0]
        js = json.loads(zipf.read(member).decode("utf-8"))

    js.pop("history", None)

    with zipfile.ZipFile(filename, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        zipf.writestr(member, json.dumps(js, indent=2))

    loaded = NDDataset.load(filename)

    assert loaded.history == []
    assert_array_equal(loaded.data, ds.data)
    assert_array_equal(loaded.mask, ds.mask)
    assert loaded.meta["nested"] == ds.meta["nested"]


# ---------------------------------------------------------------------------
# Legacy migration tests
# ---------------------------------------------------------------------------


def test_migrate_legacy_file_requires_trust_acknowledgement(tmp_path):
    from spectrochempy.utils.persistence import migrate_legacy_file

    ds = NDDataset(np.array([1.0, 2.0, 3.0]), name="migrate_trust")
    filename = ds.save_as(tmp_path / "migrate_trust", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)

    with pytest.raises(SpectroChemPyError, match="allow_unsafe_legacy=True"):
        migrate_legacy_file(filename)

    with pytest.warns(UserWarning, match="trusted sources"):
        migrated = migrate_legacy_file(filename, allow_unsafe_legacy=True)

    loaded = NDDataset.load(migrated)
    assert_dataset_equal(loaded, ds)


def test_migrate_legacy_file_converts_to_safe_format(tmp_path):
    from spectrochempy.utils.persistence import migrate_legacy_file

    ds = NDDataset(np.array([1.0, 2.0, 3.0]), name="migrate_basic")
    filename = ds.save_as(tmp_path / "migrate_basic", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)

    with pytest.warns(UserWarning):
        migrated = migrate_legacy_file(filename, allow_unsafe_legacy=True, verbose=True)

    loaded = NDDataset.load(migrated)
    assert_dataset_equal(loaded, ds)

    with zipfile.ZipFile(migrated, "r") as zipf:
        member = zipf.namelist()[0]
        js = json.loads(zipf.read(member).decode("utf-8"))
    assert js["data"]["encoding"] == "raw-base64"
    assert js["__format__"] == "scp"
    assert js["__version__"] == 3


def test_migrate_legacy_file_safe_load_after_migration(tmp_path, monkeypatch):
    from spectrochempy.utils.persistence import migrate_legacy_file

    ds = NDDataset(np.array([1.0, 2.0, 3.0]), name="migrate_nopickle")
    filename = ds.save_as(tmp_path / "migrate_nopickle", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)

    with pytest.warns(UserWarning):
        migrated = migrate_legacy_file(filename, allow_unsafe_legacy=True)

    def fail_pickle_loads(*args, **kwargs):
        raise AssertionError("pickle.loads must not run during safe default load")

    with monkeypatch.context() as m:
        m.setattr("spectrochempy.utils.jsonutils.pickle.loads", fail_pickle_loads)
        loaded = NDDataset.load(migrated)

    assert_array_equal(loaded.data, ds.data)


def test_migrate_legacy_file_preserves_coords(tmp_path):
    from spectrochempy.utils.persistence import migrate_legacy_file

    x = Coord(np.linspace(4000, 400, 100), title="wavenumber")
    ds = NDDataset(
        np.random.default_rng(42).random((5, 100)),
        name="migrate_coords",
        coord=(Coord(np.arange(5)), x),
    )
    filename = ds.save_as(tmp_path / "migrate_coords", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)

    with pytest.warns(UserWarning):
        migrated = migrate_legacy_file(filename, allow_unsafe_legacy=True)
    loaded = NDDataset.load(migrated)

    assert_dataset_equal(loaded, ds)


def test_migrate_legacy_file_raises_for_already_safe(tmp_path):
    from spectrochempy.utils.persistence import migrate_legacy_file

    ds = NDDataset(np.array([1.0, 2.0, 3.0]), name="migrate_already_safe")
    filename = ds.save_as(tmp_path / "migrate_already_safe", confirm=False)

    with pytest.raises(SpectroChemPyError, match="already in safe format"):
        migrate_legacy_file(filename, allow_unsafe_legacy=True)


def test_migrate_legacy_file_raises_for_nonexistent_source():
    from spectrochempy.utils.persistence import migrate_legacy_file

    with pytest.raises(FileNotFoundError):
        migrate_legacy_file("/nonexistent/file.scp", allow_unsafe_legacy=True)


def test_migrate_legacy_file_raises_for_wrong_extension(tmp_path):
    from spectrochempy.utils.persistence import migrate_legacy_file

    f = tmp_path / "data.csv"
    f.write_text("a,b,c")

    with pytest.raises(ValueError, match="must have a .scp or .pscp extension"):
        migrate_legacy_file(f, allow_unsafe_legacy=True)


def test_migrate_legacy_file_raises_when_destination_exists(tmp_path):
    from spectrochempy.utils.persistence import migrate_legacy_file

    ds = NDDataset(np.array([1.0, 2.0, 3.0]), name="migrate_exists")
    filename = ds.save_as(tmp_path / "migrate_exists", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)

    dest = tmp_path / "migrate_exists_migrated.scp"
    dest.write_text("existing content")

    with pytest.raises(FileExistsError):
        migrate_legacy_file(filename, allow_unsafe_legacy=True)

    with pytest.warns(UserWarning):
        migrated = migrate_legacy_file(
            filename, destination=dest, allow_unsafe_legacy=True, overwrite=True
        )
    loaded = NDDataset.load(migrated)
    assert_array_equal(loaded.data, ds.data)


def test_migrate_legacy_file_raises_for_source_equals_destination(tmp_path):
    from spectrochempy.utils.persistence import migrate_legacy_file

    ds = NDDataset(np.array([1.0, 2.0, 3.0]), name="migrate_same")
    filename = ds.save_as(tmp_path / "migrate_same", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)

    with pytest.raises(ValueError, match="resolve to the same path"):
        migrate_legacy_file(filename, destination=filename, allow_unsafe_legacy=True)

    assert filename.exists()


def test_migrate_legacy_file_default_destination(tmp_path):
    from spectrochempy.utils.persistence import migrate_legacy_file

    ds = NDDataset(np.array([1.0, 2.0, 3.0]), name="migrate_default_dest")
    filename = ds.save_as(tmp_path / "migrate_default_dest", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)

    with pytest.warns(UserWarning):
        migrated = migrate_legacy_file(filename, allow_unsafe_legacy=True)

    assert migrated == tmp_path / "migrate_default_dest_migrated.scp"
    loaded = NDDataset.load(migrated)
    assert_dataset_equal(loaded, ds)


def test_migrate_legacy_file_preserves_existing_destination_on_failure(
    tmp_path, monkeypatch
):
    from spectrochempy.utils.persistence import migrate_legacy_file

    ds = NDDataset(np.array([1.0, 2.0, 3.0]), name="migrate_cleanup")
    filename = ds.save_as(tmp_path / "migrate_cleanup", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)

    dest = tmp_path / "migrate_cleanup_migrated.scp"
    dest.write_text("original content that must be preserved")

    def fail_dump(self, f, **kwargs):
        raise RuntimeError("dump failed")

    with monkeypatch.context() as m:
        m.setattr(NDDataset, "dump", fail_dump)
        with pytest.raises(RuntimeError, match="dump failed"):
            migrate_legacy_file(
                filename,
                destination=dest,
                allow_unsafe_legacy=True,
                overwrite=True,
            )

    # Original destination must survive the failure.
    assert dest.exists()
    assert dest.read_text() == "original content that must be preserved"


def test_migrate_legacy_file_pscp_roundtrip(tmp_path):
    from spectrochempy.utils.persistence import migrate_legacy_file

    ds1 = NDDataset(np.array([1.0, 2.0, 3.0]), name="pscp_child1")
    ds2 = NDDataset(np.array([4.0, 5.0, 6.0]), name="pscp_child2")
    proj = Project(name="migrate_pscp_project")
    proj.add_dataset(ds1)
    proj.add_dataset(ds2)

    filename = proj.save_as(tmp_path / "migrate_pscp_project", confirm=False)
    _rewrite_project_dataset_payload_as_legacy_pickle(filename)

    with pytest.warns(UserWarning):
        migrated = migrate_legacy_file(filename, allow_unsafe_legacy=True)

    loaded = Project.load(migrated)
    assert len(loaded.datasets) == 2
    assert_array_equal(loaded["pscp_child1"].data, ds1.data)
    assert_array_equal(loaded["pscp_child2"].data, ds2.data)

    with zipfile.ZipFile(migrated, "r") as zipf:
        member = zipf.namelist()[0]
        js = json.loads(zipf.read(member).decode("utf-8"))
    assert js["__format__"] == "pscp"
    assert js["__version__"] == 3


def test_migrate_legacy_file_atomic_replaces_existing(tmp_path):
    from spectrochempy.utils.persistence import migrate_legacy_file

    ds = NDDataset(np.array([1.0, 2.0, 3.0]), name="migrate_atomic")
    filename = ds.save_as(tmp_path / "migrate_atomic", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)

    dest = tmp_path / "migrate_atomic_migrated.scp"
    dest.write_text("old content")

    with pytest.warns(UserWarning):
        migrated = migrate_legacy_file(
            filename, destination=dest, allow_unsafe_legacy=True, overwrite=True
        )

    loaded = NDDataset.load(migrated)
    assert_dataset_equal(loaded, ds)


def test_migrate_legacy_file_rejects_cross_suffix(tmp_path):
    from spectrochempy.utils.persistence import migrate_legacy_file

    ds = NDDataset(np.array([1.0, 2.0, 3.0]), name="migrate_cross")
    filename = ds.save_as(tmp_path / "migrate_cross", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)

    with pytest.raises(ValueError, match="does not match source suffix"):
        migrate_legacy_file(
            filename, destination=tmp_path / "wrong.pscp", allow_unsafe_legacy=True
        )


def test_migrate_legacy_file_rejects_destination_without_suffix(tmp_path):
    from spectrochempy.utils.persistence import migrate_legacy_file

    ds = NDDataset(np.array([1.0, 2.0, 3.0]), name="migrate_nosuffix")
    filename = ds.save_as(tmp_path / "migrate_nosuffix", confirm=False)
    _rewrite_dataset_data_payload_as_legacy_pickle(filename)

    with pytest.raises(ValueError, match="must have a .scp or .pscp extension"):
        migrate_legacy_file(
            filename, destination=tmp_path / "output", allow_unsafe_legacy=True
        )


def test_native_roundtrip_preserves_aware_acquisition_date(tmp_path):
    acquisition_date = datetime(
        2024,
        1,
        2,
        3,
        4,
        5,
        tzinfo=timezone(timedelta(hours=2)),
    )
    dataset = NDDataset([1.0, 2.0, 3.0], name="aware_acquisition")
    dataset.acquisition_date = acquisition_date
    dataset._modified = datetime(2024, 1, 3, tzinfo=timezone.utc)
    source_data = dataset.data.copy()
    source_public_date = dataset.acquisition_date
    source_created = dataset._created
    source_modified = dataset._modified

    filename = dataset.dump(tmp_path / "aware_acquisition.scp")
    restored = NDDataset.load(filename)

    assert restored._acquisition_date == acquisition_date
    assert restored._acquisition_date.tzinfo == acquisition_date.tzinfo
    assert restored.acquisition_date == source_public_date
    assert dataset._created == source_created
    assert dataset._modified == source_modified
    assert restored._modified == source_modified
    assert_array_equal(restored.data, source_data)
    assert_array_equal(dataset.data, source_data)
    assert dataset._acquisition_date == acquisition_date


def test_native_load_accepts_dataset_without_acquisition_date(tmp_path):
    dataset = NDDataset([1.0, 2.0, 3.0], name="legacy_without_acquisition")
    filename = dataset.dump(tmp_path / "legacy_without_acquisition.scp")

    with zipfile.ZipFile(filename, "r") as zipf:
        member = zipf.namelist()[0]
        document = json.loads(zipf.read(member).decode("utf-8"))

    document.pop("acquisition_date", None)
    with zipfile.ZipFile(filename, "w", compression=zipfile.ZIP_DEFLATED) as zipf:
        zipf.writestr(member, json.dumps(document, indent=2))

    restored = NDDataset.load(filename)

    assert restored._acquisition_date is None
    assert restored.acquisition_date is None


@pytest.mark.parametrize("offset", [0, 120, -330])
def test_native_roundtrip_preserves_created_instant_and_offset(tmp_path, offset):
    created = datetime(
        2024, 7, 2, 3, 4, 5, 678901, tzinfo=timezone(timedelta(minutes=offset))
    )
    dataset = NDDataset([1.0, 2.0, 3.0], name="created_timestamp")
    dataset._created = created
    dataset[1] = scp.MASKED
    filename = dataset.write(tmp_path / "created_timestamp.scp")
    source_modified = dataset._modified
    source_history = copy.deepcopy(dataset._history)
    with zipfile.ZipFile(filename) as archive:
        document = json.loads(archive.read(archive.namelist()[0]))
    assert document["created"]["isoformat"] == created.isoformat()

    restored = scp.read(filename)
    assert restored._created == created
    assert restored._created.utcoffset() == created.utcoffset()
    assert restored.created == dataset.created
    assert restored._modified == source_modified
    assert restored._history == source_history
    assert_array_equal(restored.data, dataset.data)
    assert_array_equal(restored.mask, dataset.mask)
    assert dataset._created == created
    assert dataset._modified == source_modified


@pytest.mark.parametrize("local_timezone", [None, "UTC0", "EST5", "JST-9"])
@pytest.mark.parametrize("project", [False, True])
@pytest.mark.parametrize("suffix", ["", "UTC", "+00:00"])
def test_native_created_legacy_utc_is_independent_of_host_timezone(
    tmp_path, monkeypatch, local_timezone, project, suffix
):
    if local_timezone is not None and not hasattr(time, "tzset"):
        pytest.skip("Requires POSIX TZ control")
    created = datetime(2024, 1, 2, 3, 4, 5, 678901, tzinfo=UTC)
    dataset = NDDataset([1.0, 2.0, 3.0], name="legacy_created")
    dataset._created = created
    container = Project(dataset) if project else dataset
    extension = ".pscp" if project else ".scp"
    filename = container.dump(tmp_path / ("legacy_created" + extension))
    with zipfile.ZipFile(filename) as archive:
        member = archive.namelist()[0]
        document = json.loads(archive.read(member))
    target = document["datasets"][0] if project else document
    target["created"]["isoformat"] = "2024-01-02T03:04:05.678901" + suffix
    with zipfile.ZipFile(filename, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, json.dumps(document))

    try:
        with monkeypatch.context() as patch:
            if local_timezone is not None:
                patch.setenv("TZ", local_timezone)
                time.tzset()
            restored = (
                Project.load(filename).datasets[0] if project else scp.read(filename)
            )
            assert restored._created == created
            assert restored._created.tzinfo == UTC
            restored._timezone = timezone(timedelta(hours=2))
            assert datetime.fromisoformat(restored.created) == created.replace(
                microsecond=0
            )
    finally:
        if hasattr(time, "tzset"):
            time.tzset()


if __name__ == "__main__":
    pytest.main([__file__])

# EOF


@pytest.mark.parametrize("imaginary", [0.0, 1.0, np.nan])
def test_load_rc3_complex_coordinate(tmp_path, imaginary):
    # Recreate the complex128 axis payload written by rc3, using the native codec.
    path = tmp_path / "rc3.scp"
    signal = np.array([2 + 1j, 5 - 3j])
    NDDataset(signal, coordset=[Coord([1.0, 3.0], title="time", units="s")]).dump(path)
    with zipfile.ZipFile(path) as archive:
        (member,) = archive.namelist()
        payload = json.loads(archive.read(member))
    axis = np.array([1.0, 3.0], dtype=np.complex128)
    axis.imag = [0.0, imaginary]
    data = payload["coordset"]["coords"][0]["data"]
    data.update(dtype=axis.dtype.str, base64=base64.b64encode(axis.tobytes()).decode())
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member, json.dumps(payload))
    if imaginary != 0:
        with pytest.raises(TypeError, match=r"coordinate 'x'.*1\.5\.0rc3"):
            NDDataset.load(path)
    else:
        restored = NDDataset.load(path)
        np.testing.assert_array_equal(restored.data, signal)
        assert not np.iscomplexobj(restored.x.data)
        np.testing.assert_array_equal(restored.x.data, axis.real)
        assert restored.x.title == "time"
        assert restored.x.units == scp.ur.s
