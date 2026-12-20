"""Native write options preserve source objects and refuse racing creations."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from importlib import import_module
from threading import Barrier
from zoneinfo import ZoneInfo

import numpy as np
import pytest

import spectrochempy as scp


def dataset(tmp_path):
    ds = scp.NDDataset(
        [1.0, 2.0, 3.0],
        name="source",
        units="V",
        coordset=[scp.Coord([0.0, 1.0, 2.0], units="s")],
        mask=[False, True, False],
    )
    ds.filename = tmp_path / "initial.scp"
    ds.history = "Known source"
    ds.meta["experiment"] = {"label": "original"}
    return ds


@pytest.mark.parametrize("method", ["function", "method", "csv"])
@pytest.mark.parametrize("copy", [False, True])
def test_copy_option_preserves_source_and_native_roundtrip(tmp_path, method, copy):
    ds = dataset(tmp_path)
    before = ds.dumps(encoding="base64")
    target = tmp_path / ("written.csv" if method == "csv" else "written.scp")
    if method == "function":
        path = scp.write(ds, target, copy=copy)
    elif method == "method":
        path = ds.write(target, copy=copy)
    else:
        path = ds.write_csv(target, copy=copy)
    assert path == target and target.is_file()
    if copy:
        assert ds.dumps(encoding="base64") == before
    if method != "csv":
        restored = scp.load(path)
        np.testing.assert_array_equal(restored.data, ds.data)
        np.testing.assert_array_equal(restored.mask, ds.mask)
        np.testing.assert_array_equal(restored.x.data, ds.x.data)
        assert restored.units == ds.units
        assert restored.history_entries == ds.history_entries
        assert restored.meta["experiment"] == ds.meta["experiment"]
        if not copy:
            assert ds.name == "written" and ds.filename == target


@pytest.mark.parametrize("named", [False, True])
def test_copy_omitted_filename_keeps_original_name(tmp_path, monkeypatch, named):
    monkeypatch.chdir(tmp_path)
    ds = dataset(tmp_path) if named else scp.NDDataset([1.0, 2.0, 3.0])
    before = ds.dumps(encoding="base64")
    name = ds.name
    path = scp.write(ds, copy=True)
    assert path.resolve() == tmp_path / (name + ".scp")
    assert ds.dumps(encoding="base64") == before
    with pytest.raises(FileExistsError):
        scp.write(ds, copy=True)
    assert ds.dumps(encoding="base64") == before


@pytest.mark.parametrize("copy", [False, True])
def test_write_failure_preserves_original_and_copy_is_consumed(
    tmp_path, monkeypatch, copy
):
    ds = dataset(tmp_path)
    before = ds.dumps(encoding="base64")
    seen = []

    def failure(self, path, **kwargs):
        seen.append((self, deepcopy(kwargs)))
        if copy:
            self.name = "changed copy"
            self.data[0] = 100
            self.meta["experiment"]["label"] = "changed"
        raise OSError("write failed")

    monkeypatch.setattr(scp.NDDataset, "dump", failure)
    with pytest.raises(OSError, match="write failed"):
        scp.write(ds, tmp_path / "broken.scp", copy=copy)
    assert (seen[0][0] is not ds) == copy
    assert "copy" not in seen[0][1]
    assert ds.dumps(encoding="base64") == before


@pytest.mark.parametrize("copy", [None, "False", 1])
def test_invalid_copy_is_rejected(tmp_path, copy):
    with pytest.raises(TypeError, match="copy must be a bool"):
        scp.write(dataset(tmp_path), tmp_path / "out.scp", copy=copy)


def native_object(tmp_path, kind):
    ds = dataset(tmp_path)
    if kind == "dataset":
        return ds, ".scp"
    project = scp.Project(name="source")
    project.add_dataset(ds)
    project.filename = tmp_path / "initial.pscp"
    return project, ".pscp"


def save(obj, method, target, **kwargs):
    if method == "save":
        return obj.save(confirm=False, **kwargs)
    if method == "write":
        return scp.write(obj, target, **kwargs)
    return getattr(obj, method)(target, **kwargs)


@pytest.mark.parametrize(
    "kind,method",
    [
        (kind, method)
        for kind in ("dataset", "project")
        for method in ("save", "save_as", "dump")
    ]
    + [("dataset", "write")],
)
def test_native_overwrite_first_second_and_default(tmp_path, monkeypatch, kind, method):
    monkeypatch.chdir(tmp_path)
    obj, suffix = native_object(tmp_path, kind)
    target = tmp_path / ("source" + suffix)
    obj.filename = target
    path = save(obj, method, target, overwrite=False)
    assert path.resolve() == target
    restored = scp.load(path)
    assert restored._implements() == obj._implements()
    original_bytes = path.read_bytes()
    identity = (obj.name, obj.filename)
    with pytest.raises(FileExistsError):
        save(obj, method, target, overwrite=False)
    assert path.read_bytes() == original_bytes
    assert (obj.name, obj.filename) == identity
    if method == "write":
        with pytest.raises(FileExistsError):
            save(obj, method, target)
    else:
        assert save(obj, method, target).resolve() == target
    assert save(obj, method, target, overwrite=True).resolve() == target


@pytest.mark.parametrize(
    "method,options",
    [("save_as", {"overwrite": False}), ("write", {"overwrite": False}), ("write", {})],
)
def test_competing_file_created_after_preflight_is_preserved(
    tmp_path, monkeypatch, method, options
):
    obj = dataset(tmp_path)
    target = tmp_path / "competing.scp"
    before = obj.dumps(encoding="base64")
    name = (
        "spectrochempy.core.writers.exporter"
        if method == "write"
        else "spectrochempy.core.dataset.arraymixins.ndio"
    )
    module = import_module(name)
    original = module.check_filename_to_save
    sentinel = b"created by another writer"

    def check(*args, **kwargs):
        path = original(*args, **kwargs)
        path.write_bytes(sentinel)
        return path

    monkeypatch.setattr(module, "check_filename_to_save", check)
    with pytest.raises(FileExistsError):
        save(obj, method, target, **options)
    assert target.read_bytes() == sentinel
    assert obj.dumps(encoding="base64") == before


def test_two_actual_native_writers_have_only_one_winner(tmp_path, monkeypatch):
    module = import_module("spectrochempy.core.dataset.arraymixins.ndio")
    factory = module.zipfile_factory
    barrier = Barrier(2)

    def synchronized(*args, **kwargs):
        barrier.wait(timeout=10)
        return factory(*args, **kwargs)

    monkeypatch.setattr(module, "zipfile_factory", synchronized)
    target = tmp_path / "contended.scp"
    sources = [dataset(tmp_path), dataset(tmp_path)]
    sources[1].data = [4.0, 5.0, 6.0]

    def write(source):
        try:
            scp.write(source, target, overwrite=False, copy=True)
        except FileExistsError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(write, sources))
    assert sorted(results) == [False, True]
    np.testing.assert_array_equal(
        scp.load(target).data, sources[results.index(True)].data
    )


def test_dump_staging_removed_on_compression_failure(tmp_path, monkeypatch):
    import tempfile
    import zipfile

    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(staging))
    obj = dataset(tmp_path)
    before = obj.dumps(encoding="base64")

    def fail(*args, **kwargs):
        raise OSError("compression failed")

    monkeypatch.setattr(zipfile.ZipFile, "write", fail)
    with pytest.raises(OSError, match="compression failed"):
        obj.dump(tmp_path / "partial.scp", overwrite=False)
    assert not list(staging.iterdir())
    assert obj.dumps(encoding="base64") == before


@pytest.mark.parametrize(
    "tz",
    [
        None,
        UTC,
        timezone(timedelta(hours=5, minutes=30)),
        timezone(timedelta(hours=-3, minutes=-30)),
        ZoneInfo("Europe/Paris"),
        ZoneInfo("America/New_York"),
    ],
)
def test_native_roundtrip_datetime_labels_preserves_offset(tmp_path, tz):
    values = [datetime(2024, month, 2, 3, 4, 5, 678901, tzinfo=tz) for month in (1, 7)]
    ds = scp.NDDataset([1.0, 2.0], coordset=[scp.Coord([0.0, 1.0], labels=values)])

    path = ds.write(tmp_path / "datetime-labels.scp")
    restored = scp.load(path)

    for actual, expected in zip(restored.x.labels, values, strict=True):
        assert actual.replace(tzinfo=None) == expected.replace(tzinfo=None)
        assert actual.utcoffset() == expected.utcoffset()
