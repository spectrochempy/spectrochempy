"""SPG assembly respects native member identities, not just shared units."""

import io
import struct
import zipfile
from datetime import UTC
from datetime import datetime
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.utils.objects import ScpObjectList
from tests.test_core.test_readers._omnic_synthetic import (
    synthetic_spa_with_optical_velocity,
)
from tests.test_core.test_readers._omnic_synthetic import synthetic_spg_members


@pytest.mark.parametrize(
    "codes, field, message",
    [
        ([16, 11], "ycode", "signal quantities"),
        ([15, 31], "ycode", "signal quantities"),
        ([1, 32], "xcode", "spectral axis"),
    ],
)
def test_spg_rejects_known_member_conflicts_even_when_units_match(
    codes, field, message
):
    content = synthetic_spg_members([{field: value} for value in codes])
    with pytest.raises(ValueError, match=message):
        scp.read_spg({"mixed.spg": content}, sortbydate=False)


@pytest.mark.parametrize("merge", [None, False, True])
@pytest.mark.parametrize(
    "codes, field, message",
    [
        ([16, 11], "ycode", "signal quantities"),
        ([15, 31], "ycode", "signal quantities"),
        ([1, 32], "xcode", "spectral axis"),
    ],
)
def test_spg_split_keeps_native_identity_through_outer_assembly(
    merge, codes, field, message
):
    members = [
        {field: value, "data": [index + 10, index + 20]}
        for index, value in enumerate(codes)
    ]
    options = {} if merge is None else {"merge": merge}
    content = synthetic_spg_members(members)
    if merge is False:
        result = scp.read_spg(
            {"mixed.spg": content}, allow_inconsistent_x=True, **options
        )
    else:
        with pytest.warns(UserWarning, match=message):
            result = scp.read_spg(
                {"mixed.spg": content}, allow_inconsistent_x=True, **options
            )
    assert isinstance(result, ScpObjectList)
    assert len(result) == 2
    actual = sorted(tuple(ds.data[0]) for ds in result)
    assert actual == [(10, 20), (11, 21)]
    for member in members:
        reference = scp.read_spg({"one.spg": synthetic_spg_members([member])})
        selected = next(
            ds for ds in result if tuple(ds.data[0]) == tuple(member["data"])
        )
        assert selected.title == reference.title
        assert selected.units == reference.units
        assert selected.x.title == reference.x.title
        assert selected.x.units == reference.x.units
    assert all("_import_measurement_identity" not in ds.__dict__ for ds in result)


@pytest.mark.parametrize("field, value", [("ycode", 17), ("ycode", 16), ("xcode", 32)])
@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize(
    "options", [{}, {"allow_inconsistent_x": True, "merge": False}]
)
def test_spg_compatible_native_members_still_assemble_and_sort(
    field, value, count, options
):
    members = [
        {field: value, "data": [1, 2], "timestamp": 4_000_000_020, "label": "Raman"},
        {field: value, "data": [3, 4], "timestamp": 4_000_000_010, "label": "infrared"},
        {field: value, "data": [5, 6], "timestamp": 4_000_000_030, "label": "other"},
    ][:count]
    ds = scp.read_spg({"same.spg": synthetic_spg_members(members)}, **options)
    assert isinstance(ds, scp.NDDataset)
    ordered = sorted(members, key=lambda member: member["timestamp"])
    np.testing.assert_array_equal(ds.data, [member["data"] for member in ordered])
    assert ds.y.labels[:, 1].tolist() == [member["label"] for member in ordered]
    np.testing.assert_array_equal(
        ds.y.data, [label[0].timestamp() for label in ds.y.labels]
    )
    assert "_import_measurement_identity" not in ds.__dict__


def test_spg_unrecognized_codes_do_not_establish_a_conflict():
    members = [{"ycode": 254, "xcode": 254}, {"ycode": 255, "xcode": 255}]
    ds = scp.read_spg({"unknown.spg": synthetic_spg_members(members)}, sortbydate=False)
    assert isinstance(ds, scp.NDDataset)
    assert ds.shape == (2, 2)
    assert ds.title == "intensity"
    assert ds.x.title == "xaxis"


@pytest.mark.parametrize(
    "changed",
    [
        {"firstx": 3900},
        {"data": [3, 4, 5]},
        {"xcode": 3},
        {"ycode": 20},
    ],
)
def test_spg_existing_grid_and_unit_rejections_keep_the_split_escape_hatch(changed):
    second = {"data": [3, 4], **changed}
    content = synthetic_spg_members([{}, second])
    with pytest.raises(ValueError, match="Inconsistent data set"):
        scp.read_spg({"geometry.spg": content})
    result = scp.read_spg(
        {"geometry.spg": content}, allow_inconsistent_x=True, merge=False
    )
    assert len(result) == 2
    expected = synthetic_spg_members([second])
    reference = scp.read_spg({"reference.spg": expected})
    selected = next(
        ds
        for ds in result
        if ds.data.shape[1] == reference.shape[1]
        and tuple(ds.data[0]) == tuple(reference.data[0])
    )
    np.testing.assert_array_equal(selected.x.data, reference.x.data)
    assert selected.x.units == reference.x.units
    assert selected.units == reference.units


@pytest.mark.parametrize("route", ["files", "directory", "zip"])
def test_spg_known_constraints_survive_unknown_members_and_nested_imports(
    tmp_path, route
):
    first = synthetic_spg_members([{"ycode": 0}, {"ycode": 26}])
    second = synthetic_spg_members([{"ycode": 31}])
    if route == "zip":
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("first.spg", first)
            archive.writestr("second.spg", second)
        source = {"nested.zip": buffer.getvalue()}
    else:
        (tmp_path / "first.spg").write_bytes(first)
        (tmp_path / "second.spg").write_bytes(second)
        source = (
            tmp_path
            if route == "directory"
            else [tmp_path / "first.spg", tmp_path / "second.spg"]
        )
    with pytest.warns(UserWarning, match="signal quantities"):
        result = scp.read(source, merge=True)
    assert len(result) == 2
    assert sorted(ds.shape for ds in result) == [(1, 2), (2, 2)]
    assert all("_import_measurement_identity" not in ds.__dict__ for ds in result)


@pytest.mark.parametrize("ycode", [16, 17])
def test_spg_native_signal_identity_agrees_with_named_spa_units(ycode):
    source = {
        "member.spg": synthetic_spg_members([{"ycode": ycode, "data": [20, 30]}]),
        "other.spa": synthetic_spa_with_optical_velocity(
            8.8617, timestamp=4_000_000_000
        ),
    }
    if ycode == 16:
        with pytest.warns(UserWarning, match="signal quantities"):
            result = scp.read(source, merge=True)
        assert len(result) == 2
        transmittance = next(ds for ds in result if ds.units == scp.ur.Unit("percent"))
        np.testing.assert_array_equal(transmittance.data, [[20, 30]])
    else:
        result = scp.read(source, merge=True)
        assert isinstance(result, scp.NDDataset)
        assert result.shape == (2, 2)


@pytest.mark.parametrize("sortbydate", [False, True])
def test_two_member_fixture_keeps_native_labels_timestamps_and_payloads_paired(
    sortbydate,
):
    path = Path(__file__).parent / "ressources" / "omnic" / "wodger.spg"
    content = path.read_bytes()
    count = struct.unpack_from("<H", content, 294)[0]
    records = [
        struct.unpack_from("<BBII", content, 304 + 16 * index) for index in range(count)
    ]
    captions = [position for key, _, position, _ in records if key == 107]
    payloads = [(position, length) for key, _, position, length in records if key == 3]
    epoch = datetime(1899, 12, 31, tzinfo=UTC)
    expected = []
    for caption, (payload, length) in zip(captions, payloads, strict=True):
        raw_time = struct.unpack_from("<I", content, caption + 256)[0]
        label = content[caption : caption + 256].split(b"\x00", 1)[0].decode("latin-1")
        row = struct.unpack_from(f"<{length // 4}f", content, payload)
        expected.append((epoch + timedelta(seconds=raw_time), label, row))
    if sortbydate:
        expected.sort(key=lambda member: member[0])
    ds = scp.read_spg(path, sortbydate=sortbydate)
    assert ds.shape[0] == len(expected) == 2
    for index, (stamp, label, row) in enumerate(expected):
        assert ds.y.labels[index, 0] == stamp
        assert ds.y.labels[index, 1] == label
        assert ds.y.data[index] == stamp.timestamp()
        np.testing.assert_array_equal(ds.data[index], row)


@pytest.mark.parametrize("reader", [scp.read, scp.read_zip])
@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize("merge", [None, False, True])
@pytest.mark.parametrize(
    "field, codes, message",
    [
        ("ycode", [16, 11, 16], "signal quantities"),
        ("xcode", [1, 32, 1], "spectral axis"),
    ],
)
def test_zip_forwards_spg_member_separation_without_overriding_merge(
    reader, depth, merge, field, codes, message
):
    content = synthetic_spg_members([{field: code} for code in codes])
    filename = "mixed.spg"
    for _ in range(depth):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(filename, content)
        content = buffer.getvalue()
        filename = "inner.zip"
    source = {"outer.zip": content}
    options = {"allow_inconsistent_x": True}
    if merge is not None:
        options["merge"] = merge
    if merge is False:
        result = reader(source, **options)
    else:
        with pytest.warns(UserWarning, match=message):
            result = reader(source, **options)
    assert isinstance(result, ScpObjectList)
    assert sorted(ds.shape[0] for ds in result) == (
        [1, 1, 1] if merge is False else [1, 2]
    )
    actual = sorted(tuple(row) for ds in result for row in ds.data)
    assert actual == [(1, 1.5), (2, 2.5), (3, 3.5)]
    assert all("_import_measurement_identity" not in ds.__dict__ for ds in result)


@pytest.mark.parametrize("options", [{}, {"allow_inconsistent_x": False}])
def test_zip_keeps_strict_spg_rejection_without_opt_in(options):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(
            "mixed.spg", synthetic_spg_members([{"ycode": 16}, {"ycode": 11}])
        )
    with pytest.warns(UserWarning, match="Skipped"), pytest.raises(
        ValueError, match="signal quantities"
    ):
        scp.read({"strict.zip": buffer.getvalue()}, **options)


@pytest.mark.parametrize("sortbydate", [None, False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_spg_sort_option_reaches_every_separated_group(sortbydate, nested):
    members = [
        {
            "ycode": code,
            "timestamp": 4_000_000_040 - index * 10,
            "label": f"source {index}",
            "data": [index + 1, np.nan],
        }
        for index, code in enumerate([15, 31, 15, 31])
    ]
    content = synthetic_spg_members(members)
    filename = "mixed.spg"
    if nested:
        for _ in range(2):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr(filename, content)
            content = buffer.getvalue()
            filename = "inner.zip"
    options = {} if sortbydate is None else {"sortbydate": sortbydate}
    with pytest.warns(UserWarning, match="signal quantities"):
        result = scp.read(
            {filename: content}, allow_inconsistent_x=True, merge=True, **options
        )
    assert isinstance(result, ScpObjectList)
    assert len(result) == 2
    for title, indices in [("single beam", [0, 2]), ("Raman intensity", [1, 3])]:
        if sortbydate is not False:
            indices = list(reversed(indices))
        group = next(dataset for dataset in result if dataset.title == title)
        np.testing.assert_array_equal(
            group.data, [members[index]["data"] for index in indices]
        )
        assert not np.any(group.mask)
        assert group.y.labels[:, 1].tolist() == [f"source {i}" for i in indices]
        assert group.y.data.tolist() == [
            label[0].timestamp() for label in group.y.labels
        ]
        assert "_import_measurement_identity" not in group.__dict__


def _absorbance_and_single_beam_spg():
    # Two absorbance members with slightly different collection times and a
    # single-beam background, as in an OMNIC adsorption series.
    return synthetic_spg_members(
        [
            {"data": [1, 2], "timestamp": 4_000_000_020, "collection_length": 15846},
            {"data": [3, 4], "timestamp": 4_000_000_010, "collection_length": 15851},
            {
                "ycode": 11,
                "data": [5, 6],
                "timestamp": 4_000_000_000,
                "collection_length": 15852,
            },
        ]
    )


def test_spg_split_members_keep_their_header_metadata(tmp_path):
    path = tmp_path / "series.spg"
    path.write_bytes(_absorbance_and_single_beam_spg())
    result = scp.read_spg(path, allow_inconsistent_x=True, merge=False)
    assert len(result) == 3
    lengths = sorted(ds.meta.collection_length.m for ds in result)
    np.testing.assert_allclose(lengths, [158.46, 158.51, 158.52])
    for ds in result:
        assert ds.meta.laser_frequency == 15798 * scp.ur("cm^-1")
        assert ds.meta.collection_length.units == scp.ur.s
        np.testing.assert_allclose(ds.meta.optical_velocity, 8.8617, rtol=1e-6)


@pytest.mark.parametrize("merge", [None, True])
def test_spg_split_group_from_one_file_keeps_file_provenance(tmp_path, merge):
    path = tmp_path / "series.spg"
    path.write_bytes(_absorbance_and_single_beam_spg())
    options = {} if merge is None else {"merge": merge}
    with pytest.warns(UserWarning, match="signal quantities"):
        result = scp.read_spg(path, allow_inconsistent_x=True, **options)
    assert len(result) == 2
    merged = next(ds for ds in result if ds.shape == (2, 2))
    single = next(ds for ds in result if ds.shape == (1, 2))

    np.testing.assert_array_equal(merged.data, [[3, 4], [1, 2]])
    assert merged.name == "series"
    assert merged.filename == path
    assert merged.description.startswith("Omnic title:")
    assert merged.meta.laser_frequency == 15798 * scp.ur("cm^-1")
    # The collection time differs between members: the last member is kept,
    # as for a consistent group.
    np.testing.assert_allclose(merged.meta.collection_length.m, 158.51)
    np.testing.assert_allclose(merged.meta.optical_velocity, 8.8617, rtol=1e-6)
    members = scp.read_spg(path, allow_inconsistent_x=True, merge=False)
    absorbance_dates = [
        ds._acquisition_date for ds in members if ds.data[0, 0] in (1, 3)
    ]
    assert merged._acquisition_date == min(absorbance_dates)
    assert merged.history_entries[0]["message"] == (
        "Merged 2 imported datasets from series.spg"
    )
    assert single.filename == path
    assert all("_import_single_source" not in ds.__dict__ for ds in result)


def test_spg_split_members_keep_their_own_experiment_info(tmp_path):
    path = tmp_path / "titles.spg"
    path.write_bytes(
        synthetic_spg_members(
            [
                {"data": [1, 2], "experiment_title": "first experiment"},
                {"data": [3, 4], "experiment_title": "second experiment"},
                {"ycode": 11, "data": [5, 6]},
            ]
        )
    )
    result = scp.read_spg(path, allow_inconsistent_x=True, merge=False)
    titles = {tuple(ds.data[0]): ds.meta.get("omnic_experiment_title") for ds in result}
    assert titles == {
        (1, 2): "first experiment",
        (3, 4): "second experiment",
        (5, 6): None,
    }


@pytest.mark.parametrize("description", ["", "user description"])
def test_spg_split_group_keeps_a_shared_description(tmp_path, description):
    path = tmp_path / "series.spg"
    path.write_bytes(_absorbance_and_single_beam_spg())
    with pytest.warns(UserWarning, match="signal quantities"):
        result = scp.read_spg(path, allow_inconsistent_x=True, description=description)
    assert {ds.description for ds in result} == {description}


def test_spg_split_group_keeps_an_explicit_empty_description_with_distinct_titles(
    tmp_path,
):
    path = tmp_path / "titles.spg"
    path.write_bytes(
        synthetic_spg_members(
            [
                {"data": [1, 2], "timestamp": 4_000_000_010, "experiment_title": "A"},
                {"data": [3, 4], "timestamp": 4_000_000_020, "experiment_title": "B"},
                {"ycode": 11, "data": [5, 6], "timestamp": 4_000_000_000},
            ]
        )
    )
    with pytest.warns(UserWarning, match="signal quantities"):
        result = scp.read_spg(path, allow_inconsistent_x=True, description="")
    merged = next(ds for ds in result if ds.shape == (2, 2))
    assert merged.description == ""
    assert merged.name == "titles"
    members = scp.read_spg(path, allow_inconsistent_x=True, merge=False, description="")
    assert {ds.description for ds in members} == {""}
    assert {ds.meta.get("omnic_experiment_title") for ds in members} == {
        "A",
        "B",
        None,
    }


def test_same_base_name_in_zip_is_not_taken_as_one_file():
    content = synthetic_spg_members([{"data": [1, 2]}])
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a/x.spg", content)
        archive.writestr("b/x.spg", content)
    ds = scp.read_zip({"pair.zip": buffer.getvalue()}, merge=True)
    assert isinstance(ds, scp.NDDataset)
    assert ds.shape == (2, 2)
    assert ds.filename is None
    assert ds.name != "x"


def test_merge_of_several_files_still_has_no_single_filename(tmp_path):
    for name, timestamp in [
        ("first.spg", 4_000_000_000),
        ("second.spg", 4_000_000_010),
    ]:
        (tmp_path / name).write_bytes(
            synthetic_spg_members([{"data": [1, 2], "timestamp": timestamp}])
        )
    ds = scp.read_spg([tmp_path / "first.spg", tmp_path / "second.spg"])
    assert isinstance(ds, scp.NDDataset)
    assert ds.shape == (2, 2)
    assert ds.filename is None
    assert not ds.name.startswith(("first", "second"))
