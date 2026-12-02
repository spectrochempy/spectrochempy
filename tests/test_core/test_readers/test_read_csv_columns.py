"""Opt-in reading of numeric CSV series sharing one coordinate."""

import warnings

import numpy as np
import pytest

import spectrochempy as scp


@pytest.mark.parametrize("reader", [scp.read_csv, scp.csv.read, scp.read])
def test_columns_public_readers_preserve_series_order_and_labels(reader):
    content = b"time,reactor cell,gas cell\n2,1,10\n1,2,20\n0,3,30\n"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds = reader({"signals.csv": content}, layout="columns", units="V")
    assert ds.shape == (2, 3)
    np.testing.assert_array_equal(ds.x.data, [2, 1, 0])
    np.testing.assert_array_equal(ds.y.data, [0, 1])
    np.testing.assert_array_equal(ds.y.labels, ["reactor cell", "gas cell"])
    np.testing.assert_array_equal(ds.data, [[1, 2, 3], [10, 20, 30]])
    assert ds.units == scp.ur.V


@pytest.mark.parametrize(
    "content, expected",
    [
        (b"0,1,10\n1,2,20\n", [[1, 2], [10, 20]]),
        (b"0,1,10\n", [[1], [10]]),
        (b"time,signal\n0,1\n1,2\n", [[1, 2]]),
    ],
)
def test_columns_without_header_or_with_single_row_or_series(content, expected):
    ds = scp.read_csv({"signals.csv": content}, layout="columns")
    np.testing.assert_array_equal(ds.data, expected)
    assert ds.shape == np.asarray(expected).shape


@pytest.mark.parametrize(
    "content",
    [
        b"# synthetic\n; exported\n\n0;1,5;2.5\n1;3,5;4.5\n",
        b"0\t1.5\t2.5\n1\t3.5\t4.5\n",
    ],
)
def test_columns_keep_existing_delimiter_and_comment_rules(content):
    ds = scp.read_csv({"signals.csv": content}, layout="columns")
    np.testing.assert_array_equal(ds.data, [[1.5, 3.5], [2.5, 4.5]])


def test_columns_does_not_round_nonuniform_coordinate():
    points = [0.0, 0.16666666666666666, 0.3333333333333333, 0.500000000123]
    content = "\n".join(f"{t!r},1,2" for t in points).encode()
    ds = scp.read_csv({"signals.csv": content}, layout="columns")
    np.testing.assert_array_equal(ds.x.data, points)
    np.testing.assert_array_equal(ds.copy().x.data, points)
    np.testing.assert_array_equal(ds.coordset.copy().x.data, points)
    merged = scp.read_csv(
        {"a.csv": content, "b.csv": content}, layout="columns", merge=True
    )
    np.testing.assert_array_equal(merged.x.data, points)
    assert merged.shape == (4, len(points))


def test_columns_without_header_has_index_coordinate():
    ds = scp.read_csv({"signals.csv": b"0,1,2\n1,3,4\n"}, layout="columns")
    np.testing.assert_array_equal(ds.y.data, [0, 1])
    assert ds.y.labels is None


def test_columns_two_column_writer_metadata_remains_supported():
    ds = scp.read_csv(
        {"signals.csv": b"elapsed time / s,signal / V\n0,1\n1,2\n"},
        layout="columns",
    )
    assert ds.x.title == "elapsed time"
    assert ds.x.units == scp.ur.s
    assert ds.title == "signal"
    assert ds.units == scp.ur.V
    np.testing.assert_array_equal(ds.data, [[1, 2]])


@pytest.mark.parametrize(
    "content, message",
    [
        (b"\n", "requires an x column and data"),
        (b"time,a,b\n", "requires an x column and data"),
        (b"1\n2\n", "requires an x column and data"),
        (b"0,1,2\n1,3\n", "rectangular"),
        (b"time,a\n0,1,2\n", "rectangular"),
        (b"time,a,b\n0,1,bad\n", "could not convert"),
    ],
)
def test_columns_rejects_unsupported_tables(content, message):
    with pytest.raises(ValueError, match=message):
        scp.read_csv({"signals.csv": content}, layout="columns")


@pytest.mark.parametrize("layout", ["rows", "long", "invalid", None])
def test_unknown_layout_is_rejected(layout):
    with pytest.raises(ValueError, match="layout must be"):
        scp.read_csv({"signals.csv": b"0,1\n1,2\n"}, layout=layout)


@pytest.mark.parametrize("origin", ["omnic", "tga"])
def test_columns_rejects_origin_specific_metadata(origin):
    with pytest.raises(ValueError, match="omit origin"):
        scp.read_csv(
            {"signals.csv": b"0,1,2\n1,3,4\n"}, layout="columns", origin=origin
        )


def test_explicit_xy_keeps_first_series_and_warning():
    with pytest.warns(UserWarning, match="1 additional data column"):
        ds = scp.read_csv({"signals.csv": b"0,1,2\n1,3,4\n"}, layout="xy")
    assert ds.shape == (1, 2)
    np.testing.assert_array_equal(ds.data, [[1, 3]])


def test_columns_multiple_files_keep_all_series_when_merged(tmp_path):
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text("time,a,b\n0,1,2\n1,3,4\n")
    b.write_text("time,c,d\n0,5,6\n1,7,8\n")
    separate = scp.read_csv(a, b, layout="columns", merge=False)
    assert len(separate) == 2
    assert all(ds.shape == (2, 2) for ds in separate)
    merged = scp.read_csv(a, b, layout="columns", merge=True, sortbydate=False)
    assert merged.shape == (4, 2)
    np.testing.assert_array_equal(merged.y.labels, ["a", "b", "c", "d"])
    np.testing.assert_array_equal(merged.data, [[1, 3], [2, 4], [5, 7], [6, 8]])
