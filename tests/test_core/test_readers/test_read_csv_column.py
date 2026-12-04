"""Named numeric column selection from mixed CSV tables."""

import numpy as np
import pytest

import spectrochempy as scp


@pytest.mark.parametrize("reader", [scp.read_csv, scp.csv.read, scp.read])
def test_named_column_mixed_table_to_pressure_coord(reader):
    content = (
        b"index,spectrum_title,acquisition_time_utc,pressure_torr,role,note\n"
        b'0,reference,2016-10-18T13:42:21Z,0,vacuum,"reference, no CO"\n'
        b"1,dose,2016-10-18T13:49:35Z,0.002,CO dose,\n"
        b"2,dose,2016-10-18T13:54:06Z,0.000123456789,CO dose,\n"
    )
    ds = reader({"pressures.csv": content}, column="pressure_torr", units="torr")
    assert ds.shape == (1, 3)
    assert ds.title == "pressure_torr"
    assert ds.units == scp.ur.torr
    assert "pressure_torr" in str(ds.history)
    np.testing.assert_array_equal(ds.x.data, [0, 1, 2])
    np.testing.assert_array_equal(ds.data, [[0, 0.002, 0.000123456789]])
    pressure = ds.to_coord(title="pressure", units="torr")
    assert pressure.title == "pressure"
    assert pressure.units == scp.ur.torr
    np.testing.assert_array_equal(pressure.data, [0, 0.002, 0.000123456789])


@pytest.mark.parametrize(
    "content, column, expected",
    [
        (b"pressure,note\n0.1,ok\n", "pressure", [0.1]),
        (b"# comment\n\n note ; pressure \nx;0.2\ny;0.1\n", "pressure", [0.2, 0.1]),
        (b"note\tpressure\nx\t0.2\ny\t0.1\n", "pressure", [0.2, 0.1]),
        (b"note, pressure \nx,0.2\ny,0.1\n", " pressure ", [0.2, 0.1]),
    ],
)
def test_named_column_delimiters_order_and_single_row(content, column, expected):
    ds = scp.read_csv({"table.csv": content}, column=column, title="pressure")
    np.testing.assert_array_equal(ds.data, [expected])
    assert ds.title == "pressure"


@pytest.mark.parametrize(
    "content, column, message",
    [
        (b"pressure,note\n0.1,x\n", "missing", "not found"),
        (b"pressure, pressure \n0.1,0.2\n", "pressure", "ambiguous"),
        (b"0,1\n2,3\n", "pressure", "requires a non-numeric header"),
        (b"\n", "pressure", "requires a non-numeric header"),
        (b"pressure,note\n", "pressure", "non-empty rectangular"),
        (b"pressure,note\n0.1\n", "pressure", "non-empty rectangular"),
        (b"pressure,note\n0.1,x,extra\n", "pressure", "non-empty rectangular"),
        (b"pressure,note\n,x\n", "pressure", "could not convert"),
        (b"pressure,note\ninvalid,x\n", "pressure", "could not convert"),
    ],
)
def test_named_column_rejects_missing_ambiguous_or_invalid_data(
    content, column, message
):
    with pytest.raises(ValueError, match=message):
        scp.read_csv({"table.csv": content}, column=column)


@pytest.mark.parametrize("column", [0, ["pressure"], "", " "])
def test_named_column_requires_name(column):
    with pytest.raises(ValueError, match="non-empty string"):
        scp.read_csv({"table.csv": b"pressure,note\n0.1,x\n"}, column=column)


@pytest.mark.parametrize("options", [{"layout": "columns"}, {"origin": "omnic"}])
def test_named_column_rejects_other_layout_or_origin(options):
    with pytest.raises(ValueError, match="requires layout='xy' and no origin"):
        scp.read_csv(
            {"table.csv": b"pressure,note\n0.1,x\n"}, column="pressure", **options
        )


def test_named_column_does_not_inherit_discarded_coordinate_metadata(tmp_path):
    path = tmp_path / "table.csv"
    path.write_text("time / s,pressure / torr\n1,0.2\n2,0.1\n")
    ds = scp.read_csv(path, column="pressure / torr", units="torr")
    assert ds.x.units is None
    assert ds.units == scp.ur.torr
    np.testing.assert_array_equal(ds.x.data, [0, 1])


def test_named_column_multiple_files():
    ds = scp.read_csv(
        {"a.csv": b"note,p\nx,0.2\n", "b.csv": b"p,note\n0.3,y\n"},
        column="p",
        merge=True,
        sortbydate=False,
    )
    np.testing.assert_array_equal(ds.data, [[0.2], [0.3]])


@pytest.mark.parametrize(
    "content",
    [
        b"note;pressure\n;0.1\nx;0.2\n",
        b"note,pressure\n# reference,0.1\nx,0.2\n",
        b"note,pressure\n; reference,0.1\nx,0.2\n",
        b'pressure,note\n0.1,"a;b;c"\n0.2,"d;e;f"\n',
        b'pressure,note\n0.1,"a\tb\tc"\n0.2,"d\te\tf"\n',
        b'pressure,note\n0.1,"first line\n# continuation"\n0.2,other\n',
        b"# source\n; comment\n\nnote;pressure\nx;0,1\ny;0,2\n",
        b";pressure\nx;0.1\ny;0.2\n",
    ],
)
def test_named_column_preserves_rows_and_ignores_text_separators(content):
    ds = scp.read_csv({"table.csv": content}, column="pressure", csv_delimiter=",")
    np.testing.assert_array_equal(ds.data, [[0.1, 0.2]])
