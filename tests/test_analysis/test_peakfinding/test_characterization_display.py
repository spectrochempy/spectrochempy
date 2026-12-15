"""Native characterization previews preserve numerical result records."""

from copy import deepcopy

import pytest

import spectrochempy as scp


def characterize():
    dataset = scp.NDDataset(
        [0, 2.123456789, 0],
        units="V",
        coordset=[scp.Coord([3, 2, 0], units="Hz")],
    )
    dataset.history = "Acquisition"
    return dataset.characterize_peaks_1d([1])


def test_1d_native_display_keeps_precision_rows_and_history():
    result = characterize()
    rows = result.rows
    original = deepcopy(rows)
    history = result.history_entries
    html = result._repr_html_()
    assert "Peak characterization — 1 peak" in html
    for heading in ("Position (Hz)", "Height (V)", "FWHM (Hz)"):
        assert heading in html
    assert "Width availability" not in html
    assert "2.12346" in html
    assert result.rows is rows
    assert result.rows == original
    assert result.rows[0]["sample_height"].magnitude == 2.123456789
    assert result.history_entries == history
    assert "_history" not in repr(result)
    assert "Acquisition" not in repr(result)
    assert "Position (Hz)" in repr(result)


@pytest.mark.parametrize(
    ("data", "mask", "code", "label"),
    [
        ([4, 6, 5], False, "boundary", "Half-height crossing outside data"),
        (
            [0, 6, 0],
            [False, False, True],
            "invalid_sample",
            "Masked or non-finite data",
        ),
        ([-2, -1, -2], False, "nonpositive_height", "Height not above baseline"),
    ],
)
def test_unavailable_widths_are_readable_but_codes_unchanged(data, mask, code, label):
    result = scp.NDDataset(data, mask=mask).characterize_peaks_1d([1], use_coord=False)
    assert label in result._repr_html_()
    assert "Width availability" in result._repr_html_()
    assert label in result.rows[0]._repr_html_()
    assert result.rows[0]["width_status"] == code
    assert result.rows[0]["fwhm"] is None


def test_invalid_width_beyond_preview_keeps_availability_column():
    row = characterize().rows[0]
    result = scp.PeakCharacterizationResult(
        (*[row] * 10, {**row, "fwhm": None, "width_status": "boundary"}), (), ()
    )
    html = result._repr_html_()
    assert "Width availability" in html
    assert "Showing 10 of 11 peaks" in html
    assert html.count("<tr>") == 11


def test_empty_result_has_native_table():
    result = scp.NDDataset([0, 1, 0]).characterize_peaks_1d([], use_coord=False)
    assert "0 peaks" in result._repr_html_()
    assert "FWHM" in result._repr_html_()
    assert result.rows == ()


def test_unknown_status_is_escaped_without_changing_python():
    row = {**characterize().rows[0], "fwhm": None, "width_status": "<future_reason>"}
    result = scp.PeakCharacterizationResult((row,), (), ())
    html = result._repr_html_()
    assert "&lt;future reason&gt;" in html
    assert "<future_reason>" not in html
    assert result.rows[0] is row


def test_2d_groups_units_and_per_axis_availability():
    dataset = scp.NDDataset(
        [[0, 0, 0, 0, 0], [0, 6, 4, 7, 0], [0, 0, 0, 0, 0]],
        units="V",
        coordset=[
            scp.Coord([0, 1, 2], units="s"),
            scp.Coord([0, 2, 4, 6, 8], units="Hz"),
        ],
    )
    peaks = dataset.find_peaks(dims=("y", "x"), height=5, as_result=True)
    result = dataset.characterize_peaks_2d(peaks, threshold=3, radii={"y": 1, "x": 4})
    original = deepcopy((result.rows, result.groups, result.history_entries))
    html = result._repr_html_()
    assert "Group" in html
    assert "Shared region" in html
    assert "y width availability" in html
    assert "x width availability" in html
    selected_html = result.rows[0]._repr_html_()
    assert "1 peak" in selected_html and "Shared region" in selected_html
    assert "Group" in selected_html and "Region" in selected_html
    assert (result.rows, result.groups, result.history_entries) == original


def test_2d_available_widths_use_axis_units():
    dataset = scp.NDDataset(
        [[0, 0, 0], [0, 6, 0], [0, 0, 0]],
        units="V",
        coordset=[scp.Coord([0, 1, 2], units="s"), scp.Coord([0, 2, 4], units="Hz")],
    )
    peaks = dataset.find_peaks(dims=("y", "x"), height=5, as_result=True)
    result = dataset.characterize_peaks_2d(peaks, threshold=3, radii={"y": 1, "x": 2})
    html = result._repr_html_()
    assert "y FWHM (s)" in result.rows[0]._repr_html_()
    assert "x FWHM (Hz)" in result.rows[0]._repr_html_()
    assert "y FWHM (s)" in html
    assert "x FWHM (Hz)" in html
    assert "width availability" not in html


def test_ipython_selects_native_html():
    formatter = pytest.importorskip("IPython.core.formatters").DisplayFormatter()
    bundle, _ = formatter.format(characterize())
    assert "<table>" in bundle["text/html"]
    assert "Peak characterization" in bundle["text/plain"]


def test_empty_2d_result_keeps_axis_schema():
    dataset = scp.NDDataset(
        [[0, 0, 0], [0, 6, 0], [0, 0, 0]],
        coordset=[scp.Coord([0, 1, 2]), scp.Coord([0, 2, 4])],
    )
    peaks = dataset.find_peaks(dims=("y", "x"), height=20, as_result=True)
    result = dataset.characterize_peaks_2d(peaks, threshold=3, radii={"y": 1, "x": 2})
    html = result._repr_html_()
    assert "0 peaks" in html
    assert "x FWHM" in html
    assert "y FWHM" in html
    assert "Position" not in html


def test_selected_row_is_a_dictionary_with_native_html_and_exact_records():
    from pickle import dumps
    from pickle import loads

    row = characterize().rows[0]
    plain = deepcopy(dict(row))
    formatter = pytest.importorskip("IPython.core.formatters").DisplayFormatter()
    bundle, _ = formatter.format(row)
    assert isinstance(row, dict)
    assert "Peak characterization — 1 peak" in bundle["text/html"]
    assert "Position (Hz)" in bundle["text/html"]
    assert "FWHM (Hz)" in bundle["text/html"]
    assert repr(row) == repr(plain)
    assert dict(row) == plain
    assert row["sample_height"].magnitude == 2.123456789
    for restored in (deepcopy(row), loads(dumps(row))):
        assert restored == row
        assert restored._repr_html_() == row._repr_html_()
    row["width_status"] = "<future_reason>"
    html = row._repr_html_()
    assert "&lt;future reason&gt;" in html
    assert row["width_status"] == "<future_reason>"
