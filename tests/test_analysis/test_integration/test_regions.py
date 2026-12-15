import builtins
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pint
import pytest

import spectrochempy as scp


def _spectrum():
    return scp.NDDataset(
        [0, -1, -3, 0, 1, -1],
        coordset=[scp.Coord([0, 1, 3, 4, 5, 6], units="s")],
        units="V",
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_multiple_regions_match_single_integrals_without_mutation(reverse):
    source = _spectrum()
    if reverse:
        source = source[::-1]
    source.annotate("acquired spectrum")
    before = source.copy()
    history = deepcopy(source.history_entries)
    regions = [
        {"label": "First", "region_id": "a", "bounds": {"x": (0.5, 2)}},
        {"label": "Second", "region_id": "b", "bounds": {"x": (2, 3.5)}},
    ]
    supplied = deepcopy(regions)
    results = scp.integrate_regions(source, regions, noise_std=0.2)
    assert isinstance(results, scp.RegionIntegrationResults)
    assert len(results) == 2
    assert results[-1] is results.results[-1]
    expected_cells = ["-1.88 ± 0.23", "-3.62 ± 0.23"]
    for result, region, combined in zip(results, regions, expected_cells, strict=True):
        single = source.integrate_region(region["bounds"], noise_std=0.2)
        assert result == single
        assert result.value < 0
        assert f"<td>{combined}</td>" in results._repr_html_()
        assert combined in repr(results)
        assert result.unit == scp.ur.V * scp.ur.s
        assert (
            result.history_entries[-1]["parameters"]
            == single.history_entries[-1]["parameters"]
        )
    for rendered in (results._repr_html_(), repr(results)):
        assert "Region ID" not in rendered
        assert "First" in rendered and "Second" in rendered
        assert "Area (s⋅V)" in rendered
        assert "Signed area" not in rendered
        assert "Uncertainty (s⋅V)" not in rendered
        assert "Standard uncertainty" not in rendered
    assert "<td>a</td>" not in results._repr_html_()
    assert "<td>b</td>" not in results._repr_html_()
    assert [row["region_id"] for row in results.rows] == ["a", "b"]
    assert [row["region_id"] for row in results.to_dict()] == ["a", "b"]
    records = results.history_entries[-1]["parameters"]["regions"]
    assert [record["region_id"] for record in records] == ["a", "b"]
    assert source == before
    assert source.history_entries == history
    assert regions == supplied
    rows = results.to_dict()
    assert rows[0]["bounds"]["x"] == (0.5 * scp.ur.s, 2 * scp.ur.s)
    assert rows[0]["value"] == results[0].value * results[0].unit
    rows[0]["bounds"].clear()
    assert results.rows[0]["bounds"]
    entries = results.history_entries
    assert entries[-1]["operation"] == "integrate_regions"
    entries[-1]["parameters"]["regions"].clear()
    assert len(results.history_entries[-1]["parameters"]["regions"]) == 2


def test_external_units_and_optional_peak_annotation():
    registry = pint.UnitRegistry()
    results = _spectrum().integrate_regions(
        [
            {
                "bounds": {"x": (registry.Quantity(500, "ms"), 2)},
                "peak_position": registry.Quantity(1500, "ms"),
            },
            {"bounds": {"x": (2, 3)}},
        ],
        noise_std=registry.Quantity(200, "mV"),
    )
    before = results.to_dict()
    history = results.history_entries
    for rendered in (results._repr_html_(), repr(results)):
        assert "Peak position (s)" in rendered
        assert "x peak position" not in rendered
    assert results.to_dict() == before
    assert results.history_entries == history
    first, second = results.rows
    assert first["peak_position"]["x"] == 1.5 * scp.ur.s
    assert first["bounds"]["x"][0] == 0.5 * scp.ur.s
    assert first["uncertainty"].units == scp.ur.V * scp.ur.s
    assert second["peak_position"] is None
    record = results.history_entries[-1]["parameters"]["regions"][0]
    assert record["bounds"]["x"]["requested"][0]["unit"] == "millisecond"
    assert record["peak_position"]["x"]["value"] == 1500


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, None])
def test_invalid_support_is_retained_and_outside_support_is_ignored(bad_value):
    source = _spectrum()
    if bad_value is None:
        source.mask = [True, False, False, False, False, False]
    else:
        source[0] = bad_value
    results = source.integrate_regions(
        [
            {"label": "Unavailable", "bounds": {"x": (0.5, 2)}},
            {"label": "Available", "bounds": {"x": (1, 2)}},
        ],
        noise_std=1,
    )
    assert not results[0].valid
    assert results[0].value is None
    assert results[0].reason == "incomplete_support"
    assert results[0].uncertainty_status == "incomplete_support"
    assert results[1].valid
    assert len(results.rows) == 2
    for rendered in (results._repr_html_(), repr(results)):
        assert "Numerically valid" in rendered
        assert "Unavailable reason" in rendered
        assert "Missing or invalid data" in rendered
        assert "Uncertainty availability" in rendered
        assert "incomplete_support" not in rendered
    assert "<td>Yes</td>" in results._repr_html_()
    assert "<td>No</td>" in results._repr_html_()
    assert results.rows[0]["reason"] == "incomplete_support"
    assert results.to_dict()[0]["uncertainty_status"] == "incomplete_support"


def test_numeric_range_and_insufficient_background():
    source = scp.NDDataset(
        [1e308, 1e308, 0, 1, 2], coordset=[scp.Coord([0, 2, 3, 4, 5])]
    )
    results = source.integrate_regions(
        [
            {"bounds": {"x": (0, 2)}},
            {"bounds": {"x": (4, 5)}},
        ]
    )
    assert results[0].reason == "numeric_range"
    for rendered in (results._repr_html_(), repr(results)):
        assert "Outside numerical range" in rendered
        assert "numeric_range" not in rendered
    assert results.to_dict()[0]["reason"] == "numeric_range"
    assert results[1].valid
    result = _spectrum().integrate_regions(
        [{"bounds": {"x": (0, 1)}}], noise_bounds={"x": (4.1, 5.1)}
    )[0]
    assert result.valid
    assert result.uncertainty_status == "insufficient_background"
    assert result.uncertainty is None


def test_nd_bounds_positions_and_transposition():
    source = scp.NDDataset(
        [[1, 2, 3], [4, 5, 6]],
        coordset=[scp.Coord([2, 0], units="Hz"), scp.Coord([0, 1, 3], units="s")],
        units="V",
    )
    region = {
        "bounds": {"x": (0.5, 2), "y": (0.5, 1.5)},
        "peak_position": {"x": 1, "y": 1},
    }
    result = source.integrate_regions([region], noise_std=1)
    assert result[0] == source.integrate_region(region["bounds"], noise_std=1)
    assert result[0] == source.T.integrate_regions([region], noise_std=1)[0]
    assert result.rows[0]["peak_position"]["y"] == 1 * scp.ur.Hz
    assert "y bounds (Hz)" in result._repr_html_()
    assert "x bounds (s)" in result._repr_html_()
    assert "x peak position (s)" in result._repr_html_()
    assert "y peak position (Hz)" in result._repr_html_()
    assert "<td>[0.5, 1.5]</td>" in result._repr_html_()
    assert result.rows[0]["bounds"] == {
        "y": (0.5 * scp.ur.Hz, 1.5 * scp.ur.Hz),
        "x": (0.5 * scp.ur.s, 2 * scp.ur.s),
    }
    assert "Signed volume" in result._repr_html_()
    assert "<td>5.38 ± 0.82</td>" in result._repr_html_()


@pytest.mark.parametrize(
    "regions",
    [
        None,
        "x",
        {"x": (0, 1)},
        [None],
        [{}],
        [{"bounds": {"x": (0, 1)}, "typo": 1}],
        [{"bounds": {"x": (1, 0)}}],
        [{"bounds": {"x": (-1, 1)}}],
        [{"bounds": {"x": (0, 1)}, "label": 1}],
        [{"bounds": {"x": (0, 1)}, "region_id": True}],
        [{"bounds": {"x": (0, 1)}, "region_id": []}],
        [{"bounds": {"x": (0, 1)}, "peak_position": {"y": 1}}],
        [{"bounds": {"x": (0, 1)}, "peak_position": 1 * scp.ur.V}],
        [{"bounds": {"x": (0, 1)}, "peak_position": np.inf}],
        [
            {"bounds": {"x": (0, 1)}, "region_id": "same"},
            {"bounds": {"x": (1, 2)}, "region_id": "same"},
        ],
    ],
)
def test_malformed_input_raises_instead_of_returning_invalid_rows(regions):
    with pytest.raises(ValueError):
        _spectrum().integrate_regions(regions)


def test_conflicting_noise_and_empty_collection():
    with pytest.raises(ValueError, match="at most one"):
        _spectrum().integrate_regions([], noise_std=1, noise_bounds={"x": (0, 1)})
    empty = _spectrum().integrate_regions([])
    assert len(empty) == 0
    assert empty.to_dict() == []
    assert "Integration results — 0 regions" in repr(empty)
    assert "<table>" in empty._repr_html_()


def test_display_escapes_labels_preserves_units_and_limits_preview_without_pandas(
    monkeypatch,
):
    original_import = builtins.__import__

    def no_pandas(name, *args, **kwargs):
        if name.split(".")[0] == "pandas":
            raise AssertionError("Pandas must not be required")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pandas)
    results = _spectrum().integrate_regions(
        (
            {"label": "<script>alert('x')</script>", "bounds": {"x": (0.5, 2)}}
            for _ in range(12)
        ),
        noise_std=0.2,
    )
    html = results._repr_html_()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert '<th scope="col">Bounds (s)</th>' in html
    assert "<td>[0.5, 2]</td>" in html
    for rendered in (html, repr(results)):
        assert "Bounds (s)" in rendered
        assert "[0.5, 2]" in rendered
        assert "lower bound" not in rendered
        assert "upper bound" not in rendered
    assert "Area (s⋅V)" in html
    assert "<td>-1.88 ± 0.23</td>" in html
    assert "Uncertainty (s⋅V)" not in html
    assert '<th scope="col">Region</th>' in html
    assert "Region" in repr(results)
    assert "Uncertainty availability" not in html
    assert "Uncertainty availability" not in repr(results)
    assert "Region ID" not in html
    assert "Region ID" not in repr(results)
    assert "Numerically valid" not in html
    assert "Numerically valid" not in repr(results)
    assert "Unavailable reason" not in html
    assert "Unavailable reason" not in repr(results)
    assert results.to_dict()[0]["reason"] is None
    assert '<th scope="col">region_id</th>' not in html
    assert '<th scope="col">uncertainty_status</th>' not in html
    assert results.rows[0]["region_id"] == 1
    assert results.rows[0]["uncertainty_status"] == "available"
    assert "<caption>Integration results — 12 regions</caption>" in html
    assert repr(results).splitlines()[0] == "Integration results — 12 regions"
    assert "RegionIntegrationResults(" not in html
    assert "Showing 10 of 12 regions" in html
    note = "Numerical validity only; scientific interpretation not assessed."
    assert note not in html
    assert note not in repr(results)
    assert "Showing 10 of 12 regions" in repr(results)
    assert len(results.rows) == 12


def test_all_unavailable_columns_still_display_physical_units():
    source = _spectrum()
    source.mask = True
    results = source.integrate_regions([{"bounds": {"x": (0, 1)}}], noise_std=1)
    html = results._repr_html_()
    assert "Numerically valid" in html
    assert "Unavailable reason" in html
    assert "Area (s⋅V)" in html
    assert "Uncertainty (s⋅V)" not in html
    assert "±" not in html
    assert "Integration results — 1 region" in html
    assert "Integration results — 1 region" in repr(results)
    assert results.rows[0]["unit"] == scp.ur.s * scp.ur.V


def test_bounds_preserve_extended_precision_and_integer_magnitudes():
    origin = 2**53
    source = scp.NDDataset(
        [1, 2], coordset=[scp.Coord([origin, origin + 1], dtype=np.int64)]
    )
    results = source.integrate_regions([{"bounds": {"x": (origin, origin + 1)}}])
    assert '<th scope="col">Bounds</th>' in results._repr_html_()
    assert f"<td>[{origin}, {origin + 1}]</td>" in results._repr_html_()
    assert results.rows[0]["bounds"]["x"] == (origin, origin + 1)
    source = scp.NDDataset([1, 2], coordset=[scp.Coord([0, 1], units="s")])
    low = np.longdouble("0.1234567890123456789")
    result = source.integrate_regions([{"bounds": {"x": (low, 1)}}])
    assert result.rows[0]["bounds"]["x"][0].magnitude == low
    record = result.history_entries[-1]["parameters"]["regions"][0]
    assert record["bounds"]["x"]["effective"][0] == str(low)


def test_delegates_to_existing_engine(monkeypatch):
    from spectrochempy.analysis.integration import regions as module

    calls = []
    original = module.integrate_region

    def integration(dataset, bounds, **kwargs):
        calls.append((bounds, kwargs))
        return original(dataset, bounds, **kwargs)

    monkeypatch.setattr(module, "integrate_region", integration)
    requested = [{"bounds": {"x": (0, 1)}}, {"bounds": {"x": (1, 3)}}]
    result = _spectrum().integrate_regions(requested, noise_std=0)
    assert len(result) == len(calls) == 2
    assert calls == [
        (row["bounds"], {"noise_std": 0, "noise_bounds": None}) for row in requested
    ]


@pytest.mark.parametrize(
    ("noise", "code", "label"),
    [
        ({}, "not_requested", "Not requested"),
        ({"noise_std": 0}, "available", "Available"),
        (
            {"noise_bounds": {"x": (4.1, 5.1)}},
            "insufficient_background",
            "Too few valid background samples",
        ),
    ],
)
def test_display_status_labels_preserve_python_codes(noise, code, label):
    results = _spectrum().integrate_regions([{"bounds": {"x": (0, 1)}}], **noise)
    for rendered in (results._repr_html_(), repr(results)):
        if code == "not_requested":
            assert "±" not in rendered
            assert label not in rendered
            assert "Uncertainty" not in rendered
            assert "Uncertainty availability" not in rendered
        elif code == "available":
            assert "-0.5 ± 0" in rendered
            assert label not in rendered
            assert "Uncertainty" not in rendered
            assert "Uncertainty availability" not in rendered
        else:
            assert "±" not in rendered
            assert label in rendered
            assert "Uncertainty availability" in rendered
    assert f"<td>{code}</td>" not in results._repr_html_()
    assert code not in repr(results).split()
    assert "Numerically valid" not in results._repr_html_()
    assert "Numerically valid" not in repr(results)
    assert "<td>Yes</td>" not in results._repr_html_()
    assert results[0].uncertainty_status == code
    assert results.rows[0]["uncertainty"] == (
        results[0].uncertainty * results[0].unit
        if results[0].uncertainty is not None
        else None
    )
    assert results.rows[0]["uncertainty_status"] == code
    assert results.to_dict()[0]["uncertainty_status"] == code
    assert results.rows[0]["valid"] is True
    record = results.history_entries[-1]["parameters"]["regions"][0]
    assert record["uncertainty_status"] == code


@pytest.mark.parametrize("noise_std", [None, 1])
def test_status_columns_consider_regions_beyond_display_preview(noise_std):
    source = _spectrum()
    source.mask = [True, False, False, False, False, False]
    regions = [{"bounds": {"x": (1, 2)}} for _ in range(10)]
    regions.append({"bounds": {"x": (0.5, 2)}})
    results = source.integrate_regions(regions, noise_std=noise_std)
    rows = results.to_dict()
    assert all(result.valid for result in results[:10])
    assert not results[-1].valid
    assert results.rows[-1]["reason"] == "incomplete_support"
    for rendered in (results._repr_html_(), repr(results)):
        assert "Numerically valid" in rendered
        assert "Unavailable reason" in rendered
        assert "Showing 10 of 11 regions" in rendered
        if noise_std is None:
            assert "Uncertainty availability" not in rendered
        else:
            assert "Uncertainty availability" in rendered
    assert results.to_dict() == rows
    assert rows[-1]["uncertainty_status"] == (
        "not_requested" if noise_std is None else "incomplete_support"
    )


@pytest.mark.parametrize("masked", [False, True])
def test_unrequested_uncertainty_columns_hidden_without_changing_python_data(masked):
    source = _spectrum()
    source.mask = masked
    results = source.integrate_regions([{"bounds": {"x": (0, 1)}}])
    rows = results.to_dict()
    history = results.history_entries
    for rendered in (results._repr_html_(), repr(results)):
        assert "Uncertainty" not in rendered
        assert "Uncertainty availability" not in rendered
        assert "Not requested" not in rendered
        assert "±" not in rendered
        if masked:
            assert "Numerically valid" in rendered
        else:
            assert "Numerically valid" not in rendered
    assert results.to_dict() == rows
    assert results.rows == rows
    assert results.history_entries == history
    assert results[0].valid is not masked
    assert results.rows[0]["valid"] is not masked
    assert results[0].uncertainty is None
    assert rows[0]["uncertainty"] is None
    assert results[0].uncertainty_status == "not_requested"
    assert rows[0]["uncertainty_status"] == "not_requested"


@pytest.mark.parametrize(
    ("value", "uncertainty", "expected"),
    [
        (4.42, 0.0884421, "4.420 ± 0.088"),
        (-1.875, 0.23184046238739262, "-1.88 ± 0.23"),
        (1.2345, 0.0996, "1.23 ± 0.10"),
        (123.456, 9.96, "123 ± 10"),
        (1.2346, 0.00996, "1.235 ± 0.010"),
        (12345, 1234, "(1.23 ± 0.12) × 10^4"),
        (1.2345e-7, 1.234e-9, "(1.234 ± 0.012) × 10^-7"),
        (0, 0.01234, "0.000 ± 0.012"),
        (0, 1.234e-9, "(0.0 ± 1.2) × 10^-9"),
        (1.23456789, 0, "1.23457 ± 0"),
        (1.23456789, None, "1.23457"),
        (None, None, ""),
        (1e-320, 5e-324, "(1.00000 ± 0.00050) × 10^-320"),
        (1.234e308, 9.96e307, "(1.2 ± 1.0) × 10^308"),
    ],
)
def test_display_rounding_retains_full_python_precision(value, uncertainty, expected):
    results = _spectrum().integrate_regions([{"bounds": {"x": (0, 1)}}], noise_std=1)
    integral = replace(results[0], value=value, uncertainty=uncertainty)
    results = replace(results, results=(integral,))
    before = results.to_dict()
    history = results.history_entries
    assert f"<td>{expected}</td>" in results._repr_html_()
    if expected:
        assert expected in repr(results)
    assert results.to_dict() == before
    assert results.rows == before
    assert results[0].value == value
    assert results[0].uncertainty == uncertainty
    assert results.history_entries == history


def test_default_region_name_does_not_expose_internal_identifier():
    identifier = "internal-7a8c43e0"
    results = _spectrum().integrate_regions(
        [{"region_id": identifier, "bounds": {"x": (0, 1)}}]
    )
    before = results.to_dict()
    for rendered in (results._repr_html_(), repr(results)):
        assert "Region 1" in rendered
        assert identifier not in rendered
    assert results.to_dict() == before
    assert results.rows[0]["label"] == "Region 1"
    assert results.rows[0]["region_id"] == identifier
    record = results.history_entries[-1]["parameters"]["regions"][0]
    assert record["region_id"] == identifier
    assert record["label"] == "Region 1"


@pytest.mark.parametrize("count", [0, 1, 2, 10])
def test_head_keeps_rich_display_and_detached_python_data(count):
    results = _spectrum().integrate_regions(
        [
            {"label": "First", "region_id": "a", "bounds": {"x": (0.5, 2)}},
            {"label": "Second", "region_id": "b", "bounds": {"x": (2, 3.5)}},
        ],
        noise_std=0.2,
    )
    before = results.to_dict()
    history = results.history_entries
    selected = results.head(count)
    assert isinstance(selected, scp.RegionIntegrationResults)
    assert selected.results == results.results[:count]
    assert selected.rows == before[:count]
    assert selected.history_entries == history
    assert len(selected) == min(count, 2)
    assert f"Integration results — {len(selected)}" in selected._repr_html_()
    if count:
        assert selected[0] is results[0]
        assert "<td>-1.88 ± 0.23</td>" in selected._repr_html_()
        rows = selected.rows
        rows[0]["bounds"].clear()
        assert selected.rows[0]["bounds"]
    if count == 1:
        assert "First" in selected._repr_html_()
        assert "Second" not in selected._repr_html_()
    selected_history = selected.history_entries
    selected_history[-1]["parameters"]["regions"].clear()
    assert selected.history_entries == history
    assert results.to_dict() == before
    assert results.history_entries == history


def test_select_name_keeps_rich_display_and_original_python_data():
    results = _spectrum().integrate_regions(
        [
            {"label": "First", "region_id": "a", "bounds": {"x": (0.5, 2)}},
            {"label": "Second", "region_id": "b", "bounds": {"x": (2, 3.5)}},
        ],
        noise_std=0.2,
    )
    before = results.to_dict()
    history = results.history_entries
    selected = results.select("Second")
    assert isinstance(selected, scp.RegionIntegrationResults)
    assert len(selected) == 1
    assert selected[0] is results[1]
    assert selected.rows == before[1:]
    assert selected.history_entries == history
    for rendered in (selected._repr_html_(), repr(selected)):
        assert "Second" in rendered
        assert "First" not in rendered
        assert "-3.62 ± 0.23" in rendered
    rows = selected.rows
    rows[0]["bounds"].clear()
    selected_history = selected.history_entries
    selected_history[-1]["parameters"]["regions"].clear()
    assert selected.rows == before[1:]
    assert selected.history_entries == history
    assert results.to_dict() == before
    assert results.history_entries == history


def test_select_duplicate_names_retains_identifiers_and_invalid_integrals():
    source = _spectrum()
    source.mask = [True, False, False, False, False, False]
    results = source.integrate_regions(
        [
            {"label": "Same", "region_id": "a", "bounds": {"x": (0.5, 2)}},
            {"label": "Other", "region_id": "b", "bounds": {"x": (1, 2)}},
            {"label": "Same", "region_id": "c", "bounds": {"x": (2, 3.5)}},
        ]
    )
    selected = results.select("Same")
    assert selected.results == (results[0], results[2])
    assert [row["region_id"] for row in selected.rows] == ["a", "c"]
    assert selected.rows[0]["reason"] == "incomplete_support"
    assert "Missing or invalid data" in selected._repr_html_()
    assert "Numerically valid" in selected._repr_html_()
    with pytest.raises(KeyError, match="No region named"):
        results.select("Missing")
    with pytest.raises(TypeError, match="string"):
        results.select(1)
    with pytest.raises(KeyError, match="No region named"):
        results.head(0).select("Same")


def test_individual_row_has_rich_display_and_detached_dictionary_data():
    results = _spectrum().integrate_regions(
        [
            {"label": "First", "region_id": "a", "bounds": {"x": (0.5, 2)}},
            {"label": "Second", "region_id": "b", "bounds": {"x": (2, 3.5)}},
        ],
        noise_std=0.2,
    )
    before = results.to_dict()
    row = results.rows[1]
    assert isinstance(row, dict)
    assert row == before[1]
    assert row["value"] == results[1].value * results[1].unit
    html = row._repr_html_()
    assert "<caption>Integration results — 1 region</caption>" in html
    assert "<td>Second</td>" in html
    assert "First" not in html
    assert "<td>-3.62 ± 0.23</td>" in html
    assert "Region ID" not in html
    assert row == before[1]
    row["label"] = "<strong>Updated name</strong>"
    assert "&lt;strong&gt;Updated name&lt;/strong&gt;" in row._repr_html_()
    row["bounds"].clear()
    assert results.to_dict() == before
    assert results.rows[1] == before[1]
    assert results.to_dict()[1].__class__ is dict


def test_invalid_individual_row_retains_diagnostic_display():
    source = _spectrum()
    source.mask = True
    results = source.integrate_regions([{"bounds": {"x": (0, 1)}}], noise_std=1)
    row = results.rows[0]
    html = row._repr_html_()
    assert "Numerically valid" in html
    assert "Missing or invalid data" in html
    assert "Uncertainty availability" in html
    assert row["valid"] is False
    assert row["reason"] == "incomplete_support"
    assert row["uncertainty_status"] == "incomplete_support"
    assert row["value"] is None
