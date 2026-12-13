"""Smoothing comparisons delegate filters and retain exact scientific records."""

from copy import deepcopy

import numpy as np
import pytest

import spectrochempy as scp

SmoothingComparison = scp.SmoothingComparison
compare_smoothing = scp.compare_smoothing


def spectrum(descending=False):
    x = scp.Coord.linspace(-3, 3, 101, units="Hz")
    result = scp.gaussian(
        x, center=0, height=2, sigma=0.5, axis_unit="Hz", signal_unit="V"
    )
    result.history = "Known synthetic reference"
    return result[::-1] if descending else result


@pytest.mark.parametrize("descending", [False, True])
def test_delegation_metrics_units_selection_and_nonmutation(descending):
    reference = spectrum(descending)
    observed = reference + scp.normal(
        size=reference.shape, scale=0.01, seed=10, units="V", coordset=[reference.x]
    )
    original = deepcopy(
        (
            observed.data,
            observed.mask,
            observed.history_entries,
            reference.data,
            reference.history_entries,
        )
    )
    model = scp.Filter(method="gaussian", sigma=2)
    before = {key: deepcopy(getattr(model, key)) for key in model.traits(config=True)}
    results = compare_smoothing(
        observed,
        {"Gaussian": model},
        reference=reference,
        baseline_regions=[(-3, -2), (2, 3)],
        edge_regions=[(-3, -2.5), (2.5, 3)],
        peak_regions=[(-2, 2)],
    )
    assert isinstance(results, SmoothingComparison) and len(results) == 2
    trial = results.trials[1]
    expected = scp.Filter(method="gaussian", sigma=2)(observed)
    np.testing.assert_array_equal(trial.spectrum.data, expected.data)
    assert results.trials[0].spectrum is not observed
    row = results.rows[1]
    assert row["rmse"].magnitude == pytest.approx(
        (expected - reference).rms().magnitude
    )
    assert row["rmse"].units == scp.ur.V
    assert row["position_error"].units == scp.ur.Hz
    assert row["height_error"].units == scp.ur.V
    assert row["fwhm_error"].units == scp.ur.Hz
    assert "Unavailable metrics" not in results._repr_html_()
    assert len(results.select("Gaussian")) == 1
    assert results.select("Gaussian").trials[0] is trial
    assert [t.label for t in results] == ["Raw", "Gaussian"]
    with pytest.raises(KeyError):
        results.select("gauss")
    row["parameters"]["sigma"] = 99
    assert results.to_dict()[1]["parameters"]["sigma"] == 2
    assert before == {key: getattr(model, key) for key in model.traits(config=True)}
    assert not model._transformed
    after = (
        observed.data,
        observed.mask,
        observed.history_entries,
        reference.data,
        reference.history_entries,
    )
    for actual, saved in zip(after, original, strict=True):
        if isinstance(saved, np.ndarray):
            np.testing.assert_array_equal(actual, saved)
        else:
            assert actual == saved
    entries = results.history_entries
    entries.clear()
    assert len(results.history_entries) == 3


def test_metric_region_union_has_no_double_weight_and_honors_both_masks():
    reference = scp.NDDataset(
        [0, 0, 0, 0, 0],
        units="mV",
        coordset=[scp.Coord([0, 1, 2, 3, 4], units="s")],
        mask=[False, True, False, False, False],
    )
    observed = scp.NDDataset(
        [1, 100, 3, 4, 50],
        units="mV",
        coordset=[reference.x],
        mask=[False, False, False, False, True],
    )
    result = compare_smoothing(
        observed,
        {"Average": scp.Filter(method="avg", size=3)},
        reference=reference,
        baseline_regions=[(0, 3), (2, 4)],
    )
    expected = np.sqrt((1 + 9 + 16) / 3)
    assert result.rows[0]["baseline_rms"].magnitude == pytest.approx(expected)
    assert result.rows[0]["rmse"].magnitude == pytest.approx(expected)


def test_missing_reference_unknown_units_and_html_escape():
    reference = spectrum()
    result = compare_smoothing(
        reference, {"<filter>": scp.Filter(method="gaussian", sigma=2)}
    )
    row = result.rows[1]
    assert row["rmse"] is None and row["status"] == "unavailable"
    assert row["reasons"]["rmse"] == "Reference not supplied"
    assert (
        "&lt;filter&gt;" in row._repr_html_() and "<filter>" not in result._repr_html_()
    )
    a = scp.NDDataset([0, 1, 0], coordset=[scp.Coord([0, 1, 2])])
    unknown = compare_smoothing(
        a, {"Average": scp.Filter(method="avg", size=3)}, reference=a
    )
    assert not hasattr(unknown.rows[0]["rmse"], "units")
    bundle, _ = (
        pytest.importorskip("IPython.core.formatters").DisplayFormatter().format(result)
    )
    assert (
        "<table" in bundle["text/html"]
        and "Smoothing comparison" in bundle["text/plain"]
    )


def test_masked_width_and_nonfinite_data_keep_trial_and_explicit_reasons():
    reference = spectrum()
    reference[49] = scp.MASKED
    result = compare_smoothing(
        reference,
        {"Average": scp.Filter(method="avg", size=3)},
        reference=reference,
        peak_regions=[(-2, 2)],
    )
    assert result.rows[0]["fwhm_error"] is None
    assert result.rows[0]["position_error"] is not None
    bad = spectrum()
    bad[50] = np.nan
    result = compare_smoothing(
        bad, {"Average": scp.Filter(method="avg", size=3)}, reference=spectrum()
    )
    assert result.rows[0]["rmse"] is None
    assert "Non-finite" in result.rows[0]["reasons"]["rmse"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"baseline_regions": []},
        {"peak_regions": [(-4, 1)]},
        {"edge_regions": [(0, 0)]},
        {"baseline_regions": [(0, np.nan)]},
    ],
)
def test_invalid_regions_are_errors(kwargs):
    with pytest.raises(ValueError):
        compare_smoothing(spectrum(), {"Average": scp.Filter(method="avg")}, **kwargs)


def test_malformed_filter_and_reference_are_errors():
    for filters in (
        {},
        {"Raw": scp.Filter()},
        {"f": object()},
        {"d": scp.Filter(deriv=1)},
    ):
        with pytest.raises(ValueError):
            compare_smoothing(spectrum(), filters)
    different = spectrum()
    different.x = different.x + 0.01
    with pytest.raises(ValueError, match="coordinates"):
        compare_smoothing(spectrum(), {"f": scp.Filter()}, reference=different)
    with pytest.raises(ValueError):
        compare_smoothing(spectrum(), {"bad": scp.Filter(method="gaussian", sigma=-1)})


def test_numerical_failure_retains_trial_but_programming_error_propagates(monkeypatch):
    def fail(*args, **kwargs):
        raise FloatingPointError("range")

    monkeypatch.setattr(scp.Filter, "transform", fail)
    result = compare_smoothing(spectrum(), {"f": scp.Filter()}, reference=spectrum())
    assert result.trials[1].spectrum is None
    assert "Numerical filtering failure" in result.rows[1]["reasons"]["rmse"]

    def bug(*args, **kwargs):
        raise TypeError("programming error")

    monkeypatch.setattr(scp.Filter, "transform", bug)
    with pytest.raises(TypeError, match="programming"):
        compare_smoothing(spectrum(), {"f": scp.Filter()})


def test_compatible_units_and_dimension_names_use_owned_reference():
    reference = scp.NDDataset(
        [0, 1000, 0],
        units="mV",
        dims=["y"],
        coordset=[scp.Coord([0, 1000, 2000], units="ms")],
    )
    observed = scp.NDDataset(
        [0, 2, 0], units="V", coordset=[scp.Coord([0, 1, 2], units="s")]
    )
    result = compare_smoothing(
        observed,
        {"Average": scp.Filter(method="avg", size=3)},
        reference=reference,
        baseline_regions=[(0 * scp.ur.ms, 2000 * scp.ur.ms)],
    )
    assert result.rows[0]["rmse"].magnitude == pytest.approx(1 / np.sqrt(3))
    assert result.reference.dims == observed.dims
    assert reference.dims == ["y"] and reference.units == scp.ur.mV
    np.testing.assert_array_equal(reference.y.data, [0, 1000, 2000])


def test_empty_sample_support_and_nonfinite_peak_remain_unavailable():
    source = spectrum()
    result = compare_smoothing(
        source,
        {"Average": scp.Filter(method="avg", size=3)},
        reference=source,
        baseline_regions=[(0.001, 0.002)],
    )
    assert result.rows[0]["baseline_rms"] is None
    assert "No finite" in result.rows[0]["reasons"]["baseline_rms"]
    bad = source.copy()
    bad[45] = np.inf
    result = compare_smoothing(
        bad,
        {"Average": scp.Filter(method="avg", size=3)},
        reference=source,
        peak_regions=[(-2, 2)],
    )
    assert result.rows[0]["position_error"] is None


def test_finite_measurements_with_overflowing_difference_are_unavailable():
    source = scp.NDDataset(
        [1e308, 1.1e308, 1e308], units="V", coordset=[scp.Coord([0, 1, 2], units="Hz")]
    )
    reference = -source
    with np.errstate(over="ignore", invalid="ignore"):
        result = compare_smoothing(
            source,
            {"Median": scp.Filter(method="median", size=3)},
            reference=reference,
            peak_regions=[(0, 2)],
        )
    row = result.rows[0]
    assert row["rmse"] is None and row["height_error"] is None
    assert "numeric range" in row["reasons"]["height_error"]
    assert row["position_error"] is not None
