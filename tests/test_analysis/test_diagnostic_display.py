"""Presentation of retained diagnostic values and correlation maps."""

from html import unescape

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import spectrochempy as scp
from spectrochempy.analysis._base._result import AnalysisResult


@pytest.mark.parametrize("unit", [None, "percent"])
def test_small_labeled_matrix_shows_axes_units_and_masks_without_mutation(unit):
    dataset = scp.NDDataset(
        [[1, 2, 3], [4, 5, 6]],
        units=unit,
        title="Bias <metric>",
        name="Diagnostic <name>",
        coordset=[
            scp.Coord(labels=["control <script>", "spike"], title="case"),
            scp.Coord(labels=["method A", "method B", "method C"], title="method"),
        ],
    )
    dataset[0, :] = scp.MASKED
    data, mask, text = dataset.data.copy(), dataset.mask.copy(), repr(dataset)
    html = dataset._repr_html_()
    table = html.split("<summary>Dataset details</summary>")[0]
    assert "control &lt;script&gt;" in table
    assert "method A" in table
    assert "case" in table and "method" in table
    assert "<script>" not in html and "<metric>" not in html and "<name>" not in html
    assert "unit: %" in table if unit else "unit: not declared" in table
    assert ">masked</td>" in table
    assert ">4</td>" in table
    assert "Dataset details" in html
    assert_array_equal(dataset.data, data)
    assert_array_equal(dataset.mask, mask)
    assert repr(dataset) == text
    assert dataset.units == (scp.ur.Unit(unit) if unit else None)


@pytest.mark.parametrize("shape", [(13, 3), (10, 11), (2, 3, 4)])
def test_large_or_higher_dimensional_arrays_keep_existing_display(shape):
    dataset = scp.NDDataset(np.ones(shape))
    assert "<table" not in dataset._repr_html_()


def test_unlabeled_and_multicoordinate_matrices_keep_existing_display():
    dataset = scp.NDDataset([[1, 2], [3, 4]])
    assert "<table" not in dataset._repr_html_()
    dataset.set_coordset(
        y=scp.Coord(labels=["a", "b"]),
        x=[scp.Coord(labels=["c", "d"]), scp.Coord([1, 2])],
    )
    assert "<table" not in dataset._repr_html_()


@pytest.mark.parametrize("dimension", ["x", "y"])
def test_partial_coordinates_fall_back_without_error_logging(monkeypatch, dimension):
    from spectrochempy.application import application

    dataset = scp.NDDataset([[1, 2], [3, 4]])
    dataset.set_coordset(**{dimension: scp.Coord(labels=["a", "b"])})

    def forbidden(*args, **kwargs):
        raise AssertionError("Display must not log errors for missing coordinates")

    monkeypatch.setattr(application, "error_", forbidden)
    assert "<table" not in dataset._repr_html_()


def test_labeled_numeric_coordinates_and_complex_values():
    dataset = scp.NDDataset(
        [[1 + 2j, 3 + 4j]],
        coordset=[
            scp.Coord([10], labels=["sample"], units="s"),
            scp.Coord([20, 30], labels=["a", "b"], units="nm"),
        ],
    )
    html = unescape(dataset._repr_html_())
    assert "sample (10 s)" in html
    assert "a (20 nm)" in html
    assert "1+2j" in html


def test_nested_diagnostics_keep_keys_values_and_unknown_fallback():
    vector = np.ma.array([0.125, 0.25], mask=[False, True])
    diagnostics = {
        "constraint_diagnostics": {
            "C": {
                "relative_projection_distance": 0.375,
                "relative_projection_distance_by_component": vector,
            },
            "St": {"relative_projection_distance": 0.5},
            "conditional_ls_distance": {"C": 0.2, "St": 0.3},
        },
        "unknown <script>": {"optional": None, "matrix": np.eye(2)},
        "empty": {},
    }
    result = AnalysisResult(estimator="MCRALS <script>", diagnostics=diagnostics)
    text = repr(result)
    html = result._repr_html_()
    for key in (
        "C",
        "St",
        "conditional_ls_distance",
        "relative_projection_distance_by_component",
    ):
        assert key in html
    assert "Component (zero-based)" in html
    assert ">0.125</td>" in html and ">masked</td>" in html
    assert "0.375" in html and "0.5" in html
    assert "optional" in html and "matrix" in html and "Empty mapping" in html
    assert "unknown &lt;script&gt;" in html and "<script>" not in html
    assert_array_equal(vector.data, [0.125, 0.25])
    assert_array_equal(vector.mask, [False, True])
    assert repr(result) == text


@pytest.mark.parametrize("unit", [None, "absorbance ** 2"])
def test_correlation_summary_embeds_retained_maps_without_copy_or_calculation(
    monkeypatch, unit
):
    synchronous = scp.NDDataset([[1, 2], [2, 4]], units=unit)
    asynchronous = scp.NDDataset([[0, -1], [1, 0]], units=unit)
    result = scp.Correlation2DResult(synchronous, asynchronous, "y <script>")
    snapshots = [
        (item.data.copy(), item.mask.copy(), repr(item))
        for item in (synchronous, asynchronous)
    ]

    def forbidden(*args, **kwargs):
        raise AssertionError("Display must use retained maps")

    monkeypatch.setattr(scp.NDDataset, "copy", forbidden)
    html = result._repr_html_()
    assert "Correlation2DResult" in html
    assert "Perturbation dimension" in html
    assert "y &lt;script&gt;" in html and "<script>" not in html
    assert "Synchronous map" in html and "Asynchronous map" in html
    assert "Shape" in html and "Dimensions" in html and "Unit" in html
    assert html.count("<summary>NDDataset") == 2
    for item, (data, mask, text) in zip(
        (synchronous, asynchronous), snapshots, strict=True
    ):
        assert_array_equal(item.data, data)
        assert_array_equal(item.mask, mask)
        assert repr(item) == text
    assert result.synchronous is synchronous and result.asynchronous is asynchronous


def test_large_masked_correlation_maps_render_bounded_previews(monkeypatch):
    dataset = scp.NDDataset(
        np.ones((128, 128)),
        units="absorbance ** 2",
        coordset=[
            scp.Coord.linspace(1000, 2000, 128, units="cm^-1"),
            scp.Coord.linspace(1000, 2000, 128, units="cm^-1"),
        ],
    )
    dataset[0, 0] = scp.MASKED
    result = scp.Correlation2DResult(dataset, dataset, "y")
    data, mask = dataset.data.copy(), dataset.mask.copy()

    def forbidden(*args, **kwargs):
        raise AssertionError("Display must not allocate full masked maps")

    class RetainedArray(np.ndarray):
        def copy(self, *args, **kwargs):
            forbidden()

    monkeypatch.setitem(
        dataset._trait_values, "_data", dataset.data.view(RetainedArray)
    )
    monkeypatch.setitem(
        dataset._trait_values, "_mask", dataset.mask.view(RetainedArray)
    )
    monkeypatch.setattr(np.ma, "masked_where", forbidden)
    monkeypatch.setattr(scp.NDDataset, "copy", forbidden)
    html = result._repr_html_()
    assert "(128, 128)" in html
    assert html.count("first 4 × 4") == 2
    assert "masked" in html
    assert "1000" in html and "cm" in html
    assert len(html) < 20000
    assert_array_equal(dataset.data, data)
    assert_array_equal(dataset.mask, mask)


@pytest.mark.parametrize("shape", [(2, 2), (25,)])
@pytest.mark.parametrize("dtype", [float, complex, bool, int])
def test_nested_masked_array_fallback_preserves_mask_and_print_options(shape, dtype):
    value = np.ma.array(np.ones(shape, dtype=dtype), mask=np.zeros(shape, dtype=bool))
    value.mask.flat[0] = True
    data, mask = value.data.copy(), value.mask.copy()
    result = AnalysisResult(estimator="edge", diagnostics={"nested": {"value": value}})
    with np.printoptions(precision=1, threshold=1000, edgeitems=1):
        before = np.get_printoptions()
        html = result._repr_html_()
        assert np.get_printoptions() == before
    assert "--" in html
    assert "inf" not in html
    assert_array_equal(value.data, data)
    assert_array_equal(value.mask, mask)
