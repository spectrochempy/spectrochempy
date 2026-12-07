"""Read-only HTML display of retained validation and evaluation results."""

import pickle
from collections.abc import Mapping
from dataclasses import fields
from dataclasses import is_dataclass
from html.parser import HTMLParser

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis import _cross_validation
from spectrochempy.analysis import evaluation
from spectrochempy.analysis._base._result import AnalysisResult


def _snapshot(value):
    if is_dataclass(value):
        return tuple(
            (field.name, _snapshot(getattr(value, field.name)))
            for field in fields(value)
        )
    if isinstance(value, Mapping):
        return tuple((key, _snapshot(item)) for key, item in value.items())
    if isinstance(value, tuple):
        return tuple(_snapshot(item) for item in value)
    return pickle.dumps(value)


class _Tables(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.rows = []
        self.details = []
        self.cell = None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        if tag in ("td", "th"):
            self.cell = ""
        if tag == "details":
            self.details.append(dict(attrs))

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.row.append(self.cell)
            self.cell = None
        if tag == "tr":
            self.rows.append(self.row)


@pytest.fixture(params=["cv", "evaluation", "cv-invalid"])
def result(request):
    X = scp.NDDataset([[i, i * i] for i in range(8)], dims=["y", "x"])
    y = scp.NDDataset(
        [[2 * i + 1, 3] for i in range(8)],
        dims=["y", "t"],
        coordset=[
            scp.Coord(range(8)),
            scp.Coord([10, 20], labels=['<target&"a">', "constant"]),
        ],
        units="mmol/L",
        name='<observed&"name">',
        title="<response>",
    )
    if request.param.startswith("cv"):
        predictions = y.copy()
        if request.param == "cv-invalid":
            mask = np.zeros(predictions.shape, dtype=bool)
            mask[0, 0] = True
            predictions.mask = mask
        splitter = scp.KFold(4)
        result = _cross_validation._build_cross_validation_result(
            estimator=scp.PLSRegression(n_components=1, scale=False),
            splitter=splitter,
            X=X.T,
            observed=y.T,
            oof_predictions=predictions.T,
            folds=list(splitter.split(X)),
            warnings=['<warning&"message">'],
        )
        if request.param == "cv-invalid":
            np.testing.assert_array_equal(result.n_valid.data, [7, 8])
        return result
    pipeline = scp.Pipeline(
        [('<step&"name">', scp.PLSRegression(n_components=1, scale=False))]
    ).fit(X, y)
    return pipeline.evaluate(X.T, y.T, metrics=("rmsep", "r2", "bias", "mae"))


def test_per_target_metrics_units_undefined_and_closed_details(result):
    html = result._repr_html_()
    parsed = _Tables(html)
    metrics = result.global_metrics if hasattr(result, "folds") else result.metrics
    for metric in metrics:
        rows = [row for row in parsed.rows if len(row) == 7 and row[1] == metric.name]
        assert len(rows) >= 2
        for index, row in enumerate(rows[:2]):
            assert row[4] == str(metric.defined[index])
            assert float(row[6]) == result.n_valid.data[index]
            if not metric.defined[index]:
                assert row[2] == "undefined"
                assert row[5] == metric.reasons[index]
            else:
                assert float(row[2]) == pytest.approx(metric.values.data[index])
            assert row[3] == ("dimensionless" if metric.name == "r2" else "mmol l^-1")
    assert "open" in parsed.details[0]
    assert all("open" not in attributes for attributes in parsed.details[1:])
    assert "zero_observed_variance" in html
    assert "Non-executable configuration snapshot" in html
    assert "font-size:10pt" in html
    assert "Datasets" in html
    assert (
        "Folds and positions" in html
        if hasattr(result, "folds")
        else "Folds and positions" not in html
    )


def test_escapes_identity_messages_and_nested_result(result):
    html = result._repr_html_()
    assert '<target&"a">' not in html
    assert "&lt;target&amp;" in html
    assert '<observed&"name">' not in html
    assert "&lt;observed&amp;" in html
    assert "&lt;response&gt;" in html
    assert (
        "&lt;warning&amp;" in html
        if hasattr(result, "folds")
        else "&lt;step&amp;" in html
    )
    outer = AnalysisResult(estimator="test", outputs={"validation": result})
    assert html.replace("\n", "") in outer._repr_html_()


def test_rendering_never_calculates_or_mutates(result, monkeypatch):
    before = _snapshot(result)
    text = repr(result)
    print_options = np.get_printoptions()

    def forbidden(*args, **kwargs):
        raise AssertionError("Rendering must only read retained values")

    for cls in (scp.Pipeline, scp.PLSRegression):
        for name in ("fit", "predict"):
            monkeypatch.setattr(cls, name, forbidden)
    monkeypatch.setattr(_cross_validation, "_compute_regression_metrics", forbidden)
    monkeypatch.setattr(evaluation, "_compute_regression_metrics", forbidden)
    for _ in range(2):
        assert result._repr_html_()
    assert np.get_printoptions() == print_options
    assert _snapshot(result) == before
    assert repr(result) == text


@pytest.mark.parametrize("kind", ["cv", "evaluation"])
def test_scalar_target_without_coordinate(kind):
    X = scp.NDDataset([[i, i * i] for i in range(8)], dims=["x", "t"])
    y = scp.NDDataset([2 * i + 1 for i in range(8)], dims=["x"])
    model = scp.PLSRegression(n_components=1, scale=False)
    if kind == "cv":
        result = scp.cross_validate(model, X, y, cv=4, sample_dim="x")
    else:
        result = scp.Pipeline([("pls", model)]).fit(X, y).evaluate(X, y, sample_dim="x")
    html = result._repr_html_()
    assert result.n_valid.ndim == 0
    assert '<th scope="row"' in html
    assert "n_valid" in html


@pytest.mark.parametrize("kind", ["cv", "evaluation"])
@pytest.mark.parametrize("unit", [None, "dimensionless"])
def test_absent_units_are_not_inferred_dimensionless(kind, unit):
    X = scp.NDDataset([[i, i * i] for i in range(8)])
    y = scp.NDDataset(
        [[2 * i + 1, i + 2] for i in range(8)],
        units=unit,
        coordset=[scp.Coord(range(8)), scp.Coord([10, 20], units=unit)],
    )
    model = scp.PLSRegression(n_components=1, scale=False)
    if kind == "cv":
        result = scp.cross_validate(
            model, X, y, cv=4, metrics=("rmsecv", "r2", "bias", "mae")
        )
    else:
        result = (
            scp.Pipeline([("pls", model)])
            .fit(X, y)
            .evaluate(X, y, metrics=("rmsep", "r2", "bias", "mae"))
        )
    parsed = _Tables(result._repr_html_())
    expected_unit = "not specified" if unit is None else "dimensionless"
    metric_rows = [
        row
        for row in parsed.rows
        if len(row) == 7 and row[1] in ("rmsecv", "rmsep", "r2", "bias", "mae")
    ]
    for row in metric_rows:
        assert row[3] == ("dimensionless" if row[1] == "r2" else expected_unit)
        assert expected_unit in row[0]
    dataset_rows = [
        row
        for row in parsed.rows
        if len(row) == 6
        and row[0] in ("observed", "oof_predictions", "predictions", "residuals")
    ]
    assert len(dataset_rows) == 3
    assert all(row[-1] == expected_unit for row in dataset_rows)
