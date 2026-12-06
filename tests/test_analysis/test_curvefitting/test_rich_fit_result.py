"""Notebook rendering reads canonical estimates without altering fit contracts."""

import json
from copy import deepcopy
from html.parser import HTMLParser

import numpy as np
import pytest

import spectrochempy as scp
from spectrochempy.analysis._base._result import FitResult
from spectrochempy.analysis.curvefitting import optimize as optimize_module
from tests.test_analysis.test_curvefitting.test_optimize_stabilization import SCRIPT
from tests.test_analysis.test_curvefitting.test_optimize_stabilization import customline
from tests.test_analysis.test_curvefitting.test_optimize_stabilization import spectrum
from tests.test_analysis.test_curvefitting.test_public_parameter_estimates import (
    pickle_roundtrip,
)


class Tables(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.tables = {}
        self.title = None
        self.rows = []
        self.row = None
        self.cell = None
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.rows = []
        if tag == "caption":
            self.title = ""
        if tag == "tr":
            self.row = []
        if tag in ("td", "th"):
            self.cell = ""
        self.in_caption = tag == "caption"

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data
        elif self.in_caption:
            self.title += data

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.row.append(self.cell)
            self.cell = None
        if tag == "tr":
            self.rows.append(self.row)
        if tag == "table":
            self.tables[self.title] = self.rows
        self.in_caption = False


def rows(result, title="Fitted parameters"):
    table = Tables(result._repr_html_()).tables[title]
    return {row[0]: dict(zip(table[0], row, strict=True)) for row in table[1:]}


def python_fit():
    model = scp.Model(customline, prefix="line_")
    params = model.make_params(
        line_a=scp.Parameter(expr="scale*2"),
        line_b=scp.Parameter(value=-0.4, vary=False),
    )
    params.add("scale", value=0.5, min=0.1, max=2)
    return scp.Optimize(model=model, params=params, bounds_mode="native").fit(
        spectrum()
    )


def test_python_named_estimates_and_free_correlation_order():
    opt = python_fit()
    result = opt.result
    table = rows(result)
    assert tuple(table) == tuple(result.params)
    for name, estimate in result.params.items():
        row = table[name]
        assert float(row["Value"]) == pytest.approx(estimate.value, rel=1e-7)
        assert row["Kind"] == estimate.kind
        assert row["Unit"] == "not declared"
        assert row["Uncertainty status"] == estimate.uncertainty_status
        if estimate.stderr is None:
            assert row["Standard error"] == "—"
        else:
            assert float(row["Standard error"]) == pytest.approx(
                estimate.stderr, rel=1e-5
            )
    matrices = Tables(result._repr_html_()).tables
    assert matrices["Free-parameter correlations"][0] == ["Parameter", "scale"]
    assert "local first-order approximations" in result._repr_html_()


def test_html_does_not_refit_or_recompute_covariance_and_report_stays_text(monkeypatch):
    opt = python_fit()
    result = opt.result
    report, covariance = opt.report(), result.covariance.copy()
    outputs, diagnostics = dict(result.outputs), deepcopy(result.diagnostics)

    def forbidden(*args, **kwargs):
        raise AssertionError("Rendering must not fit or compute covariance")

    with monkeypatch.context() as patch:
        patch.setattr(optimize_module, "_compute_covariance_matrix", forbidden)
        patch.setattr(optimize_module.Optimize, "fit", forbidden)
        first = result._repr_html_()
        assert result._repr_html_() == first
    assert isinstance(report, str)
    assert opt.report() == report
    assert result.outputs.keys() == outputs.keys()
    assert all(result.outputs[k] is value for k, value in outputs.items())
    assert result.diagnostics == diagnostics
    np.testing.assert_array_equal(result.covariance, covariance)


@pytest.mark.parametrize("transport", [deepcopy, pickle_roundtrip])
def test_retained_python_and_common_result_survive_refitting(transport):
    for opt in [
        python_fit(),
        scp.Optimize(
            script=SCRIPT,
            usermodels={"customline": customline},
            amplitude_mode="area",
            bounds_mode="native",
        ).fit(spectrum()),
    ]:
        result = transport(opt.result)
        html = result._repr_html_()
        opt.fit(spectrum() * 1.1)
        assert result._repr_html_() == html


@pytest.mark.parametrize("dry", [False, True])
def test_common_resolved_rows_without_new_public_parameter_surface(dry):
    opt = scp.Optimize(
        script=SCRIPT,
        usermodels={"customline": customline},
        amplitude_mode="area",
        bounds_mode="native",
        dry=dry,
    ).fit(spectrum())
    result = opt.result
    report = opt.report()
    table = rows(result)
    assert table["fixed"]["Kind"] == "fixed"
    assert table["fixed"]["Standard error"] == "—"
    assert float(table["linked"]["Value"]) == pytest.approx(2 * opt.fp["slope"])
    assert table["linked"]["Kind"] == "linked"
    assert table["linked"]["Standard error"] == "—"
    assert "not propagated" in table["linked"]["Reason"]
    assert "fitted_parameters" not in result.outputs
    assert "parameter_names" not in result.outputs
    assert not hasattr(result, "params")
    for index, name in enumerate(("intercept", "slope")):
        if dry:
            assert table[name]["Standard error"] == "—"
            assert table[name]["Uncertainty status"] == "unavailable"
        else:
            assert float(table[name]["Standard error"]) == pytest.approx(
                result.stderr[index], rel=1e-5
            )
    assert opt.report() == report


def test_typed_values_units_and_uncertainty():
    model = scp.Model(
        customline, input_units={"x": "s", "a": "V/s", "b": "V"}, output_unit="V"
    )
    params = model.make_params(
        a=scp.Parameter(
            1500,
            unit="mV/s",
            backend_unit="V/s",
            diagnostic_reference=2 * scp.ur.V / scp.ur.s,
        ),
        b=scp.Parameter(0.1, unit="V", backend_unit="V", vary=False),
    )
    x = scp.Coord.linspace(0, 1000, 31, units="ms")
    ds = scp.NDDataset(
        0.002 * x.data + 0.1 + 0.001 * np.cos(np.arange(x.size)),
        coordset=[x],
        units="V",
    )
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native").fit(ds).result
    )
    table = rows(result)
    assert float(table["a"]["Value"]) == pytest.approx(
        result.params["a"].value, rel=1e-7
    )
    assert table["a"]["Unit"] == format(result.params["a"].unit, "~")
    assert table["a"]["Standard error"] != "—"
    assert table["b"]["Unit"] == "V"


def test_all_fixed_model_and_unavailable_covariance():
    model = scp.LinearModel()
    params = model.make_params(
        slope=scp.Parameter(1.7, vary=False), intercept=scp.Parameter(-0.4, vary=False)
    )
    result = scp.Optimize(model=model, params=params).fit(spectrum()).result
    summary = rows(result, "Fit summary")
    assert summary["Optimization performed"]["Value"] == "False"
    assert summary["Physical stationarity"]["Value"] == "not_checked"
    assert all(r["Standard error"] == "—" for r in rows(result).values())
    assert "Free-parameter correlations" not in Tables(result._repr_html_()).tables


def test_rank_deficiency_and_distinct_solver_stationarity_status():
    def redundant(x, a=1, b=1):
        return (a + b) * x

    result = scp.Optimize(model=scp.Model(redundant)).fit(spectrum()).result
    assert result.covariance is None
    assert result.diagnostics["covariance_reason"] == "rank_deficient"
    assert all(r["Reason"] == "rank_deficient" for r in rows(result).values())
    result.diagnostics.update(
        success=True, physical_stationarity_status="not_satisfied"
    )
    summary = rows(result, "Fit summary")
    assert summary["Solver success"]["Value"] == "True"
    assert summary["Physical stationarity"]["Value"] == "not_satisfied"


@pytest.mark.parametrize("fixed", [False, True])
def test_peak_nd_uses_free_order_and_preserves_peak_configuration(fixed):
    grid = scp.zeros(
        (7, 9),
        units="V",
        coordset=[
            scp.Coord.linspace(-2, 2, 7, units="s"),
            scp.Coord.linspace(-2, 2, 9, units="Hz"),
        ],
    )
    peaks = [
        {
            "height": {"value": 2, "fixed": fixed},
            "axes": {
                axis: {
                    "model": "gaussian",
                    "center": {"value": 0, "fixed": True},
                    "width": {"value": 1, "fixed": True},
                }
                for axis in ("x", "y")
            },
        }
    ]
    truth = [
        {
            "height": 2,
            "axes": {
                axis: {"model": "gaussian", "center": 0, "width": 1}
                for axis in ("x", "y")
            },
        }
    ]
    data = scp.simulate_peaks(grid, truth)
    data += scp.normal(scale=0.001, size=data.shape, seed=3, units="V")
    result = scp.Optimize(peaks=peaks).fit(data).result
    html = result._repr_html_()
    assert "result.peaks" in html
    assert isinstance(result.peaks, list)
    assert result.peaks is result.outputs["peaks"]
    peak_html = result.peaks._repr_html_()
    table = Tables(peak_html).tables["Resolved peak values"]
    assert table[0] == ["Peak", "Axis", "Profile", "Parameter", "Value", "Unit"]
    assert [row[3] for row in table[1:]] == [
        "center",
        "width",
        "center",
        "width",
        "height",
    ]
    assert [row[-1] for row in table[1:]] == ["Hz", "Hz", "s", "s", "V"]
    assert float(table[-1][-2]) == pytest.approx(result.peaks[0]["height"], rel=1e-7)
    for transport in (deepcopy, pickle_roundtrip):
        assert transport(result.peaks)._repr_html_() == peak_html
        assert transport(result)._repr_html_() == html
    assert json.loads(json.dumps(result.peaks)) == result.peaks
    assert str(result.peaks) == str(list(result.peaks))
    assert scp.simulate_peaks(grid, result.peaks).shape == grid.shape
    result.peaks[0]["height"] = 7
    assert (
        Tables(result.peaks._repr_html_()).tables["Resolved peak values"][-1][-2] == "7"
    )
    assert not hasattr(result, "params")
    if not fixed:
        table = rows(result)
        assert tuple(table) == result.parameter_names
        for i, name in enumerate(result.parameter_names):
            assert float(table[name]["Value"]) == pytest.approx(
                result._parameter_values[i]
            )


def test_callback_fixed_quantities_and_projected_amplitudes_are_separate():
    data = scp.full(
        (5, 7), 2, coordset=[scp.Coord.linspace(0, 1, 5), scp.Coord.linspace(0, 1, 7)]
    )
    fixed = (
        scp.Optimize(
            model=lambda template, rate: np.full(template.shape, rate),
            parameters={"rate": {"value": 2 * scp.ur.Hz, "unit": "Hz", "fixed": True}},
        )
        .fit(data)
        .result
    )
    assert rows(fixed)["rate"]["Unit"] == "Hz"
    assert rows(fixed)["rate"]["Kind"] == "fixed"
    projected = (
        scp.Optimize(
            model=lambda template: {"signal": np.ones(template.shape)},
            linear_amplitudes=True,
        )
        .fit(data)
        .result
    )
    table = Tables(projected._repr_html_()).tables
    assert table["Projected amplitudes"][1][1] == "2"
    assert "no independent standard error" in table["Projected amplitudes"][1][-1]
    assert "profiled_amplitudes" in projected._repr_html_()


def test_html_escapes_all_user_text_and_other_result_display_is_unchanged():
    attack = '<script>alert("unsafe")</script>'
    result = FitResult(
        estimator="Optimize",
        parameters={attack: attack},
        outputs={"fitted_parameters": {attack: 1}, "parameter_names": (attack,)},
        diagnostics={"message": attack, "covariance_reason": attack},
    )
    html = result._repr_html_()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert Tables(html).tables["Fitted parameters"][1][0] == attack
    other = FitResult(estimator="Other", outputs={"value": np.ones(3)})
    assert "Outputs" in other._repr_html_()
    assert "Fit summary" not in other._repr_html_()


def test_near_bound_errors_remain_unavailable():
    model = scp.LinearModel()
    params = model.make_params(
        slope=scp.Parameter(1, min=0), intercept=scp.Parameter(-0.4, vary=False)
    )
    result = (
        scp.Optimize(model=model, params=params, bounds_mode="native")
        .fit(-spectrum())
        .result
    )
    assert result.covariance is None
    row = rows(result)["slope"]
    assert row["Standard error"] == "—"
    assert row["Reason"] == result.params["slope"].source_reason


def test_legacy_vector_errors_keep_array_order_and_no_print_option_side_effect():
    result = FitResult(
        estimator="Optimize",
        covariance=np.diag([0.01, 0.04]),
        parameter_values=np.array([2.0, 3.0]),
        diagnostics={"degrees_of_freedom": 8},
    )
    result._display_legacy_parameters = (("a", np.array([2.0, 3.0]), "free", (0, 1)),)
    result._display_free_names = ("a[0]", "a[1]")
    options = np.get_printoptions()
    table = rows(result)
    assert table["a"]["Standard error"] == "[0.1 0.2]"
    matrices = Tables(result._repr_html_()).tables
    assert matrices["Free-parameter correlations"][0] == ["Parameter", "a[0]", "a[1]"]
    assert np.get_printoptions() == options


def test_zero_errors_are_distinct_from_missing_and_undefined_correlations():
    result = FitResult(
        estimator="Optimize",
        outputs={
            "fitted_parameters": {"a": 1.0, "b": 2.0},
            "parameter_names": ("a", "b"),
        },
        covariance=np.zeros((2, 2)),
        parameter_values=np.array([1.0, 2.0]),
        diagnostics={"degrees_of_freedom": 8},
    )
    assert rows(result)["a"]["Standard error"] == "0"
    assert rows(result)["a"]["Uncertainty status"] == "available"
    table = Tables(result._repr_html_()).tables["Free-parameter correlations"]
    assert table[1][2] == "nan"
    assert "NaN marks undefined matrix entries" in result._repr_html_()


def test_peak_table_nested_units_mutations_and_escaping():
    from spectrochempy.analysis._base._fit_display import _FittedPeaks

    attack = '<script>alert("unsafe")</script>'
    peaks = _FittedPeaks(
        [
            {
                "height": 2,
                "axes": {
                    "x": {
                        "model": attack,
                        "parameters": {
                            "center": 3 * scp.ur.Hz,
                            "width": 1,
                        },
                    }
                },
            },
            {"height": 5, "axes": {"y": {"model": np.exp, "parameters": {"rate": 4}}}},
        ]
    )
    html = peaks._repr_html_()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "hertz" in html or "Hz" in html
    assert "exp" in html
    for transport in (deepcopy, pickle_roundtrip):
        assert transport(peaks)._repr_html_() == html
    peaks.reverse()
    assert Tables(peaks._repr_html_()).tables["Resolved peak values"][1][-2] == "5"
    peaks.append({"height": 9, "axes": {"x": {"model": attack, "parameters": None}}})
    assert "None" not in peaks._repr_html_()
    del peaks[:]
    assert Tables(peaks._repr_html_()).tables["Resolved peak values"] == [
        ["Peak", "Axis", "Profile", "Parameter", "Value", "Unit"]
    ]


def test_interpretation_is_collapsed_and_fit_font_is_scoped():
    html = python_fit().result._repr_html_()
    assert "<details><summary>Interpretation and limitations</summary>" in html
    assert '<details class="scp-fit-result" open>' in html
    assert '<p class="scp-fit-note">' in html
    assert "Solver success does not establish physical stationarity" in html
