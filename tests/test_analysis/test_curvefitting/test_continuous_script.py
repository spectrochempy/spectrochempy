"""Public continuous scripts share Python configuration, fitting and results."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import voigt_profile

import spectrochempy as scp
from spectrochempy.analysis.curvefitting._continuous_script import (
    _parse_continuous_script,
)
from spectrochempy.analysis.curvefitting._continuous_script import (
    _render_continuous_script,
)
from spectrochempy.analysis.curvefitting._continuous_script import _script_conventions
from spectrochempy.analysis.curvefitting._continuous_spec import (
    _lower_continuous_profiles,
)

SCRIPT = """# original échantillon
CONVENTIONS: continuous-1
COMMON:
    $ shared: 0.4, 0.1, 0.9
MODEL: left
shape: VoigtModel
    $ area: 2, 0.1, 5
    * center: -1
    > sigma: shared
    * gamma: 0.25
MODEL: right
shape: GaussianModel
    > height: left_height / 2
    * center: 1.3
    > fwhm: left_gaussian_fwhm
MODEL: bg
shape: LinearModel
    * slope: 0.01
    $ intercept: 0.1, -0.5, 0.5
"""


def data(reverse=False, masked=False):
    x = np.linspace(-5, 5, 121) + 0.002 * np.sin(np.arange(121))
    if reverse:
        x = x[::-1]
    y = 2.4 * voigt_profile(x + 1, 0.3, 0.25)
    y += (2.4 * voigt_profile(0, 0.3, 0.25) / 2) * np.exp(-0.5 * ((x - 1.3) / 0.3) ** 2)
    y += 0.01 * x + 0.08 + 1e-4 * np.cos(np.arange(121))
    return scp.NDDataset(
        y,
        coordset=[scp.Coord(x, rounding=False)],
        mask=np.arange(121) % 17 == 0 if masked else None,
    )


@pytest.mark.parametrize(
    "reverse,masked", [(False, False), (False, True), (True, True)]
)
def test_public_fit_parity_and_roundtrip(reverse, masked, tmp_path):
    ds = data(reverse, masked)
    opt = scp.Optimize(script=SCRIPT, bounds_mode="native")
    assert opt.initial_script == SCRIPT
    assert opt.script == SCRIPT
    assert opt.amplitude_mode == "area"
    draft = _lower_continuous_profiles(_parse_continuous_script(SCRIPT))
    reference = (
        scp.Optimize(model=draft.model, params=draft.params, bounds_mode="native")
        .fit(ds)
        .result
    )
    opt.fit(ds)
    result = opt.result
    assert result.n_varying_parameters == 3
    assert result.parameter_names == reference.parameter_names
    np.testing.assert_array_equal(result.fitted.mask, reference.fitted.mask)
    np.testing.assert_allclose(
        result.fitted.data, reference.fitted.data, rtol=1e-12, atol=1e-13
    )
    np.testing.assert_allclose(
        result.covariance, reference.covariance, rtol=1e-10, atol=1e-14
    )
    assert result.params["right_height"].stderr == pytest.approx(
        reference.params["right_height"].stderr
    )
    assert opt.initial_script == SCRIPT
    assert opt.script.startswith("CONVENTIONS: continuous-1\n")
    assert "left_height / 2" in opt.script
    assert "paramaaaa" not in opt.script
    assert not opt.validate_script()
    assert not opt.validate_constraints()
    assert "left_area" in opt.report()
    destination = tmp_path / "definition.txt"
    destination.write_text(opt.script, encoding="utf-8")
    restored = scp.Optimize(
        script=destination.read_text(encoding="utf-8"), bounds_mode="native", dry=True
    ).fit(ds)
    np.testing.assert_allclose(
        restored.result.fitted.data, result.fitted.data, rtol=1e-12, atol=1e-13
    )
    assert restored.result.params["left_area"].value == result.params["left_area"].value
    assert opt.initial_params["left_area"].value == 2
    other = scp.Optimize(script=SCRIPT, bounds_mode="native").fit(ds * 1.1)
    assert other.result.params["left_area"].value != pytest.approx(
        result.params["left_area"].value
    )
    opt.dry = True
    opt.fit(ds)
    assert opt.result.params["left_area"].value == result.params["left_area"].value
    with pytest.raises(ValueError, match="another Optimize"):
        opt.script = SCRIPT
    with pytest.raises(AttributeError):
        opt.initial_script = "changed"


@pytest.mark.parametrize(
    "shape,fields",
    [
        ("GaussianModel", "* height: -2\n* center: 1e9\n* sigma: 0.5"),
        ("LorentzianModel", "* area: -2\n* center: 1e9\n* fwhm: 1"),
        (
            "PseudoVoigtModel",
            "* height: 0\n* center: 1e9\n* fwhm: 1\n* gaussian_fraction: 1",
        ),
        ("VoigtModel", "* area: 2\n* center: 1e9\n* sigma: 0\n* gamma: 0.5"),
        ("LinearModel", "* slope: 1.2345678901234567\n* intercept: -0.0"),
    ],
)
def test_shapes_fixed_limits_and_precision(shape, fields):
    text = f"CONVENTIONS: continuous-1\nMODEL: p\nshape: {shape}\n{fields}\n"
    x = np.array([1e9 - 1, 1e9, 1e9 + 1])
    ds = scp.NDDataset(np.zeros(3), coordset=[scp.Coord(x, rounding=False)])
    opt = scp.Optimize(script=text).fit(ds)
    assert opt.result.n_varying_parameters == 0
    assert not opt.validate_script()
    restored = scp.Optimize(script=opt.script).fit(ds)
    np.testing.assert_array_equal(restored.result.fitted.data, opt.result.fitted.data)
    assert opt.initial_script == text


@pytest.mark.parametrize(
    "invalid,match",
    [
        ("CONVENTIONS: continuous-2\n", "version"),
        ("CONVENTIONS:\n", "version"),
        ("COMMON:\nCONVENTIONS: continuous-1\n", "before"),
        (SCRIPT + "CONVENTIONS: continuous-1\n", "once"),
        (SCRIPT.replace("0.4, 0.1, 0.9", "1 + 2"), "literal"),
        (SCRIPT.replace("0.4, 0.1, 0.9", "nan"), "literal"),
        (SCRIPT.replace("0.4, 0.1, 0.9", "0.4, 0.1"), "value"),
        (
            SCRIPT.replace("left_height / 2", "np.sqrt(shared)"),
            "supported|function|[Ee]xpression",
        ),
        (SCRIPT.replace("left_height / 2", "missing"), "Unknown"),
        (SCRIPT.replace("left_height / 2", "right_height"), "[Cc]ycl"),
        (SCRIPT.replace("* slope: 0.01", "* slope: 0.01\n* slope: 0.02"), "distinct"),
        (SCRIPT.replace("GaussianModel", "gaussianmodel"), "shape"),
        (SCRIPT.replace("* gamma: 0.25", "* gamma: 0.25\n* unit: 1"), "groups"),
        (SCRIPT.replace("MODEL: bg", "MODEL: left"), "distinct"),
    ],
)
def test_invalid_scripts_fail_before_fit_and_validate_as_errors(invalid, match):
    with pytest.raises(ValueError, match=match):
        scp.Optimize(script=invalid)
    errors = scp.Optimize().validate_script(invalid)
    assert errors
    assert errors[0].line >= 1
    assert errors[0].text


@pytest.mark.parametrize(
    "kwargs",
    [
        {"amplitude_mode": "height"},
        {"autobase": True},
        {"autoampl": True},
        {"warm_start": True},
        {"usermodels": {}},
        {"params": scp.Parameters()},
        {"model": scp.LinearModel()},
        {"peaks": []},
        {"parameters": {}},
        {"shared_parameters": {}},
        {"linear_amplitudes": True},
        {"solver_options": {}},
        {"parameter_coordinates": {"x": {}}},
        {"constraints": {"fixed": ["shared"]}},
    ],
)
def test_concurrent_or_incompatible_configuration_is_refused(kwargs):
    with pytest.raises(ValueError):
        scp.Optimize(script=SCRIPT, **kwargs)


LEGACY = """MODEL: p
shape: gaussianmodel
* ampl: 1
* pos: 0
* width: 1
"""


def test_legacy_marker_keeps_existing_fit_render_and_assignments():
    ds = scp.NDDataset([0.1, 0.2, 0.1], coordset=[scp.Coord([-1, 0, 1])])
    old = scp.Optimize(script=LEGACY, dry=True).fit(ds)
    marked = scp.Optimize(script="CONVENTIONS: legacy-1\n" + LEGACY, dry=True).fit(ds)
    assert marked.initial_script is None
    assert old.initial_script is None
    assert marked.script == "CONVENTIONS: legacy-1\n" + old.script
    np.testing.assert_array_equal(marked.result.fitted.data, old.result.fitted.data)
    assert not marked.validate_script()
    marked.script = LEGACY
    marked.dry = True
    marked.fit(ds)
    assert marked.script == old.script
    marked.script = "CONVENTIONS: legacy-1\n" + LEGACY
    marked.dry = True
    marked.fit(ds)
    assert marked.script == "CONVENTIONS: legacy-1\n" + old.script
    with pytest.raises(ValueError, match="another Optimize"):
        marked.script = SCRIPT


def test_crlf_comments_and_no_implicit_continuous_selection():
    text = SCRIPT.replace("\n", "\r\n")
    opt = scp.Optimize(script=text)
    assert opt.initial_script == text
    assert opt.script == text
    assert _script_conventions("# CONVENTIONS: continuous-1\n" + LEGACY)[0] is None
    with pytest.raises(ValueError):
        scp.Optimize(script=SCRIPT.replace("CONVENTIONS: continuous-1\n", ""))


def test_rendered_bound_is_faithful_and_uses_existing_bounds_policy():
    text = "CONVENTIONS: continuous-1\nMODEL: p\nshape: LinearModel\n$ slope: 1, 0, 2\n* intercept: 0\n"
    source = _parse_continuous_script(text)
    rendered = _render_continuous_script(source, {"p_slope": 2.0})
    assert "$ slope: 2.0, 0.0, 2.0" in rendered
    with pytest.raises(ValueError, match="strictly inside"):
        scp.Optimize(script=rendered, bounds_mode="transform")
    native = scp.Optimize(script=rendered)
    model = scp.LinearModel(prefix="p_")
    params = model.make_params(
        p_slope=scp.Parameter(2, min=0, max=2), p_intercept=scp.Parameter(0, vary=False)
    )
    reference = scp.Optimize(model=model, params=params, bounds_mode="native")
    ds = scp.NDDataset([0, 1, 2], coordset=[scp.Coord([0, 1, 2])])
    native.fit(ds)
    reference.fit(ds)
    assert (
        native.result.params["p_slope"].value
        == reference.result.params["p_slope"].value
    )


@pytest.mark.parametrize("expression", ["missing", "right_height", "np.sqrt(shared)"])
def test_expression_diagnostics_identify_owner_line(expression):
    errors = scp.Optimize().validate_script(
        SCRIPT.replace("left_height / 2", expression)
    )
    assert errors[0].line == 13
    assert "height" in errors[0].text
    assert "right_height" in errors[0].message


@pytest.mark.parametrize("expression", ["1 / 0", "1e308 ** 2"])
def test_initial_expression_domain_failures_are_reported(expression):
    text = SCRIPT.replace("left_height / 2", expression)
    with pytest.raises(ValueError):
        scp.Optimize(script=text)
    assert scp.Optimize().validate_script(text)


@pytest.mark.parametrize("common", [False, True])
def test_user_text_cannot_call_injected_voigt_functions(common):
    call = "voigtcenter6c6566745f(left_sigma,left_gamma)"
    if common:
        text = SCRIPT.replace("COMMON:", "COMMON:\n    > injected: " + call).replace(
            "$ intercept: 0.1, -0.5, 0.5", "> intercept: injected"
        )
    else:
        text = SCRIPT.replace("$ intercept: 0.1, -0.5, 0.5", "> intercept: " + call)
    with pytest.raises(ValueError, match="calls.*not permitted"):
        scp.Optimize(script=text)
    errors = scp.Optimize().validate_script(text)
    assert len(errors) == 1
    assert "calls" in errors[0].message
    assert "voigtcenter" in errors[0].text


@pytest.mark.parametrize(
    "literal", ["9" * 400, "9007199254740993", "1e-500", "1e309", "True", "None", "1j"]
)
@pytest.mark.parametrize("prefix", [">", "*"])
def test_source_literals_respect_qualified_float64(literal, prefix):
    text = f"CONVENTIONS: continuous-1\nMODEL: p\nshape: LinearModel\n{prefix} slope: {literal}\n* intercept: 0\n"
    with pytest.raises(ValueError):
        scp.Optimize(script=text)
    errors = scp.Optimize().validate_script(text)
    assert len(errors) == 1
    assert errors[0].line == 4
    assert "slope" in errors[0].text


@pytest.mark.parametrize("literal", ["9007199254740992", "5e-324", "0e-999", "-0.0"])
def test_representable_expression_literals_remain_available(literal):
    text = f"CONVENTIONS: continuous-1\nMODEL: p\nshape: LinearModel\n> slope: {literal}\n* intercept: 0\n"
    assert scp.Optimize().validate_script(text) == []
    assert scp.Optimize(script=text).initial_script == text


def test_deep_dependency_graph_is_a_contextual_error_with_timeout(tmp_path):
    code = """import spectrochempy as scp
text = ("CONVENTIONS: continuous-1\\nCOMMON:\\n"
        + "".join(f"> c{i}: c{i+1}\\n" for i in range(1100))
        + "* c1100: 1\\nMODEL: p\\nshape: LinearModel\\n> slope: c0\\n* intercept: 0\\n")
try:
    scp.Optimize(script=text)
except ValueError as error:
    assert "nesting depth" in str(error)
else:
    raise AssertionError("Expected a contextual declaration error")
errors = scp.Optimize().validate_script(text)
assert len(errors) == 1
assert errors[0].line >= 1
assert "nesting depth" in errors[0].message
assert "c0" in errors[0].message
"""
    env = dict(
        os.environ,
        SCP_CONFIG_HOME=str(tmp_path / "config"),
        MPLCONFIGDIR=str(tmp_path / "mpl"),
        MPLBACKEND="Agg",
    )
    env["PYTHONPATH"] = (
        str(Path(scp.__file__).resolve().parents[1])
        + os.pathsep
        + env.get("PYTHONPATH", "")
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
