"""Bound legacy expression evaluation so a prefix regression cannot hang pytest."""

import json
import subprocess
import sys
import textwrap

import numpy as np
import pytest


def isolated_results(body):
    code = """
import json
import numpy as np
import spectrochempy as scp
from spectrochempy.analysis.curvefitting._modelspec import _resolve_expression
print('resolver-ready', flush=True)
""" + textwrap.dedent(body)
    try:
        process = subprocess.run(
            [sys.executable, "-u", "-c", code],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        pytest.fail(
            f"Legacy expression subprocess exceeded 60 seconds: {error.stdout!r}"
        )
    assert process.returncode == 0, process.stderr
    lines = [line for line in process.stdout.splitlines() if line.startswith("RESULT:")]
    assert len(lines) == 1, process.stdout
    return json.loads(lines[0][len("RESULT:") :])


@pytest.fixture(scope="module")
def resolved_expressions():
    return isolated_results(
        """
from copy import deepcopy
from spectrochempy.analysis.curvefitting._modelspec import _FitModelSpec, _ParamSpec, prepare_model
from spectrochempy.analysis.curvefitting._parameter_plan import _compile_parameter_plan
cases = [
    ('sqrt(source)', 4), ('np.sqrt(source)', 4),
    ('sqrt(source)+np.sqrt(source)', 4), ('sqrt(sqrt(source))', 16),
    ('exp(log(source))', 2), ('np.exp(np.log(source))', 2),
    ('abs(source)', -2), ('np.abs(source)', -2),
    ('sin(pi/2)+np.cos(0)', 1), ('source+pi+np.pi', 1),
    ('source**2', -2), ('(-source)**2', -2), ('sqrt((source)**2)', -2),
    ('np.float64(source)', 2), ('sqrt(source)+sqrtx', 4),
]
result = {'values': [_resolve_expression(expr, {'source': value, 'sqrtx': 7}) for expr, value in cases]}
result['parameter_priority'] = _resolve_expression('pi', {'pi': 7})
result['forward_alias'] = _resolve_expression('sqrt(alias)', {'alias': 'sqrt(source)', 'source': 16})
with np.errstate(all='ignore'):
    result['nan'] = bool(np.isnan(_resolve_expression('sqrt(source)', {'source': -1})))
    result['neginf'] = bool(np.isneginf(_resolve_expression('np.log(source)', {'source': 0})))
result['errors'] = []
for expr in ('missing', 'sqrt()', '1/source'):
    try:
        _resolve_expression(expr, {'source': 0})
    except Exception as error:
        result['errors'].append(type(error).__name__)
    else:
        raise AssertionError(expr)
spec = _FitModelSpec(common_params={
    'chained': _ParamSpec('chained', vary=False, reference='linked+sqrt(source)'),
    'linked': _ParamSpec('linked', vary=False, reference='sqrt(source)'),
    'source': _ParamSpec('source', 4.0),
})
before = deepcopy(spec)
plan = _compile_parameter_plan(spec)
assert plan.fallback and plan.vector_compatible
assert plan.fallback_reason == 'unsupported_expression_syntax'
for value in (4.0, 9.0):
    trial = deepcopy(spec)
    trial.common_params['source'].value = value
    prepared = plan.resolve(trial)
    assert prepared.common_params['linked'].value == np.sqrt(value)
    assert prepared.common_params['chained'].value == 2*np.sqrt(value)
    assert trial.common_params['linked'].reference == 'sqrt(source)'
assert spec.common_params['source'].value == before.common_params['source'].value
assert spec.common_params['linked'].reference == before.common_params['linked'].reference
result['plan_copy'] = True
for expression in ('sqrt(source)', 'exp(source)', 'log(source)'):
    model = scp.LinearModel()
    params = model.make_params()
    params.add('source', value=4, vary=False)
    params['slope'].set(expr=expression)
    try:
        scp.Optimize(model=model, params=params)
    except ValueError as error:
        assert 'parentheses only' in str(error)
    else:
        raise AssertionError('Public Python expression language changed')
result['public_calls_rejected'] = True
print('RESULT:' + json.dumps(result))
"""
    )


@pytest.mark.parametrize(
    "index, expected",
    list(enumerate([2, 2, 4, 2, 2, 2, 2, 2, 2, 1 + 2 * np.pi, -4, 4, 2, 2, 9])),
)
def test_legacy_numpy_names_terminate_and_keep_numeric_meaning(
    resolved_expressions, index, expected
):
    assert resolved_expressions["values"][index] == pytest.approx(expected)


def test_parameter_priority_aliases_and_numpy_domains_remain_legacy(
    resolved_expressions,
):
    assert resolved_expressions["parameter_priority"] == 7
    assert resolved_expressions["forward_alias"] == 2
    assert resolved_expressions["nan"]
    assert resolved_expressions["neginf"]
    assert resolved_expressions["errors"] == [
        "NameError",
        "TypeError",
        "ZeroDivisionError",
    ]
    assert resolved_expressions["plan_copy"]
    assert resolved_expressions["public_calls_rejected"]


@pytest.mark.parametrize("bounds_mode", ["transform", "native"])
def test_common_function_links_fit_masked_descending_data(bounds_mode):
    result = isolated_results(
        f"bounds_mode = {bounds_mode!r}\n"
        + r"""
def baseline(x, slope, intercept):
    return slope*x + intercept
x = np.linspace(-1, 1, 31)[::-1]
y = 2*x + 0.2 + 0.001*np.cos(7*x)
source = scp.NDDataset(y, coordset=[scp.Coord(x)])
source[3:5] = scp.MASKED
result = []
for expression, expected in (('sqrt(source)', 4), ('np.exp(source)', np.log(2)), ('log(source)', np.exp(2)), ('sqrt(alias)', 16), ('np.sqrt(np.sqrt(source))', 16)):
    opt = scp.Optimize(usermodels={'personal':baseline}, autobase=False, autoampl=False,
                       amplitude_mode='area', bounds_mode=bounds_mode)
    opt.script = ('COMMON:\n$ source: 1, 0.1, 64\n> alias: sqrt(source)\nMODEL: line\nshape: personal\n'
                  '> slope: ' + expression + '\n$ intercept: 0, -1, 1')
    opt.fit(source)
    result.append({'expression':expression, 'actual':float(opt.fp['source']),
                   'expected':float(expected), 'fitted':opt.result.fitted.data.tolist(),
                   'success':bool(opt.result.diagnostics['success']),
                   'covariance':opt.result.covariance is not None})
print('RESULT:' + json.dumps(result))
"""
    )
    for fit in result:
        assert fit["success"]
        assert fit["covariance"]
        assert fit["actual"] == pytest.approx(fit["expected"], rel=2e-3)
    for fit in result[1:]:
        np.testing.assert_allclose(fit["fitted"], result[0]["fitted"], atol=2e-6)


@pytest.mark.parametrize("bounds_mode", ["transform", "native"])
def test_common_numpy_cycles_fail_promptly_via_fit(bounds_mode):
    result = isolated_results(
        f"bounds_mode = {bounds_mode!r}\n"
        + r"""
def baseline(x, slope, intercept):
    return slope*x + intercept
source = scp.NDDataset([0.0, 1.0, 2.0], coordset=[scp.Coord([0.0, 1.0, 2.0])])
cycles = [
    ('> first: sqrt(second)\n> second: first', ['first', 'second']),
    ('> first: np.sqrt(second)\n> second: third\n> third: first', ['first', 'second', 'third']),
    ('> first: sqrt(first)', ['first']),
]
result = []
for common, names in cycles:
    opt = scp.Optimize(usermodels={'personal': baseline}, autobase=False, autoampl=False,
                       amplitude_mode='area', bounds_mode=bounds_mode)
    opt.script = ('COMMON:\n' + common + '\nMODEL: line\nshape: personal\n'
                  '> slope: first\n$ intercept: 0, -1, 1')
    try:
        opt.fit(source)
    except ValueError as error:
        message = str(error)
        assert 'Circular' in message and 'COMMON' in message, message
        assert all(name in message for name in names), message
        result.append(message)
    else:
        raise AssertionError('Cyclic COMMON fit unexpectedly succeeded')
print('RESULT:' + json.dumps(result))
"""
    )
    assert len(result) == 3
