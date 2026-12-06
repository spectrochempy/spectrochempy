# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""
Testing examples and notebooks (Py version) in docs.
This test is skipped by default as it's too slow and redundant with docs building process.
To run it explicitly, use: pytest tests/test_docs/test_py_in_docs.py --override-skip.
"""

import ast
import inspect
import subprocess
import sys
import tempfile
import traceback
from importlib.util import find_spec
from os import environ
from pathlib import Path

import matplotlib as mpl
import pytest
from traitlets import import_item

import spectrochempy as scp
from docs.corn_data import remote_inputs
from docs.corn_data import stage_example_input

pytestmark = [
    pytest.mark.slow,
    #    pytest.mark.skip(reason="Too slow and redundant with docs building process"),
]

NETWORK_URL_PATTERNS = [
    "eigenvector.com",
]

repo = Path(__file__).parent.parent.parent

# Get example files list at module level
example_files = list((repo / "src" / "spectrochempy" / "examples").glob("**/*.py"))
example_files = [
    example
    for example in example_files
    if example.stem != "__init__" and "checkpoint" not in str(example)
]

# Get nbsphinx scripts
scripts = list((repo / "docs").glob("**/*.py"))
scripts = [
    script
    for script in scripts
    if not any(
        x in str(script)
        for x in [
            "checkpoint",
            "make.py",
            "conf.py",
            "apigen.py",
            "preexecute_notebooks.py",
            "ci_artifacts.py",
            "build_diagnostics.py",
            "rtd_build.py",
            "rtd_transfer.py",
            "corn_data.py",
            "gallery",
            # Command-line utilities require arguments and are not runnable
            # example scripts.
            "tools/check_html_links.py",
        ]
    )
]


def _plugin_available(name):
    return find_spec(name) is not None


def _plugin_required_by(path):
    """Determine which (if any) optional plugin an example or script needs."""
    text = path.read_text(encoding="utf8")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            if not any(
                isinstance(target, ast.Name) and target.id == "OPTIONAL_PLUGIN"
                for target in node.targets
            ):
                continue
            if isinstance(node.value, ast.Constant) and isinstance(
                node.value.value, str
            ):
                return node.value.value

    markers = {
        "spectrochempy_nmr": "read_topspin",
        "spectrochempy_iris": "spectrochempy_iris",
        "spectrochempy_cantera": "spectrochempy_cantera",
    }
    for plugin_name, marker in markers.items():
        if marker in text:
            return plugin_name
    return None


def _requires_external_network(path):
    """Check if a script requires external network access to run."""
    text = path.read_text(encoding="utf8")
    for pattern in NETWORK_URL_PATTERNS:
        if pattern in text:
            return pattern
    return None


NETWORK_ERROR_PATTERNS = [
    "URLError",
    "ConnectionError",
    "ConnectionRefusedError",
    "ConnectionResetError",
    "TimeoutError",
    "timed out",
    "Temporary failure in name resolution",
    "getaddrinfo failed",
    "Name or service not known",
    "No route to host",
    "Network is unreachable",
    "Cannot connect to host",
    "Remote end closed connection",
    "EOF occurred in violation of protocol",
    "SSL: CERTIFICATE_VERIFY_FAILED",
    "Name or service not known",
    "Failed to establish a new connection",
]


def _looks_like_external_network_failure(error_text, network_marker):
    """
    Determine if a failure is likely due to external network unavailability.

    Returns ``True`` only when *error_text* contains patterns consistent with
    an external network failure **and** the script is known to require external
    network access (*network_marker* is not ``None``).

    Parameters
    ----------
    error_text : str or None
        The error output (stderr or exception string).
    network_marker : str or None
        The network URL pattern detected in the script, or ``None``.

    Returns
    -------
    bool
    """
    if not network_marker:
        return False
    error_text = error_text or ""
    if "CornInputError:" in error_text:
        return False

    # FileNotFoundError is ambiguous (local file vs network URL)
    # Only treat as network failure if the path looks like a URL
    if "FileNotFoundError" in error_text:
        if "http://" in error_text.lower() or "https://" in error_text.lower():
            return True
        if network_marker.lower() in error_text.lower():
            return True
        return False

    for pattern in NETWORK_ERROR_PATTERNS:
        if pattern.lower() in error_text.lower():
            return True

    # As a last保守 check: if the network marker domain appears in the error
    # text alongside a failure context, treat as network failure
    if network_marker.lower() in error_text.lower():
        return True

    return False


def _exception_chain_text(error):
    """Describe exception causes without including source lines from tracebacks."""
    messages = []
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        messages.append(f"{type(error).__name__}: {error}")
        if error.__cause__ is not None:
            error = error.__cause__
        elif not error.__suppress_context__:
            error = error.__context__
        else:
            break
    return "\n".join(messages)


def nbsphinx_script_run(path):
    import matplotlib

    matplotlib.use("Agg")  # Force non-interactive backend before any other imports

    pipe = None
    so = None
    serr = None
    try:
        import os

        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"  # Set backend through environment as well
        with tempfile.TemporaryDirectory(prefix="scp-doc-script-") as directory:
            env["SCP_CONFIG_HOME"] = str(Path(directory) / "config")
            env["MPLCONFIGDIR"] = str(Path(directory) / "matplotlib")
            Path(env["SCP_CONFIG_HOME"]).mkdir()
            bootstrap = (
                inspect.getsource(_exception_chain_text)
                + """
import runpy
import sys
import traceback
from pathlib import Path
import spectrochempy as scp

sys.path.insert(0, sys.argv.pop(1))
from corn_data import remote_inputs

scp.preferences.datadir = sys.argv.pop(1)
sys.argv = sys.argv[1:]
sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
try:
    with remote_inputs():
        runpy.run_path(sys.argv[0], run_name="__main__")
except Exception as error:
    traceback.print_exc()
    print("SCPY_SCRIPT_EXCEPTION_CHAIN=" + _exception_chain_text(error), file=sys.stderr)
    raise SystemExit(1) from None
"""
            )
            pipe = subprocess.Popen(  # noqa: S603
                [
                    sys.executable,
                    "-c",
                    bootstrap,
                    str(repo / "docs"),
                    str(scp.preferences.datadir),
                    str(path),
                    "--nodisplay",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf8",
                env=env,
            )
            (so, serr) = pipe.communicate()
    except Exception as e:
        print(f"An error occurred while running the script {path}: {e}")

    return pipe.returncode, so, serr


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="does not run well on windows - to be investigated",
)
@pytest.mark.parametrize(
    "script",
    sorted(scripts, key=lambda script: script.stem),
    ids=lambda x: x.stem,
)
def test_nbsphinx_script_(script):
    # some test will failed due to the magic commands or for other known reasons
    # SKIP THEM
    name = script.name
    if name in []:
        return
    required = _plugin_required_by(script)
    if required and not _plugin_available(required):
        pytest.skip(f"requires the optional {required} plugin")

    network_marker = _requires_external_network(script)

    e, message, err = nbsphinx_script_run(script)
    # this give unicoderror on workflow with window
    if e:
        error_text = (err or "").rsplit("SCPY_SCRIPT_EXCEPTION_CHAIN=", 1)[-1]
        if _looks_like_external_network_failure(error_text, network_marker):
            pytest.skip(f"external network ({network_marker}) not reachable")
        error_msg = f"Error in script: {script}\n"
        error_msg += f"Return code: {e}\n"
        error_msg += f"Standard output:\n{message}\n"
        if err:
            error_msg += f"Error output:\n{err}\n"
        pytest.fail(error_msg)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="does not run well on windows - to be investigated",
)
@pytest.mark.parametrize(
    "example", sorted(example_files, key=lambda x: x.stem), ids=lambda x: x.stem
)
def test_examples(example):
    """Test example files."""
    required = _plugin_required_by(example)
    if required and not _plugin_available(required):
        pytest.skip(f"requires the optional {required} plugin")

    network_marker = _requires_external_network(example)

    scp.NO_DISPLAY = True
    mpl.use("agg", force=True)

    # set test file and folder in environment
    DATADIR = scp.pathclean(scp.preferences.datadir)
    environ["TEST_FILE"] = str(DATADIR / "irdata" / "nh4y-activation.spg")
    environ["TEST_FOLDER"] = str(DATADIR / "irdata" / "subdir")
    environ["TEST_NMR_FOLDER"] = str(
        DATADIR / "nmrdata" / "bruker" / "tests" / "nmr" / "topspin_2d"
    )

    parts = list(example.parts)
    parts[-1] = parts[-1][0:-3]
    sel = parts[-parts[::-1].index("spectrochempy") - 1 :]
    module = ".".join(sel)

    original_datadir = scp.preferences.datadir
    with tempfile.TemporaryDirectory(prefix="scp-example-input-") as directory:
        input_directory = stage_example_input(example, directory)
        if input_directory is not None:
            scp.preferences.datadir = input_directory
        try:
            with remote_inputs():
                import_item(module)
        except Exception as e:
            error_text = _exception_chain_text(e)
            if _looks_like_external_network_failure(error_text, network_marker):
                pytest.skip(f"external network ({network_marker}) not reachable")
            error_msg = f"Error in example: {example}\n"
            error_msg += f"Module: {module}\n"
            error_msg += f"Exception: {type(e).__name__}: {e}\n"
            error_msg += f"Traceback:\n{''.join(traceback.format_exception(e))}\n"
            pytest.fail(error_msg)
        finally:
            scp.preferences.datadir = original_datadir


# --------------------------------------------------------------------------------------
# Unit tests for helper functions (not marked slow — run directly)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("contents", [None, b"", b"not a MAT or ZIP file"])
@pytest.mark.parametrize(
    ("variable", "url"),
    [
        ("SCPY_CORN_DATA", "https://www.eigenvector.com/data/Corn/corn.mat"),
        (
            "SCPY_CORN_ZIP",
            "https://eigenvector.com/wp-content/uploads/2019/06/corn.mat_.zip",
        ),
    ],
)
def test_script_runner_rejects_broken_configured_input(
    tmp_path, monkeypatch, variable, url, contents
):
    missing = tmp_path / "eigenvector.com" / "missing-input"
    missing.parent.mkdir()
    if contents is not None:
        missing.write_bytes(contents)
    monkeypatch.setenv(variable, str(missing))
    script = tmp_path / "example.py"
    script.write_text(f"import spectrochempy as scp\nscp.read({url!r}, merge=False)\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(pytest.fail.Exception) as caught:
        test_nbsphinx_script_(script)
    if contents is None:
        assert "missing-input" in str(caught.value)
    elif not contents:
        assert "Configured Corn fixture is empty" in str(caught.value)


@pytest.mark.parametrize("subprocess_runner", [False, True])
@pytest.mark.parametrize("configured", ["SCPY_CORN_DATA", "SCPY_CORN_ZIP"])
def test_runner_skips_unconfigured_network_failure(
    tmp_path, monkeypatch, subprocess_runner, configured
):
    import runpy

    monkeypatch.delenv("SCPY_CORN_DATA", raising=False)
    monkeypatch.delenv("SCPY_CORN_ZIP", raising=False)
    monkeypatch.setenv(configured, str(tmp_path / "unused-input"))
    url = (
        "https://eigenvector.com/wp-content/uploads/2019/06/corn.mat_.zip"
        if configured == "SCPY_CORN_DATA"
        else "https://www.eigenvector.com/data/Corn/corn.mat"
    )
    example = tmp_path / "spectrochempy" / "examples" / "example.py"
    example.parent.mkdir(parents=True)
    example.write_text(f"raise ConnectionError({url!r} + ': Network is unreachable')\n")
    monkeypatch.setitem(
        globals(), "import_item", lambda module: runpy.run_path(example)
    )
    runner = test_nbsphinx_script_ if subprocess_runner else test_examples
    with pytest.raises(pytest.skip.Exception, match="external network"):
        runner(example)


@pytest.mark.parametrize("explicit_cause", [False, True])
@pytest.mark.parametrize("network_source", [False, True])
@pytest.mark.parametrize("network_error", [False, True])
def test_example_import_classifies_chained_failure(
    tmp_path, monkeypatch, explicit_cause, network_source, network_error
):
    example = tmp_path / "spectrochempy" / "examples" / "example.py"
    example.parent.mkdir(parents=True)
    example.write_text(
        'url = "https://www.eigenvector.com/data/Corn/corn.mat"'
        if network_source
        else 'filename = "local_data.mat"'
    )

    def failed_import(module):
        try:
            if network_error:
                raise ConnectionError(
                    "https://www.eigenvector.com/data/Corn/corn.mat: Network is unreachable"
                )
            raise ValueError("bad local data shape")
        except Exception as error:
            if explicit_cause:
                raise FileNotFoundError from error
            raise FileNotFoundError  # noqa: B904

    monkeypatch.setitem(globals(), "import_item", failed_import)
    monkeypatch.setitem(globals(), "environ", {})
    monkeypatch.setattr(scp, "NO_DISPLAY", True)
    expected = (
        pytest.skip.Exception
        if network_source and network_error
        else pytest.fail.Exception
    )
    with pytest.raises(expected) as caught:
        test_examples(example)
    if network_source and network_error:
        assert "external network (eigenvector.com) not reachable" in str(caught.value)
    else:
        assert "FileNotFoundError" in str(caught.value)
        cause = "Network is unreachable" if network_error else "bad local data shape"
        assert cause in str(caught.value)


def test_unit__requires_external_network(tmp_path):
    """_requires_external_network detects eigenvector.com in script text."""
    p = tmp_path / "script.py"
    p.write_text('scp.read("http://www.eigenvector.com/data/Corn/corn.mat")')
    assert _requires_external_network(p) == "eigenvector.com"

    p2 = tmp_path / "no_network.py"
    p2.write_text("x = 1 + 1")
    assert _requires_external_network(p2) is None


def test_example_import_keeps_local_failure_with_url_in_source(tmp_path, monkeypatch):
    import runpy

    example = tmp_path / "spectrochempy" / "examples" / "example.py"
    example.parent.mkdir(parents=True)
    example.write_text(
        "def read(url):\n"
        "    raise FileNotFoundError('local calibration.mat')\n"
        "read('https://www.eigenvector.com/data/Corn/corn.mat')\n"
    )
    monkeypatch.setitem(
        globals(), "import_item", lambda module: runpy.run_path(example)
    )
    monkeypatch.setitem(globals(), "environ", {})
    monkeypatch.setattr(scp, "NO_DISPLAY", True)
    with pytest.raises(pytest.fail.Exception, match="local calibration.mat"):
        test_examples(example)


def test_unit_exception_chain_respects_suppression_and_cycles():
    network = ConnectionError("Network is unreachable")
    local = FileNotFoundError("local calibration.mat")
    local.__context__ = network
    local.__suppress_context__ = True
    assert _exception_chain_text(local) == "FileNotFoundError: local calibration.mat"

    local.__cause__ = network
    network.__cause__ = local
    text = _exception_chain_text(local)
    assert text.count("FileNotFoundError") == 1
    assert text.count("ConnectionError") == 1


def test_unit__looks_like_external_network_failure_FileNotFoundError_with_url():
    """FileNotFoundError containing http/https URL is a network failure."""
    assert _looks_like_external_network_failure(
        'FileNotFoundError: [Errno 2] No such file or directory: "http://www.eigenvector.com/data/Corn/corn.mat"',
        "eigenvector.com",
    )


def test_unit__looks_like_external_network_failure_FileNotFoundError_no_url():
    """FileNotFoundError without URL is NOT a network failure."""
    assert not _looks_like_external_network_failure(
        'FileNotFoundError: [Errno 2] No such file or directory: "local_data.mat"',
        "eigenvector.com",
    )


def test_unit__looks_like_external_network_failure_no_marker():
    """Without a network marker, no error is considered network failure."""
    assert not _looks_like_external_network_failure(
        "FileNotFoundError: http://example.com/data.mat",
        None,
    )


def test_unit__looks_like_external_network_failure_connection_errors():
    """Connection/Timeout/DNS errors are network failures (with marker)."""
    for err_text in [
        "URLError: <urlopen error [Errno -2] Name or service not known>",
        "TimeoutError: timed out",
        "ConnectionRefusedError: [Errno 111] Connection refused",
        "Temporary failure in name resolution",
        "getaddrinfo failed",
        "No route to host",
        "Network is unreachable",
        "Failed to establish a new connection",
    ]:
        assert _looks_like_external_network_failure(
            err_text, "eigenvector.com"
        ), f"expected network failure for: {err_text}"


def test_unit__looks_like_external_network_failure_non_network():
    """AssertionError, ValueError, ShapeError are NOT network failures."""
    for err_text in [
        "AssertionError: assert 1 == 2",
        "ValueError: operands could not be broadcast together with shapes (3,) (4,)",
        "TypeError: 'NoneType' object is not iterable",
    ]:
        assert not _looks_like_external_network_failure(
            err_text, "eigenvector.com"
        ), f"expected NOT network failure for: {err_text}"


def test_unit__looks_like_external_network_failure_none_text():
    """None error text does not crash and returns False."""
    assert not _looks_like_external_network_failure(None, "eigenvector.com")
    assert not _looks_like_external_network_failure(None, None)


def test_doc_script_inherits_data_directory(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "marker.txt").write_text("selected fixture", encoding="utf-8")
    script = tmp_path / "read_data.py"
    script.write_text(
        "import spectrochempy as scp\n"
        "assert (scp.preferences.datadir / 'marker.txt').read_text() == 'selected fixture'\n"
    )
    original_datadir = scp.preferences.datadir
    try:
        scp.preferences.datadir = data
        status, output, errors = nbsphinx_script_run(script)
    finally:
        scp.preferences.datadir = original_datadir
    assert status == 0, output + errors


@pytest.mark.parametrize("to_mpl", [False, True])
def test_doc_script_generated_styles_are_isolated(tmp_path, to_mpl):
    script = tmp_path / "generate_style.py"
    script.write_text(
        "import os\n"
        "import sys\n"
        "from pathlib import Path\n"
        "import matplotlib as mpl\n"
        "import spectrochempy as scp\n"
        "assert sys.argv == [__file__, '--nodisplay']\n"
        "scp.preferences.font.size = 23\n"
        f"scp.preferences.makestyle('runner_isolation', to_mpl={to_mpl!r})\n"
        "generated = Path(os.environ['SCP_CONFIG_HOME']) / 'stylesheets' / 'runner_isolation.mplstyle'\n"
        "assert generated.is_file()\n"
        f"assert (Path(mpl.get_configdir()) / 'stylelib' / generated.name).is_file() == {to_mpl!r}\n"
        "scp.preferences.reset()\n"
        "scp.preferences.style = 'runner_isolation'\n"
        "assert scp.preferences.font.size == 23\n"
        "print('GENERATED_STYLE=' + str(generated))\n"
    )
    original = Path(scp.preferences.stylesheets) / "runner_isolation.mplstyle"
    assert not original.exists()
    status, output, errors = nbsphinx_script_run(script)
    assert status == 0, errors
    generated = next(
        line.removeprefix("GENERATED_STYLE=")
        for line in output.splitlines()
        if line.startswith("GENERATED_STYLE=")
    )
    assert not Path(generated).exists()
    assert not original.exists()


@pytest.mark.parametrize(
    "raise_statement",
    ["raise FileNotFoundError", "raise FileNotFoundError from error"],
)
def test_doc_script_preserves_network_exception_chain(tmp_path, raise_statement):
    script = tmp_path / "network_failure.py"
    script.write_text(
        "from urllib.error import URLError\n"
        "try:\n"
        "    raise URLError('https://www.eigenvector.com/data/Corn/corn.mat: Network is unreachable')\n"
        "except URLError as error:\n"
        f"    {raise_statement}\n"
    )
    status, output, errors = nbsphinx_script_run(script)
    assert status == 1, output + errors
    assert "URLError:" in errors
    assert "Network is unreachable" in errors
    assert "FileNotFoundError" in errors
    assert _looks_like_external_network_failure(errors, "eigenvector.com")
    assert not _looks_like_external_network_failure(errors, None)


@pytest.mark.parametrize(
    "source",
    [
        "raise FileNotFoundError('local_data.mat')",
        "try:\n"
        "    raise ValueError('bad shape')\n"
        "except ValueError as error:\n"
        "    raise FileNotFoundError('local_data.mat') from error",
    ],
)
def test_doc_script_local_failure_is_not_network_failure(tmp_path, source):
    script = tmp_path / "local_failure.py"
    script.write_text(source)
    status, output, errors = nbsphinx_script_run(script)
    assert status == 1, output + errors
    assert "FileNotFoundError" in errors
    assert "local_data.mat" in errors
    assert not _looks_like_external_network_failure(errors, "eigenvector.com")


@pytest.mark.parametrize("status", [0, 7])
def test_doc_script_preserves_exit_status_and_output(tmp_path, status):
    script = tmp_path / "exit_script.py"
    script.write_text(f"print('script output')\nraise SystemExit({status})\n")
    actual, output, errors = nbsphinx_script_run(script)
    assert actual == status, output + errors
    assert "script output" in output
    assert "Traceback" not in errors
