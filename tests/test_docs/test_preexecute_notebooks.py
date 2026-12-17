"""Validate the separate notebook execution diagnostic without scientific data."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

nbformat = pytest.importorskip("nbformat")
pytest.importorskip("nbconvert")
pytest.importorskip("sphinx")

runner = importlib.import_module("docs.preexecute_notebooks")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    sources = tmp_path / "sources"
    sources.mkdir()
    manifest = tmp_path / "manifest.json"
    monkeypatch.setattr(runner, "SOURCES", sources)
    monkeypatch.setattr(runner, "MANIFEST", manifest)
    monkeypatch.setenv("JUPYTER_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setenv("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    return sources, manifest


def _notebook(source="print('executed')", **metadata):
    return nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(source)], metadata=metadata
    )


def test_scope_detects_unicode_notebook_and_its_rename(tmp_path):
    bash = shutil.which("bash")
    git = shutil.which("git")
    if bash is None or git is None:
        pytest.skip("This GitHub Actions classifier requires Bash and Git")

    def commit(*args):
        return subprocess.check_output(
            [git, "-c", "user.name=CI", "-c", "user.email=ci@example.invalid", *args],
            cwd=tmp_path,
            text=True,
        )

    selector = (
        Path(__file__).resolve().parents[2]
        / ".github/workflows/scripts/docs_execution_scope.sh"
    )
    commit("init", "-q")
    commit("commit", "--allow-empty", "-qm", "base")
    path = tmp_path / "docs/sources/notebook-é.ipynb"
    path.parent.mkdir(parents=True)
    path.touch()
    commit("add", ".")
    commit("commit", "-qm", "notebook")
    assert (
        subprocess.check_output(
            [bash, str(selector), "HEAD^", "HEAD"], cwd=tmp_path, text=True
        ).strip()
        == "true"
    )

    commit("mv", "docs/sources/notebook-é.ipynb", "moved.ipynb")
    commit("commit", "-qm", "move")
    assert (
        subprocess.check_output(
            [bash, str(selector), "HEAD^", "HEAD"], cwd=tmp_path, text=True
        ).strip()
        == "true"
    )


def test_static_notebook_render_overrides_execution_metadata(tmp_path):
    from sphinx.application import Sphinx

    source = tmp_path / "source"
    source.mkdir()
    (source / "conf.py").write_text(
        'extensions = ["nbsphinx"]\n'
        'master_doc = "index"\n'
        'nbsphinx_custom_formats = {".ipynb": '
        '"docs.preexecute_notebooks.read_unexecuted_notebook"}\n',
        encoding="utf-8",
    )
    notebook = _notebook(
        "raise AssertionError('must not execute')", nbsphinx={"execute": "always"}
    )
    notebook.cells.insert(0, nbformat.v4.new_markdown_cell("# Static notebook"))
    nbformat.write(notebook, source / "index.ipynb")

    output = tmp_path / "html"
    app = Sphinx(
        str(source),
        str(source),
        str(output),
        str(tmp_path / "doctrees"),
        "html",
        warningiserror=True,
    )
    app.build()

    assert app.statuscode == 0
    assert "must not execute" in (output / "index.html").read_text(encoding="utf-8")


def _write_manifest(sources, notebooks, **settings):
    defaults = {
        "execute": "auto",
        "kernel_name": "python3",
        "execute_arguments": [],
        "allow_errors": True,
        "timeout": 90,
    }
    defaults.update(settings)
    entries = {}
    for name, notebook in notebooks.items():
        path = sources / name
        nbformat.write(notebook, path)
        entries[name] = {
            "execute": runner._should_execute(notebook, defaults["execute"]),
            "input_sha256": runner._digest(path),
        }
    runner._save({"settings": defaults, "notebooks": entries})


def test_selection_preserves_nbsphinx_auto_and_metadata():
    notebook = _notebook()
    assert runner._should_execute(notebook, "auto")
    notebook.cells[0].execution_count = 1
    assert not runner._should_execute(notebook, "auto")
    notebook.metadata.nbsphinx = {"execute": "always"}
    assert runner._should_execute(notebook, "auto")
    notebook.metadata.nbsphinx.execute = "never"
    assert not runner._should_execute(notebook, "auto")
    assert not runner._should_execute(_notebook(""), "auto")
    notebook.metadata.nbsphinx.execute = "invalid"
    with pytest.raises(ValueError, match="Invalid"):
        runner._should_execute(notebook, "auto")


def test_prepare_uses_existing_preparation_and_configuration(workspace, monkeypatch):
    sources, manifest = workspace
    first = sources / "first.ipynb"
    excluded = sources / "excluded.ipynb"
    calls = []

    def prepare():
        calls.append("prepare")
        nbformat.write(_notebook(), first)
        nbformat.write(_notebook(), excluded)

    builder = SimpleNamespace(
        _prepare_build=prepare,
        _get_notebook_files=lambda: {first.with_suffix(""), excluded.with_suffix("")},
    )
    monkeypatch.setattr(runner, "BuildDocumentation", lambda: builder)
    settings = {
        "nbsphinx_execute": "auto",
        "nbsphinx_kernel_name": "python3",
        "nbsphinx_execute_arguments": ["--InlineBackend.rc={'figure.dpi': 96}"],
        "nbsphinx_allow_errors": True,
        "nbsphinx_timeout": 90,
        "sphinx_gallery_conf": {"plot_gallery": True},
        "exclude_patterns": ["excluded.ipynb"],
        "nbsphinx_exclude_patterns": [],
    }
    monkeypatch.setattr("sphinx.config.eval_config_file", lambda *_: settings)
    runner.prepare()
    result = json.loads(manifest.read_text())
    assert calls == ["prepare"]
    assert set(result["notebooks"]) == {"first.ipynb"}
    assert (
        result["settings"]["execute_arguments"]
        == settings["nbsphinx_execute_arguments"]
    )


def test_real_kernel_saves_outputs_cwd_and_allowed_errors(workspace):
    sources, manifest = workspace
    (sources / "input.txt").write_text("local input")
    notebook = _notebook(
        "import os\nfrom pathlib import Path\n"
        f"assert os.environ['PYTHONPATH'].split(os.pathsep)[0] == {str(runner.DOCS.parent / 'src')!r}\n"
        "print(Path('input.txt').read_text())"
    )
    notebook.cells.append(nbformat.v4.new_code_cell("raise ValueError('expected')"))
    _write_manifest(sources, {"sample.ipynb": notebook})
    runner.execute("sample.ipynb")
    saved = nbformat.read(sources / "sample.ipynb", as_version=4)
    assert saved.cells[0].outputs[0].text.strip() == "local input"
    assert saved.cells[1].outputs[0].ename == "ValueError"
    assert saved.metadata.nbsphinx.execute == "never"
    assert (
        json.loads(manifest.read_text())["notebooks"]["sample.ipynb"]["error_outputs"]
        == 1
    )
    runner.verify()
    with pytest.raises(RuntimeError, match="already processed"):
        runner.execute("sample.ipynb")


def test_real_kernels_isolate_preferences_between_notebooks(workspace, monkeypatch):
    sources, _ = workspace
    user_config = sources / "user-config"
    user_config.mkdir()
    user_preferences = user_config / "PlotPreferences.json"
    saved_preferences = json.dumps({"PlotPreferences": {"lines_linewidth": 7.5}})
    user_preferences.write_text(saved_preferences)
    monkeypatch.setenv("SCP_CONFIG_HOME", str(user_config))
    source = (
        "import os\n"
        "from pathlib import Path\n"
        "import spectrochempy as scp\n"
        "from spectrochempy.application.application import app\n"
        "prefs = scp.preferences\n"
        "assert prefs.lines.linewidth == "
        "app.plot_preferences.traits()['lines_linewidth'].default_value\n"
        "prefs.lines.linewidth = 9.5\n"
        "config_home = Path(os.environ['SCP_CONFIG_HOME'])\n"
        "assert (config_home / 'PlotPreferences.json').is_file()\n"
        "print(config_home)"
    )
    _write_manifest(
        sources,
        {"first.ipynb": _notebook(source), "second.ipynb": _notebook(source)},
        allow_errors=False,
    )
    config_homes = []
    for name in ("first.ipynb", "second.ipynb"):
        runner.execute(name)
        saved = nbformat.read(sources / name, as_version=4)
        output = next(
            output
            for output in saved.cells[0].outputs
            if output.output_type == "stream"
        )
        config_home = Path(output.text.strip())
        assert config_home != user_config
        assert not config_home.exists()
        assert os.environ["SCP_CONFIG_HOME"] == str(user_config)
        assert user_preferences.read_text() == saved_preferences
        config_homes.append(config_home)
    assert config_homes[0] != config_homes[1]


@pytest.mark.parametrize("inherited_config", [False, True])
def test_failure_stops_and_cannot_pass_verification(
    workspace, monkeypatch, inherited_config
):
    sources, _ = workspace
    _write_manifest(sources, {"sample.ipynb": _notebook()})
    if inherited_config:
        monkeypatch.setenv("SCP_CONFIG_HOME", str(sources))
    else:
        monkeypatch.delenv("SCP_CONFIG_HOME", raising=False)
    config_homes = []

    class FailingProcessor:
        def __init__(self, **kwargs):
            assert kwargs["timeout"] == 90
            assert kwargs["allow_errors"] is True

        def preprocess(self, *_):
            config_home = Path(os.environ["SCP_CONFIG_HOME"])
            assert config_home.is_dir()
            assert config_home != sources
            config_homes.append(config_home)
            raise TimeoutError("cell timeout")

    monkeypatch.setattr(runner, "ExecutePreprocessor", FailingProcessor)
    with pytest.raises(TimeoutError, match="cell timeout"):
        runner.execute("sample.ipynb")
    assert len(config_homes) == 1
    assert not config_homes[0].exists()
    assert os.environ.get("SCP_CONFIG_HOME") == (
        str(sources) if inherited_config else None
    )
    with pytest.raises(RuntimeError, match="incomplete"):
        runner.verify()


def test_metadata_overrides_and_skipped_notebooks(workspace, monkeypatch):
    sources, _ = workspace
    notebooks = {
        "sample.ipynb": _notebook(nbsphinx={"timeout": 3, "allow_errors": False}),
        "skip.ipynb": _notebook(nbsphinx={"execute": "never"}),
    }
    _write_manifest(sources, notebooks)
    calls = []

    class Processor:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def preprocess(self, notebook, resources):
            assert resources["metadata"]["path"] == str(sources)

    monkeypatch.setattr(runner, "ExecutePreprocessor", Processor)
    runner.execute("sample.ipynb")
    runner.execute("skip.ipynb")
    assert len(calls) == 1
    assert calls[0]["timeout"] == 3
    assert calls[0]["allow_errors"] is False
    runner.verify()
    with (sources / "sample.ipynb").open("a") as stream:
        stream.write("\n")
    with pytest.raises(RuntimeError, match="changed"):
        runner.verify()


@pytest.mark.parametrize(
    ("version", "version_type", "use_artifacts"),
    [
        ("prerelease", "branch", False),
        ("stable", "branch", False),
        ("42", "external", False),
        ("42", "external", True),
        ("latest", "branch", False),
        ("latest", "branch", True),
    ],
)
def test_rtd_commands_select_the_build_mode(version, version_type, use_artifacts):
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / ".readthedocs.yaml").read_text())
    commands = config["build"]["jobs"]["build"]["html"]
    env = {
        **os.environ,
        "READTHEDOCS_VERSION": version,
        "READTHEDOCS_VERSION_TYPE": version_type,
        "SCPY_RTD_GITHUB_RESULTS": "",
    }
    if os.name == "nt":
        pytest.skip("Read the Docs uses a POSIX shell")
    selected = [
        subprocess.check_output(
            [
                "sh",
                "-c",
                (
                    'python() { if [ "$*" = "-m docs.rtd_transfer selected" ]; '
                    f"then return {0 if use_artifacts else 1}; "
                    'else echo "$*"; fi; }; ' + command
                ),
            ],
            env=env,
            text=True,
        ).strip()
        for command in commands
    ]
    selected = [command for command in selected if command]
    if version_type == "external" or (version == "latest" and not use_artifacts):
        assert selected == [
            "-u docs/make.py html --no-exec --warning-is-error --no-data -j auto",
        ]
        return
    if use_artifacts:
        assert selected == ["-u -m docs.rtd_build"]
        return

    expected = sorted(
        path.with_suffix(".ipynb").relative_to(runner.SOURCES).as_posix()
        for path in runner.BuildDocumentation()._get_notebook_files()
    )
    assert expected
    assert selected == [
        "-u -m docs.preexecute_notebooks prepare",
        *(f"-u -m docs.preexecute_notebooks execute {name}" for name in expected),
        "-u -m docs.preexecute_notebooks verify",
        "-u docs/make.py html --warning-is-error --no-sync --no-data -j auto",
    ]


def test_documentation_clis_are_not_collected_as_notebook_examples():
    examples = importlib.import_module("tests.test_docs.test_py_in_docs")
    assert Path(runner.__file__).resolve() not in examples.scripts
    assert (
        Path(runner.__file__).with_name("ci_artifacts.py").resolve()
        not in examples.scripts
    )
    assert (
        Path(runner.__file__).with_name("rtd_build.py").resolve()
        not in examples.scripts
    )


@pytest.mark.parametrize("missing", [True, False])
def test_corn_skip_executes_other_cells_and_keeps_download_runnable(
    workspace, monkeypatch, missing
):
    sources, manifest = workspace
    notebook = _notebook("print('before Corn')")
    notebook.cells.extend(
        [
            nbformat.v4.new_code_cell(
                "raise RuntimeError('must not execute')"
                if missing
                else "print('Corn present')",
                metadata={"tags": ["requires-corn"]},
            ),
            nbformat.v4.new_code_cell("print('after Corn')"),
        ]
    )
    _write_manifest(sources, {"sample.ipynb": notebook})
    monkeypatch.setenv("SCPY_DOCS_CORN_UNAVAILABLE", "1" if missing else "0")
    monkeypatch.delenv("SCPY_CORN_DATA", raising=False)
    monkeypatch.delenv("SCPY_CORN_ZIP", raising=False)
    runner.execute("sample.ipynb")
    result = nbformat.read(sources / "sample.ipynb", as_version=4)
    code = [cell for cell in result.cells if cell.cell_type == "code"]
    assert code[0].outputs[0].text == "before Corn\n"
    assert code[-1].outputs[0].text == "after Corn\n"
    if missing:
        assert code[1].outputs == []
    else:
        assert code[1].outputs[0].text == "Corn present\n"
    assert code[1].metadata.tags == ["requires-corn"]
    entry = json.loads(manifest.read_text())["notebooks"]["sample.ipynb"]
    assert entry["skipped_corn_cells"] == int(missing)
    assert entry["error_outputs"] == 0
    runner.verify()


def test_corn_omission_does_not_catch_an_unrelated_cell_error(workspace, monkeypatch):
    from nbclient.exceptions import CellExecutionError

    sources, _manifest = workspace
    notebook = _notebook("raise ValueError('independent failure')")
    notebook.metadata.setdefault("nbsphinx", {})["allow_errors"] = False
    _write_manifest(sources, {"sample.ipynb": notebook})
    monkeypatch.setenv("SCPY_DOCS_CORN_UNAVAILABLE", "1")
    monkeypatch.delenv("SCPY_CORN_DATA", raising=False)
    monkeypatch.delenv("SCPY_CORN_ZIP", raising=False)
    with pytest.raises(CellExecutionError, match="independent failure"):
        runner.execute("sample.ipynb")
