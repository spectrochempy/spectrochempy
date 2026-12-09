"""Exercise release preparation shell steps without GitHub or package uploads."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[3]
WORKFLOWS = ROOT / ".github" / "workflows"
VERSION_STEPS = [
    ("validate_release_artifacts.yml", "detect-version", "Determine core version"),
    (
        "build_package.yml",
        "build-and-publish_pypi",
        "Determine core version for PyPI build",
    ),
    (
        "build_package.yml",
        "build_and_publish_conda_package",
        "Determine core version for conda build",
    ),
]
requires_bash = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None,
    reason="Release workflow shell steps run on Ubuntu with Bash",
)


def workflow_steps(filename, job):
    workflow = yaml.safe_load((WORKFLOWS / filename).read_text())
    return workflow["jobs"][job]["steps"]


def named_step(filename, job, name):
    return next(s for s in workflow_steps(filename, job) if s.get("name") == name)


@requires_bash
@pytest.mark.parametrize(("filename", "job", "name"), VERSION_STEPS)
@pytest.mark.parametrize(
    ("ref", "head", "expected"),
    [
        ("spectrochempy-v1.5.0rc1", "", "1.5.0rc1"),
        ("123/merge", "release/1.5.0rc2", "1.5.0rc2"),
        ("123/merge", "release/1.5.0", "1.5.0"),
        ("master", "master", "dev"),
        ("123/merge", "release/not-a-version", None),
    ],
)
def test_artifact_version_selection(tmp_path, filename, job, name, ref, head, expected):
    step = named_step(filename, job, name)
    script = "\n".join(
        line for line in step["run"].splitlines() if " -m pip install " not in line
    )
    output = tmp_path / "github-output"
    env = {
        **os.environ,
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        "GITHUB_REF_NAME": ref,
        "RELEASE_HEAD_REF": head,
        "RELEASE_VERSION": "",
        "GITHUB_OUTPUT": str(output),
        "GITHUB_ENV": str(output),
    }
    result = subprocess.run(
        ["bash", "-eu", "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if expected is None:
        assert result.returncode != 0
        assert not output.exists()
    else:
        assert result.returncode == 0, result.stderr
        version = output.read_text().strip().split("=", 1)[1]
        if expected == "dev":
            assert ".dev" in version
        else:
            assert version == expected


@requires_bash
def test_manual_validation_uses_requested_candidate(tmp_path):
    step = named_step(
        "validate_release_artifacts.yml", "detect-version", "Determine core version"
    )
    script = "\n".join(
        line for line in step["run"].splitlines() if " -m pip install " not in line
    )
    output = tmp_path / "github-output"
    env = {
        **os.environ,
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        "GITHUB_REF_NAME": "master",
        "RELEASE_HEAD_REF": "master",
        "RELEASE_VERSION": "1.5.0rc3",
        "GITHUB_OUTPUT": str(output),
    }
    result = subprocess.run(
        ["bash", "-eu", "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert output.read_text().strip() == "core_version=1.5.0rc3"


@pytest.mark.parametrize("version", ["1.5.0rc1", "1.5.0"])
def test_conda_validation_recipe_uses_detected_version(tmp_path, version):
    step = named_step(
        "validate_release_artifacts.yml", "validate-core-conda", "Generate conda recipe"
    )
    assert step["env"]["SETUPTOOLS_SCM_PRETEND_VERSION"] == (
        "${{ needs.detect-version.outputs.core_version }}"
    )
    scripts = tmp_path / ".github" / "workflows" / "scripts"
    scripts.mkdir(parents=True)
    shutil.copy(ROOT / "pyproject.toml", tmp_path)
    shutil.copy(ROOT / "README.md", tmp_path)
    shutil.copy(WORKFLOWS / "scripts" / "generate_conda_recipe.py", scripts)
    shutil.copytree(WORKFLOWS / "scripts" / "templates", scripts / "templates")
    env = {
        **os.environ,
        "SETUPTOOLS_SCM_PRETEND_VERSION": version,
    }
    result = subprocess.run(
        [sys.executable, str(scripts / "generate_conda_recipe.py")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    recipe = yaml.safe_load((tmp_path / "recipe" / "recipe.yaml").read_text())
    assert recipe["package"]["version"] == version
    assert f"SETUPTOOLS_SCM_PRETEND_VERSION={version}" in recipe["build"]["script"]


@requires_bash
@pytest.mark.parametrize(
    ("version", "confirmed", "accepted"),
    [
        ("1.5.0rc1", "false", True),
        ("1.5.0rc1", "true", True),
        ("1.5.0", "false", False),
        ("1.5.0", "true", True),
        ("invalid", "true", False),
    ],
)
def test_zenodo_confirmation_is_required_only_for_finals(version, confirmed, accepted):
    step = named_step(
        "prepare_new_release.yml",
        "Prepare_new_release",
        "Check Zenodo integration is enabled",
    )
    env = {
        **os.environ,
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
        "RELEASE_VERSION": version,
        "CONFIRM_ZENODO": confirmed,
    }
    result = subprocess.run(
        ["bash", "-eu", "-c", step["run"]],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert (result.returncode == 0) is accepted, result.stderr


@requires_bash
@pytest.mark.parametrize(
    ("existing", "auto_merge", "draft", "expected_actions"),
    [
        (False, False, False, []),
        (True, False, True, []),
        (True, True, False, ["merge", "ready"]),
        (True, False, False, ["ready"]),
    ],
)
def test_existing_release_is_held_before_push(
    tmp_path, existing, auto_merge, draft, expected_actions
):
    steps = workflow_steps("prepare_new_release.yml", "Prepare_new_release")
    guard = next(
        s
        for s in steps
        if s.get("name")
        == "Keep an existing release PR in draft before updating its branch"
    )
    push = next(s for s in steps if s.get("name") == "Push release branch")
    assert steps.index(guard) < steps.index(push)
    gh = tmp_path / "gh"
    gh.write_text(
        f"#!{sys.executable}\n"
        "import json,os,sys\n"
        "from pathlib import Path\n"
        "args=sys.argv[1:]\n"
        "with Path(os.environ['GH_LOG']).open('a') as f: f.write(json.dumps(args)+'\\n')\n"
        "if args[:2]==['pr','list']: print('2109' if os.environ['EXISTING']=='true' else '')\n"
        "elif args[:2]==['pr','view']:\n"
        " print(os.environ['AUTO_MERGE'] if 'autoMergeRequest' in args else os.environ['DRAFT'])\n"
    )
    gh.chmod(0o755)
    log = tmp_path / "gh.log"
    env = {
        **os.environ,
        "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
        "GH_LOG": str(log),
        "EXISTING": str(existing).lower(),
        "AUTO_MERGE": str(auto_merge).lower(),
        "DRAFT": str(draft).lower(),
        "RELEASE_VERSION": "1.5.0rc1",
    }
    result = subprocess.run(
        ["bash", "-eu", "-c", guard["run"]],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    actions = [c[1] for c in calls if c[1] in ("merge", "ready")]
    assert actions == expected_actions
    for call in calls:
        if call[1] == "merge":
            assert "--disable-auto" in call
        if call[1] == "ready":
            assert "--undo" in call
