"""Check the evidence required for a macOS capacity waiver or a release."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[3] / ".github/workflows/scripts/macos_ci.py"
spec = importlib.util.spec_from_file_location("macos_ci", SCRIPT)
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


def job(attempt):
    return {
        "name": ci.MAC_JOB,
        "head_sha": "abc",
        "run_attempt": attempt,
        "id": attempt,
        "conclusion": "cancelled",
        "runner_id": 0,
        "steps": [],
        "labels": ["macos-latest"],
        "html_url": f"https://example.org/{attempt}",
    }


@pytest.fixture
def scenario(monkeypatch, tmp_path):
    entries = [job(1), job(2)]
    checks = [{"name": "Linux", "bucket": "pass", "link": "linux"}]
    annotations = [
        {"path": ".github", "annotation_level": "failure", "message": ci.NO_RUNNER}
    ]
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps(
            {"pull_request": {"number": 123, "head": {"sha": "abc", "ref": "fix/data"}}}
        )
    )
    for key, value in {
        "GITHUB_RUN_ID": "1",
        "GITHUB_EVENT_PATH": str(event),
        "GITHUB_SHA": "abc",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "org/repo",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(ci, "jobs", lambda run: entries)
    monkeypatch.setattr(ci, "pages", lambda endpoint, key=None: annotations)
    monkeypatch.setattr(ci, "gh", lambda *args: checks)
    return entries, checks, annotations, event


def test_two_capacity_cancellations(scenario):
    assert "did not run" in ci.merge_check()


@pytest.mark.parametrize(
    "change",
    ["single", "commit", "ran", "assigned", "manual", "failed", "other", "release"],
)
def test_no_waiver_without_evidence(scenario, change):
    entries, checks, annotations, event = scenario
    if change == "single":
        entries.pop()
    elif change == "commit":
        entries[0]["head_sha"] = "previous"
    elif change == "ran":
        entries[0]["steps"] = [{"name": "Test package", "conclusion": "cancelled"}]
    elif change == "assigned":
        entries[0]["runner_id"] = 2
    elif change == "manual":
        annotations.clear()
    elif change == "failed":
        entries[1]["conclusion"] = "failure"
    elif change == "other":
        checks[0]["bucket"] = "fail"
    else:
        event.write_text(event.read_text().replace("fix/data", "release/1.5.0"))
    with pytest.raises(SystemExit):
        ci.merge_check()


def test_release_requires_actual_test_step(scenario, monkeypatch):
    entries = scenario[0]
    monkeypatch.setattr(
        ci, "pages", lambda *args: [{"id": 1, "event": "push", "head_sha": "abc"}]
    )
    with pytest.raises(SystemExit):
        ci.release_check()
    entries[-1]["conclusion"] = "success"
    with pytest.raises(SystemExit):
        ci.release_check()
    entries[-1]["steps"] = [{"name": "Test package", "conclusion": "success"}]
    assert "passed macOS" in ci.release_check()


def test_previous_test_failure_blocks_two_capacity_cancellations(scenario):
    entries = scenario[0]
    entries.insert(0, {**job(0), "conclusion": "failure"})
    with pytest.raises(SystemExit):
        ci.merge_check()


def test_repair_checks_built_commit_instead_of_dispatch_commit(scenario, monkeypatch):
    entries = scenario[0]
    entries[-1].update(
        conclusion="success", steps=[{"name": "Test package", "conclusion": "success"}]
    )
    monkeypatch.setattr(
        ci, "pages", lambda *args: [{"id": 1, "event": "push", "head_sha": "abc"}]
    )
    monkeypatch.setenv("RELEASE_COMMIT", "untested-tag")
    with pytest.raises(SystemExit):
        ci.release_check()


def test_success_then_one_cancellation_is_not_two_cancellations(scenario):
    entries = scenario[0]
    entries[0].update(
        conclusion="success", steps=[{"name": "Test package", "conclusion": "success"}]
    )
    with pytest.raises(SystemExit):
        ci.merge_check()


def test_old_tag_recognizes_original_macos_job(scenario, monkeypatch):
    entries = scenario[0]
    entries[-1].update(
        name=ci.REQUIRED_CHECK,
        conclusion="success",
        steps=[{"name": "Test package", "conclusion": "success"}],
    )
    monkeypatch.setattr(
        ci,
        "pages",
        lambda *args: [{"id": 1, "event": "workflow_dispatch", "head_sha": "abc"}],
    )
    assert "passed macOS" in ci.release_check()
    entries[-1]["labels"] = ["ubuntu-latest"]
    with pytest.raises(SystemExit):
        ci.release_check()


def test_plugin_release_verifies_bumped_commit_before_tagging():
    workflow = yaml.safe_load((SCRIPT.parents[1] / "release_plugin.yml").read_text())
    steps = workflow["jobs"]["release-plugin"]["steps"]
    commands = [step.get("run", "") for step in steps]
    push = next(i for i, cmd in enumerate(commands) if "git push origin HEAD:" in cmd)
    guard = next(i for i, cmd in enumerate(commands) if "macos_ci.py release" in cmd)
    tag = next(i for i, cmd in enumerate(commands) if 'git tag "$tag"' in cmd)
    publish = next(i for i, cmd in enumerate(commands) if "gh release create" in cmd)
    assert push < guard < tag < publish
    assert "RELEASE_COMMIT=$(git rev-parse HEAD)" in commands[guard]
    assert "if" not in steps[guard]


def test_gate_skips_fork_schedules_and_still_handles_cancellations():
    workflow = yaml.safe_load((SCRIPT.parents[1] / "test_package.yml").read_text())
    condition = workflow["jobs"]["macos-result"]["if"]
    assert "always()" in condition
    assert (
        "(github.event_name != 'schedule' || github.repository == 'spectrochempy/spectrochempy')"
        in condition
    )
