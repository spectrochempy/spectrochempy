"""Validate manual fork preview source and destination selection."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / ".github/workflows/scripts")
)
import publish_fork_preview as publisher  # noqa: E402
from verify_docs_upload import WORKFLOW  # noqa: E402

COMMIT = "a" * 40


@pytest.fixture
def records():
    repo = {"id": 9, "full_name": "contributor/spectrochempy"}
    run = {
        "repository": {"full_name": publisher.REPOSITORY},
        "head_repository": repo,
        "path": WORKFLOW,
        "status": "completed",
        "conclusion": "success",
        "head_sha": COMMIT,
        "head_branch": "feature",
        "event": "pull_request",
    }
    pr = {
        "number": 17,
        "state": "open",
        "head": {"repo": copy.deepcopy(repo), "sha": COMMIT, "ref": "feature"},
        "base": {"repo": {"full_name": publisher.REPOSITORY}, "ref": "master"},
    }
    return run, pr


def test_current_fork_preview(records):
    run, pr = records
    assert publisher.current_preview(run, pr, 17) == COMMIT


@pytest.mark.parametrize(
    ("record", "path", "value"),
    [
        ("run", ("status",), "in_progress"),
        ("run", ("conclusion",), "failure"),
        ("run", ("event",), "push"),
        ("run", ("path",), "other.yml"),
        ("run", ("head_repository", "id"), 10),
        ("run", ("head_repository", "full_name"), "other/repo"),
        ("run", ("head_sha",), "b" * 40),
        ("run", ("head_branch",), "other"),
        ("pr", ("number",), 18),
        ("pr", ("state",), "closed"),
        ("pr", ("base", "ref"), "other"),
        ("pr", ("base", "repo", "full_name"), "other/repo"),
        ("pr", ("head", "repo"), None),
        ("pr", ("head", "repo", "full_name"), publisher.REPOSITORY),
    ],
)
def test_rejects_mismatched_source(records, record, path, value):
    run, pr = records
    obj = run if record == "run" else pr
    for part in path[:-1]:
        obj = obj[part]
    obj[path[-1]] = value
    with pytest.raises(ValueError):
        publisher.current_preview(run, pr, 17)


def test_rechecks_pr_before_fixed_preview_upload(records, monkeypatch):
    run, pr = records
    calls = []
    monkeypatch.setattr(
        publisher,
        "github",
        lambda path, token: run if path.startswith("actions/") else pr,
    )
    monkeypatch.setattr(
        publisher, "ensure_full_if_labeled", lambda *args: calls.append("label")
    )
    monkeypatch.setattr(publisher, "html_artifact", lambda *args: {"digest": "digest"})
    monkeypatch.setattr(publisher, "fetch_archive", lambda *args: None)
    monkeypatch.setattr(publisher, "extract_html", lambda *args: None)
    monkeypatch.setattr(publisher, "upload", lambda *args: calls.append(args[1:5]))
    publisher.publish(123, 17, "gh", "rtd")
    assert calls == [
        "label",
        "label",
        ("spectrochempy-docs", "17", "external", COMMIT),
        "label",
    ]


def test_changed_pr_is_not_uploaded(records, monkeypatch):
    run, pr = records
    monkeypatch.setattr(
        publisher,
        "github",
        lambda path, token: run if path.startswith("actions/") else pr,
    )
    monkeypatch.setattr(publisher, "ensure_full_if_labeled", lambda *args: None)
    monkeypatch.setattr(publisher, "html_artifact", lambda *args: {"digest": "digest"})
    monkeypatch.setattr(publisher, "fetch_archive", lambda *args: None)
    monkeypatch.setattr(
        publisher, "extract_html", lambda *args: pr.update(state="closed")
    )
    monkeypatch.setattr(
        publisher, "upload", lambda *args: pytest.fail("unexpected upload")
    )
    with pytest.raises(ValueError, match="current open fork"):
        publisher.publish(123, 17, "gh", "rtd")


def test_closed_during_upload_is_reported(records, monkeypatch):
    run, pr = records
    monkeypatch.setattr(
        publisher,
        "github",
        lambda path, token: run if path.startswith("actions/") else pr,
    )
    monkeypatch.setattr(publisher, "ensure_full_if_labeled", lambda *args: None)
    monkeypatch.setattr(publisher, "html_artifact", lambda *args: {"digest": "digest"})
    monkeypatch.setattr(publisher, "fetch_archive", lambda *args: None)
    monkeypatch.setattr(publisher, "extract_html", lambda *args: None)
    monkeypatch.setattr(publisher, "upload", lambda *args: pr.update(state="closed"))
    with pytest.raises(RuntimeError, match="remains published"):
        publisher.publish(123, 17, "gh", "rtd")


def test_fork_preview_workflow_has_disabled_by_default_gate():
    import yaml

    workflow_path = (
        Path(__file__).resolve().parents[2]
        / ".github/workflows/docs-rtd-fork-preview.yml"
    )
    workflow = yaml.safe_load(workflow_path.read_text())
    condition = workflow["jobs"]["upload"]["if"]
    assert " ".join(condition.split()) == (
        "github.repository == 'spectrochempy/spectrochempy' && "
        "github.ref == 'refs/heads/master' && "
        "vars.RTD_FORK_PREVIEW_ENABLED == 'true' && "
        "(github.actor_id == '2428474' || github.actor_id == '10098314')"
    )
    assert workflow["jobs"]["upload"]["environment"] == "spectrochempy-docs"
