"""Test documentation upload routing and artifact validation."""

import hashlib
import importlib.util
import stat
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
from zipfile import ZipInfo

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / ".github/workflows/scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location(
    "verify_docs_upload", SCRIPTS / "verify_docs_upload.py"
)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)
COMMIT = "a" * 40


def run(event):
    return {
        "repository": {"full_name": module.REPOSITORY},
        "head_repository": {"full_name": module.REPOSITORY},
        "path": module.WORKFLOW,
        "conclusion": "success",
        "head_sha": COMMIT,
        "head_branch": "master",
        "event": event,
    }


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_current_master_only(event):
    assert module.destinations(run(event), master=COMMIT) == [("master", "branch")]
    with pytest.raises(module.ObsoleteRunError, match="current master"):
        module.destinations(run(event), master="b" * 40)


def test_open_current_pr_only():
    record = {**run("pull_request"), "head_branch": "feature"}
    pr = {
        "number": 17,
        "state": "open",
        "head": {
            "sha": COMMIT,
            "ref": "feature",
            "repo": {"full_name": module.REPOSITORY},
        },
        "base": {"ref": "master", "repo": {"full_name": module.REPOSITORY}},
    }
    assert module.destinations(record, pull_request=pr) == [("17", "external")]
    pr["head"]["sha"] = "b" * 40
    with pytest.raises(module.ObsoleteRunError, match="outdated"):
        module.destinations(record, pull_request=pr)


def test_fork_run_cannot_use_an_official_pr(monkeypatch):
    record = {**run("pull_request"), "head_repository": {"full_name": "fork/core"}}
    monkeypatch.setattr(module, "github", lambda *_: pytest.fail("unexpected API call"))
    with pytest.raises(module.ObsoleteRunError, match="Fork"):
        module.live_destinations(record, "token")


def test_untrusted_run_rejected():
    record = {**run("push"), "conclusion": "failure"}
    with pytest.raises(ValueError, match="Untrusted"):
        module.destinations(record, master=COMMIT)


@pytest.mark.parametrize(
    ("version", "prerelease", "alias", "expected"),
    [
        ("1.2.3", False, "stable", [("1.2.3", "branch"), ("stable", "branch")]),
        ("1.2.4rc1", True, "prerelease", [("prerelease", "branch")]),
    ],
)
def test_current_release_branches(version, prerelease, alias, expected):
    record = {**run("release"), "head_branch": f"spectrochempy-v{version}"}
    release = {
        "tag_name": record["head_branch"],
        "draft": False,
        "prerelease": prerelease,
        "published_at": "2026-01-01",
    }
    heads = {alias: COMMIT, version: COMMIT}
    assert module.destinations(record, release=release, heads=heads) == expected
    heads[alias] = "b" * 40
    if alias == "stable":
        assert module.destinations(record, release=release, heads=heads) == [
            (version, "branch")
        ]
    else:
        with pytest.raises(module.ObsoleteRunError, match="branch is not current"):
            module.destinations(record, release=release, heads=heads)


def make_zip(path, extra=None):
    with ZipFile(path, "w") as archive:
        for page in module.REQUIRED_PAGES:
            archive.writestr(page, page)
        if extra is not None:
            archive.writestr(extra, "unexpected")
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def test_extract_verified_html(tmp_path):
    archive = tmp_path / "site.zip"
    checksum = make_zip(archive)
    with pytest.raises(ValueError, match="checksum"):
        module.extract_html(archive, "sha256:" + "0" * 64, tmp_path / "bad")
    output = tmp_path / "site"
    module.extract_html(archive, checksum, output)
    assert (output / "reference/index.html").read_text() == "reference/index.html"


@pytest.mark.parametrize("extra", ["../outside", "/absolute", "escaping-link"])
def test_artifact_cannot_escape_the_output_directory(tmp_path, extra):
    archive = tmp_path / "site.zip"
    if extra == "escaping-link":
        extra = ZipInfo(extra)
        extra.create_system = 3
        extra.external_attr = (stat.S_IFLNK | 0o777) << 16
    checksum = make_zip(archive, extra)
    output = tmp_path / "site"
    with pytest.raises(ValueError, match="Unsafe HTML archive path"):
        module.extract_html(archive, checksum, output)
    assert not output.exists()


def test_superseded_during_download_does_not_publish(monkeypatch):
    record = run("push")
    revisions = iter([[("master", "branch")], [("unexpected", "branch")]])
    monkeypatch.setattr(module, "github", lambda *_: record)
    monkeypatch.setattr(module, "live_destinations", lambda *_: next(revisions))
    monkeypatch.setattr(module, "html_artifact", lambda *_: {"digest": "fixture"})
    monkeypatch.setattr(module, "fetch_archive", lambda *_: None)
    monkeypatch.setattr(module, "extract_html", lambda *_: None)
    monkeypatch.setattr(module, "upload", lambda *_: pytest.fail("unexpected upload"))
    with pytest.raises(module.ObsoleteRunError, match="destination changed"):
        module.publish(12, "spectrochempy-artifacts-test", "gh", "rtd")


def test_latest_alias_and_isolated_project(monkeypatch):
    def missing(*_):
        raise module.HTTPError("https://app.readthedocs.org", 404, "missing", {}, None)

    monkeypatch.setattr(module, "rtd", missing)
    assert (
        module.latest_upload_name("spectrochempy-artifacts-test", "token") == "latest"
    )
    with pytest.raises(module.HTTPError):
        module.latest_upload_name("spectrochempy", "token")
    monkeypatch.setattr(
        module, "rtd", lambda *_: {"type": "branch", "identifier": "master"}
    )
    assert module.latest_upload_name("spectrochempy", "token") == "master"


def test_final_publishes_archive_before_stable(monkeypatch):
    calls = []
    record = {**run("release"), "head_branch": "spectrochempy-v1.2.3"}
    monkeypatch.setattr(module, "github", lambda *_: record)
    monkeypatch.setattr(
        module,
        "live_destinations",
        lambda *_: [("1.2.3", "branch"), ("stable", "branch")],
    )
    monkeypatch.setattr(module, "html_artifact", lambda *_: {"digest": "fixture"})
    monkeypatch.setattr(module, "fetch_archive", lambda *_: None)
    monkeypatch.setattr(module, "extract_html", lambda _a, _d, target: target.mkdir())
    monkeypatch.setattr(module, "archive_exists", lambda *_: False)
    monkeypatch.setattr(
        module, "upload", lambda _html, _project, version, *_: calls.append(version)
    )
    monkeypatch.setattr(module, "rtd", lambda *_: None)
    monkeypatch.setattr(
        module, "hide_superseded_prerelease", lambda *_: calls.append("hide")
    )
    module.publish(12, "spectrochempy-artifacts-test", "gh", "rtd", channels=["stable"])
    assert calls == ["1.2.3", "stable", "hide"]


def test_disabled_channel_skips_before_downloading(monkeypatch):
    record = run("schedule")
    monkeypatch.setattr(module, "github", lambda *_: record)
    monkeypatch.setattr(
        module, "html_artifact", lambda *_: pytest.fail("unexpected artifact request")
    )
    with pytest.raises(module.ObsoleteRunError, match="disabled"):
        module.publish(12, "spectrochempy-artifacts-test", "gh", "rtd", channels=["pr"])


def test_success_without_html_is_only_skipped_for_a_skipped_producer(monkeypatch):
    conclusion = "skipped"

    def github(path, _):
        return (
            {"artifacts": []}
            if "/artifacts?" in path
            else {"jobs": [{"conclusion": conclusion}]}
        )

    monkeypatch.setattr(module, "github", github)
    with pytest.raises(module.ObsoleteRunError, match="producer was skipped"):
        module.html_artifact(12, COMMIT, "test")
    conclusion = "success"
    with pytest.raises(RuntimeError, match="unique HTML artifact"):
        module.html_artifact(12, COMMIT, "test")


def test_published_candidate_cannot_be_replayed_after_final(monkeypatch):
    tag = "spectrochempy-v1.2.3rc1"
    stable = "b" * 40
    record = {**run("workflow_dispatch"), "head_branch": tag}
    responses = {
        f"releases/tags/{tag}": {
            "tag_name": tag,
            "draft": False,
            "prerelease": True,
            "published_at": "2026-01-01",
        },
        f"commits/{tag}": {"sha": COMMIT},
        "branches/prerelease": {"commit": {"sha": COMMIT}},
        "branches/stable": {"commit": {"sha": stable}},
    }
    version_lines = {COMMIT: (1, 2, 3), stable: (1, 2, 2)}

    def github(path, _):
        return responses[path]

    def release_line(commit, _):
        return version_lines[commit]

    monkeypatch.setattr(module, "github", github)
    monkeypatch.setattr(module, "release_line", release_line)
    assert module.live_destinations(record, "token") == [("prerelease", "branch")]
    version_lines[stable] = (1, 2, 3)
    with pytest.raises(module.ObsoleteRunError, match="superseded by stable"):
        module.live_destinations(record, "token")


def test_rtd_accepts_successful_empty_visibility_response(monkeypatch):
    from transfer_rtd_results import rtd

    response = BytesIO()
    response.status = 204
    monkeypatch.setitem(rtd.__globals__, "request", lambda *_, **_kw: response)
    assert rtd("projects/test/versions/prerelease/", "token", "PATCH", {}) is None


def test_new_project_uses_public_reads_for_scoped_token(monkeypatch):
    from io import BytesIO

    def public(url, timeout):
        assert url == f"{module.RTD_API}/projects/spectrochempy-docs/versions/latest/"
        assert timeout == 30
        return BytesIO(b'{"type":"branch","identifier":"latest"}')

    monkeypatch.setattr(module, "urlopen", public)
    monkeypatch.setattr(
        module, "rtd", lambda *_: pytest.fail("unexpected privileged API")
    )
    assert module.latest_upload_name("spectrochempy-docs", "project-token") == "latest"


def test_new_project_release_does_not_change_visibility(monkeypatch):
    calls = []
    record = {**run("release"), "head_branch": "spectrochempy-v1.2.3"}
    monkeypatch.setattr(module, "github", lambda *_: record)
    monkeypatch.setattr(
        module,
        "live_destinations",
        lambda *_: [("1.2.3", "branch"), ("stable", "branch")],
    )
    monkeypatch.setattr(module, "html_artifact", lambda *_: {"digest": "fixture"})
    monkeypatch.setattr(module, "fetch_archive", lambda *_: None)
    monkeypatch.setattr(module, "extract_html", lambda _a, _d, target: target.mkdir())
    monkeypatch.setattr(module, "archive_exists", lambda *_: False)
    monkeypatch.setattr(
        module, "rtd", lambda *_: pytest.fail("unexpected privileged API")
    )
    monkeypatch.setattr(
        module, "upload", lambda _html, _project, version, *_: calls.append(version)
    )
    module.publish(12, "spectrochempy-docs", "gh", "rtd", channels=["stable"])
    assert calls == ["1.2.3", "stable"]


def test_automatic_null_channels_is_rejected(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "upload",
            "--run-id",
            "12",
            "--project",
            "spectrochempy-docs",
            "--channels=null",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
    assert "JSON list" in capsys.readouterr().err


def test_existing_archive_requires_matching_provenance(monkeypatch):
    marker = {"commit": COMMIT, "run_id": 12, "digest": "sha256:test"}
    monkeypatch.setattr(
        module,
        "read_rtd",
        lambda *_: {
            "built": True,
            "urls": {
                "documentation": "https://spectrochempy-docs.readthedocs.io/en/1.2.3/"
            },
        },
    )

    def read_marker(request, *, timeout):
        assert request.get_header("User-agent") == "spectrochempy-docs-publisher/1.0"
        assert request.full_url == (
            "https://spectrochempy-docs.readthedocs.io/en/1.2.3/"
            "_static/spectrochempy-upload-provenance.json"
        )
        assert timeout == 30
        return BytesIO(module.json.dumps(marker).encode())

    monkeypatch.setattr(module, "urlopen", read_marker)
    assert module.archive_exists("spectrochempy-docs", "1.2.3", marker, "token")
    with pytest.raises(ValueError, match="different provenance"):
        module.archive_exists(
            "spectrochempy-docs", "1.2.3", {**marker, "run_id": 13}, "token"
        )


@pytest.mark.parametrize("status", [403, 404])
def test_existing_archive_with_unreadable_provenance_is_not_replaced(
    monkeypatch, status
):
    monkeypatch.setattr(
        module,
        "read_rtd",
        lambda *_: {
            "built": True,
            "urls": {
                "documentation": "https://spectrochempy-docs.readthedocs.io/en/1.2.3/"
            },
        },
    )

    def reject(request, *, timeout):
        raise module.HTTPError(request.full_url, status, "unavailable", {}, None)

    monkeypatch.setattr(module, "urlopen", reject)
    expected = ValueError if status == 404 else module.HTTPError
    with pytest.raises(expected):
        module.archive_exists("spectrochempy-docs", "1.2.3", {}, "token")


def test_archive_retry_does_not_replace_first_upload(monkeypatch):
    calls = []
    record = {**run("release"), "head_branch": "spectrochempy-v1.2.3"}
    marker_seen = []
    monkeypatch.setattr(module, "github", lambda *_: record)
    monkeypatch.setattr(
        module,
        "live_destinations",
        lambda *_: [("1.2.3", "branch"), ("stable", "branch")],
    )
    monkeypatch.setattr(module, "html_artifact", lambda *_: {"digest": "fixture"})
    monkeypatch.setattr(module, "fetch_archive", lambda *_: None)
    monkeypatch.setattr(module, "extract_html", lambda _a, _d, target: target.mkdir())
    monkeypatch.setattr(
        module, "archive_exists", lambda _p, _v, marker, _t: marker in marker_seen
    )

    def upload(_html, _project, version, *_):
        calls.append(version)
        if version == "1.2.3":
            marker_seen.append({"commit": COMMIT, "run_id": 12, "digest": "fixture"})
        elif calls.count("stable") == 1:
            raise RuntimeError("network failure")

    monkeypatch.setattr(module, "upload", upload)
    with pytest.raises(RuntimeError, match="network failure"):
        module.publish(12, "spectrochempy-docs", "gh", "rtd", channels=["stable"])
    module.publish(12, "spectrochempy-docs", "gh", "rtd", channels=["stable"])
    assert calls == ["1.2.3", "stable", "stable"]


@pytest.mark.parametrize("version", ["1.2.3", "1.2.4rc1"])
def test_legacy_project_rejects_direct_release_before_download(monkeypatch, version):
    record = {**run("release"), "head_branch": f"spectrochempy-v{version}"}
    monkeypatch.setattr(module, "github", lambda *_: record)
    monkeypatch.setattr(
        module, "html_artifact", lambda *_: pytest.fail("unexpected artifact request")
    )
    with pytest.raises(ValueError, match="legacy project"):
        module.publish(12, "spectrochempy", "gh", "rtd")


def test_existing_archive_visibility_retried_before_stable(monkeypatch):
    calls = []
    record = {**run("release"), "head_branch": "spectrochempy-v1.2.3"}
    monkeypatch.setattr(module, "github", lambda *_: record)
    monkeypatch.setattr(
        module,
        "live_destinations",
        lambda *_: [("1.2.3", "branch"), ("stable", "branch")],
    )
    monkeypatch.setattr(module, "html_artifact", lambda *_: {"digest": "fixture"})
    monkeypatch.setattr(module, "fetch_archive", lambda *_: None)
    monkeypatch.setattr(module, "extract_html", lambda _a, _d, target: target.mkdir())
    monkeypatch.setattr(module, "archive_exists", lambda *_: True)
    monkeypatch.setattr(
        module, "upload", lambda _h, _p, version, *_: calls.append(("upload", version))
    )
    monkeypatch.setattr(
        module,
        "rtd",
        lambda path, *_: calls.append(("visibility", path.split("/")[-2])),
    )
    monkeypatch.setattr(module, "hide_superseded_prerelease", lambda *_: None)
    module.publish(12, "spectrochempy-artifacts-test", "gh", "rtd", channels=["stable"])
    assert calls == [
        ("visibility", "1.2.3"),
        ("upload", "stable"),
        ("visibility", "stable"),
    ]


def test_docs_full_label_rejects_older_reference_only_run(monkeypatch):
    def github(path, _token):
        if path == "pulls/17":
            return {"labels": [{"name": "docs-full"}]}
        return {
            "jobs": [{"name": "Render integrated Sphinx site", "conclusion": "skipped"}]
        }

    monkeypatch.setattr(module, "github", github)
    with pytest.raises(module.ObsoleteRunError, match="full documentation"):
        module.ensure_full_if_labeled(21, "17", "test")


def test_disabled_release_channel_skips_before_legacy_restriction(monkeypatch):
    record = {**run("workflow_dispatch"), "head_branch": "spectrochempy-v1.2.3rc1"}
    monkeypatch.setattr(module, "github", lambda *_: record)
    with pytest.raises(module.ObsoleteRunError, match="disabled"):
        module.publish(12, "spectrochempy", "gh", "rtd", channels=["latest"])
    with pytest.raises(ValueError, match="legacy project"):
        module.publish(12, "spectrochempy", "gh", "rtd")
