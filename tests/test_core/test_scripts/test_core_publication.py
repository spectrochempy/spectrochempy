"""Local contracts for published Core routes, immutable uploads and RTD aliases."""

import hashlib
import io
import json
import sys
import tarfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).parents[3] / ".github" / "workflows" / "scripts"
sys.path.insert(0, str(SCRIPTS))
import publish_core_conda as conda
import publish_release_docs as docs
import release_version as versions
import rtd_core_install as install


def event(version="1.5.0rc1"):
    return {
        "action": "published",
        "release": {
            "tag_name": "spectrochempy-v" + version,
            "draft": False,
            "prerelease": "rc" in version,
            "published_at": "2026-12-09T12:00:00Z",
        },
    }


@pytest.mark.parametrize(
    "version,label,branch",
    [("1.5.0rc1", "prerelease", "prerelease"), ("1.5.0", "main", "stable")],
)
def test_published_routes(version, label, branch):
    route = versions.published_release(event(version))
    assert (route["version"], route["conda_label"], route["docs_branch"]) == (
        version,
        label,
        branch,
    )


@pytest.mark.parametrize(
    "version", ["01.5.0rc1", "1.5.0rc01", "1.5.0a1", "1.5.0.dev1", "1.5.0+local", "1.5"]
)
def test_unsupported_publication_version_is_rejected(version):
    with pytest.raises(versions.ReleaseVersionError):
        versions.published_release(event(version))


@pytest.mark.parametrize("change", ["draft", "action", "flag", "plugin", "unpublished"])
def test_non_published_or_inconsistent_release_cannot_route(change):
    data = event()
    if change == "draft":
        data["release"]["draft"] = True
    if change == "action":
        data["action"] = "created"
    if change == "flag":
        data["release"]["prerelease"] = False
    if change == "plugin":
        data["release"]["tag_name"] = "spectrochempy-nmr-v0.7.0"
    if change == "unpublished":
        data["release"]["published_at"] = None
    with pytest.raises(versions.ReleaseVersionError):
        versions.published_release(data)


def artifact(tmp_path, version="1.5.0rc1", metadata_version=None):
    path = tmp_path / f"spectrochempy-{version}-stable.tar.bz2"
    payload = json.dumps(
        {
            "name": "spectrochempy",
            "version": metadata_version or version,
            "subdir": "noarch",
            "build": "stable",
            "depends": ["python >=3.11"],
        }
    ).encode()
    with tarfile.open(path, "w:bz2") as stream:
        item = tarfile.TarInfo("info/index.json")
        item.size = len(payload)
        stream.addfile(item, io.BytesIO(payload))
    return path


def remote_row(path, version="1.5.0rc1", label="prerelease"):
    return {
        "version": version,
        "basename": "noarch/" + path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "labels": [label],
    }


@pytest.mark.parametrize(
    "version,label", [("1.5.0rc1", "prerelease"), ("1.5.0", "main")]
)
def test_upload_routes_and_exact_retry_is_idempotent(
    tmp_path, monkeypatch, version, label
):
    path = artifact(tmp_path, version)
    rows = []
    calls = []
    monkeypatch.setattr(conda.conda_publish, "fetch_json", lambda *a: deepcopy(rows))

    def upload(path, **kw):
        calls.append(kw)
        rows.append(remote_row(path, version, label))
        return 0

    monkeypatch.setattr(conda.conda_publish, "upload_conda", upload)
    assert conda.publish(event(version), path, delay=0) == 0
    assert calls[0]["label"] == label
    assert calls[0].get("allow_override", False) is False
    assert conda.publish(event(version), path, delay=0) == 0
    assert len(calls) == 1


@pytest.mark.parametrize("conflict", ["digest", "labels", "basename"])
def test_upload_never_replaces_conflicting_artifact(tmp_path, monkeypatch, conflict):
    path = artifact(tmp_path)
    row = remote_row(path)
    row[{"digest": "sha256", "labels": "labels", "basename": "basename"}[conflict]] = (
        ["main"] if conflict == "labels" else "different"
    )
    monkeypatch.setattr(conda.conda_publish, "fetch_json", lambda *a: [row])
    monkeypatch.setattr(
        conda.conda_publish,
        "upload_conda",
        lambda *a, **k: pytest.fail("must not upload"),
    )
    with pytest.raises(ValueError):
        conda.publish(event(), path)


def test_embedded_conda_version_is_checked_before_network(tmp_path, monkeypatch):
    path = artifact(tmp_path, metadata_version="1.4.0")
    monkeypatch.setattr(
        conda.conda_publish, "fetch_json", lambda *a: pytest.fail("must not query")
    )
    with pytest.raises(ValueError):
        conda.publish(event(), path)


def test_dry_run_and_concurrent_identical_upload(tmp_path, monkeypatch):
    path = artifact(tmp_path)
    rows = []
    monkeypatch.setattr(conda.conda_publish, "fetch_json", lambda *a: deepcopy(rows))
    monkeypatch.setattr(
        conda.conda_publish,
        "upload_conda",
        lambda *a, **k: pytest.fail("dry run must not upload"),
    )
    assert conda.publish(event(), path, dry_run=True) == 0

    def concurrent(path, **kw):
        rows.append(remote_row(path))
        return 1

    monkeypatch.setattr(conda.conda_publish, "upload_conda", concurrent)
    assert conda.publish(event(), path, delay=0) == 0


class Repo:
    def __init__(self, heads=None):
        self.refs = heads or {"stable": "s"}
        self.versions = {
            "s": "1.4.0",
            "r1": "1.5.0rc1",
            "r2": "1.5.0rc2",
            "f": "1.5.0",
            "old": "1.3.0",
        }
        self.pushed = []
        self.related = True

    def heads(self):
        return dict(self.refs)

    def version_at(self, sha):
        return versions.Version(self.versions[sha])

    def ancestor(self, old, new):
        return self.related

    def commit(self, tag):
        return {f"spectrochempy-v{v}": k for k, v in self.versions.items()}[tag]

    def push(self, changes):
        self.pushed.append(changes)


def test_rc_does_not_move_stable_and_rc2_cannot_be_rewound():
    repo = Repo()
    changes, targets = docs.branch_plan(versions.published_release(event()), "r1", repo)
    assert changes == [("prerelease", "", "r1")]
    assert targets == ["prerelease"]
    repo.refs["prerelease"] = "r2"
    assert docs.branch_plan(versions.published_release(event()), "r1", repo) == ([], [])


def test_final_creates_immutable_archive_and_advances_stable():
    repo = Repo({"stable": "s", "prerelease": "r2"})
    changes, targets = docs.branch_plan(
        versions.published_release(event("1.5.0")), "f", repo
    )
    assert changes == [("1.5.0", "", "f"), ("stable", "s", "f")]
    assert targets == ["stable", "1.5.0"]
    repo.refs.update({"stable": "f", "1.5.0": "f"})
    assert (
        docs.branch_plan(versions.published_release(event("1.5.0")), "f", repo)[0] == []
    )
    assert docs.branch_plan(versions.published_release(event()), "r1", repo) == ([], [])
    repo.refs["1.5.0"] = "r1"
    with pytest.raises(ValueError, match="immutable"):
        docs.branch_plan(versions.published_release(event("1.5.0")), "f", repo)


def test_unrelated_release_and_draft_never_push():
    repo = Repo()
    repo.related = False
    with pytest.raises(ValueError, match="descend"):
        docs.publish(event(), repo, apply=True, client=object())
    data = event()
    data["release"]["draft"] = True
    with pytest.raises(ValueError):
        docs.publish(data, repo, apply=True, client=object())
    assert repo.pushed == []


class Client:
    def __init__(self):
        self.calls = []
        self.items = [
            {
                "slug": "latest",
                "verbose_name": "latest",
                "identifier": "master",
                "ref": None,
                "type": "branch",
            },
            {"slug": "stable", "ref": "stable", "type": "branch"},
            {"slug": "prerelease", "verbose_name": "prerelease", "type": "branch"},
            {"slug": "1.5.0", "verbose_name": "1.5.0", "type": "branch"},
        ]

    def versions(self):
        return deepcopy(self.items)

    def request(self, method, path, data=None):
        self.calls.append((method, path, data))
        if method == "POST" and path.endswith("/builds/"):
            return {
                "build": {"id": len(self.calls)},
                "version": {"slug": path.split("/")[1]},
            }
        return {"default_version": "stable"}


def test_explicit_rtd_builds_and_final_hides_candidate_without_deleting_it():
    client = Client()
    repo = Repo()
    docs.publish(event(), repo, client=client, apply=True)
    assert ("POST", "versions/prerelease/builds/", None) in client.calls
    assert not any("versions/stable/" in path for _, path, _ in client.calls)
    client.calls.clear()
    docs.publish(event("1.5.0"), repo, client=client, apply=True)
    assert ("POST", "versions/stable/builds/", None) in client.calls
    assert ("POST", "versions/1.5.0/builds/", None) in client.calls
    assert ("PATCH", "versions/prerelease/", {"hidden": True}) in client.calls
    assert not any(method == "DELETE" for method, _, _ in client.calls)


def test_direct_upload_still_updates_release_branches():
    client = Client()
    repo = Repo()
    docs.publish(event("1.5.0"), repo, client=client, apply=True, branches_only=True)
    assert repo.pushed == [[("1.5.0", "", "f"), ("stable", "s", "f")]]
    assert client.calls == [("GET", "", None)]


def test_invalid_rtd_mapping_does_not_change_branches():
    client = Client()
    client.items[1]["ref"] = "1.5.0rc1"
    repo = Repo()
    with pytest.raises(ValueError, match="protected stable"):
        docs.publish(event(), repo, client=client, apply=True)
    assert repo.pushed == []


def test_invalid_native_latest_mapping_does_not_change_branches():
    client = Client()
    client.items[0]["identifier"] = "another-branch"
    repo = Repo()
    with pytest.raises(ValueError, match="latest must remain mapped to master"):
        docs.publish(event(), repo, client=client, apply=True)
    assert repo.pushed == []


def test_doc_dry_run_never_calls_rtd_or_pushes():
    repo = Repo()
    client = Client()
    assert docs.publish(event(), repo, client=client)["builds"] == ["prerelease"]
    assert repo.pushed == client.calls == []


def test_lease_guard_is_atomic():
    calls = []
    repo = docs.Repository()
    repo.git = lambda *args: calls.append(args)
    repo.push([("1.5.0", "", "f"), ("stable", "s", "f")])
    assert calls == [
        (
            "push",
            "--atomic",
            "--force-with-lease=refs/heads/1.5.0:",
            "--force-with-lease=refs/heads/stable:s",
            "origin",
            "f:refs/heads/1.5.0",
            "f:refs/heads/stable",
        )
    ]


def test_rtd_exact_release_version_and_branch_guard(tmp_path):
    (tmp_path / "zenodo.json").write_text(json.dumps({"version": "1.5.0rc1"}))

    def git(*args):
        return "a refs/heads/prerelease" if args[0] == "ls-remote" else "a"

    assert install.release_target("prerelease", tmp_path, git) == "1.5.0rc1"
    with pytest.raises(ValueError):
        install.release_target("stable", tmp_path, git)
    with pytest.raises(ValueError):
        install.release_target("1.5.0", tmp_path, git)
    assert install.release_target("latest", tmp_path, git) is None


@pytest.mark.parametrize("directory", ["checkout", "checkout with spaces % and #"])
def test_plugin_cannot_replace_editable_core(tmp_path, monkeypatch, directory):
    tmp_path = tmp_path / directory
    tmp_path.mkdir()
    direct = {"url": tmp_path.as_uri(), "dir_info": {"editable": True}}
    dist = SimpleNamespace(
        version="1.5.0rc1", read_text=lambda name: json.dumps(direct)
    )
    monkeypatch.setattr(install, "distribution", lambda name: dist)
    assert install.core_identity(tmp_path)["version"] == "1.5.0rc1"
    direct["dir_info"]["editable"] = False
    with pytest.raises(ValueError, match="editable"):
        install.core_identity(tmp_path)


def test_editable_core_identity_rejects_remote_file_host(tmp_path, monkeypatch):
    direct = {
        "url": "file://remote" + tmp_path.as_uri()[7:],
        "dir_info": {"editable": True},
    }
    dist = SimpleNamespace(
        version="1.5.0rc1", read_text=lambda name: json.dumps(direct)
    )
    monkeypatch.setattr(install, "distribution", lambda name: dist)
    with pytest.raises(ValueError, match="editable"):
        install.core_identity(tmp_path)


def test_atomic_git_push_rejects_a_concurrent_release_without_creating_archive(
    tmp_path, monkeypatch
):
    import subprocess

    remote = tmp_path / "remote.git"
    work = tmp_path / "work"

    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=work, text=True, stderr=subprocess.DEVNULL
        ).strip()

    subprocess.run(
        ["git", "init", "--bare", str(remote)], check=True, capture_output=True
    )
    work.mkdir()
    git("init")
    git("config", "user.email", "release-test@example.invalid")
    git("config", "user.name", "Release test")
    (work / "zenodo.json").write_text(json.dumps({"version": "1.4.0"}))
    git("add", "zenodo.json")
    git("commit", "-m", "stable")
    stable = git("rev-parse", "HEAD")
    git("tag", "spectrochempy-v1.4.0")
    git("remote", "add", "origin", str(remote))
    git("push", "origin", "HEAD:stable")
    (work / "zenodo.json").write_text(json.dumps({"version": "1.5.0"}))
    git("add", "zenodo.json")
    git("commit", "-m", "final candidate")
    final = git("rev-parse", "HEAD")
    git("tag", "spectrochempy-v1.5.0")
    monkeypatch.chdir(work)
    repo = docs.Repository()
    changes, _ = docs.branch_plan(
        versions.published_release(event("1.5.0")), final, repo
    )
    assert ("stable", stable, final) in changes
    git("commit", "--allow-empty", "-m", "concurrent release")
    concurrent = git("rev-parse", "HEAD")
    git("push", "origin", "HEAD:stable")
    with pytest.raises(subprocess.CalledProcessError):
        repo.push(changes)
    assert repo.heads()["stable"] == concurrent
    assert "1.5.0" not in repo.heads()


def test_final_does_not_hide_a_newer_release_candidate():
    repo = Repo({"stable": "s", "prerelease": "future"})
    repo.versions["future"] = "1.6.0rc1"
    client = Client()
    docs.publish(event("1.5.0"), repo, client=client, apply=True)
    assert ("PATCH", "versions/prerelease/", {"hidden": True}) not in client.calls


def test_older_final_rerun_cannot_create_or_move_any_branch():
    repo = Repo({"stable": "f", "1.5.0": "f"})
    assert docs.branch_plan(
        versions.published_release(event("1.3.0")), "old", repo
    ) == ([], [])


def test_missing_rtd_channel_does_not_trigger_a_different_build():
    client = Client()
    client.items = client.items[:2]
    with pytest.raises(RuntimeError, match="not registered"):
        docs.build_versions(client, ["prerelease"], delay=0)
    assert not any(path.endswith("/builds/") for _, path, _ in client.calls)


def test_plugin_cannot_change_core_version_without_replacing_editable_path(
    tmp_path, monkeypatch
):
    direct = {"url": install.ROOT.as_uri(), "dir_info": {"editable": True}}
    dist = SimpleNamespace(
        version="1.5.0rc1", read_text=lambda name: json.dumps(direct)
    )
    monkeypatch.setattr(install, "distribution", lambda name: dist)
    record = tmp_path / "identity.json"
    record.write_text(json.dumps(install.core_identity()))
    monkeypatch.setattr(install, "RECORD", record)
    install.check()
    dist.version = "1.4.0"
    with pytest.raises(ValueError, match="replaced"):
        install.check()


def test_prerelease_docs_use_native_build_and_display_the_version(monkeypatch):
    from jinja2 import DictLoader
    from jinja2 import Environment

    from docs import rtd_transfer

    monkeypatch.setenv("READTHEDOCS_VERSION", "prerelease")
    monkeypatch.setenv("SCPY_RTD_DOCS_ARTIFACTS", "1")
    monkeypatch.setenv("SCPY_RTD_GITHUB_RESULTS", "1")
    assert not rtd_transfer.selected()
    layout = (SCRIPTS.parents[2] / "docs" / "_templates" / "layout.html").read_text()
    env = Environment(
        autoescape=True,
        loader=DictLoader(
            {
                "layout.html": layout,
                "!layout.html": "{% block docs_body %}Page body{% endblock %}",
            }
        ),
    )
    html = env.get_template("layout.html").render(
        docs_context="prerelease",
        docs_build_version="1.5.0rc1",
        stable_release_url="/stable/",
    )
    assert "release-candidate documentation for 1.5.0rc1" in html
    assert 'href="/stable/"' in html
    assert html.count("Page body") == 1


def test_live_release_must_keep_identity_and_prerelease_flag():
    data = event()
    data["release"]["id"] = 123
    assert (
        versions.verify_live_release(data, deepcopy(data["release"]))["conda_label"]
        == "prerelease"
    )
    for key, value in [("id", 124), ("prerelease", False), ("draft", True)]:
        live = deepcopy(data["release"])
        live[key] = value
        with pytest.raises(versions.ReleaseVersionError):
            versions.verify_live_release(data, live)


def test_published_event_cli_rejects_mismatched_checked_out_tag(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "event.json"
    path.write_text(json.dumps(event()))
    monkeypatch.setenv("GITHUB_REF_NAME", "spectrochempy-v1.5.0")
    assert versions.main(["published-event", str(path)]) == 1
    assert "disagrees" in capsys.readouterr().err


def test_documentation_version_comes_from_prepared_metadata_not_the_highest_tag():
    repo = docs.Repository()

    def git(*args):
        if args[0] == "show":
            return json.dumps({"version": "1.5.0rc1"})
        return "spectrochempy-v1.5.0rc1\nspectrochempy-v1.5.0"

    repo.git = git
    assert repo.version_at("same-commit") == versions.Version("1.5.0rc1")


def test_publication_workflows_gate_uploads_and_do_not_route_plugin_tags():
    import yaml

    workflow = yaml.safe_load((SCRIPTS.parent / "build_package.yml").read_text())
    jobs = workflow["jobs"]
    assert "detect-release-scope" in jobs["build-and-publish_pypi"]["needs"]
    pypi_steps = jobs["build-and-publish_pypi"]["steps"]
    gate = next(
        i
        for i, s in enumerate(pypi_steps)
        if s.get("name") == "Validate exact Core artifacts before PyPI publication"
    )
    upload = next(
        i
        for i, s in enumerate(pypi_steps)
        if s.get("name") == "Publish package to PyPI"
    )
    assert gate < upload
    assert "is_core_release == 'true'" in pypi_steps[upload]["if"]
    assert not any(
        "publish_core_conda.py" in s.get("run", "")
        for s in jobs["build_and_publish_plugin_conda_release"]["steps"]
    )


def test_rtd_build_trigger_must_be_confirmed_for_the_requested_channel():
    client = Client()
    client.request = lambda *a, **k: {}
    with pytest.raises(RuntimeError, match="did not confirm"):
        docs.build_versions(client, ["prerelease"], delay=0)


def test_release_install_pins_editable_version_and_regenerates_only_its_index(
    tmp_path, monkeypatch
):
    calls = []
    monkeypatch.setattr(install, "ROOT", tmp_path)
    monkeypatch.setattr(install, "RECORD", tmp_path / "identity.json")
    monkeypatch.setattr(install, "CONSTRAINT", tmp_path / "constraint.txt")
    monkeypatch.setattr(install, "release_target", lambda slug: "1.5.0rc1")
    monkeypatch.setattr(
        install, "core_identity", lambda: {"root": str(tmp_path), "version": "1.5.0rc1"}
    )
    monkeypatch.setattr(
        install.subprocess,
        "run",
        lambda *args, **kw: calls.append(kw["env"]["SETUPTOOLS_SCM_PRETEND_VERSION"]),
    )
    module = SimpleNamespace(
        _generate_release_index=lambda version: calls.append(("index", version))
    )
    monkeypatch.setitem(sys.modules, "update_version_and_release_notes", module)
    install.install()
    assert calls == ["1.5.0rc1", ("index", "1.5.0rc1")]
    assert (tmp_path / "constraint.txt").read_text() == "spectrochempy==1.5.0rc1\n"


def test_native_rtd_branch_mapping_and_automatic_latest_alias():
    assert docs.maps_to_branch(
        {"type": "branch", "verbose_name": "stable", "ref": None}, "stable"
    )
    assert docs.maps_to_branch(
        {
            "slug": "latest",
            "type": "branch",
            "verbose_name": "latest",
            "identifier": "master",
            "ref": None,
        },
        "master",
    )
    assert not docs.maps_to_branch(
        {
            "slug": "latest",
            "type": "branch",
            "verbose_name": "latest",
            "identifier": "other",
            "ref": None,
        },
        "master",
    )
    assert not docs.maps_to_branch(
        {"type": "tag", "verbose_name": "stable", "ref": "1.5.0rc1"}, "stable"
    )


@pytest.mark.parametrize(
    "requirement,expected",
    [("spectrochempy", "1.4.0"), ("spectrochempy==1.5.0rc1", "1.5.0rc1")],
)
def test_pip_installation_requires_opt_in_for_rc(tmp_path, requirement, expected):
    import subprocess
    import zipfile

    for version in ["1.4.0", "1.5.0rc1"]:
        name = f"spectrochempy-{version}"
        with zipfile.ZipFile(tmp_path / f"{name}-py3-none-any.whl", "w") as wheel:
            wheel.writestr(
                f"{name}.dist-info/METADATA",
                f"Metadata-Version: 2.1\nName: spectrochempy\nVersion: {version}\n",
            )
            wheel.writestr(
                f"{name}.dist-info/WHEEL",
                "Wheel-Version: 1.0\nGenerator: fixture\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
            )
            wheel.writestr(f"{name}.dist-info/RECORD", "")
    report = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--dry-run",
            "--ignore-installed",
            "--no-index",
            "--no-deps",
            "--find-links",
            str(tmp_path),
            "--report",
            str(report),
            requirement,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (
        json.loads(report.read_text())["install"][0]["metadata"]["version"] == expected
    )
