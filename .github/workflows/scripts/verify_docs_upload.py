# ruff: noqa: S310, S603
"""Publish the verified HTML artifact from an official documentation run."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.parse import urlencode
from urllib.request import Request
from urllib.request import urlopen
from zipfile import ZipFile

from release_version import TAG_PREFIX
from release_version import parse_release
from release_version import published_release
from transfer_rtd_results import PROJECTS as LEGACY_PROJECTS
from transfer_rtd_results import RTD_API
from transfer_rtd_results import github
from transfer_rtd_results import rtd
from transfer_rtd_results import signed_url

from docs.rtd_transfer import REPOSITORY
from docs.rtd_transfer import WORKFLOW

SHA = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
MAX_ARCHIVE = 1_000_000_000
CHANNELS = {"pr", "latest", "stable", "prerelease"}
PROJECTS = LEGACY_PROJECTS | {"spectrochempy-docs"}
REQUIRED_PAGES = ("index.html", "reference/index.html", "objects.inv")


class ObsoleteRunError(ValueError):
    """The source is no longer the revision to publish."""


def source_commit(run):
    commit = run.get("head_sha", "")
    if (
        run.get("repository", {}).get("full_name") != REPOSITORY
        or run.get("path") != WORKFLOW
        or run.get("conclusion") != "success"
        or not SHA.fullmatch(commit)
    ):
        raise ValueError("Untrusted documentation workflow run")
    return commit


def destinations(run, *, master=None, pull_request=None, release=None, heads=None):
    """Return RTD destinations for a successful, current official source run."""
    commit = source_commit(run)
    event = run["event"]
    branch = run.get("head_branch") or ""
    if event == "pull_request":
        pr = pull_request or {}
        head = pr.get("head", {})
        base = pr.get("base", {})
        if (
            pr.get("state") != "open"
            or head.get("sha") != commit
            or head.get("ref") != branch
            or base.get("ref") != "master"
            or (base.get("repo") or {}).get("full_name") != REPOSITORY
            or (head.get("repo") or {}).get("full_name") != REPOSITORY
            or not isinstance(pr.get("number"), int)
        ):
            raise ObsoleteRunError("Pull request is closed, outdated, or from a fork")
        return [(str(pr["number"]), "external")]
    if event in {"push", "schedule", "workflow_dispatch"} and branch == "master":
        if commit != master:
            raise ObsoleteRunError("Documentation run is not current master")
        return [("master", "branch")]
    if event in {"release", "workflow_dispatch"} and branch.startswith(TAG_PREFIX):
        route = published_release({"action": "published", "release": release or {}})
        if branch != route["tag"]:
            raise ValueError("Documentation run does not match the release tag")
        heads = heads or {}
        alias = route["docs_branch"]
        if alias == "stable":
            if heads.get(route["version"]) != commit:
                raise ValueError("Release archive does not match the tag")
            targets = [(route["version"], "branch")]
            if heads.get(alias) == commit:
                targets.append((alias, "branch"))
            return targets
        if heads.get(alias) != commit:
            raise ObsoleteRunError("Release documentation branch is not current")
        return [(alias, "branch")]
    raise ObsoleteRunError("Documentation run is outside the publication channels")


def live_destinations(run, token):
    commit = source_commit(run)
    if (run.get("head_repository") or {}).get("full_name") != REPOSITORY:
        raise ObsoleteRunError("Fork previews remain on the native RTD builder")
    branch = run.get("head_branch") or ""
    if run["event"] == "pull_request":
        owner = REPOSITORY.split("/")[0]
        query = urlencode(
            {"state": "open", "base": "master", "head": f"{owner}:{branch}"}
        )
        pulls = github(f"pulls?{query}", token)
        if len(pulls) != 1:
            raise ObsoleteRunError("No unique open PR for this documentation run")
        return destinations(run, pull_request=pulls[0])
    if branch.startswith(TAG_PREFIX) and run["event"] in {
        "release",
        "workflow_dispatch",
    }:
        tag = quote(branch, safe="")
        release = github(f"releases/tags/{tag}", token)
        route = published_release({"action": "published", "release": release})
        if github(f"commits/{tag}", token)["sha"] != commit:
            raise ObsoleteRunError(
                "Published tag no longer points to the source commit"
            )
        names = {route["docs_branch"], "stable"}
        if route["docs_branch"] == "stable":
            names.add(route["version"])
        refs = {
            name: github(f"branches/{name}", token)["commit"]["sha"]
            for name in sorted(names)
        }
        alias = route["docs_branch"]
        if alias == "prerelease" and release_line(commit, token) <= release_line(
            refs["stable"], token
        ):
            raise ObsoleteRunError("The prerelease is superseded by stable")
        if refs[alias] != commit and is_ancestor(refs[alias], commit, token):
            raise RuntimeError(
                f"GitHub has not prepared the {alias} branch for this release"
            )
        return destinations(run, release=release, heads=refs)
    return destinations(run, master=github("branches/master", token)["commit"]["sha"])


def release_line(commit, token):
    item = github(f"contents/zenodo.json?ref={commit}", token)
    version = parse_release(json.loads(base64.b64decode(item["content"]))["version"])
    return version.major, version.minor, version.micro


def is_ancestor(older, newer, token):
    if older == newer:
        return True
    return github(f"compare/{older}...{newer}?per_page=1", token)["status"] == "ahead"


def channel_for(run):
    if run["event"] == "pull_request":
        return "pr"
    branch = run.get("head_branch") or ""
    if branch == "master":
        return "latest"
    if branch.startswith(TAG_PREFIX):
        return "prerelease" if "rc" in branch else "stable"
    raise ObsoleteRunError("Documentation run is outside the publication channels")


def html_artifact(run_id, commit, token):
    items = github(f"actions/runs/{run_id}/artifacts?per_page=100", token)["artifacts"]
    matches = [
        item
        for item in items
        if item["name"] == f"docs-html-{commit}" and not item["expired"]
    ]
    if not matches:
        jobs = github(f"actions/runs/{run_id}/jobs?per_page=100", token)["jobs"]
        if jobs and all(job["conclusion"] == "skipped" for job in jobs):
            raise ObsoleteRunError("The documentation producer was skipped")
    if len(matches) != 1 or not DIGEST.fullmatch(matches[0].get("digest") or ""):
        raise RuntimeError("A unique HTML artifact with a GitHub digest is required")
    return matches[0]


def ensure_full_if_labeled(run_id, number, token):
    pr = github(f"pulls/{int(number)}", token)
    if any(label["name"] == "docs-full" for label in pr.get("labels", [])):
        jobs = github(f"actions/runs/{run_id}/jobs?per_page=100", token)["jobs"]
        render = [job for job in jobs if job["name"] == "Render integrated Sphinx site"]
        if len(render) != 1 or render[0]["conclusion"] != "success":
            raise ObsoleteRunError("PR requires a successful full documentation render")


def fetch_archive(artifact, archive, token):
    url = signed_url(artifact["id"], token)
    with urlopen(url, timeout=120) as response, archive.open("xb") as target:  # noqa: S310
        while chunk := response.read(1024 * 1024):
            if target.tell() + len(chunk) > MAX_ARCHIVE:
                raise ValueError("Compressed HTML artifact is too large")
            target.write(chunk)


def extract_html(archive, digest, target):
    with archive.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != f"sha256:{actual}":
        raise ValueError("HTML artifact checksum mismatch")
    with ZipFile(archive) as bundle:
        entries = bundle.infolist()
        if (
            len(entries) > 100_000
            or sum(entry.file_size for entry in entries) > MAX_ARCHIVE
        ):
            raise ValueError("Uncompressed HTML artifact is too large")
        names = set()
        for entry in entries:
            name = entry.filename.rstrip("/") if entry.is_dir() else entry.filename
            mode = stat.S_IFMT(entry.external_attr >> 16)
            if (
                name in names
                or any(part in {"", ".", ".."} for part in name.split("/"))
                or "\\" in name
                or mode not in {0, stat.S_IFREG, stat.S_IFDIR}
            ):
                raise ValueError(f"Unsafe HTML archive path: {name!r}")
            names.add(name)
        target.mkdir()
        for entry in entries:
            path = target / entry.filename
            if entry.is_dir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(entry) as source, path.open("xb") as output:
                    shutil.copyfileobj(source, output)
    if any(
        not (target / name).is_file() or not (target / name).stat().st_size
        for name in REQUIRED_PAGES
    ):
        raise ValueError(
            "HTML artifact is missing the site index, API index, or inventory"
        )


def read_rtd(project, path, token):
    if project == "spectrochempy-docs":
        with urlopen(f"{RTD_API}/projects/{project}/{path}", timeout=30) as response:  # noqa: S310
            return json.load(response)
    return rtd(f"projects/{project}/{path}", token)


def upload(html, project, version, kind, commit, token):
    executable = shutil.which("readthedocs")
    if executable is None:
        raise RuntimeError("The readthedocs upload client is required")
    env = {**os.environ, "READTHEDOCS_TOKEN": token}
    env.pop("GH_TOKEN", None)
    result = subprocess.run(  # noqa: S603
        [
            executable,
            "--api-url",
            RTD_API.removesuffix("/api/v3"),
            "upload",
            "--project-slug",
            project,
            "--html",
            str(html),
            "--version-name",
            version,
            "--version-type",
            kind,
            "--commit",
            commit,
        ],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        timeout=1200,
    )
    match = re.fullmatch(
        rf"https://app\.readthedocs\.org/projects/{re.escape(project)}/builds/(\d+)/?",
        result.stdout.strip(),
    )
    if not match:
        raise RuntimeError("Unexpected RTD build URL")
    build_id = int(match[1])
    for _ in range(60):
        build = read_rtd(project, f"builds/{build_id}/", token)
        state = build["state"]
        if isinstance(state, dict):
            state = state["code"]
        if state in {"finished", "cancelled"}:
            allowed = {version}
            if version == "master":
                allowed.add("latest")
            if (
                state != "finished"
                or build["success"] is not True
                or build["commit"] != commit
                or str(build["version"]) not in allowed
            ):
                raise RuntimeError(
                    f"RTD build {build_id} did not publish the planned revision"
                )
            print(result.stdout.strip(), flush=True)  # noqa: T201
            return
        time.sleep(10)
    raise RuntimeError(f"RTD build {build_id} did not finish in time")


def latest_upload_name(project, token):
    try:
        version = read_rtd(project, "versions/latest/", token)
    except HTTPError as error:
        if (
            project in {"spectrochempy-artifacts-test", "spectrochempy-docs"}
            and error.code == 404
        ):
            return "latest"
        raise
    if version["type"] == "branch":
        if version["identifier"] == "master":
            return "master"
        if (
            project in {"spectrochempy-artifacts-test", "spectrochempy-docs"}
            and version["identifier"] == "latest"
        ):
            return "latest"
    raise ValueError("RTD latest does not refer to master")


def archive_exists(project, version, marker, token):
    try:
        item = read_rtd(project, f"versions/{version}/", token)
    except HTTPError as error:
        if error.code == 404:
            return False
        raise
    if not item.get("built"):
        return False
    url = item.get("urls", {}).get("documentation", "")
    from urllib.parse import urlsplit

    parsed = urlsplit(url)
    allowed = {f"{project}.readthedocs.io"}
    if project == "spectrochempy":
        allowed.add("www.spectrochempy.fr")
    if parsed.scheme != "https" or parsed.hostname not in allowed or parsed.username:
        raise ValueError("Unexpected archive documentation URL")
    try:
        request = Request(
            url.rstrip("/") + "/_static/spectrochempy-upload-provenance.json",
            headers={"User-Agent": "spectrochempy-docs-publisher/1.0"},
        )
        with urlopen(request, timeout=30) as response:  # noqa: S310
            existing = json.load(response)
    except HTTPError as error:
        if error.code == 404:
            raise ValueError("Existing archive has no verifiable provenance") from error
        raise
    if existing != marker:
        raise ValueError("Existing archive has different provenance")
    return True


def publish(run_id, project, github_token, rtd_token, *, smoke=False, channels=None):
    if project not in PROJECTS or (
        smoke and project not in {"spectrochempy-artifacts-test", "spectrochempy-docs"}
    ):
        raise ValueError("Unexpected RTD project")
    run = github(f"actions/runs/{run_id}", github_token)
    commit = source_commit(run)
    if channels is not None and channel_for(run) not in channels:
        raise ObsoleteRunError("Automatic upload is disabled for this channel")
    if project == "spectrochempy" and channel_for(run) in {"stable", "prerelease"}:
        raise ValueError(
            "Direct release uploads to the legacy project are not supported"
        )
    targets = live_destinations(run, github_token)
    if smoke and targets != [("master", "branch")]:
        raise ValueError("Smoke tests require a successful run for current master")
    artifact = html_artifact(run_id, commit, github_token)
    with tempfile.TemporaryDirectory(prefix="scp-rtd-upload-") as directory:
        root = Path(directory)
        archive = root / "site.zip"
        fetch_archive(artifact, archive, github_token)
        html = root / "html"
        extract_html(archive, artifact["digest"], html)
        for version, kind in targets:
            if (version, kind) not in live_destinations(run, github_token):
                if version == "stable":
                    continue
                raise ObsoleteRunError(
                    "Publication destination changed during preparation"
                )
            if kind == "external":
                ensure_full_if_labeled(run_id, version, github_token)
            if smoke:
                version = f"upload-smoke-{commit[:7]}"
            elif version == "master":
                version = latest_upload_name(project, rtd_token)
            archive_already_uploaded = False
            if kind == "branch" and re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
                marker = {
                    "commit": commit,
                    "run_id": run_id,
                    "digest": artifact["digest"],
                }
                archive_already_uploaded = archive_exists(
                    project, version, marker, rtd_token
                )
                if not archive_already_uploaded:
                    (html / "_static").mkdir(exist_ok=True)
                    marker_path = (
                        html / "_static" / "spectrochempy-upload-provenance.json"
                    )
                    if marker_path.exists():
                        raise ValueError(
                            "Artifact already contains the reserved provenance file"
                        )
                    marker_path.write_text(json.dumps(marker), encoding="utf-8")
            if not archive_already_uploaded:
                upload(html, project, version, kind, commit, rtd_token)
                if kind == "branch" and re.fullmatch(
                    r"[0-9]+\.[0-9]+\.[0-9]+", version
                ):
                    marker_path.unlink()
            if project != "spectrochempy-docs" and (
                version in {"stable", "prerelease"}
                or (kind == "branch" and version[0].isdigit())
            ):
                if (version, kind) not in live_destinations(run, github_token):
                    raise ObsoleteRunError(
                        "Release branches have advanced since the upload"
                    )
                rtd(
                    f"projects/{project}/versions/{version}/",
                    rtd_token,
                    "PATCH",
                    {"hidden": False},
                )
            if version == "stable" and project != "spectrochempy-docs":
                hide_superseded_prerelease(project, commit, github_token, rtd_token)


def hide_superseded_prerelease(project, stable, github_token, rtd_token):
    path = f"projects/{project}/versions/prerelease/"
    try:
        rtd(path, rtd_token)
        rc = github("branches/prerelease", github_token)["commit"]["sha"]
    except HTTPError as error:
        if error.code == 404:
            return
        raise
    if release_line(rc, github_token) <= release_line(stable, github_token):
        rtd(path, rtd_token, "PATCH", {"hidden": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", type=int, required=True)
    parser.add_argument("--project", choices=sorted(PROJECTS), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-obsolete", action="store_true")
    parser.add_argument("--channels", type=json.loads, default=argparse.SUPPRESS)
    args = parser.parse_args()
    if hasattr(args, "channels") and (
        not isinstance(args.channels, list)
        or any(
            not isinstance(channel, str) or channel not in CHANNELS
            for channel in args.channels
        )
    ):
        parser.error(
            "--channels must be a JSON list of pr, latest, stable, or prerelease"
        )
    try:
        publish(
            args.run_id,
            args.project,
            os.environ["GH_TOKEN"],
            os.environ["READTHEDOCS_TOKEN"],
            smoke=args.smoke,
            channels=getattr(args, "channels", None),
        )
    except ObsoleteRunError as error:
        if not args.skip_obsolete:
            raise
        print(f"Skipping documentation upload: {error}", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
