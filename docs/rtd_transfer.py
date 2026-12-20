# ruff: noqa: S310, S603, S607, T201
"""Select verified public GitHub results without exposing an Actions token to RTD."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.parse import urlsplit
from urllib.request import Request
from urllib.request import urlopen
from zipfile import ZipFile

REPOSITORY = "spectrochempy/spectrochempy"
API = f"https://api.github.com/repos/{REPOSITORY}"
WORKFLOW = ".github/workflows/docs-artifact-prototype.yml"
GITHUB_ACTIONS_APP = 15368
KINDS = ("tutorials", "gallery")


def public_mode():
    return os.environ.get("SCPY_RTD_GITHUB_RESULTS") == "1" and (
        os.environ.get("READTHEDOCS_VERSION") == "latest"
        or (
            os.environ.get("READTHEDOCS_VERSION_TYPE") == "external"
            and os.environ.get("SCPY_RTD_GITHUB_RESULTS_PR") == "1"
        )
    )


def selected():
    if os.environ.get("READTHEDOCS_VERSION") == "prerelease":
        return False
    return public_mode() or (
        os.environ.get("SCPY_RTD_DOCS_ARTIFACTS") == "1"
        and os.environ.get("READTHEDOCS_VERSION_TYPE") != "external"
    )


def check_name(project):
    return f"RTD prepared inputs: {project}"


def _json(path):
    request = Request(
        f"{API}/{path}",
        headers={"Accept": "application/vnd.github+json"},
    )
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def storage_url(url):
    parsed = urlsplit(url)
    hostname = parsed.hostname or ""
    if (
        parsed.scheme != "https"
        or parsed.username
        or parsed.password
        or parsed.port not in (None, 443)
        or not hostname.endswith(
            (".blob.core.windows.net", ".actions.githubusercontent.com")
        )
    ):
        raise ValueError("Unexpected GitHub artifact storage URL")
    return url


def envelope(commit):
    project = os.environ.get("READTHEDOCS_PROJECT", "spectrochempy")
    query = urlencode({"check_name": check_name(project), "per_page": 100})
    checks = _json(f"commits/{commit}/check-runs?{query}")["check_runs"]
    for check in sorted(checks, key=lambda item: item["id"], reverse=True):
        if (
            check.get("name") != check_name(project)
            or check.get("head_sha") != commit
            or check.get("app", {}).get("id") != GITHUB_ACTIONS_APP
            or check.get("conclusion") != "success"
        ):
            continue
        value = json.loads(check["output"]["text"])
        if value.get("commit") != commit or value.get("project") != project:
            raise RuntimeError("The prepared inputs do not match this RTD checkout")
        if value.get("expires_at", 0) <= time.time() + 5:
            continue
        if set(value.get("artifacts", {})) != set(KINDS):
            raise RuntimeError("Incomplete prepared input pair")
        return value
    return None


def verified_inputs(commit):
    value = envelope(commit)
    if value is None:
        return None
    run_id = int(value["run_id"])
    run = _json(f"actions/runs/{run_id}")
    if (
        run["head_sha"] != commit
        or run.get("repository", {}).get("full_name") != REPOSITORY
        or run.get("path") != WORKFLOW
        or run.get("conclusion") != "success"
        or run.get("event")
        not in {"push", "pull_request", "workflow_dispatch", "schedule"}
    ):
        raise RuntimeError("The prepared inputs come from an unexpected workflow run")
    artifacts = {
        item["id"]: item
        for item in _json(f"actions/runs/{run_id}/artifacts?per_page=100")["artifacts"]
        if not item["expired"]
    }
    result = {}
    for kind, entry in value["artifacts"].items():
        artifact = artifacts.get(entry["id"])
        if (
            artifact is None
            or artifact["name"] != f"docs-{kind}-{commit}"
            or artifact.get("digest") != entry["digest"]
        ):
            raise RuntimeError(
                "Prepared input identity or checksum differs from GitHub"
            )
        result[kind] = {**artifact, "transfer_url": storage_url(entry["url"])}
    return run_id, result


def prepared_directory(commit):
    return Path(__file__).resolve().parents[1] / "build" / "rtd-inputs" / commit


def extract_verified(response, digest, destination):
    with tempfile.TemporaryFile(dir=destination.parent) as archive:
        shutil.copyfileobj(response, archive)
        archive.seek(0)
        if digest != f"sha256:{hashlib.file_digest(archive, 'sha256').hexdigest()}":
            raise RuntimeError("GitHub Actions artifact ZIP checksum mismatch")
        archive.seek(0)
        with ZipFile(archive) as bundle:
            bundle.extractall(destination)


def prepare_inputs(commit):
    selection = verified_inputs(commit)
    if selection is None:
        return False

    run_id, artifacts = selection
    destination = prepared_directory(commit)
    destination.parent.mkdir(parents=True, exist_ok=True)
    identity = {
        "run_id": run_id,
        "artifacts": {
            kind: [item["id"], item["digest"]] for kind, item in artifacts.items()
        },
    }
    if destination.exists():
        if json.loads((destination / "source.json").read_text()) != identity:
            raise RuntimeError("Cached RTD inputs belong to another artifact pair")
        return True
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / "inputs"
        staged.mkdir()
        for kind, original in artifacts.items():
            artifact = original
            deadline = time.monotonic() + 90
            while True:
                if artifact is not None:
                    try:
                        with urlopen(artifact["transfer_url"], timeout=60) as response:
                            extract_verified(
                                response, original["digest"], staged / kind
                            )
                        break
                    except HTTPError as error:
                        if error.code not in {401, 403, 410}:
                            raise
                        error.close()
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"No renewed download link for {kind} in run {run_id}"
                    )
                time.sleep(10)
                refreshed = verified_inputs(commit)
                artifact = None
                if refreshed is not None:
                    new_run, items = refreshed
                    artifact = items[kind]
                    if (new_run, artifact["id"], artifact["digest"]) != (
                        run_id,
                        original["id"],
                        original["digest"],
                    ):
                        raise RuntimeError(
                            "Prepared artifact identity changed during transfer"
                        )
        (staged / "source.json").write_text(json.dumps(identity))
        staged.rename(destination)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("selected", "ready"))
    args = parser.parse_args()
    if args.operation == "selected":
        return 0 if selected() else 1
    if not public_mode():
        return 0
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parents[1], text=True
    ).strip()
    if not prepare_inputs(commit):
        print(
            "GitHub is preparing the documentation; RTD will be triggered when ready."
        )
        return 183
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
