"""Publish immutable Core Conda artifacts to their event-derived label."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import conda_publish
from release_version import published_release
from validate_release_artifacts import ValidationReport
from validate_release_artifacts import _read_conda_package
from validate_release_artifacts import discover_conda_artifact
from validate_release_artifacts import validate_conda_metadata

PACKAGE = "spectrochempy"
OWNER = "spectrocat"


def remote_state(path, version, label):
    """Return whether the exact artifact already exists; reject any conflict."""
    rows = conda_publish.fetch_json(
        conda_publish.ANACONDA_FILES_URL.format(owner=OWNER, package=PACKAGE)
    )
    if rows is None:
        return False
    if not isinstance(rows, list):
        raise ValueError("Invalid Anaconda file inventory")
    matching = [r for r in rows if r.get("version") == version]
    if not matching:
        return False
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    for row in matching:
        labels = {
            item if isinstance(item, str) else item.get("name")
            for item in row.get("labels", [])
        }
        if (
            row.get("basename") != f"noarch/{path.name}"
            or row.get("sha256") != digest
            or labels != {label}
        ):
            raise ValueError(
                "Published Core version differs in filename, digest or labels"
            )
    return True


def publish(event, artifact, *, dry_run=False, retries=8, delay=15):
    """Validate metadata, never overwrite, and verify exact post-upload identity."""
    route = published_release(event)
    path = Path(artifact)
    version, label = route["version"], route["conda_label"]
    report = ValidationReport(PACKAGE, version, "conda")
    if discover_conda_artifact(path, PACKAGE, version, report) is not None:
        validate_conda_metadata(path, PACKAGE, version, report)
    if not report.passed:
        raise ValueError(report.to_markdown())
    if _read_conda_package(path).index.get("subdir") != "noarch":
        raise ValueError("Core publication requires a noarch Conda artifact")
    if remote_state(path, version, label):
        return 0
    if dry_run:
        sys.stdout.write(f"Would publish {path.name} to {OWNER}/label/{label}\n")
        return 0
    result = conda_publish.upload_conda(
        path, plugin=PACKAGE, version=version, owner=OWNER, label=label, verify=False
    )
    for attempt in range(retries):
        if remote_state(path, version, label):
            return 0
        if result != 0:
            return result
        if attempt + 1 < retries:
            time.sleep(delay)
    raise RuntimeError("Uploaded Core artifact could not be verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    return publish(
        json.loads(args.event.read_text()), args.artifact, dry_run=args.dry_run
    )


if __name__ == "__main__":
    raise SystemExit(main())
