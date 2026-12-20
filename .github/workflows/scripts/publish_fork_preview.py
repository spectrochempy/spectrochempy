"""Publish untrusted fork PR HTML to its RTD preview after manual approval."""

import argparse
import os
import tempfile
from pathlib import Path

from transfer_rtd_results import REPOSITORY
from transfer_rtd_results import github
from verify_docs_upload import ensure_full_if_labeled
from verify_docs_upload import extract_html
from verify_docs_upload import fetch_archive
from verify_docs_upload import html_artifact
from verify_docs_upload import source_commit
from verify_docs_upload import upload

PROJECT = "spectrochempy-docs"


def current_preview(run, pr, number):
    commit = source_commit(run)
    head = pr.get("head") or {}
    base = pr.get("base") or {}
    source_repo = head.get("repo") or {}
    run_repo = run.get("head_repository") or {}
    if (
        run.get("status") != "completed"
        or run.get("event") != "pull_request"
        or pr.get("number") != number
        or pr.get("state") != "open"
        or base.get("ref") != "master"
        or (base.get("repo") or {}).get("full_name") != REPOSITORY
        or not source_repo.get("id")
        or source_repo.get("full_name") == REPOSITORY
        or source_repo.get("id") != run_repo.get("id")
        or source_repo.get("full_name") != run_repo.get("full_name")
        or head.get("ref") != run.get("head_branch")
        or head.get("sha") != commit
    ):
        raise ValueError("Run does not match the current open fork PR")
    return commit


def publish(run_id, number, github_token, rtd_token):
    if run_id <= 0 or number <= 0:
        raise ValueError("Run ID and PR number must be positive")
    run = github(f"actions/runs/{run_id}", github_token)

    def check():
        pr = github(f"pulls/{number}", github_token)
        commit = current_preview(run, pr, number)
        ensure_full_if_labeled(run_id, number, github_token)
        return commit

    commit = check()
    artifact = html_artifact(run_id, commit, github_token)
    with tempfile.TemporaryDirectory(prefix="scp-rtd-fork-preview-") as directory:
        root = Path(directory)
        archive = root / "site.zip"
        fetch_archive(artifact, archive, github_token)
        html = root / "html"
        extract_html(archive, artifact["digest"], html)
        if check() != commit:
            raise ValueError("PR changed during preview preparation")
        upload(html, PROJECT, str(number), "external", commit, rtd_token)
        try:
            if check() != commit:
                raise ValueError("PR head changed")
        except Exception as error:
            raise RuntimeError(
                "Could not confirm the PR after upload; the preview may be stale "
                "or belong to a closed PR and remains published"
            ) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pull-request", type=int, required=True)
    parser.add_argument("--run-id", type=int, required=True)
    args = parser.parse_args()
    publish(
        args.run_id,
        args.pull_request,
        os.environ["GH_TOKEN"],
        os.environ["READTHEDOCS_TOKEN"],
    )


if __name__ == "__main__":
    main()
