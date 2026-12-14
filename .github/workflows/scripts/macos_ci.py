"""Evaluate macOS CI capacity exceptions and verify release test evidence."""

import json
import os
import subprocess
import sys
from pathlib import Path

MAC_JOB = "macOS Python 3.14 test execution"
REQUIRED_CHECK = "Test using macos-latest and python 3.14"
NO_RUNNER = (
    "The job was not acquired by Runner of type hosted even after multiple attempts"
)


def gh(*args):
    return json.loads(subprocess.check_output(["gh", *args], text=True))  # noqa: S603, S607


def pages(endpoint, key=None):
    for page in gh("api", "--paginate", "--slurp", endpoint):
        yield from page[key] if key else page


def jobs(run_id):
    return pages(
        f"repos/{{owner}}/{{repo}}/actions/runs/{run_id}/jobs?filter=all&per_page=100",
        "jobs",
    )


def mac_attempts(entries, sha, names=(MAC_JOB,)):
    return sorted(
        (
            j
            for j in entries
            if j["name"] in names
            and j["head_sha"] == sha
            and "macos-latest" in j["labels"]
        ),
        key=lambda j: j["run_attempt"],
        reverse=True,
    )


def passed(job):
    return job["conclusion"] == "success" and any(
        step["name"] == "Test package" and step["conclusion"] == "success"
        for step in job["steps"]
    )


def unavailable(job):
    if (
        job["conclusion"] != "cancelled"
        or job["runner_id"] != 0
        or job["steps"] != []
        or job["labels"] != ["macos-latest"]
    ):
        return False
    annotations = pages(f"repos/{{owner}}/{{repo}}/check-runs/{job['id']}/annotations")
    return any(
        a["path"] == ".github"
        and a["annotation_level"] == "failure"
        and a["message"] == NO_RUNNER
        for a in annotations
    )


def attempts_until_success(attempts):
    for job in attempts:
        if passed(job):
            break
        yield job


def merge_check():
    run_id = os.environ["GITHUB_RUN_ID"]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    pr = event.get("pull_request")
    sha = pr["head"]["sha"] if pr else os.environ["GITHUB_SHA"]
    attempts = mac_attempts(jobs(run_id), sha)
    if attempts and passed(attempts[0]):
        return "macOS tests passed."
    attempts = list(attempts_until_success(attempts))
    if (
        not pr
        or pr["head"]["ref"].startswith("release/")
        or len(attempts) < 2
        or attempts[0]["run_attempt"] == attempts[1]["run_attempt"]
        or not all(unavailable(j) for j in attempts)
    ):
        raise SystemExit(
            "A successful macOS test is required. After a capacity cancellation, rerun the macOS job."
        )

    checks = gh("pr", "checks", str(pr["number"]), "--json", "name,bucket,link")
    prefix = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run_id}/job/"
    other = [
        c
        for c in checks
        if not (c["name"] in {MAC_JOB, REQUIRED_CHECK} and c["link"].startswith(prefix))
    ]
    if not other or any(c["bucket"] not in {"pass", "skipping"} for c in other):
        raise SystemExit(
            "Other PR checks must finish successfully. Rerun this check after they finish."
        )
    links = ", ".join(j["html_url"] for j in attempts[:2])
    return f"macOS tests did not run. Two hosted-runner capacity cancellations on {sha}: {links}"


def release_check():
    sha = os.environ.get("RELEASE_COMMIT") or os.environ["GITHUB_SHA"]
    # Only trust tests of the tagged tree on the repository itself. PR tests
    # run against a synthetic merge commit and may have received a waiver.
    endpoint = f"repos/{{owner}}/{{repo}}/actions/workflows/test_package.yml/runs?head_sha={sha}&per_page=100"
    for run in pages(endpoint, "workflow_runs"):
        if run["event"] not in {"push", "workflow_dispatch"} or run["head_sha"] != sha:
            continue
        tests = mac_attempts(jobs(run["id"]), sha, (MAC_JOB, REQUIRED_CHECK))
        if tests and passed(tests[0]):
            return f"Release commit {sha} passed macOS tests: {tests[0]['html_url']}"
    raise SystemExit(
        "Run the Tests workflow on the release tag, wait for macOS success, then rerun publication."
    )


if __name__ == "__main__":
    message = release_check() if sys.argv[1:] == ["release"] else merge_check()
    sys.stdout.write(message + "\n")
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as summary:
        print(message, file=summary)
