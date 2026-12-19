"""Advance and explicitly build documentation for published Core releases only."""

# ruff: noqa: S603, S607

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from packaging.version import Version
from release_version import TAG_PREFIX
from release_version import canonical_version
from release_version import published_release
from sync_rtd_versions import Client


class Repository:
    def git(self, *args):
        return subprocess.check_output(["git", *args], text=True).strip()

    def heads(self):
        return {
            ref.removeprefix("refs/heads/"): sha
            for sha, ref in (
                line.split()
                for line in self.git("ls-remote", "--heads", "origin").splitlines()
            )
        }

    def commit(self, tag):
        return self.git("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}")

    def version_at(self, sha):
        metadata = json.loads(self.git("show", f"{sha}:zenodo.json"))
        version = canonical_version(metadata["version"])
        if TAG_PREFIX + version not in self.git("tag", "--points-at", sha).splitlines():
            raise ValueError("Documentation metadata does not match a Core tag")
        return Version(version)

    def ancestor(self, old, new):
        result = subprocess.run(
            ["git", "merge-base", "--is-ancestor", old, new], check=False
        )
        if result.returncode not in (0, 1):
            raise RuntimeError("Cannot verify documentation branch ancestry")
        return result.returncode == 0

    def push(self, changes):
        args = ["push", "--atomic"]
        args += [
            f"--force-with-lease=refs/heads/{name}:{old}" for name, old, _ in changes
        ]
        args += ["origin", *[f"{new}:refs/heads/{name}" for name, _, new in changes]]
        self.git(*args)


def branch_plan(route, sha, repo):
    """Plan immutable archives and monotonic aliases against current remote heads."""
    heads = repo.heads()
    stable = heads.get("stable")
    if not stable:
        raise ValueError("Existing stable branch is required")
    version = Version(route["version"])
    stable_version = repo.version_at(stable)
    if stable_version.is_prerelease:
        raise ValueError("Stable branch must point at a final release")
    changes = []
    if route["docs_branch"] == "stable":
        archive = heads.get(route["version"])
        if archive and archive != sha:
            raise ValueError("Numeric release archive is immutable")
        if version < stable_version:
            return [], []
        if not archive:
            changes.append((route["version"], "", sha))
    alias = route["docs_branch"]
    old = heads.get(alias)
    if version < stable_version or (
        alias == "prerelease" and version <= stable_version
    ):
        return changes, []
    if old:
        previous = repo.version_at(old)
        if version < previous:
            return changes, []
        if version == previous and old != sha:
            raise ValueError("A released version cannot be replaced")
    if not repo.ancestor(stable, sha) or (old and not repo.ancestor(old, sha)):
        raise ValueError("Release does not descend from current documentation")
    if old != sha:
        changes.append((alias, old or "", sha))
    targets = [alias]
    if alias == "stable":
        targets.append(route["version"])
    return changes, targets


def check_project(client):
    """Reject incorrect stable/latest mappings without changing project settings."""
    versions = {v["slug"]: v for v in client.versions()}
    if not maps_to_branch(versions.get("latest", {}), "master"):
        raise ValueError("RTD latest must remain mapped to master")
    if not maps_to_branch(versions.get("stable", {}), "stable"):
        raise ValueError("RTD stable must track the protected stable branch")
    if client.request("GET", "").get("default_version") == "prerelease":
        raise ValueError("Prerelease must not be the default documentation")


def maps_to_branch(item, branch):
    """Recognize a native RTD branch or its explicit managed alias."""
    if item.get("slug") == "latest":
        return (
            item.get("type") == "branch"
            and item.get("ref") is None
            and item.get("identifier") == branch
        )
    return (
        item.get("type") == "branch"
        and item.get("ref") in (None, branch)
        and (item.get("ref") == branch or item.get("verbose_name") == branch)
    )


def build_versions(client, targets, *, hide_prerelease=False, delay=5):
    """Check mappings and explicitly trigger RTD, independent of GitHub webhooks."""
    client.request("POST", "sync-versions/")
    for attempt in range(12):
        versions = {v["slug"]: v for v in client.versions()}
        if all(target in versions for target in targets):
            break
        if attempt == 11:
            raise RuntimeError("Published documentation branches not registered on RTD")
        time.sleep(delay)
    project = client.request("GET", "")
    if project.get("default_version") == "prerelease":
        raise ValueError("Prerelease must not be the default documentation")
    latest = versions.get("latest", {})
    if not maps_to_branch(latest, "master"):
        raise ValueError("RTD latest must remain mapped to master")
    for target in targets:
        item = versions[target]
        if target == "stable":
            if not maps_to_branch(item, "stable"):
                raise ValueError("RTD stable must track the protected stable branch")
        elif not maps_to_branch(item, target):
            raise ValueError("RTD release channel must map to its Git branch")
    triggered = []
    for target in targets:
        client.request(
            "PATCH", f"versions/{target}/", {"active": True, "hidden": False}
        )
        response = client.request("POST", f"versions/{target}/builds/")
        if (
            not isinstance(response, dict)
            or not response.get("build", {}).get("id")
            or response.get("version", {}).get("slug") != target
        ):
            raise RuntimeError("RTD did not confirm a build for the requested version")
        triggered.append({"version": target, "build": response["build"]["id"]})
    if hide_prerelease and "prerelease" in versions:
        client.request("PATCH", "versions/prerelease/", {"hidden": True})
    return triggered


def publish(event, repo, *, client=None, apply=False, branches_only=False):
    route = published_release(event)
    sha = repo.commit(route["tag"])
    if repo.version_at(sha) != Version(route["version"]):
        raise ValueError("Published tag disagrees with checkout release metadata")
    changes, targets = branch_plan(route, sha, repo)
    plan = {
        "version": route["version"],
        "commit": sha,
        "changes": changes,
        "builds": targets,
    }
    if apply:
        if client is None:
            raise ValueError("RTD client is required before changing release branches")
        check_project(client)
        if changes:
            repo.push(changes)
        if targets and not branches_only:
            prerelease = repo.heads().get("prerelease")
            hide = route["docs_branch"] == "stable" and (
                not prerelease
                or repo.version_at(prerelease) <= Version(route["version"])
            )
            plan["triggered"] = build_versions(client, targets, hide_prerelease=hide)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--branches-only", action="store_true")
    args = parser.parse_args()
    client = None
    if args.apply:
        token = os.environ.get("SCPY_RTD_API_TOKEN")
        if not token:
            raise ValueError("SCPY_RTD_API_TOKEN is required")
        client = Client(token)
    plan = publish(
        json.loads(args.event.read_text()),
        Repository(),
        client=client,
        apply=args.apply,
        branches_only=args.branches_only,
    )
    sys.stdout.write(json.dumps(plan, indent=2) + "\n")


if __name__ == "__main__":
    main()
