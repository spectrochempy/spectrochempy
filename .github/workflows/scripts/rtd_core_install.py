"""Install the RTD checkout and preserve its exact editable Core under plugins."""

# ruff: noqa: S603, S607

import argparse
import json
import os
import subprocess
import sys
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

from release_version import TAG_PREFIX
from release_version import ReleaseVersionError
from release_version import canonical_version
from release_version import is_prerelease

ROOT = Path(__file__).resolve().parents[3]
RECORD = ROOT / "build" / "rtd-core-identity.json"
CONSTRAINT = ROOT / "build" / "rtd-core-constraints.txt"


def release_target(slug, root=ROOT, git=None):
    """Require release views to build their protected branch/tag commit."""
    git = git or (
        lambda *args: subprocess.check_output(
            ["git", *args], cwd=root, text=True
        ).strip()
    )
    if slug in {"stable", "prerelease"}:
        version = canonical_version(
            json.loads((root / "zenodo.json").read_text())["version"]
        )
        if is_prerelease(version) != (slug == "prerelease"):
            raise ValueError(
                "Release documentation channel disagrees with checkout version"
            )
        expected = git("ls-remote", "origin", f"refs/heads/{slug}").split()
        if not expected or expected[0] != git("rev-parse", "HEAD"):
            raise ValueError("RTD checkout does not match the protected release branch")
        return version
    name = slug.removeprefix(TAG_PREFIX)
    try:
        version = canonical_version(name)
    except ReleaseVersionError:
        return None
    declared = canonical_version(
        json.loads((root / "zenodo.json").read_text())["version"]
    )
    if declared != version:
        raise ValueError(
            "Archived documentation version disagrees with checkout metadata"
        )
    return version


def core_identity(root=ROOT):
    dist = distribution("spectrochempy")
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    url = urlsplit(direct.get("url", ""))
    if (
        url.scheme != "file"
        or bool(url.netloc)
        or Path(url2pathname(url.path)).resolve() != root.resolve()
        or direct.get("dir_info", {}).get("editable") is not True
    ):
        raise ValueError("RTD Core must remain editable from this exact checkout")
    return {"root": str(root.resolve()), "version": dist.version}


def install():
    target = release_target(os.environ.get("READTHEDOCS_VERSION", ""))
    env = dict(os.environ)
    if target:
        env["SETUPTOOLS_SCM_PRETEND_VERSION"] = target
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-e", ".[docs,wavelets]"],
        cwd=ROOT,
        env=env,
        check=True,
    )
    identity = core_identity()
    if target and identity["version"] != target:
        raise ValueError(
            "Installed Core does not match the release documentation version"
        )
    if target:
        import_module("update_version_and_release_notes")._generate_release_index(
            target
        )
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(identity) + "\n")
    CONSTRAINT.write_text(f"spectrochempy=={identity['version']}\n")


def check():
    if core_identity() != json.loads(RECORD.read_text()):
        raise ValueError("Plugin installation replaced the RTD Core")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["install", "check"])
    args = parser.parse_args()
    install() if args.command == "install" else check()
