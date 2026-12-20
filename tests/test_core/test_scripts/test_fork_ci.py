"""Protect lightweight branch checks and the upstream CI boundary."""

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github/workflows"


def test_branch_check_reuses_only_the_core_test():
    workflow = yaml.safe_load((WORKFLOWS / "test_package.yml").read_text())
    # PyYAML reads the unquoted YAML key "on" as True.
    assert workflow[True]["push"]["branches"] == ["**"]
    full = workflow["jobs"]["test-package"]
    branch = workflow["jobs"]["core-only"]
    rows = full["strategy"]["matrix"]["include"]
    assert branch["strategy"]["matrix"]["include"] == [
        row for row in rows if row["core_only"]
    ]
    assert len(branch["strategy"]["matrix"]["include"]) == 1
    assert branch["steps"] == full["steps"]
    version = next(s for s in branch["steps"] if "latest-tag" in s.get("run", ""))
    assert "!matrix.core_only" in version["if"]


@pytest.mark.parametrize(
    "workflow",
    [
        "build_package",
        "test_citing_papers",
        "test_nmr_plugin_consumption",
        "test_plugin_recovery",
        "validate_release_artifacts",
    ],
)
def test_auxiliary_jobs_require_upstream_or_manual_dispatch(workflow):
    jobs = yaml.safe_load((WORKFLOWS / f"{workflow}.yml").read_text())["jobs"]
    for job in jobs.values():
        if "needs" not in job:
            assert job["if"] == (
                "github.repository == 'spectrochempy/spectrochempy' || "
                "github.event_name == 'workflow_dispatch'"
            )
