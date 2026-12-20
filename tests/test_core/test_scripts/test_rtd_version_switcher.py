"""Exercise the RTD version selector with both addon loading orders."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[3]


def test_rtd_version_switcher():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed to exercise documentation JavaScript")
    result = subprocess.run(
        [node, str(Path(__file__).with_suffix(".cjs"))],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
