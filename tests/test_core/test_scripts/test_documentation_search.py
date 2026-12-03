# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from jinja2 import Environment
from jinja2 import FileSystemLoader

ROOT = Path(__file__).parents[3]


def test_main_navigation_has_one_search_entrypoint():
    env = Environment(
        loader=FileSystemLoader(ROOT / "docs" / "_templates"), autoescape=True
    )
    html = env.get_template("navbar-nav.html").render(
        _=lambda value: value,
        hasdoc=lambda _target: True,
        pathto=lambda path: f"{path}.html",
        include_api=True,
        section_title="Guides",
        pagename="userguide/index",
    )
    assert "Core + NMR search" not in html
    for path in (
        "gettingstarted/index",
        "userguide/index",
        "reference/navigation",
        "gettingstarted/examples/index",
        "credits/index",
    ):
        assert f'href="{path}.html"' in html


def test_registered_plugins_have_explicit_version_pairs():
    projects = json.loads((ROOT / "docs/documentation-search.json").read_text())
    assert len({plugin["project"] for plugin in projects}) == len(projects)
    nmr = next(p for p in projects if p["project"] == "spectrochempy-nmr")
    assert nmr["versions"]["latest"] == "latest"
    assert nmr["versions"]["stable"] == "stable"
    assert "1.3.1" not in nmr["versions"]


def test_search_button_integration():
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
