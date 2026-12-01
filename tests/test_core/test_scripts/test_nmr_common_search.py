# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

import ast
import os
from pathlib import Path

import pytest
from jinja2 import Environment
from jinja2 import FileSystemLoader

ROOT = Path(__file__).parents[3]


def _search_target(context):
    tree = ast.parse((ROOT / "docs" / "conf.py").read_text(encoding="utf-8"))
    helper = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_nmr_common_search_url"
    )
    namespace = {"os": os}
    exec(  # noqa: S102 - the function is read from the repository itself
        compile(ast.Module(body=[helper], type_ignores=[]), "conf.py", "exec"),
        namespace,
    )
    return namespace["_nmr_common_search_url"](context)


@pytest.mark.parametrize(
    ("context", "target"),
    [("development", "latest"), ("preview", "latest"), ("stable", "stable")],
)
def test_common_search_navigation_preserves_the_native_sections(
    context, target, monkeypatch
):
    monkeypatch.delenv("SCPY_NMR_SEARCH_URL", raising=False)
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
        nmr_common_search_url=_search_target(context),
    )
    assert f'href="https://nmr.spectrochempy.fr/{target}/search.html"' in html
    assert 'aria-label="Search Core and NMR"' in html
    for path in (
        "gettingstarted/index",
        "userguide/index",
        "reference/navigation",
        "gettingstarted/examples/index",
        "credits/index",
    ):
        assert f'href="{path}.html"' in html


def test_common_search_target_can_be_overridden_for_preproduction(monkeypatch):
    url = "https://nmr.spectrochempy.fr/stable-preview/search.html"
    monkeypatch.setenv("SCPY_NMR_SEARCH_URL", url)
    assert _search_target("stable") == url
