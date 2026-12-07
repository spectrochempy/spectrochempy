"""Section introductions and global links remain reachable from the sidebar."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from jinja2 import Environment
from jinja2 import FileSystemLoader

ROOT = Path(__file__).parents[3]


def test_section_root_resolves_nested_pages_and_handles_cycles():
    tree = ast.parse((ROOT / "docs/conf.py").read_text())
    helper = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_section_root"
    )
    namespace = {}
    exec(  # noqa: S102
        compile(ast.Module(body=[helper], type_ignores=[]), "conf.py", "exec"),
        namespace,
    )
    env = SimpleNamespace(
        config=SimpleNamespace(root_doc="index"),
        toctree_includes={
            "index": ["gettingstarted/index", "userguide/index"],
            "gettingstarted/index": ["gettingstarted/install/index"],
            "gettingstarted/install/index": ["gettingstarted/install/linux"],
            "userguide/index": ["userguide/analysis/index"],
            "userguide/analysis/index": ["userguide/index"],
        },
    )
    resolve = namespace["_section_root"]
    assert resolve(env, "gettingstarted/install/linux") == "gettingstarted/index"
    assert resolve(env, "userguide/analysis/index") == "userguide/index"
    assert resolve(env, "gettingstarted/index") == "gettingstarted/index"
    assert resolve(env, "missing/page") is None
    assert resolve(env, "index") is None


def test_global_navigation_includes_home_and_marks_only_the_current_page():
    environment = Environment(
        loader=FileSystemLoader(ROOT / "docs/_templates"), autoescape=True
    )
    rendered = environment.get_template("navbar-nav.html").render(
        _=lambda label: label,
        include_api=True,
        hasdoc=lambda target: target != "reference/navigation",
        pathto=lambda target: f"/{target}.html",
        section_title="Getting started",
        pagename="gettingstarted/install/index",
        root_doc="index",
    )
    for target in (
        "index",
        "gettingstarted/index",
        "userguide/index",
        "reference/glossary",
        "gettingstarted/examples/index",
        "credits/index",
    ):
        assert f'href="/{target}.html"' in rendered
    assert 'aria-current="page"' not in rendered
    assert 'class="nav-item current active"' in rendered


@pytest.mark.parametrize(
    "pagename", ["gettingstarted/index", "gettingstarted/install/index"]
)
def test_sidebar_heading_links_to_the_section_introduction(pagename):
    environment = Environment(
        loader=FileSystemLoader(ROOT / "docs/_templates"), autoescape=True
    )
    environment.filters["tobool"] = bool
    rendered = environment.get_template("sidebar-nav-bs.html").render(
        _=lambda label: label,
        meta={},
        theme_show_nav_level=1,
        theme_navigation_depth=4,
        theme_collapse_navigation=False,
        theme_sidebar_includehidden=True,
        section_root="gettingstarted/index",
        section_title="Getting started",
        hasdoc=lambda target: True,
        pathto=lambda target: f"/{target}.html",
        pagename=pagename,
        generate_toctree_html=lambda *args, **kwargs: "",
    )
    assert 'href="/gettingstarted/index.html"' in rendered
    assert ('aria-current="page"' in rendered) == (pagename == "gettingstarted/index")
