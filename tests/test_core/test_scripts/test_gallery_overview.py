"""The gallery overview keeps every category at the same heading level."""

from pathlib import Path

import pytest

ROOT = Path(__file__).parents[3]


def test_overview_categories_contain_their_example_groups(tmp_path, monkeypatch):
    core = pytest.importorskip("docutils.core")
    nodes = pytest.importorskip("docutils.nodes")
    rst = pytest.importorskip("docutils.parsers.rst")
    roles = pytest.importorskip("docutils.parsers.rst.roles")
    directives = pytest.importorskip("docutils.parsers.rst.directives")
    jinja = pytest.importorskip("jinja2")

    class Toctree(rst.Directive):
        has_content = True
        option_spec = {
            "maxdepth": int,
            "titlesonly": directives.flag,
            "hidden": directives.flag,
        }

        def run(self):
            return []

    def doc_role(name, rawtext, text, lineno, inliner, options=None, content=None):
        return [nodes.reference(rawtext, text, refuri="#")], []

    monkeypatch.setitem(directives._directives, "toctree", Toctree)
    monkeypatch.setitem(roles._roles, "doc", doc_role)
    monkeypatch.setitem(roles._roles, "ref", doc_role)
    categories = {
        "core": "Datasets and plotting",
        "processing": "Processing",
        "analysis": "Analysis",
        "simulation": "Modeling and simulation",
    }
    for key, title in categories.items():
        target = tmp_path / "gallery" / f"auto_examples_{key}" / "index.rst"
        target.parent.mkdir(parents=True)
        group = f"{title} example"
        target.write_text(
            f".. gallery-overview-start\n\n{'#' * len(title)}\n{title}\n"
            f"{'#' * len(title)}\n\n{group}\n{'-' * len(group)}\n\n"
            "Example content.\n\n.. toctree::\n"
        )
    plugins = tmp_path / "gallery/auto_examples_plugins/index.rst"
    plugins.parent.mkdir(parents=True)
    plugins.write_text(".. gallery-overview-start\n\nPlugin examples.\n")
    template = (ROOT / "docs/sources/gettingstarted/examples/index.rst").read_text()
    rendered = jinja.Template(template).render(include_gallery=True)
    tree = core.publish_doctree(
        rendered,
        source_path=str(tmp_path / "index.rst"),
        settings_overrides={"halt_level": 2, "doctitle_xform": False},
    )
    page = next(node for node in tree.children if isinstance(node, nodes.section))
    sections = {
        node[0].astext(): node
        for node in page.children
        if isinstance(node, nodes.section)
    }
    for title in categories.values():
        assert title in sections
        assert any(
            isinstance(node, nodes.section) and node[0].astext() == f"{title} example"
            for node in sections[title].children
        )
    assert "Plugins" in sections
    overview = sections["Browse the gallery"]
    assert len(list(overview.findall(nodes.reference))) == 5
