# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

import ast
import importlib
from io import StringIO
from pathlib import Path

import pytest
from jinja2 import DictLoader
from jinja2 import Environment
from packaging.version import InvalidVersion
from packaging.version import Version

ROOT = Path(__file__).parents[3]


def _documentation_helpers():
    tree = ast.parse((ROOT / "docs/conf.py").read_text(encoding="utf-8"))
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_docs_noindex", "_nmr_docs_url"}
    ]
    namespace = {"Version": Version, "InvalidVersion": InvalidVersion}
    exec(  # noqa: S102
        compile(ast.Module(body=functions, type_ignores=[]), "conf.py", "exec"),
        namespace,
    )
    return namespace


@pytest.mark.parametrize("reference_page", ["index", "plugins"])
@pytest.mark.parametrize(
    ("version", "context", "external", "channel", "noindex"),
    [
        ("1.5.0", "stable", False, "stable", False),
        ("1.5.0rc2.dev4", "development", False, "latest", False),
        ("1.5.0rc2", "prerelease", False, "prerelease", True),
        ("1.5.0rc2", "development", False, "latest", True),
        ("1.5.0", "preview", False, "latest", True),
        ("1.5.0", "stable", True, "stable", True),
        ("unknown", "development", False, "latest", False),
    ],
)
def test_documentation_channels_and_search_engine_visibility(
    version, context, external, channel, noindex, reference_page
):
    helpers = _documentation_helpers()
    root = helpers["_nmr_docs_url"](context)
    assert root == f"https://nmr.spectrochempy.fr/{channel}/"
    assert helpers["_docs_noindex"](version, context, external) is noindex
    template = (ROOT / f"docs/sources/reference/{reference_page}.rst").read_text()
    rendered = (
        Environment(autoescape=True).from_string(template).render(nmr_docs_url=root)
    )
    for reader in ("read", "read_topspin", "read_agilent"):
        assert (
            f"<{root}reference/generated/spectrochempy_nmr.{reader}.html>" in rendered
        )
    assert "/projects/nmr/latest/" not in rendered


@pytest.mark.parametrize(
    ("context", "expected"),
    [
        ("prerelease", "This is release-candidate documentation for 1.5.0rc1."),
        ("development", "This is development documentation."),
        ("preview", "This is a pull request documentation preview"),
        ("stable", None),
    ],
)
def test_context_banner_is_rendered_by_pydata_theme(tmp_path, context, expected):
    pytest.importorskip("sphinx")
    pytest.importorskip("pydata_sphinx_theme")
    from sphinx.application import Sphinx

    sources = tmp_path / "sources"
    sources.mkdir()
    templates = ROOT / "docs" / "_templates"
    html_context = {
        "docs_context": context,
        "docs_build_version": "1.5.0rc1",
        "docs_preview_name": "example-pr",
        "stable_release_url": "https://www.spectrochempy.fr/stable/",
        "READTHEDOCS": context != "preview",
        "docs_noindex": _documentation_helpers()["_docs_noindex"](
            "1.5.0rc2.dev4" if context == "development" else "1.5.0", context
        ),
    }
    (sources / "conf.py").write_text(
        'project = "Context test"\n'
        'html_theme = "pydata_sphinx_theme"\n'
        f"templates_path = [{str(templates)!r}]\n"
        f"html_context = {html_context!r}\n",
        encoding="utf-8",
    )
    (sources / "index.rst").write_text(
        "Example\n=======\n\nDocument body preserved.\n", encoding="utf-8"
    )
    warnings = StringIO()
    app = Sphinx(
        str(sources),
        str(sources),
        str(tmp_path / "html"),
        str(tmp_path / "doctrees"),
        "html",
        status=StringIO(),
        warning=warnings,
        freshenv=True,
    )
    app.build()
    assert app.statuscode == 0, warnings.getvalue()
    html = (tmp_path / "html" / "index.html").read_text(encoding="utf-8")
    assert html.count("Document body preserved.") == 1
    assert ('<meta name="robots" content="noindex"' in html) is (
        context in {"preview", "prerelease"}
    )
    if expected is None:
        assert 'class="docs-context-banner' not in html
    else:
        assert expected in html
        assert html.count('class="docs-context-banner') == 1
        assert 'data-docs-target="stable"' in html


def _load_whatsnew_target_helper():
    """Extract ``_current_whatsnew_doc`` from conf.py without executing it."""
    tree = ast.parse((ROOT / "docs" / "conf.py").read_text(encoding="utf-8"))
    helper = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_current_whatsnew_doc"
    )
    namespace = {
        "Path": Path,
        "Version": Version,
        "InvalidVersion": InvalidVersion,
        "SRC": ROOT / "docs" / "sources",
    }
    exec(  # noqa: S102 - the function is read from the repository itself
        compile(ast.Module(body=[helper], type_ignores=[]), "conf.py", "exec"),
        namespace,
    )
    return namespace["_current_whatsnew_doc"]


def test_whatsnew_target_follows_the_documented_version(tmp_path):
    helper = _load_whatsnew_target_helper()
    for name in ("latest.rst", "v1.1.3.rst", "v1.2.0rc1.rst"):
        (tmp_path / name).write_text("", encoding="utf-8")

    # Development builds read the rolling changelog...
    assert helper("1.1.4.dev12", tmp_path) == "whatsnew/latest"
    assert helper("1.1.4.dev", tmp_path) == "whatsnew/latest"

    # ...while released versions read their own release notes.
    assert helper("1.1.3", tmp_path) == "whatsnew/v1.1.3"
    assert helper("1.2.0rc1", tmp_path) == "whatsnew/v1.2.0rc1"

    # Missing or unreadable versions keep the release-notes index.
    assert helper("1.0.0", tmp_path) == "whatsnew/index"
    assert helper("not-a-version", tmp_path) == "whatsnew/index"


def test_whatsnew_entry_points_use_the_version_aware_target():
    template = (ROOT / "docs" / "sources" / "index.rst.tmpl").read_text(
        encoding="utf-8"
    )
    about = (ROOT / "docs" / "sources" / "credits" / "index.rst").read_text(
        encoding="utf-8"
    )
    conf = (ROOT / "docs" / "conf.py").read_text(encoding="utf-8")

    assert 'href="{{ current_whatsnew_doc }}.html"' in template
    assert "whatsnew/index.html" not in template
    assert ":doc:`what's new in this version </{{ current_whatsnew_doc }}>`" in about
    assert '"current_whatsnew_doc": current_whatsnew_doc' in conf
    assert "current_whatsnew_doc=current_whatsnew_doc" in conf


def _load_docs_make():
    """Import ``docs.make`` the way the workflows do, from the repository root."""
    return importlib.import_module("docs.make")


def test_versions_manifest_distinguishes_stable_and_development(tmp_path):
    docs_make = _load_docs_make()
    (tmp_path / "1.0.0").mkdir()
    (tmp_path / "0.12.8").mkdir()
    (tmp_path / "latest").mkdir()

    manifest = docs_make._write_versions_manifest(tmp_path)

    assert manifest == {
        "schema_version": 2,
        "latest": "latest",
        "development": "latest",
        "stable": "1.0.0",
        "versions": ["1.0.0", "0.12.8"],
    }


def test_stable_root_sync_preserves_development_versions_and_previews(tmp_path):
    docs_make = _load_docs_make()
    stable = tmp_path / "1.0.0"
    development = tmp_path / "latest"
    preview = tmp_path / "docs-navigation"
    for directory in (stable, development, preview):
        directory.mkdir()

    (tmp_path / "index.html").write_text("old development", encoding="utf-8")
    (tmp_path / "CNAME").write_text("www.spectrochempy.fr", encoding="utf-8")
    (stable / "index.html").write_text("stable", encoding="utf-8")
    (stable / "stable-only.html").write_text("stable page", encoding="utf-8")
    (development / "index.html").write_text("development", encoding="utf-8")
    (development / "development-only.html").write_text(
        "development page", encoding="utf-8"
    )
    (preview / "index.html").write_text("preview", encoding="utf-8")

    selected = docs_make._sync_stable_docs_to_root(tmp_path, "1.0.0")

    assert selected == "1.0.0"
    assert (tmp_path / "index.html").read_text(encoding="utf-8") == "stable"
    assert (tmp_path / "stable-only.html").is_file()
    assert not (tmp_path / "development-only.html").exists()
    assert (development / "index.html").read_text(encoding="utf-8") == "development"
    assert (preview / "index.html").read_text(encoding="utf-8") == "preview"
    assert (tmp_path / "CNAME").read_text(encoding="utf-8") == "www.spectrochempy.fr"


def test_navigation_labels_contexts_and_page_fallback_are_present():
    layout = (ROOT / "docs" / "_templates" / "layout.html").read_text(encoding="utf-8")
    script = (ROOT / "docs" / "_static" / "js" / "github-pages-versions.js").read_text(
        encoding="utf-8"
    )

    assert "Documentation version" in layout
    assert "This is development documentation." in layout
    assert "pull request documentation preview" in layout
    assert "not READTHEDOCS and docs_context" in layout
    assert "Stable — ${manifest.stable}" in script
    assert "Development — unreleased" in script
    assert 'group.label = "Previous versions"' in script
    assert "relativePathFromBase" in script
    assert "pageExists(candidate)" in script
    assert 'new URL("index.html"' in script


@pytest.mark.parametrize(
    ("readthedocs", "github_pages", "show_legacy_selector"),
    [
        (False, False, True),
        (False, True, False),
        (True, False, False),
        (True, True, False),
    ],
)
def test_legacy_version_selector_is_only_rendered_outside_rtd_and_pages(
    readthedocs, github_pages, show_legacy_selector
):
    layout = (ROOT / "docs" / "_templates" / "layout.html").read_text(encoding="utf-8")
    parent = "".join(
        f"{{% block {name} %}}{{% endblock %}}"
        for name in ("sidebartitle", "menu", "docs_body", "extrahead")
    )
    environment = Environment(
        loader=DictLoader(
            {"layout.html": layout, "!layout.html": parent, "searchbox.html": ""}
        ),
        autoescape=True,
    )
    rendered = environment.get_template("layout.html").render(
        READTHEDOCS=readthedocs,
        github_pages=github_pages,
        root_doc="index",
        pathto=lambda path, *_args: path,
        docs_context="stable",
    )

    assert ('id="versions-dropdown"' in rendered) is show_legacy_selector
    assert ("github-pages-versions.js" in rendered) is show_legacy_selector


def test_version_selector_keeps_its_accessible_name_and_drops_its_visible_title():
    layout = (ROOT / "docs" / "_templates" / "layout.html").read_text(encoding="utf-8")
    script = (ROOT / "docs" / "_static" / "js" / "github-pages-versions.js").read_text(
        encoding="utf-8"
    )
    style = (ROOT / "docs" / "_static" / "css" / "spectrochempy.css").read_text(
        encoding="utf-8"
    )

    # The selected option already names the consulted version, so the
    # "Currently viewing" line and the visible title are both redundant.
    assert "docs-current-version" not in layout
    assert "docs-current-version" not in script
    assert "docs-current-version" not in style
    assert "Currently viewing" not in script
    assert '<label for="versions-dropdown">' not in layout
    assert ".switch-menus label" not in style

    # Removing the visible title must not remove the accessible name.
    assert 'aria-label="Documentation version"' in layout
    assert 'title="Documentation version"' in layout
    assert 'id="versions-dropdown"' in layout
    assert "github-pages-versions.js" in layout

    # The context banners and the option labels are part of the contract.
    assert "This is development documentation." in layout
    assert "pull request documentation preview" in layout
    assert "Stable — ${manifest.stable}" in script
    assert "Development — unreleased" in script
    assert "Preview — ${selector.dataset.previewName" in script


def test_development_context_never_writes_into_the_stable_version(
    monkeypatch,
):
    docs_make = _load_docs_make()
    monkeypatch.setenv("SCPY_DOCS_CONTEXT", "development")
    monkeypatch.setattr(
        docs_make.BuildDocumentation, "_get_previous_tag", lambda self: "1.0.0"
    )
    monkeypatch.setattr("spectrochempy.version", "1.1.0")

    build = docs_make.BuildDocumentation.__new__(docs_make.BuildDocumentation)
    build.tagname = None

    assert build._determine_version() == ("1.1.0", "1.0.0", "latest")


def test_stable_context_uses_the_published_release_tag(monkeypatch):
    docs_make = _load_docs_make()
    monkeypatch.setenv("SCPY_DOCS_CONTEXT", "stable")
    monkeypatch.setenv("SCPY_DOCS_RELEASE_TAG", "spectrochempy-v1.0.0")
    monkeypatch.setattr(
        docs_make.BuildDocumentation, "_get_previous_tag", lambda self: "1.0.0"
    )
    monkeypatch.setattr("spectrochempy.version", "1.1.0")

    build = docs_make.BuildDocumentation.__new__(docs_make.BuildDocumentation)
    build.tagname = None

    assert build._determine_version() == ("1.0.0", "1.0.0", "1.0.0")


def test_tag_build_propagates_strict_sphinx_options():
    docs_make = (ROOT / "docs" / "make.py").read_text(encoding="utf-8")

    assert "warningiserror=args.warning_is_error" in docs_make
    assert "noapi=args.no_api" in docs_make
    assert "noexec=args.no_exec" in docs_make
    assert "Sphinx build failed with status code" in docs_make


def test_failed_sphinx_build_cannot_run_post_build_or_write_marker(
    tmp_path, monkeypatch
):
    docs_make = _load_docs_make()
    monkeypatch.setattr(docs_make, "HTML", tmp_path)

    stable = tmp_path / "1.0.0"
    stable.mkdir()
    (stable / "index.html").write_text("partial build", encoding="utf-8")

    build = docs_make.BuildDocumentation.__new__(docs_make.BuildDocumentation)
    build.settings = {"noexec": True}
    build._prepare_build = lambda: None

    def fail_build():
        raise RuntimeError("Sphinx build failed with status code 1")

    build._run_sphinx_build = fail_build
    build._post_build = lambda: pytest.fail("post-build ran after a failed build")

    with pytest.raises(RuntimeError, match="status code 1"):
        build._make_docs()

    assert not (stable / ".spectrochempy-doc-version").exists()


def test_stable_retention_keeps_five_newest_numeric_versions_and_refreshes_catalogue(
    tmp_path,
):
    docs_make = _load_docs_make()
    versions = [
        "0.6.10",
        "0.12.7",
        "0.12.8",
        "0.12.9",
        "0.12.10",
        "1.0.0",
        "1.1.0",
    ]
    for version in versions:
        (tmp_path / version).mkdir()
    for distinct in ("latest", "1.2.0rc1", "docs-navigation"):
        (tmp_path / distinct).mkdir()

    removed, manifest = docs_make.prune_stable_versions(tmp_path, keep_count=5)

    assert removed == ["0.12.7", "0.6.10"]
    assert manifest["versions"] == [
        "1.1.0",
        "1.0.0",
        "0.12.10",
        "0.12.9",
        "0.12.8",
    ]
    assert not (tmp_path / "0.6.10").exists()
    assert (tmp_path / "latest").is_dir()
    assert (tmp_path / "1.2.0rc1").is_dir()
    assert (tmp_path / "docs-navigation").is_dir()
    assert (tmp_path / "versions.json").is_file()
