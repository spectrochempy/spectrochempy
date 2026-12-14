# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Tests for Sphinx-Gallery example staging."""

from __future__ import annotations

import importlib.util
import json
import sys
import textwrap
from functools import partial
from pathlib import Path
from urllib.parse import urljoin
from urllib.parse import urlsplit

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CONF_PATH = REPO_ROOT / "docs" / "conf.py"


def _load_docs_conf(monkeypatch):
    pytest.importorskip("sphinx")
    for key in ("SCPY_CORN_DATA", "SCPY_CORN_ZIP", "SCPY_CORN_SYNTHETIC"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SPHINX_PATTERN", "index")
    module_name = "_spectrochempy_docs_conf_for_tests"
    sys.modules.pop(module_name, None)
    spec = importlib.util.spec_from_file_location(module_name, CONF_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_external_plugin_manifest(root: Path, *, include_section=True) -> Path:
    examples = root / "examples"
    source = examples / "core" / "c_importer" / "plot_external_reader.py"
    source.parent.mkdir(parents=True)
    source.write_text(
        textwrap.dedent(
            '''
            # sphinx_gallery_thumbnail_number = 1

            """
            External reader example
            =======================
            """

            # %%
            import spectrochempy as scp

            dataset = scp.read("irdata/nh4y-activation.spg")
            '''
        ).lstrip(),
        encoding="utf-8",
    )
    (source.parent / "readme.rst").write_text(
        ".. _examples-importer-index:\n\nImport / Export\n---------------\n",
        encoding="utf-8",
    )
    manifest = examples / "gallery.toml"
    manifest.write_text(
        textwrap.dedent(
            """
            [plugin]
            name = "spectrochempy-external"
            title = "External plugin"

            [[examples]]
            path = "core/c_importer/plot_external_reader.py"
            """
        ).lstrip(),
        encoding="utf-8",
    )
    if include_section:
        with manifest.open("a", encoding="utf-8") as stream:
            stream.write(
                'section = "Import / Export"\nsection_ref = "examples-importer-index"\n'
            )
    return manifest


def test_plugin_manifest_examples_are_staged_once(monkeypatch, tmp_path):
    conf = _load_docs_conf(monkeypatch)
    manifest = _write_external_plugin_manifest(tmp_path / "external-plugin")

    project = tmp_path / "project"
    (project / "plugins").mkdir(parents=True)
    monkeypatch.setattr(conf, "PROJECT", project)
    monkeypatch.setattr(conf, "BUILDIR", tmp_path / "build")
    monkeypatch.setattr(conf, "example_source_dir", tmp_path / "empty-examples")
    monkeypatch.setattr(
        conf, "gallery_sections", ("core", "processing", "analysis", "plugins")
    )
    monkeypatch.setenv("SCP_PLUGIN_GALLERY_MANIFESTS", str(manifest))

    entries = conf._load_plugin_gallery_entries()
    staged = conf._stage_gallery_examples()
    conf._write_plugin_gallery_readmes(staged, entries)

    canonical = staged / "core" / "c_importer" / "plot_external_reader.py"
    plugin_copy = staged / "plugins" / "spectrochempy-external"

    assert canonical.exists()
    assert not plugin_copy.exists()
    assert not list((staged / "plugins").glob("**/plot_*.py"))
    assert not list((staged / "plugins").glob("**/*.ipynb"))


def test_plugin_index_references_canonical_gallery_page(monkeypatch, tmp_path):
    conf = _load_docs_conf(monkeypatch)
    manifest = _write_external_plugin_manifest(tmp_path / "external-plugin")

    project = tmp_path / "project"
    (project / "plugins").mkdir(parents=True)
    monkeypatch.setattr(conf, "PROJECT", project)
    monkeypatch.setenv("SCP_PLUGIN_GALLERY_MANIFESTS", str(manifest))

    entries = conf._load_plugin_gallery_entries()
    readme = conf._plugin_gallery_readme(entries)

    assert (
        ":ref:`sphx_glr_gettingstarted_examples_gallery_auto_examples_core_c_importer_plot_external_reader.py`"
        in readme
    )
    assert "``spectrochempy-external``" in readme
    assert ":ref:`Import / Export <examples-importer-index>`" in readme


def test_plugin_gallery_manifests_do_not_leave_top_level_plot_examples():
    offenders = []
    for manifest in sorted(
        (REPO_ROOT / "plugins").glob("spectrochempy-*/examples/gallery.toml")
    ):
        examples_dir = manifest.parent
        offenders.extend(
            path.relative_to(REPO_ROOT).as_posix()
            for path in sorted(examples_dir.glob("plot_*.py"))
        )

    assert offenders == []


def test_generated_credits_file_keeps_final_newline(monkeypatch):
    _load_docs_conf(monkeypatch)

    credits = REPO_ROOT / "docs" / "sources" / "credits" / "credits.rst"
    assert credits.read_bytes().endswith(b"\n")


def test_corn_input_does_not_change_subsequent_gallery_data(monkeypatch, tmp_path):
    clean_modules = pytest.importorskip("sphinx_gallery.scrapers").clean_modules

    import spectrochempy as scp

    conf = _load_docs_conf(monkeypatch)
    source = tmp_path / "private.mat"
    source.write_bytes(b"Corn input")
    monkeypatch.setenv("SCPY_CORN_DATA", str(source))
    settings = {"reset_modules": (conf.reset_scp_preferences,)}
    original = scp.preferences.datadir
    try:
        clean_modules(settings, "plot_pls_pipeline.py", "before")
        assert scp.preferences.datadir != conf.DOCS_DATA
        assert (
            scp.preferences.datadir / "corn.mat"
        ).read_bytes() == source.read_bytes()

        clean_modules(settings, "plot_unrelated.py", "before")
        assert scp.preferences.datadir == conf.DOCS_DATA

        clean_modules(settings, "plot_pls_pipeline.py", "before")
        clean_modules(settings, "plot_pls_pipeline.py", "after")
        assert scp.preferences.datadir == conf.DOCS_DATA
    finally:
        conf.close_corn_inputs(None, None)
        scp.preferences.datadir = original


def test_gallery_closes_remote_fixture_transport(monkeypatch, tmp_path):
    clean_modules = pytest.importorskip("sphinx_gallery.scrapers").clean_modules
    import requests

    conf = _load_docs_conf(monkeypatch)
    source = tmp_path / "corn.mat"
    source.write_bytes(b"private Corn input")
    monkeypatch.setenv("SCPY_CORN_DATA", str(source))
    settings = {"reset_modules": (conf.reset_scp_preferences,)}
    original = requests.get
    try:
        clean_modules(settings, "plot_pls.py", "before")
        response = requests.get(
            "https://www.eigenvector.com/data/Corn/corn.mat", timeout=1
        )
        assert response.content == source.read_bytes()
        clean_modules(settings, "plot_pls.py", "after")
        assert requests.get is original
        clean_modules(settings, "plot_pls.py", "before")
        conf.close_corn_inputs(None, None)
        assert requests.get is original
    finally:
        conf.close_corn_inputs(None, None)


def test_catalog_from_external_manifest(monkeypatch, tmp_path):
    sphinx = pytest.importorskip("sphinx.application")
    pytest.importorskip("sphinx_gallery.gen_gallery")
    nbformat = pytest.importorskip("nbformat")
    conf = _load_docs_conf(monkeypatch)
    manifest = _write_external_plugin_manifest(
        tmp_path / "plugin", include_section=False
    )
    monkeypatch.setenv("SCP_PLUGIN_GALLERY_MANIFESTS", str(manifest))
    entries = conf._load_plugin_gallery_entries()
    staged = tmp_path / "staged"
    conf._stage_manifest_examples(staged, entries[-1:])

    root = tmp_path / "src"
    gallery = root / "gallery" / "auto_examples_core" / "c_importer"
    gallery.mkdir(parents=True)
    (root / "conf.py").write_text('project = "test"\nrelease = "1.5.0rc2"\n')
    (root / "index.rst").write_text(
        "Gallery\n=======\n\n.. toctree::\n\n"
        "   gallery/auto_examples_core/c_importer/plot_external_reader\n"
    )
    identifier = "core/c_importer/plot_external_reader"
    script = (staged / identifier).with_suffix(".py")
    (script.parent / "README.txt").write_text("Importers\n=========\n")
    rst = gallery / script.with_suffix(".rst").name
    output = tmp_path / "candidate"

    def build(*, generate=False):
        overrides = {}
        if generate:
            overrides = {
                "extensions": ["sphinx_gallery.gen_gallery"],
                "sphinx_gallery_conf": {
                    "examples_dirs": str(script.parent),
                    "gallery_dirs": str(gallery.relative_to(root)),
                    "plot_gallery": False,
                    "backreferences_dir": None,
                },
            }
        app = sphinx.Sphinx(
            root, root, output, tmp_path / "doctrees", "html", confoverrides=overrides
        )
        app.connect(
            "build-finished",
            partial(conf.write_catalog, gallery_root="gallery", plugins=entries),
        )
        app.build()

    build(generate=True)
    catalog = json.loads((output / "gallery.json").read_text())
    (example,) = catalog["examples"]
    assert example["id"] == identifier
    assert example["plugin"] == "spectrochempy-external"
    assert example["requires"] == ["spectrochempy-external"]
    assert example["section"] == "Importers"
    assert example["methods"] is None
    assert example["datasets"] == ["irdata/nh4y-activation.spg"]
    url = urljoin("https://docs.example/candidate/gallery.json", example["notebook"])
    assert urlsplit(url).path.startswith("/candidate/_downloads/")
    path = tmp_path / urlsplit(url).path.lstrip("/")
    notebook = nbformat.read(path, as_version=4)
    assert any("scp.read(" in cell.source for cell in notebook.cells)

    rst.write_text(
        "Updated title\n=============\n\nRead spectra.\n\n"
        ".. meta::\n   :gallery-methods: New method\n   :gallery-requires: extra\n"
    )
    build()
    (updated,) = json.loads((output / "gallery.json").read_text())["examples"]
    assert updated["id"] == identifier
    assert updated["title"] == "Updated title"
    assert updated["notebook"] is None
    assert updated["methods"] == ["New method"]
    assert updated["requires"] == ["spectrochempy-external", "extra"]


def test_catalog_recognizes_scientific_calls():
    pytest.importorskip("docutils")
    from docs.gallery_catalog import _scientific_metadata

    source = (
        "scp.snv(region)\n"
        "scp.denoise(region)\n"
        "scp.autoscale(region)\n"
        "ax.autoscale(enable=True, axis='y')\n"
        "scp.Meta()\n"
        "scp.Filter(method='savgol')\n"
        "scp.multiplot([region], method='lines')\n"
        "scp.plot_multiple([region], method='pen')"
    )
    methods, _ = _scientific_metadata(
        {"cells": [{"cell_type": "code", "source": source}]}
    )
    assert methods == ["Filter", "autoscale", "denoise", "savgol", "snv"]
