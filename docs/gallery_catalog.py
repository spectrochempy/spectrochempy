# ruff: noqa: S603
"""Write the version-local catalog from Sphinx's gallery pages and downloads."""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote

from docutils import nodes

from spectrochempy.lazyimport.api_methods import _LAZY_IMPORTS
from spectrochempy.lazyimport.dataset_methods import _LAZY_DATASETS_IMPORTS


def _scientific_metadata(notebook):
    methods = set()
    datasets = set()
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            continue
        for call in ast.walk(tree):
            if not isinstance(call, ast.Call) or not isinstance(
                call.func, ast.Attribute
            ):
                continue
            name = call.func.attr
            receiver = call.func.value
            namespace = ast.unparse(receiver).split(".")
            is_scp = namespace[0] == "scp"
            api = _LAZY_IMPORTS if is_scp else _LAZY_DATASETS_IMPORTS
            module = api.get(name, "")
            scientific = module.startswith(
                ("spectrochempy.analysis.", "spectrochempy.processing.")
            )
            plugin_class = is_scp and len(namespace) > 1 and name[0].isupper()
            if scientific or plugin_class:
                methods.add(name)
                for keyword in call.keywords:
                    if (
                        keyword.arg == "method"
                        and isinstance(keyword.value, ast.Constant)
                        and isinstance(keyword.value.value, str)
                    ):
                        methods.add(keyword.value.value)
            if is_scp and name.startswith("read") and call.args:
                arg = call.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    datasets.add(arg.value)
    return sorted(methods) or None, sorted(datasets) or None


def _catalog_entry(app, doc, identifier, plugin):
    tree = app.env.get_doctree(doc)
    section_title = app.env.titles.get(doc.rpartition("/")[0] + "/index")
    section = identifier.rsplit("/", 1)[0]
    if section_title is not None:
        section = section_title.astext()
    fields = {"gallery-methods", "gallery-datasets", "gallery-requires"}
    annotations = {
        node["name"]: [x.strip() for x in node["content"].split(",") if x.strip()]
        for node in tree.findall(nodes.meta)
        if node.get("name") in fields
    }
    paragraphs = tree.findall(nodes.paragraph)
    summary = next(
        (p.astext() for p in paragraphs if p.parent.tagname == "section"), None
    )
    headings = [
        title.astext()
        for title in tree.findall(nodes.title)
        if title.parent.tagname == "section"
    ]
    download = app.env.dlfiles.get(doc + ".ipynb")
    notebook_url = None
    methods = datasets = None
    if download and doc in download[0]:
        path = Path("_downloads") / download[1]
        target = Path(app.outdir) / path
        if target.is_file():
            notebook_url = quote(path.as_posix())
            methods, datasets = _scientific_metadata(
                json.loads(target.read_text(encoding="utf-8"))
            )
    requires = plugin.get("requires", annotations.get("gallery-requires"))
    if plugin and "gallery-requires" in annotations:
        requires = list(dict.fromkeys([*requires, *annotations["gallery-requires"]]))
    return {
        "id": identifier,
        "title": app.env.titles[doc].astext(),
        "summary": summary,
        "section": plugin.get("section", section),
        "html": app.builder.get_target_uri(doc),
        "notebook": notebook_url,
        "origin": "plugin" if plugin else "core",
        "plugin": plugin.get("plugin"),
        "requires": requires,
        "methods": plugin.get("methods", annotations.get("gallery-methods", methods)),
        "datasets": plugin.get(
            "datasets", annotations.get("gallery-datasets", datasets)
        ),
        "sections": headings[1:],
    }


def write_catalog(app, exception, *, gallery_root, plugins, preview_id=None):
    if exception is not None or app.builder.name != "html":
        return
    examples = []
    by_path = {entry["path"]: entry for entry in plugins}
    prefix = f"{gallery_root}/auto_examples_"
    for doc in sorted(app.env.found_docs):
        if doc.startswith(prefix):
            identifier = doc.removeprefix(prefix)
        elif preview_id and doc == f"gallery/{Path(preview_id).name}":
            identifier = preview_id
        else:
            continue
        source = Path(app.srcdir) / (doc + ".py")
        if source.is_file() and Path(app.builder.get_outfilename(doc)).is_file():
            plugin = by_path.get(identifier + ".py", {})
            examples.append(_catalog_entry(app, doc, identifier, plugin))
    revision = os.environ.get("READTHEDOCS_GIT_COMMIT_HASH")
    if not revision and (git := shutil.which("git")):
        result = subprocess.run(
            [git, "rev-parse", "HEAD"],
            cwd=app.confdir,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            revision = result.stdout.strip()
    catalog = {
        "schema_version": 1,
        "version": app.config.release,
        "source_revision": revision,
        "examples": examples,
    }
    (Path(app.outdir) / "gallery.json").write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
