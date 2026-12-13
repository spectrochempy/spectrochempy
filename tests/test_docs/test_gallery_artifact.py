"""Verify direct notebook downloads in the integrated HTML artifact."""

import json
import os
from pathlib import Path
from urllib.parse import unquote
from urllib.parse import urljoin

import pytest


def test_integrated_gallery_catalog():
    destination = os.environ.get("READTHEDOCS_OUTPUT")
    if not destination:
        pytest.skip("requires a built documentation artifact")
    import nbformat

    root = Path(destination) / "html"
    catalog = json.loads((root / "gallery.json").read_text(encoding="utf-8"))
    assert catalog["schema_version"] == 1
    examples = catalog["examples"]
    ids = [e["id"] for e in examples]
    assert ids == sorted(set(ids))
    gallery = root / "gettingstarted/examples/gallery"
    pages = {
        page.relative_to(root).as_posix()
        for page in gallery.glob("auto_examples_*/**/plot*.html")
    }
    assert pages == {e["html"] for e in examples}
    by_id = {e["id"]: e for e in examples}
    pca = by_id["analysis/a_decomposition/plot_pca_spec"]
    assert pca["title"] == "Explore an IR series with PCA"
    assert "PCA" in pca["methods"]
    assert "irdata/nh4y-activation.spg" in pca["datasets"]
    assert "Inspect the fitted outputs" in pca["sections"]
    smoothing = by_id["processing/filtering/plot_smoothing_window_size"]
    assert "savgol" in smoothing["methods"]
    assert by_id["processing/transformations/plot_preprocessing"]["methods"] == ["SNV"]
    denoising = by_id["processing/denoising/plot_denoising"]["methods"]
    assert "PCA" in denoising
    assert "pen" not in denoising
    assert "Meta" not in by_id["analysis/a_decomposition/plot_pca_iris"]["methods"]
    assert "autoscale" not in by_id["analysis/c_curvefitting/plot_fit"]["methods"]
    iris = by_id["analysis/a_decomposition/plot_iris_intro"]
    assert iris["plugin"] == "spectrochempy-iris"
    assert iris["plugin"] in iris["requires"]
    prefix = "https://docs.example/prerelease/"
    for example in examples:
        for field in ("html", "notebook"):
            link = example[field]
            assert link, (example["id"], field)
            url = urljoin(prefix + "gallery.json", link)
            assert url.startswith(prefix)
            path = root / unquote(url.removeprefix(prefix))
            assert path.is_file()
            if field == "notebook":
                notebook = nbformat.read(path, as_version=4)
                nbformat.validate(notebook)
                assert notebook.cells
