"""Gallery reading order and code-before-output conventions."""

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[3]


def test_gallery_order_starts_with_an_introduction_and_keeps_unlisted_examples():
    pytest.importorskip("sphinx_gallery.sorting")
    sort_key = importlib.import_module("docs.gallery_style").GalleryExampleSortKey
    key = sort_key("examples/core/d_plotting")
    names = [
        "plot_z_new.py",
        "plot_2d_projections.py",
        "plot_plotting.py",
        "plot_a_new.py",
    ]
    assert sorted(names, key=key) == [
        "plot_plotting.py",
        "plot_2d_projections.py",
        "plot_a_new.py",
        "plot_z_new.py",
    ]
    assert sorted(names, key=sort_key("examples/new_section")) == sorted(names)


def test_gallery_examples_use_code_before_output():
    parser = pytest.importorskip("sphinx_gallery.py_source_parser")
    generator = pytest.importorskip("sphinx_gallery.gen_rst")
    scripts = sorted((ROOT / "src/spectrochempy/examples").rglob("plot_*.py"))
    assert scripts
    for script in scripts:
        file_conf, blocks = parser.split_code_and_text_blocks(script)
        outputs = [
            f"\noutput-sentinel-{index}\n" if block.type == "code" else ""
            for index, block in enumerate(blocks)
        ]
        rendered = generator.rst_blocks(
            blocks, outputs, file_conf, {"line_numbers": False}
        )
        for index, block in enumerate(blocks):
            if block.type == "code":
                output_position = rendered.index(f"output-sentinel-{index}")
                code_position = rendered.rfind(".. code-block::", 0, output_position)
                marker_position = rendered.rfind(
                    ".. GENERATED FROM PYTHON SOURCE LINES", 0, output_position
                )
                assert code_position > marker_position, script.relative_to(ROOT)
