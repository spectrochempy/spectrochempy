"""Public empty-grid composition contract."""

import subprocess
import sys

import matplotlib.pyplot as plt
import pytest

import spectrochempy as scp


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize(
    "rows,cols,squeeze,shape",
    [
        (1, 1, True, None),
        (1, 2, True, (2,)),
        (2, 1, True, (2,)),
        (2, 3, True, (2, 3)),
        (1, 1, False, (1, 1)),
        (1, 2, False, (1, 2)),
    ],
)
def test_grid_shape_and_empty_axes(rows, cols, squeeze, shape):
    fig, axes = scp.subplots(rows, cols, squeeze=squeeze)
    assert len(fig.axes) == rows * cols
    assert all(not ax.has_data() for ax in fig.axes)
    if shape is None:
        assert axes is fig.axes[0]
    else:
        assert axes.shape == shape
        assert list(axes.flat) == fig.axes


def test_shared_axes_and_ratios():
    fig, axes = scp.subplots(
        2,
        2,
        sharex="col",
        sharey="row",
        width_ratios=[1, 2],
        height_ratios=[3, 1],
        layout="constrained",
    )
    assert axes[0, 0].get_shared_x_axes().joined(axes[0, 0], axes[1, 0])
    assert not axes[0, 0].get_shared_x_axes().joined(axes[0, 0], axes[0, 1])
    assert axes[0, 0].get_shared_y_axes().joined(axes[0, 0], axes[0, 1])
    grid = axes[0, 0].get_gridspec()
    assert grid.get_width_ratios() == [1, 2]
    assert grid.get_height_ratios() == [3, 1]
    fig.canvas.draw()


def test_subplots_without_installed_styles(monkeypatch):
    monkeypatch.delitem(plt.style.library, "scpy", raising=False)
    with plt.rc_context({"axes.facecolor": "pink"}):
        fig, ax = scp.subplots()
        assert ax.figure is fig
        assert ax.get_facecolor() == (1, 1, 1, 1)
        assert plt.rcParams["axes.facecolor"] == "pink"


def test_preferences_and_style_are_preserved():
    from spectrochempy.application.preferences import preferences

    original = {
        name: getattr(preferences, name)
        for name in (
            "figure_figsize",
            "figure_dpi",
            "figure_facecolor",
        )
    }
    try:
        preferences.figure_figsize = (7, 3)
        preferences.figure_dpi = 120
        preferences.figure_facecolor = "ivory"
        with plt.rc_context({"axes.facecolor": "pink"}):
            fig, _ = scp.subplots()
            assert tuple(fig.get_size_inches()) == (7, 3)
            assert fig.dpi == 120
            assert fig.get_facecolor() == pytest.approx((1, 1, 240 / 255, 1))
            assert plt.rcParams["axes.facecolor"] == "pink"
        override, _ = scp.subplots(figsize=(9, 4))
        assert tuple(override.get_size_inches()) == (9, 4)
    finally:
        for name, value in original.items():
            setattr(preferences, name, value)


@pytest.mark.parametrize(
    "options", [{"nrows": 0}, {"width_ratios": [1, 2]}, {"layout": "invalid"}]
)
def test_invalid_grid_does_not_leak_or_clear_figures(options):
    previous, ax = plt.subplots()
    line = ax.plot([1, 2], [3, 4])[0]
    before = plt.get_fignums()
    with pytest.raises(ValueError):
        scp.subplots(**options)
    assert plt.get_fignums() == before
    assert ax.lines[0] is line
    assert previous.axes == [ax]


def test_pca_panels_export_once_without_premature_show(tmp_path, monkeypatch):
    from spectrochempy.utils import mplutils

    shown = []
    saved = []
    save_figure = mplutils._save_figure

    def save(target, output):
        saved.append(target)
        save_figure(target, output)

    monkeypatch.setattr(mplutils, "show", lambda: shown.append(True))
    monkeypatch.setattr(mplutils, "_save_figure", save)
    fig, (score, variance) = scp.subplots(1, 2, layout="constrained")
    assert shown == saved == []
    data = scp.NDDataset(
        [
            [1.0, 2.0, 4.0],
            [2.0, 4.0, 3.0],
            [4.0, 3.0, 5.0],
            [3.0, 6.0, 2.0],
            [5.0, 1.0, 6.0],
        ]
    )
    pca = scp.PCA(n_components=2).fit(data)
    _ = pca.plot_score(ax=score, show=False)
    assert shown == saved == []
    output = tmp_path / "pca.svg"
    _ = pca.plot_scree(ax=variance, output=output)
    assert shown == [True]
    assert saved == [fig]
    assert len(fig.axes) == 3
    assert score.collections and variance.patches
    assert score.figure is fig and variance.figure is fig
    text = output.read_text()
    assert "PC1" in text and "cumulative explained variance" in text


def test_public_lookup_keeps_matplotlib_lazy():
    code = """
import sys
import spectrochempy as scp
assert callable(scp.subplots)
assert 'matplotlib' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
