"""Styles work without installing assets or changing Matplotlib's library."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

import spectrochempy as scp
from spectrochempy.plotting._stylesheets import _SHIPPED_STYLES
from spectrochempy.plotting._stylesheets import _resolve_style
from spectrochempy.plotting._stylesheets import _user_stylesheets


@pytest.fixture
def user_styles(tmp_path, monkeypatch):
    from spectrochempy.application.application import app

    scp.preferences._ensure_app_ready()
    monkeypatch.setattr(app.plot_preferences.cfg, "config_dir", str(tmp_path))
    scp.preferences.stylesheets = str(_SHIPPED_STYLES)
    directory = _user_stylesheets(tmp_path)
    directory.mkdir()
    return directory


def test_resolver_preserves_mpl_inputs_and_list_order(tmp_path):
    custom = {"axes.facecolor": "pink"}
    path = tmp_path / "custom.mplstyle"
    url = "https://example.org/custom.mplstyle"
    styles = ["scpy", "default", "dark_background", custom, path, url]
    result = _resolve_style(styles, config_dir=tmp_path)
    assert result == [str((_SHIPPED_STYLES / "scpy.mplstyle").resolve()), *styles[1:]]
    assert result[3] is custom


def test_user_style_wins_over_shipped_and_stale_mpl_copy(user_styles, monkeypatch):
    file = user_styles / "paper.mplstyle"
    file.write_text("figure.facecolor: pink\n")
    monkeypatch.setitem(plt.style.library, "paper", {"figure.facecolor": "black"})
    scp.preferences.style = "paper"
    assert scp.preferences.figure.facecolor == "pink"
    ax = scp.NDDataset([1.0, 2.0, 1.0]).plot(style="paper")
    assert ax.figure.get_facecolor() == mpl.colors.to_rgba("pink")


def test_discovery_does_not_mutate_mpl(user_styles):
    from spectrochempy.application._preferences.plot_preferences import available_styles

    (user_styles / "local.mplstyle").write_text("font.size: 19\n")
    original = list(plt.style.available)
    first = available_styles()
    assert {"local", "scpy", "paper", "dark_background"} <= set(first)
    assert available_styles() == first
    assert plt.style.available == original


@pytest.mark.parametrize("kind", ["1d", "2d", "multiplot"])
def test_render_without_installed_styles(
    kind, sample_1d_dataset, sample_2d_dataset, user_styles, monkeypatch, tmp_path
):
    for path in _SHIPPED_STYLES.glob("*.mplstyle"):
        monkeypatch.delitem(plt.style.library, path.stem, raising=False)
    scp.preferences.reset()
    if kind == "1d":
        ax = sample_1d_dataset.plot(style=["scpy", {"figure.facecolor": "pink"}])
    elif kind == "2d":
        ax = sample_2d_dataset.plot(method="image", style="scpy")
    else:
        axes = scp.multiplot([sample_1d_dataset, sample_1d_dataset], style="paper")
        ax = axes.flat[0]
    ax.figure.savefig(tmp_path / f"{kind}.png")
    assert (tmp_path / f"{kind}.png").stat().st_size > 0


def test_mpl_user_style_and_explicit_path_are_shared(
    user_styles, tmp_path, monkeypatch
):
    from matplotlib import style

    module = style if hasattr(style, "USER_LIBRARY_PATHS") else style.core
    mpl_dir = tmp_path / "mpl-styles"
    mpl_dir.mkdir()
    path = mpl_dir / "mpl_custom.mplstyle"
    path.write_text("axes.facecolor: pink\n")
    monkeypatch.setattr(module, "USER_LIBRARY_PATHS", [str(mpl_dir)])
    plt.style.reload_library()
    try:
        for name in ("mpl_custom", str(path), path.as_uri()):
            scp.preferences.style = name
            assert scp.preferences.axes.facecolor == "pink"
            ax = scp.NDDataset([1.0, 2.0, 1.0]).plot(style=name)
            assert ax.get_facecolor() == mpl.colors.to_rgba("pink")
    finally:
        monkeypatch.undo()
        plt.style.reload_library()


def test_makestyle_saves_preferences_outside_package(user_styles, caplog):
    scp.preferences.reset()
    scp.preferences.font.size = 30
    scp.preferences.font.family = "monospace"
    scp.preferences.axes.facecolor = "#123456"
    scp.preferences.axes.prop_cycle = "cycler('color', ['#123456', '#abcdef'])"
    scp.preferences.figure.figsize = (7.0, 4.0)
    scp.preferences.colormap_sequential = "jet"
    scp.preferences.show_projections = True
    original = set(_SHIPPED_STYLES.iterdir())
    with mpl.rc_context({"font.size": 10.0}):
        assert scp.preferences.makestyle("snapshot") == "snapshot"
    path = user_styles / "snapshot.mplstyle"
    assert path.is_file()
    assert set(_SHIPPED_STYLES.iterdir()) == original
    values = mpl.rc_params_from_file(path, use_default_template=False)
    assert values["font.size"] == 30
    assert values["font.family"] == ["monospace"]
    assert values["axes.facecolor"] == "#123456"
    assert values["axes.prop_cycle"].by_key()["color"] == ["#123456", "#abcdef"]
    assert values["figure.figsize"] == [7.0, 4.0]
    assert "backend" not in values
    assert not [record for record in caplog.records if record.name == "matplotlib"]
    scp.preferences.reset()
    scp.preferences.style = "snapshot"
    assert scp.preferences.font.size == 30
    assert scp.preferences.axes.facecolor == "#123456"
    assert scp.preferences.colormap_sequential == "jet"
    assert scp.preferences.show_projections is True
    assert scp.preferences.figure.figsize == (7.0, 4.0)
    ax = scp.NDDataset([1.0, 2.0, 1.0]).plot()
    assert ax.xaxis.label.get_fontsize() > 0
    assert ax.get_facecolor() == mpl.colors.to_rgba("#123456")


@pytest.mark.parametrize("name", ["../escape", "/escape", "sub/name", "sub\\name", ""])
def test_makestyle_rejects_directory_names(user_styles, name):
    with pytest.raises(ValueError, match="filename"):
        scp.preferences.makestyle(name)


@pytest.mark.parametrize("name", ["article.v1", "article.mplstyle"])
def test_exported_names_resolve(user_styles, name):
    scp.preferences.makestyle(name)
    assert _resolve_style(name) != name
    scp.preferences.style = name


def test_render_with_readonly_mpl_directories(user_styles, monkeypatch, tmp_path):
    from pathlib import Path

    from spectrochempy.core.plotters import plot_setup

    blocked = [Path(mpl.get_configdir()), Path(mpl.get_data_path())]
    for method in ("mkdir", "write_text", "write_bytes", "unlink"):
        original = getattr(Path, method)

        def guard(self, *args, _original=original, **kwargs):
            if any(self.is_relative_to(directory) for directory in blocked):
                raise PermissionError("read-only Matplotlib directory")
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(Path, method, guard)
    for name in ("scpy", "paper"):
        monkeypatch.delitem(plt.style.library, name, raising=False)
    monkeypatch.setattr(plot_setup, "_MPL_READY", False)
    monkeypatch.setattr(plot_setup, "_ASSETS_INSTALLED", False)
    ax = scp.NDDataset([1.0, 2.0, 1.0]).plot()
    ax.figure.savefig(tmp_path / "readonly.png")
    assert (tmp_path / "readonly.png").stat().st_size > 0


def test_qualified_style_name_is_shared(user_styles):
    name = "spectrochempy.plotting.stylesheets.paper"
    scp.preferences.style = name
    assert scp.preferences.figure.dpi == 300
    ax = scp.NDDataset([1.0, 2.0, 1.0]).plot(style=name)
    assert ax.figure.dpi == 300


def test_mpl_enum_values_are_loaded(user_styles):
    scp.preferences.lines.solid_capstyle = "butt"
    scp.preferences.style = "seaborn-v0_8"
    assert scp.preferences.lines.solid_capstyle == "round"


def test_native_preferences_survive_snapshot(user_styles):
    scp.preferences.reset()
    scp.preferences.colormap_categorical_threshold = 3
    scp.preferences.axes3d.elev = 70
    scp.preferences.axes3d.azim = 80
    scp.preferences.figure.window_position = (25, 30)
    scp.preferences.latex_preamble = "some # text\nnext line"
    scp.preferences.makestyle("native")
    scp.preferences.reset()
    scp.preferences.style = "native"
    assert scp.preferences.colormap_categorical_threshold == 3
    assert scp.preferences.axes3d.elev == 70
    assert scp.preferences.axes3d.azim == 80
    assert scp.preferences.figure.window_position == (25, 30)
    assert scp.preferences.latex_preamble == "some # text\nnext line"


@pytest.mark.parametrize("registered", [False, True])
def test_quoted_comment_text_survives_style_loading(
    user_styles, monkeypatch, registered
):
    expected = "%b # %d"
    if registered:
        monkeypatch.setitem(
            plt.style.library, "datehash", {"date.autoformatter.day": expected}
        )
    else:
        scp.preferences.date.autoformatter_day = expected
        scp.preferences.makestyle("datehash")
        values = mpl.rc_params_from_file(
            user_styles / "datehash.mplstyle", use_default_template=False
        )
        assert values["date.autoformatter.day"] == expected
    scp.preferences.date.autoformatter_day = "changed"
    scp.preferences.style = "datehash"
    assert scp.preferences.date.autoformatter_day == expected


@pytest.mark.parametrize("value", ['"%b # %d"', "%b\n%d", "%b\r%d"])
def test_unrepresentable_text_is_rejected_before_writing(user_styles, value):
    path = user_styles / "unsupported.mplstyle"
    previous = "font.size: 18\n"
    path.write_text(previous)
    scp.preferences.date.autoformatter_day = value
    with pytest.raises(
        ValueError, match="date.autoformatter.day cannot be represented"
    ):
        scp.preferences.makestyle("unsupported")
    assert path.read_text() == previous


@pytest.mark.parametrize("value", ['"%b # %d"', "%b\n%d", "  %b # %d  "])
def test_registered_style_text_is_not_reserialized(user_styles, monkeypatch, value):
    monkeypatch.setitem(
        plt.style.library, "literal_date", {"date.autoformatter.day": value}
    )
    scp.preferences.style = "literal_date"
    assert scp.preferences.date.autoformatter_day == value


@pytest.mark.parametrize("value", ['"%b %d"', "  %b # %d  "])
def test_representable_quoted_text_roundtrips(user_styles, value):
    scp.preferences.date.autoformatter_day = value
    scp.preferences.makestyle("literal")
    scp.preferences.date.autoformatter_day = "changed"
    scp.preferences.style = "literal"
    assert scp.preferences.date.autoformatter_day == value
