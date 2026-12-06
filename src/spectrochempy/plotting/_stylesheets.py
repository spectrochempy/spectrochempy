"""Locate styles without installing them in Matplotlib's libraries."""

from enum import Enum
from pathlib import Path

_SHIPPED_STYLES = Path(__file__).parent / "stylesheets"


def _style_value_text(value, *, quoted=True):
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, (list, tuple)):
        text = ", ".join(str(item) for item in value)
    else:
        text = str(value)
    if quoted and ("#" in text or (text.startswith('"') and text.endswith('"'))):
        text = '"' + text + '"'
    return text


def _user_stylesheets(config_dir):
    config_dir = Path(config_dir)
    if config_dir == Path.home() / ".spectrochempy" / "config":
        return config_dir.parent / "stylesheets"
    return config_dir / "stylesheets"


def _style_directories(stylesheets=None, config_dir=None):
    if config_dir is None:
        from spectrochempy.application.application import app
        from spectrochempy.application.preferences import preferences

        preferences._ensure_app_ready()
        config_dir = app.plot_preferences.cfg.config_dir
        if stylesheets is None:
            stylesheets = app.plot_preferences.stylesheets
    directories = [_user_stylesheets(config_dir)]
    if stylesheets:
        directories.append(Path(stylesheets).expanduser())
    directories.append(_SHIPPED_STYLES)
    return list(dict.fromkeys(directories))


def _resolve_style(style, *, stylesheets=None, config_dir=None):
    if isinstance(style, (list, tuple)):
        return [
            _resolve_style(item, stylesheets=stylesheets, config_dir=config_dir)
            for item in style
        ]
    if not isinstance(style, str) or style in ("default", "none", ""):
        return style
    if "/" in style or "\\" in style:
        return style
    filename = style if style.endswith(".mplstyle") else f"{style}.mplstyle"
    for directory in _style_directories(stylesheets, config_dir):
        candidate = directory / filename
        if candidate.is_file():
            return str(candidate.resolve())
    return style


def _available_styles(stylesheets=None, config_dir=None):
    import matplotlib as mpl
    from matplotlib import pyplot as plt

    styles = set(plt.style.available)
    directories = _style_directories(stylesheets, config_dir)
    directories.append(Path(mpl.get_configdir()) / "stylelib")
    for directory in directories:
        styles.update(path.stem for path in directory.glob("*.mplstyle"))
    return sorted(styles)
