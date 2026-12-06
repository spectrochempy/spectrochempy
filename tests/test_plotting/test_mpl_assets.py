# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

"""
Tests for matplotlib assets installation (stylesheets only).

Note: Font installation has been removed. SpectroChemPy now relies on
Matplotlib's built-in fonts.
"""

import hashlib
from pathlib import Path

import pytest

from spectrochempy.plotting._stylesheets import _SHIPPED_STYLES


def test_no_stylesheets_installed(fake_mpl_dirs):
    from spectrochempy.plotting._mpl_assets import ensure_mpl_assets_installed

    ensure_mpl_assets_installed()
    ensure_mpl_assets_installed()
    configdir, datadir, _ = fake_mpl_dirs
    assert not (configdir / "stylelib").exists()
    assert not (datadir / "stylelib").exists()


def test_obsolete_stylesheet_removed_from_both_libraries(fake_mpl_dirs, monkeypatch):
    from spectrochempy.plotting import _mpl_assets

    configdir, datadir, _ = fake_mpl_dirs
    shipped = b"axes3d.depthshade : True\n"
    monkeypatch.setattr(
        _mpl_assets,
        "_OBSOLETE_STYLESHEETS",
        {"mycustom.mplstyle": hashlib.sha256(shipped).hexdigest()},
    )

    user_copy = configdir / "stylelib" / "mycustom.mplstyle"
    system_copy = datadir / "stylelib" / "mycustom.mplstyle"
    for path in (user_copy, system_copy):
        path.parent.mkdir(parents=True)
        path.write_bytes(shipped)

    _mpl_assets.ensure_mpl_assets_installed()

    assert not user_copy.exists()
    assert not system_copy.exists()


def test_modified_obsolete_stylesheet_kept(fake_mpl_dirs, monkeypatch):
    from spectrochempy.plotting import _mpl_assets

    configdir, _, _ = fake_mpl_dirs
    monkeypatch.setattr(
        _mpl_assets,
        "_OBSOLETE_STYLESHEETS",
        {"mycustom.mplstyle": hashlib.sha256(b"shipped\n").hexdigest()},
    )

    user_copy = configdir / "stylelib" / "mycustom.mplstyle"
    user_copy.parent.mkdir(parents=True)
    user_copy.write_bytes(b"lines.linewidth : 2\n")

    _mpl_assets.ensure_mpl_assets_installed()

    assert user_copy.read_bytes() == b"lines.linewidth : 2\n"


def test_no_obsolete_stylesheet_shipped():
    from spectrochempy.plotting import _mpl_assets

    stylesheets_src = Path(_mpl_assets.__file__).parent / "stylesheets"
    for name in _mpl_assets._OBSOLETE_STYLESHEETS:
        assert not (stylesheets_src / name).exists()


@pytest.mark.parametrize("name", ["scpy.mplstyle", "grayscale.mplstyle"])
def test_current_copies_migrated_without_removing_mpl_grayscale(fake_mpl_dirs, name):
    from spectrochempy.plotting import _mpl_assets

    configdir, datadir, _ = fake_mpl_dirs
    content = (_SHIPPED_STYLES / name).read_bytes()
    for directory in (configdir, datadir):
        path = directory / "stylelib" / name
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
    _mpl_assets.ensure_mpl_assets_installed()
    assert not (configdir / "stylelib" / name).exists()
    assert (datadir / "stylelib" / name).exists() == (name == "grayscale.mplstyle")


def test_legacy_digest_and_modified_copies(fake_mpl_dirs, monkeypatch):
    from spectrochempy.plotting import _mpl_assets

    configdir, datadir, _ = fake_mpl_dirs
    old = b"axes.facecolor: .75\n"
    monkeypatch.setattr(
        _mpl_assets,
        "_LEGACY_STYLESHEETS",
        {"scpy.mplstyle": {hashlib.sha256(old).hexdigest()}},
    )
    for directory in (configdir, datadir):
        path = directory / "stylelib" / "scpy.mplstyle"
        path.parent.mkdir(parents=True)
        path.write_bytes(old if directory == configdir else old + b"# edited\n")
    _mpl_assets.ensure_mpl_assets_installed()
    assert not (configdir / "stylelib" / "scpy.mplstyle").exists()
    assert (datadir / "stylelib" / "scpy.mplstyle").read_bytes() == old + b"# edited\n"


def test_readonly_cleanup_is_nonfatal(fake_mpl_dirs, monkeypatch):
    from spectrochempy.plotting import _mpl_assets

    configdir, _, _ = fake_mpl_dirs
    path = configdir / "stylelib" / "scpy.mplstyle"
    path.parent.mkdir(parents=True)
    path.write_bytes((_SHIPPED_STYLES / path.name).read_bytes())

    def denied(self, *args, **kwargs):
        raise PermissionError("read-only")

    monkeypatch.setattr(Path, "unlink", denied)
    _mpl_assets.ensure_mpl_assets_installed()
    assert path.is_file()


@pytest.mark.parametrize("name", ["my_personal.mplstyle", "scpy.mplstyle"])
def test_personal_styles_in_package_are_not_cleanup_references(
    fake_mpl_dirs, monkeypatch, tmp_path, name
):
    from spectrochempy.plotting import _mpl_assets
    from spectrochempy.plotting import _stylesheets
    from spectrochempy.plotting._mpl_assets import ensure_mpl_assets_installed

    package_styles = tmp_path / "package_styles"
    package_styles.mkdir()
    content = b"axes.facecolor: pink\n"
    (package_styles / name).write_bytes(content)
    monkeypatch.setattr(_stylesheets, "_SHIPPED_STYLES", package_styles)
    monkeypatch.setattr(_mpl_assets, "_SHIPPED_STYLES", package_styles, raising=False)
    for directory in fake_mpl_dirs[:2]:
        path = directory / "stylelib" / name
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
    ensure_mpl_assets_installed()
    for directory in fake_mpl_dirs[:2]:
        assert (directory / "stylelib" / name).read_bytes() == content
