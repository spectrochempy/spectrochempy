# ======================================================================================
# Copyright (©) 2014-2027 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa
import os
import json
import logging
import pytest
from pathlib import Path
import spectrochempy as scp
from spectrochempy.application.application import SpectroChemPy
from spectrochempy.application.application import app
from unittest.mock import patch
import subprocess
import sys
from unittest.mock import Mock


def test_app_initialization():
    """Test basic application initialization"""
    assert app.name == "SpectroChemPy"
    assert isinstance(app.config_dir, Path)
    assert app.config_dir.exists()


def test_version_info():
    """Test version information"""
    assert len(scp.version.split(".")) >= 3  # Should have at least major.minor.patch
    assert isinstance(scp.copyright, str)
    assert "LCS" in scp.copyright


def test_citation_uses_full_release_and_doi():
    assert "(2027)" in scp.cite
    assert "year = {2027}" in scp.__citation__
    assert f"(version {scp.version})" in scp.cite
    assert "https://doi.org/10.5281/zenodo.3823841" in scp.cite
    assert scp.__citation__.startswith("@software{SpectroChemPy_")
    assert f"version = {{{scp.version}}}" in scp.__citation__
    assert "doi = {10.5281/zenodo.3823841}" in scp.__citation__
    assert scp.__citation__.count("{") == scp.__citation__.count("}")


def test_citation_keeps_local_version_suffix():
    from spectrochempy.application.info import SCPInfo

    info = SCPInfo(version="1.5.1+local.1")
    assert "(version 1.5.1+local.1)" in info.cite
    assert "version = {1.5.1+local.1}" in info.citation


def test_package_status_is_stable_by_default():
    """The package description must not label the whole API experimental."""
    assert "feature-frozen during the release-candidate period" in scp.long_description
    assert "stable in the" in scp.long_description
    assert "final 1.0 release" in scp.long_description
    assert "outside this commitment" in scp.long_description
    assert "still experimental" not in scp.long_description


def test_normal_import_has_no_package_experimental_warning(tmp_path):
    """A normal import must not emit a package-level experimental warning."""
    result = subprocess.run(
        [sys.executable, "-W", "always", "-c", "import spectrochempy"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "SCP_CONFIG_HOME": str(tmp_path)},
    )

    assert result.returncode == 0, result.stderr
    assert "spectrochempy is still experimental" not in result.stderr.lower()


def test_logging_levels():
    """Test logging level settings"""
    # Test default level
    initial_level = scp.get_loglevel()

    # Test setting different levels
    scp.set_loglevel("DEBUG")
    assert scp.get_loglevel() == logging.DEBUG

    scp.set_loglevel("INFO")
    assert scp.get_loglevel() == logging.INFO

    scp.set_loglevel("WARNING")
    assert scp.get_loglevel() == logging.WARNING

    # Reset to initial level
    scp.set_loglevel(initial_level)


def test_preferences():
    """Test preferences handling"""
    # Test preferences exist
    assert scp.preferences is not None

    # Test resetting preferences
    scp.preferences.reset()
    assert scp.preferences is not None
    assert not scp.preferences.data


def test_config_directory(monkeypatch):
    """Test config directory handling"""
    # Test with environment variable
    test_config_path = Path.home() / ".spectrochempy_test"
    monkeypatch.setenv("SCP_CONFIG_HOME", str(test_config_path))

    if test_config_path.exists():
        config_dir = app.config_dir
        assert config_dir.exists()
        assert str(test_config_path) in str(config_dir)


def test_datadir():
    """Test datadir functionality"""
    DATADIR = scp.preferences.datadir

    assert DATADIR.exists()
    assert DATADIR.is_dir()
    assert DATADIR.name == "testdata"


def test_invalid_json_config_is_repaired_on_startup(tmp_path, capsys):
    """Invalid JSON config files should be preserved and repaired on startup."""
    invalid = tmp_path / "CP.json"
    invalid.write_text("{not valid json", encoding="utf-8")

    app = SpectroChemPy(config_dir=tmp_path, log_level=logging.WARNING)
    app._init_all_preferences()

    backups = list(tmp_path.glob("CP.json.corrupt-*"))

    assert capsys.readouterr().out == ""
    assert invalid.exists()
    assert len(backups) == 1
    assert json.loads(invalid.read_text(encoding="utf-8")) == {}
    assert app.general_preferences is not None
    assert app.plot_preferences is not None


@pytest.mark.parametrize(
    "level,expected",
    [
        ("DEBUG", logging.DEBUG),
        ("INFO", logging.INFO),
        ("WARNING", logging.WARNING),
        ("ERROR", logging.ERROR),
    ],
)
def test_log_levels(level, expected):
    """Test different logging levels"""
    scp.set_loglevel(level)
    assert scp.get_loglevel() == expected


def test_get_release_date_with_git():
    """Test release date retrieval with git available"""
    from spectrochempy.application.info import release_date

    date = release_date
    assert isinstance(date, str)
    assert date != "unknown"


def test_lazy_environment_starts_update_check_once(monkeypatch):
    from spectrochempy.application import application

    start = Mock()
    update = Mock()
    monkeypatch.setattr(application.app, "start", start)
    monkeypatch.setattr(application, "_start_update_check", update)
    monkeypatch.setattr(application, "_no_display", False)
    monkeypatch.setattr(application, "_scpy_startup_loglevel", "INFO")
    monkeypatch.setattr(application, "_is_pytest", False)
    monkeypatch.setattr(application, "_app_started", False)
    monkeypatch.delenv("DOC_BUILDING", raising=False)

    application._get_environment()
    application._get_environment()

    start.assert_called_once_with()
    update.assert_called_once_with()


if __name__ == "__main__":
    pytest.main([__file__])
