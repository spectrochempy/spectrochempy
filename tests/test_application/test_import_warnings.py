"""Import warnings in notebooks, Python capture and host applications."""

import warnings
from unittest.mock import Mock

import pytest

from spectrochempy.application.application import SpectroChemPy
from spectrochempy.utils.exceptions import SpectroChemPyImportWarning


def test_notebook_import_warning(monkeypatch, tmp_path):
    display = Mock()
    monkeypatch.setattr("IPython.display.display", display)
    monkeypatch.setattr(
        "spectrochempy.application.application.get_ipython",
        Mock(return_value=Mock(kernel=True)),
    )
    with warnings.catch_warnings():
        app = SpectroChemPy(config_dir=tmp_path)
        warnings.showwarning = app._custom_warning
        warnings.simplefilter("always")
        message = SpectroChemPyImportWarning("groups differ <x>", origin="<source>")
        warnings.warn(message, stacklevel=1)
        warnings.warn("third party", stacklevel=1)
        with warnings.catch_warnings(record=True) as seen:
            warnings.warn(message, stacklevel=1)
            assert seen[0].message is message
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(SpectroChemPyImportWarning):
            warnings.warn(message, stacklevel=1)
    display.assert_called_once()
    bundle = display.call_args.args[0]
    assert display.call_args.kwargs["raw"]
    assert "groups differ <x>" in bundle["text/plain"]
    assert "<source>" in bundle["text/plain"]
    assert "groups differ &lt;x&gt;" in bundle["text/html"]
    assert "&lt;source&gt;" in bundle["text/html"]


def test_display_failure_falls_back_to_text(monkeypatch, tmp_path):
    with warnings.catch_warnings():
        app = SpectroChemPy(config_dir=tmp_path)
        monkeypatch.setattr(
            "spectrochempy.application.application.get_ipython",
            Mock(return_value=Mock(kernel=True)),
        )
        monkeypatch.setattr("IPython.display.display", Mock(side_effect=RuntimeError))
        log = Mock()
        monkeypatch.setattr(app.log, "warning", log)
        warnings.showwarning = app._custom_warning
        warnings.simplefilter("always")
        warnings.warn(SpectroChemPyImportWarning("groups differ"), stacklevel=1)
        log.assert_called_once_with("(SpectroChemPyImportWarning) groups differ")


def test_startup_preserves_capture_and_host_hook(tmp_path):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        SpectroChemPy(config_dir=tmp_path)
        warnings.warn("captured", stacklevel=1)
        assert str(seen[-1].message) == "captured"
        host = Mock()
        warnings.showwarning = host
        SpectroChemPy(config_dir=tmp_path)
        warnings.warn("external", stacklevel=1)
        host.assert_called_once()
