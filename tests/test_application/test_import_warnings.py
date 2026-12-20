"""Import warnings in notebooks, Python capture and host applications."""

import io
import logging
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
        monkeypatch.setattr(warnings, "showwarning", app._custom_warning)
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


@pytest.mark.parametrize("level", [logging.WARNING, logging.ERROR])
def test_notebook_respects_console_and_preserves_log(monkeypatch, tmp_path, level):
    display = Mock()
    monkeypatch.setattr("IPython.display.display", display)
    monkeypatch.setattr(
        "spectrochempy.application.application.get_ipython",
        Mock(return_value=Mock(kernel=True)),
    )
    with warnings.catch_warnings():
        app = SpectroChemPy(config_dir=tmp_path, log_level=level)
        console, journal = app.log.handlers
        monkeypatch.setattr(console, "stream", io.StringIO())
        monkeypatch.setattr(journal, "stream", io.StringIO())
        monkeypatch.setattr(warnings, "showwarning", app._custom_warning)
        warnings.simplefilter("always")
        warnings.warn(SpectroChemPyImportWarning("groups differ"), stacklevel=1)
        assert display.call_count == (1 if level == logging.WARNING else 0)
        assert not console.stream.getvalue()
        assert journal.stream.getvalue().count("groups differ") == 1


def test_display_failure_falls_back_to_text(monkeypatch, tmp_path):
    with warnings.catch_warnings():
        app = SpectroChemPy(config_dir=tmp_path)
        monkeypatch.setattr(
            "spectrochempy.application.application.get_ipython",
            Mock(return_value=Mock(kernel=True)),
        )
        monkeypatch.setattr("IPython.display.display", Mock(side_effect=RuntimeError))
        console = app.log.handlers[0]
        monkeypatch.setattr(console, "stream", io.StringIO())
        monkeypatch.setattr(warnings, "showwarning", app._custom_warning)
        warnings.simplefilter("always")
        warnings.warn(SpectroChemPyImportWarning("groups differ"), stacklevel=1)
        assert "(SpectroChemPyImportWarning) groups differ" in console.stream.getvalue()


def test_startup_preserves_capture_and_host_hook(tmp_path, monkeypatch):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        SpectroChemPy(config_dir=tmp_path)
        warnings.warn("captured", stacklevel=1)
        assert str(seen[-1].message) == "captured"
        host = Mock()
        monkeypatch.setattr(warnings, "showwarning", host)
        SpectroChemPy(config_dir=tmp_path)
        warnings.warn("external", stacklevel=1)
        host.assert_called_once()
