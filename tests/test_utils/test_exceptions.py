# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
# ruff: noqa

import pathlib

import pytest

import spectrochempy as scp
from spectrochempy.utils.decorators import deprecated
from spectrochempy.utils.exceptions import ProtocolError, ignored


def test_protocolerror():
    # wrong protocol
    with pytest.raises(ProtocolError):
        _ = scp.read("wodger", protocol="xxx")


def test_deprecated():
    @deprecated(replace="something")
    def deprecated_function():
        pass

    with pytest.warns(DeprecationWarning):
        deprecated_function()


def test_ignored():
    with ignored(FileNotFoundError):
        pathlib.Path("file-that-does-not-exist").unlink()


@pytest.mark.parametrize(
    ("mode", "notebook", "compact"),
    [
        ("auto", True, True),
        ("auto", False, False),
        ("compact", False, True),
        ("full", True, False),
    ],
)
def test_traceback_mode(mode, notebook, compact):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from spectrochempy.application.application import SpectroChemPy
    from spectrochempy.processing.fft.zero_filling import _validate_target_size

    # Avoid writing the user's preferences or replacing IPython's handlers.
    app = SimpleNamespace(general_preferences=SimpleNamespace(traceback_mode=mode))
    app._compact_caller = SpectroChemPy._compact_caller.__get__(app)
    shell = Mock(kernel=object() if notebook else None)
    shell.compile.format_code_name.side_effect = lambda name: (
        ("Cell", "In[2]") if name == __file__ else None
    )
    shell.get_exception_only.return_value = "ValueError: short FFT"
    with pytest.raises(ValueError) as caught:
        _validate_target_size(6, 9, "x", "FFT")
    error = caught.value
    info = (ValueError, error, error.__traceback__)
    SpectroChemPy._ipython_catch_exceptions(app, shell, *info)
    if compact:
        shell.get_exception_only.assert_called_once_with(info)
        lines = shell._showtraceback.call_args.args[2]
        assert "Cell In[2]" in lines[0]
        assert "ValueError: short FFT" in lines
        assert "%tb" in lines[-1]
    else:
        shell.showtraceback.assert_called_once_with(info, tb_offset=None)

    with pytest.raises(ValueError) as other:
        raise ValueError("outside SpectroChemPy")
    assert app._compact_caller(other.value.__traceback__, notebook=notebook) is None
