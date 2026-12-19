"""Warning routing through public dataset plots."""

import io
import logging
import os
import subprocess
import sys
import warnings
from contextlib import nullcontext
from unittest.mock import Mock

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

import spectrochempy as scp
from spectrochempy.application.application import app
from spectrochempy.utils._plot_warnings import _plot_warning_context

_LOG_LIMIT = "Attempt to set non-positive ylim on a log-scaled axis will be ignored."


@pytest.fixture
def warning_output(monkeypatch):
    previous_level = scp.get_loglevel()
    scp.set_loglevel("WARNING")
    handlers = {handler.name: handler for handler in app.log.handlers}
    console, journal = handlers["console"], handlers["string"]
    display = Mock()
    monkeypatch.setattr("IPython.display.display", display)
    monkeypatch.setattr(
        "spectrochempy.application.application.get_ipython",
        Mock(return_value=Mock(kernel=True)),
    )
    monkeypatch.setattr(console, "stream", io.StringIO())
    monkeypatch.setattr(journal, "stream", io.StringIO())
    try:
        monkeypatch.setattr(warnings, "showwarning", app._custom_warning)
        with warnings.catch_warnings():
            warnings.simplefilter("always", UserWarning)
            yield display, console, journal.stream
    finally:
        scp.set_loglevel(previous_level)


@pytest.mark.parametrize("entry", ["method", "shortcut", "function"])
@pytest.mark.parametrize("level", [logging.WARNING, logging.ERROR])
def test_dataset_plot_warning_in_notebook(entry, level, warning_output, monkeypatch):
    display, console, journal = warning_output
    monkeypatch.setattr(console, "level", level)
    dataset = scp.NDDataset([100.0, 0.1])
    kwargs = {"yscale": "log", "ylim": (0.0, 110.0), "show": False}
    if entry == "method":
        ax = dataset.plot(method="scatter", **kwargs)
    elif entry == "shortcut":
        ax = dataset.plot_scatter(**kwargs)
    else:
        ax = scp.plot_scatter(dataset, **kwargs)

    assert ax.get_yscale() == "log"
    assert ax.get_ylim()[0] > 0
    assert journal.getvalue().count(_LOG_LIMIT) == 1
    assert "SpectroChemPy · Plot (scatter) · Matplotlib" in journal.getvalue()
    assert not console.stream.getvalue()
    if level == logging.ERROR:
        display.assert_not_called()
        return
    display.assert_called_once()
    output = display.call_args.args[0]
    for mime in ("text/plain", "text/html"):
        assert "SpectroChemPy · Plot (scatter)" in output[mime]
        assert _LOG_LIMIT in output[mime]
        assert "Matplotlib" in output[mime]
        assert "UserWarning" in output[mime]
        assert "positive limits" in output[mime]


def test_terminal_and_direct_matplotlib_warnings(warning_output, monkeypatch):
    display, console, _ = warning_output
    monkeypatch.setattr(
        "spectrochempy.application.application.get_ipython", lambda: None
    )
    ax = scp.NDDataset([100.0, 0.1]).plot_scatter(
        yscale="log", ylim=(0.0, 110.0), show=False
    )
    ax.set_ylim(0, 10)
    text = console.stream.getvalue()
    assert text.count(_LOG_LIMIT) == 2
    assert text.count("SpectroChemPy · Plot (scatter)") == 1
    display.assert_not_called()


def test_plot_preserves_restored_stdlib_warning_hook(
    warning_output, monkeypatch, tmp_path
):
    display, _, journal = warning_output
    default_hook = warnings._showwarning_orig
    monkeypatch.setattr(warnings, "showwarning", default_hook)

    _ = scp.NDDataset([1.0, 2.0]).plot_scatter(
        title="\U0010ffff", output=tmp_path / "warning-hook.png", show=False
    )

    assert warnings.showwarning is default_hook
    assert "SpectroChemPy · Plot (scatter) · Matplotlib" in journal.getvalue()
    display.assert_called_once()


@pytest.mark.parametrize("restore_stdlib_hook", [False, True])
def test_plot_preserves_host_warning_formatter(
    warning_output, monkeypatch, restore_stdlib_hook, tmp_path
):
    hook = warnings._showwarning_orig if restore_stdlib_hook else app._custom_warning
    host_formatter = Mock(return_value="host warning formatting\n")
    stderr = io.StringIO()
    monkeypatch.setattr(warnings, "showwarning", hook)
    monkeypatch.setattr(warnings, "formatwarning", host_formatter)
    monkeypatch.setattr(sys, "stderr", stderr)
    app._ensure_warning_hook()
    assert warnings.showwarning is hook

    _ = scp.NDDataset([1.0, 2.0]).plot_scatter(
        title="\U0010ffff", output=tmp_path / "host-warning.png", show=False
    )

    host_formatter.assert_called_once()
    assert "host warning formatting" in stderr.getvalue()


def test_plot_export_warning_keeps_plot_context(warning_output, tmp_path):
    display, _, journal = warning_output
    output = tmp_path / "missing-glyph.png"

    _ = scp.NDDataset([1.0, 2.0]).plot_scatter(
        title="\U0010ffff", output=output, show=False
    )

    assert output.exists()
    assert "Glyph 1114111" in journal.getvalue()
    assert "SpectroChemPy · Plot (scatter) · Matplotlib" in journal.getvalue()
    display.assert_called_once()


def test_axisartist_export_warning_keeps_plot_context(warning_output, tmp_path):
    from mpl_toolkits.axisartist import Axes

    display, _, journal = warning_output
    figure = plt.figure()
    axes = figure.add_subplot(111, axes_class=Axes)
    axes.axis["bottom"].label.set_text("\U0010ffff")
    output = tmp_path / "axisartist-missing-glyph.png"

    _ = scp.NDDataset([1.0, 2.0]).plot_scatter(
        ax=axes, clear=False, output=output, show=False
    )

    assert output.exists()
    assert "Glyph 1114111" in journal.getvalue()
    assert "SpectroChemPy · Plot (scatter) · Matplotlib" in journal.getvalue()
    display.assert_called_once()


@pytest.mark.parametrize("explicit_ax", [False, True])
@pytest.mark.parametrize("nested_figure", [False, True])
def test_shared_axis_redraw_warning_keeps_original_figure_attribution(
    warning_output, explicit_ax, nested_figure
):
    display, _, journal = warning_output
    _, old_axes = plt.subplots()
    plot_figure = plt.figure()
    if nested_figure:
        plot_axes = plot_figure.subfigures(1, 1).subplots()
    else:
        plot_axes = plot_figure.subplots()
    plot_axes.sharex(old_axes)
    old_axes.set_title("\U0010ffff")

    kwargs = {"clear": False, "show": False}
    if explicit_ax:
        kwargs["ax"] = plot_axes
    _ = scp.NDDataset([1.0, 2.0]).plot_scatter(**kwargs)

    assert "Glyph 1114111" in journal.getvalue()
    assert "SpectroChemPy · Plot (scatter)" not in journal.getvalue()
    display.assert_not_called()


def test_plot_multiple_warnings_are_not_contextualized(warning_output):
    display, console, _ = warning_output
    dataset = scp.NDDataset([100.0, 0.1])

    _ = scp.plot_multiple(
        [dataset, dataset], yscale="log", ylim=(0.0, 110.0), show=False
    )

    assert _LOG_LIMIT in console.stream.getvalue()
    assert "SpectroChemPy · Plot (scatter)" not in console.stream.getvalue()
    display.assert_not_called()


def test_plot_multiple_single_dataset_warnings_are_not_contextualized(warning_output):
    display, console, _ = warning_output
    dataset = scp.NDDataset([100.0, 0.1])

    _ = scp.plot_multiple(dataset, yscale="log", ylim=(0.0, 110.0), show=False)

    assert _LOG_LIMIT in console.stream.getvalue()
    assert "SpectroChemPy · Plot (scatter)" not in console.stream.getvalue()
    display.assert_not_called()


def test_multiplot_warnings_are_not_contextualized(warning_output):
    display, console, _ = warning_output
    dataset = scp.NDDataset([100.0, 0.1])

    _ = scp.multiplot([dataset, dataset], yscale="log", ylim=(0.0, 110.0), show=False)

    assert _LOG_LIMIT in console.stream.getvalue()
    assert "SpectroChemPy · Plot (lines)" not in console.stream.getvalue()
    display.assert_not_called()


def test_dataset_multiple_method_export_warning_is_not_contextualized(
    warning_output, tmp_path
):
    display, console, _ = warning_output
    output = tmp_path / "multiple-missing-glyph.png"

    _ = scp.NDDataset([1.0, 2.0]).plot(
        method="multiple", title="\U0010ffff", output=output, show=False
    )

    assert output.exists()
    assert "Glyph 1114111" in console.stream.getvalue()
    assert "SpectroChemPy · Plot (multiple)" not in console.stream.getvalue()
    display.assert_not_called()


@pytest.mark.parametrize("missing_attribute", ["showwarning", "formatwarning"])
def test_missing_stdlib_warning_attributes_keep_fallback(missing_attribute, tmp_path):
    script = f"""
import warnings
import spectrochempy
delattr(warnings, {missing_attribute!r})
warnings.warn("fallback remains available", UserWarning)
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                [os.path.abspath("src"), os.environ.get("PYTHONPATH", "")]
            ),
            "TMPDIR": str(tmp_path),
            "MPLCONFIGDIR": str(tmp_path / "mpl"),
            "SCP_CONFIG_HOME": str(tmp_path / "config"),
        },
        capture_output=True,
        text=True,
    )


def test_plot_map_return_dict_keeps_warning_context(warning_output, tmp_path):
    display, _, journal = warning_output
    output = tmp_path / "map-missing-glyph.png"

    result = scp.NDDataset([[1.0, 2.0], [3.0, 4.0]]).plot_map(
        title="\U0010ffff", return_dict=True, output=output, show=False
    )

    assert isinstance(result, dict)
    assert output.exists()
    assert "Glyph 1114111" in journal.getvalue()
    assert "SpectroChemPy · Plot (contour) · Matplotlib" in journal.getvalue()
    display.assert_called_once()


def test_plot_map_return_dict_in_subfigure(warning_output):
    figure = plt.figure()
    axes = figure.subfigures(1, 1).subplots()

    result = scp.NDDataset([[1.0, 2.0], [3.0, 4.0]]).plot_map(
        ax=axes, return_dict=True, show=False
    )

    assert isinstance(result, dict)
    assert result["fig"] is axes.figure


def test_inline_show_warning_keeps_plot_context(tmp_path):
    script = r"""
import matplotlib
matplotlib.interactive(False)
import matplotlib.pyplot as plt
import warnings
from IPython.core.interactiveshell import InteractiveShell
shell = InteractiveShell.instance()
import spectrochempy as scp
from spectrochempy.application.application import app
_ = scp.NDDataset([1.0, 2.0]).plot_scatter(show=False)
plt.close("all")
old_figure = plt.figure()
old_figure.subplots().set_title("\U0010ffff")
root_figure = plt.figure()
plot_ax = root_figure.subfigures(1, 1).subplots()
warnings.simplefilter("always", UserWarning)
app.get_ipython = lambda: None
stream = next(h for h in app.log.handlers if h.name == "string").stream
_ = scp.NDDataset([1.0, 2.0]).plot_scatter(
    ax=plot_ax, title="\U0010ffff", show=True
)
assert "SpectroChemPy · Plot (scatter) · Matplotlib" in stream.getvalue()
assert stream.getvalue().count("SpectroChemPy · Plot (scatter) · Matplotlib") == 2
assert stream.getvalue().count("Glyph 1114111") >= 3
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env={
            **os.environ,
            "TMPDIR": str(tmp_path),
            "MPLCONFIGDIR": str(tmp_path / "mpl"),
            "MPLBACKEND": "module://matplotlib_inline.backend_inline",
            "IPYTHONDIR": str(tmp_path / "ipython"),
            "SCP_CONFIG_HOME": str(tmp_path / "config"),
        },
    )


def test_agg_show_does_not_attribute_old_figure_warning(tmp_path):
    script = r"""
import matplotlib
matplotlib.use("Agg")
matplotlib.interactive(False)
import warnings
import spectrochempy as scp
from spectrochempy.application.application import app
_ = scp.NDDataset([1.0, 2.0]).plot_scatter(show=False)
import matplotlib.pyplot as plt
plt.close("all")
plt.ioff()
warnings.filterwarnings("always", message="FigureCanvasAgg is non-interactive")
old_figure = plt.figure()
plt.figure()
app.get_ipython = lambda: None
stream = next(h for h in app.log.handlers if h.name == "string").stream
_ = scp.NDDataset([100.0, 0.1]).plot_scatter(show=True)
assert stream.getvalue().count(
    " WARNING | (UserWarning) FigureCanvasAgg is non-interactive"
) == 2
assert stream.getvalue().count("SpectroChemPy · Plot (scatter) · Matplotlib") == 1
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env={
            **os.environ,
            "TMPDIR": str(tmp_path),
            "MPLCONFIGDIR": str(tmp_path / "mpl"),
            "SCP_CONFIG_HOME": str(tmp_path / "config"),
            "DISPLAY": ":1",
        },
    )


def test_plain_warning_debug_origin_is_preserved(warning_output):
    _, _, _ = warning_output
    previous_level = scp.get_loglevel()
    scp.set_loglevel("DEBUG")
    journal = next(h for h in app.log.handlers if h.name == "string").stream
    try:
        warnings.warn("plain origin probe", UserWarning, stacklevel=1)
    finally:
        scp.set_loglevel(previous_level)

    assert "test_plot_warnings.py/test_plain_warning_debug_origin_is_preserved" in (
        journal.getvalue()
    )


def test_composite_without_dispatch_preserves_warning_output(warning_output):
    display, console, _ = warning_output
    _ = scp.plot_scree([0.0, 0.0], show=False)
    assert "Attempting to set identical low and high ylims" in console.stream.getvalue()
    display.assert_not_called()


def test_nested_plot_restores_context_and_excludes_callback_warnings(warning_output):
    display, console, _ = warning_output
    _, (ax, callback_ax) = plt.subplots(1, 2)
    callback_ax.plot([1, 2], [1, 2])
    callback_ax.set_yscale("log")
    dataset = scp.NDDataset([100.0, 0.1], coordset=[scp.Coord([1.0, 2.0])])
    called = False

    def callback(_):
        nonlocal called
        if called:
            return
        called = True
        warnings.warn("Warning from callback", stacklevel=1)
        callback_ax.set_ylim(0, 10)
        _ = dataset.plot_pen(yscale="log", ylim=(0.0, 110.0), show=False)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=_LOG_LIMIT, category=UserWarning)
            with pytest.raises(UserWarning, match="non-positive ylim"):
                _ = dataset.plot_pen(yscale="log", ylim=(0.0, 110.0), show=False)

    ax.callbacks.connect("xlim_changed", callback)
    _ = dataset.plot_scatter(
        ax=ax,
        clear=False,
        xscale="log",
        xlim=(0, 3),
        yscale="log",
        ylim=(0, 110),
        show=False,
    )
    plain = [args[0]["text/plain"] for args, _ in display.call_args_list]
    assert called
    assert len(plain) == 3
    assert sum("Plot (scatter)" in message for message in plain) == 2
    assert sum("Plot (pen)" in message for message in plain) == 1
    assert "Warning from callback" in console.stream.getvalue()
    assert console.stream.getvalue().count(_LOG_LIMIT) == 1


@pytest.mark.parametrize("action", ["ignore", "default", "always"])
def test_python_filters_and_capture(action, warning_output, monkeypatch):
    display, _, _ = warning_output
    dataset = scp.NDDataset([100.0, 0.1])

    def captured():
        with warnings.catch_warnings(record=True) as caught:
            warnings.filterwarnings(action, message=_LOG_LIMIT, category=UserWarning)
            for _ in range(2):
                _ = dataset.plot_scatter(yscale="log", ylim=(0.0, 110.0), show=False)
        return [
            (warning.category, warning.filename, warning.lineno)
            for warning in caught
            if str(warning.message) == _LOG_LIMIT
        ]

    contextual = captured()
    monkeypatch.setattr(
        "spectrochempy.plotting.backends.matplotlib_backend._plot_warning_context",
        nullcontext,
    )
    assert contextual == captured()
    if action == "ignore":
        assert not contextual
    elif action == "always":
        assert len(contextual) == 2
    else:
        assert contextual
    for category, filename, lineno in contextual:
        assert category is UserWarning
        assert filename.endswith(("plot1d.py", "mplutils.py"))
        assert lineno > 0
    display.assert_not_called()


def test_warning_promoted_to_error_clears_plot_context(warning_output):
    display, console, _ = warning_output
    dataset = scp.NDDataset([100.0, 0.1])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=_LOG_LIMIT, category=UserWarning)
        with pytest.raises(UserWarning, match="non-positive ylim") as caught:
            _ = dataset.plot_scatter(yscale="log", ylim=(0.0, 110.0), show=False)
        assert type(caught.value) is UserWarning

    ax = dataset.plot_scatter(yscale="log", ylim=(0.01, 110), show=False)
    ax.set_ylim(0, 10)
    assert console.stream.getvalue().count(_LOG_LIMIT) == 1
    display.assert_not_called()


@pytest.mark.parametrize("composite", [False, True])
def test_save_preserves_promoted_warning(composite, monkeypatch, tmp_path):
    warning = UserWarning("Figure export diagnostic")

    def savefig(*args, **kwargs):
        warnings.warn(warning, stacklevel=1)

    monkeypatch.setattr(Figure, "savefig", savefig)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=str(warning), category=UserWarning)
        destination = tmp_path / "figure.png"
        if composite:
            with _plot_warning_context("scatter"), pytest.raises(
                OSError, match="Could not save the figure"
            ) as caught:
                _ = scp.plot_scree([60.0, 40.0], output=destination, show=False)
            assert isinstance(caught.value.__cause__, UserWarning)
            assert caught.value.__cause__ is warning
        else:
            with pytest.raises(UserWarning, match=str(warning)) as caught:
                _ = scp.NDDataset([1.0, 2.0]).plot(output=destination, show=False)
            assert caught.value is warning


@pytest.mark.parametrize("entry", ["plot_multiple", "multiplot", "method"])
def test_composite_dispatch_preserves_export_exception_behavior(
    entry, monkeypatch, tmp_path
):
    warning = UserWarning("Composite export diagnostic")

    def savefig(*args, **kwargs):
        warnings.warn(warning, stacklevel=1)

    monkeypatch.setattr(Figure, "savefig", savefig)
    dataset = scp.NDDataset([1.0, 2.0])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=str(warning), category=UserWarning)
        with pytest.raises(OSError, match="Could not save the figure") as caught:
            if entry == "plot_multiple":
                _ = scp.plot_multiple(dataset, output=tmp_path / "plot-multiple.png")
            elif entry == "multiplot":
                _ = scp.multiplot(
                    dataset,
                    nrow=1,
                    ncol=1,
                    output=tmp_path / "multiplot.png",
                    show=False,
                )
            else:
                _ = dataset.plot(
                    method="multiple",
                    output=tmp_path / "method-multiple.png",
                    show=False,
                )
    assert caught.value.__cause__ is warning


@pytest.mark.parametrize("context_aware", [False, True])
def test_cold_start_preserves_warning_capture(context_aware, tmp_path):
    flags = []
    if hasattr(sys.flags, "context_aware_warnings"):
        flags = ["-X", f"context_aware_warnings={int(context_aware)}"]
    elif context_aware:
        pytest.skip("Context-aware warnings require Python 3.14")
    script = """
import warnings

with warnings.catch_warnings(record=True) as caught:
    import spectrochempy as scp

    warnings.filterwarnings("always", message="Attempt to set non-positive ylim")
    _ = scp.NDDataset([100.0, 0.1]).plot_scatter(
        yscale="log", ylim=(0.0, 110.0), show=False
    )
    assert sum("Attempt to set non-positive ylim" in str(w.message) for w in caught) == 1
_ = scp.NDDataset([100.0, 0.1]).plot_scatter(yscale="log", show=False)
assert warnings.showwarning == warnings._showwarning_orig
"""
    subprocess.run(
        [sys.executable, *flags, "-c", script],
        check=True,
        env={
            **os.environ,
            "DOC_BUILDING": "1",
            "MPLBACKEND": "Agg",
            "SCP_CONFIG_HOME": str(tmp_path),
        },
    )


@pytest.mark.parametrize("context_aware", [False, True])
def test_warm_start_preserves_warning_capture(context_aware, tmp_path):
    flags = []
    if hasattr(sys.flags, "context_aware_warnings"):
        flags = ["-X", f"context_aware_warnings={int(context_aware)}"]
    elif context_aware:
        pytest.skip("Context-aware warnings require Python 3.14")
    script = """
import warnings
import spectrochempy as scp

# Force the application warning hook to be active before entering capture.
_ = scp.NDDataset([100.0, 0.1]).plot_scatter(
    yscale="log", ylim=(0.01, 110), show=False
)
with warnings.catch_warnings(record=True) as caught:
    warnings.filterwarnings("always", message="Attempt to set non-positive ylim")
    _ = scp.NDDataset([100.0, 0.1]).plot_scatter(
        yscale="log", ylim=(0.0, 110.0), show=False
    )
assert sum("Attempt to set non-positive ylim" in str(w.message) for w in caught) == 1
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    source = object()
    warnings.warn("source-bearing", source=source)
assert len(caught) == 1
assert caught[0].source is source
"""
    subprocess.run(
        [sys.executable, *flags, "-c", script],
        check=True,
        env={
            **os.environ,
            "DOC_BUILDING": "1",
            "MPLBACKEND": "Agg",
            "SCP_CONFIG_HOME": str(tmp_path),
        },
    )
