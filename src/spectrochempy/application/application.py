# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Defines the `application` on which the API rely."""

import inspect
import io
import logging
import sys
import traceback
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from os import environ
from pathlib import Path

import traitlets as tr
from IPython import get_ipython
from IPython.core.interactiveshell import InteractiveShell
from traitlets.config.application import Application
from traitlets.config.configurable import Config
from traitlets.config.manager import BaseJSONConfigManager

from spectrochempy.application.config import SpectroChemPyJSONConfigManager
from spectrochempy.utils._logging import _apply_loglevel
from spectrochempy.utils._plot_warnings import _matplotlib_warning_method

_active_warning_message = ContextVar(
    "spectrochempy_active_warning_message", default=None
)


def _install_warning_message_context():
    """Expose the original WarningMessage to the legacy showwarning hook."""
    original = getattr(warnings, "_showwarnmsg", None)
    if original is None or getattr(original, "_spectrochempy_context_wrapper", False):
        return

    def show_warning_message(message):
        token = _active_warning_message.set(message)
        try:
            default_hook = getattr(warnings, "_showwarning_orig", None)
            recorder = getattr(warnings, "_showwarnmsg_impl", None)
            recording = isinstance(getattr(recorder, "__self__", None), list)
            if getattr(sys.flags, "context_aware_warnings", False):
                get_context = getattr(warnings, "_get_context", None)
                if get_context is not None:
                    recording = getattr(get_context(), "log", None) is not None
            if (
                not recording
                and default_hook is not None
                and getattr(warnings, "showwarning", None) is default_hook
                and not _has_custom_warning_formatter()
            ):
                method = _matplotlib_warning_method()
                if method is not None:
                    app._custom_warning(
                        message.message,
                        message.category,
                        message.filename,
                        message.lineno,
                        message.file,
                        message.line,
                    )
                    return None
            return original(message)
        finally:
            _active_warning_message.reset(token)

    show_warning_message._spectrochempy_context_wrapper = True
    warnings._showwarnmsg = show_warning_message


def _current_warning_message(message, category, filename, lineno, file, line):
    warning_message = _active_warning_message.get()
    if (
        warning_message is not None
        and warning_message.message is message
        and warning_message.category is category
        and warning_message.filename == filename
        and warning_message.lineno == lineno
    ):
        return warning_message
    return warnings.WarningMessage(message, category, filename, lineno, file, line)


def _has_custom_warning_formatter():
    default_formatter = getattr(warnings, "_formatwarning_orig", None)
    return (
        default_formatter is not None
        and getattr(warnings, "formatwarning", default_formatter)
        is not default_formatter
    )


__all__ = [
    "DEBUG",
    "INFO",
    "WARNING",
    "ERROR",
    "CRITICAL",
    "error_",
    "info_",
    "debug_",
    "warning_",
    "NO_DISPLAY",
    "get_loglevel",
    "set_loglevel",
    "get_config_dir",
]


# --------------------------------------------------------------------------------------
# Public functions
# --------------------------------------------------------------------------------------
def get_config_dir():
    """
    Determine the SpectroChemPy configuration directory name and creates the directory if it doesn't exist.

    This directory is typically `$HOME/.spectrochempy/config` ,
    but if the
    SCP_CONFIG_HOME environment variable is set and the
    `$SCP_CONFIG_HOME` directory exists, it will be that
    directory.

    If neither exists, the former will be created.

    Returns
    -------
    config_dir : str
        The absolute path to the configuration directory.

    """
    from spectrochempy.utils.file import find_or_create_spectrochempy_dir

    # first look for SCP_CONFIG_HOME
    scp = environ.get("SCP_CONFIG_HOME")

    if scp is not None and Path(scp).exists():
        return Path(scp)

    config = find_or_create_spectrochempy_dir() / "config"
    if not config.exists():
        config.mkdir(exist_ok=True)

    return config


def get_log_dir():
    """
    Get log directory name or create SpectroChemPy log output file directory.

    This directory is typically ``$HOME/.spectrochempy/logs``,
    but if the
    SCPY_LOGS environment variable is set and the
    ``$SCPY_LOGS`` directory exists, it will be that
    directory.

    If neither exists, the former will be created.

    Returns
    -------
    log_dir : str
        The absolute path to the log directory.
    """
    from spectrochempy.utils.file import find_or_create_spectrochempy_dir

    # first look for SCP_LOGS
    log_dir = environ.get("SCP_LOGS")

    if log_dir is not None and Path(log_dir).exists():  # pragma: no cover
        return Path(log_dir)

    log_dir = find_or_create_spectrochempy_dir() / "logs"
    if not log_dir.exists():  # pragma: no cover
        log_dir.mkdir(exist_ok=True)

    return log_dir


# ======================================================================================
# Application
# ======================================================================================
class _ConsoleHandler(logging.StreamHandler):
    """Render contextual warnings after the console's level and filters run."""

    def emit(self, record):
        details = getattr(record, "scp_warning_details", None)
        if details is not None and getattr(get_ipython(), "kernel", None) is not None:
            from spectrochempy.application.jupyter import _display_warning

            try:
                _display_warning(**details)
            except Exception:
                # A disconnected frontend must not interrupt a successful read.
                super().emit(record)
            return
        super().emit(record)


class SpectroChemPy(Application):
    """
    SpectroChemPy is the main class, containing most of the setup.

    Configuration and more.
    """

    name = tr.Unicode("SpectroChemPy")
    description = tr.Unicode("Main application")

    # ----------------------------------------------------------------------------------
    # Private attributes
    # ----------------------------------------------------------------------------------
    _running = tr.Bool(False)
    _loaded_config_files = tr.List()
    _from_warning_ = False

    # ----------------------------------------------------------------------------------
    # Non configurable attributes
    # ----------------------------------------------------------------------------------

    # config
    config_file_name = tr.Unicode(None, help="Configuration file name")
    config_dir = tr.Instance(Path, help="Set the configuration directory location")
    config_manager = tr.Instance(BaseJSONConfigManager)

    @tr.default("config_dir")
    def _config_dir_default(self):
        return get_config_dir()

    @tr.default("log_dir")
    def _log_dir_default(self):
        return get_log_dir()

    @tr.default("config_manager")
    def _config_manager_default(self):
        return SpectroChemPyJSONConfigManager(config_dir=str(self.config_dir))

    reset_config = tr.Bool(False, help="Should we restore a default configuration ?")

    # ----------------------------------------------------------------------------------
    # Configurables attributes
    # ----------------------------------------------------------------------------------

    # logger
    log_dir = tr.Instance(Path, help="The log output directory location").tag(
        config=True
    )
    log_format = tr.Unicode(
        "%(highlevel)s %(message)s",
        help="The Logging format template",
    ).tag(config=True)
    logging_config = tr.Dict(
        {
            "handlers": {
                "console": {
                    "class": "spectrochempy.application.application._ConsoleHandler",
                },
                "string": {
                    "class": "logging.StreamHandler",
                    "formatter": "console",
                    "level": "INFO",
                    "stream": io.StringIO(),
                },
            },
            "loggers": {
                "SpectroChemPy": {
                    "level": "DEBUG",
                    "handlers": ["console", "string"],
                },
            },
        }
    ).tag(config=True)

    @tr.observe("log_level")
    def _apply_log_level_to_loggers(self, change):
        level = change["new"]
        if isinstance(level, str):
            level = getattr(logging, level)
        _apply_loglevel(int(level))

    # ----------------------------------------------------------------------------------
    # Error/warning capture
    # ----------------------------------------------------------------------------------
    def _compact_caller(self, tb, *, notebook=False):
        """Find the caller of the final contiguous block of Core frames."""
        prefs = getattr(self, "general_preferences", None)
        mode = getattr(prefs, "traceback_mode", "auto")
        if mode == "full" or (mode == "auto" and not notebook):
            return None

        caller = None
        while tb is not None:
            module = tb.tb_frame.f_globals.get("__name__") or ""
            if module.partition(".")[0] != "spectrochempy":
                caller = tb
            if tb.tb_next is None and caller is tb:
                # An exception in user code or a dependency.
                return None
            tb = tb.tb_next
        return caller

    def _ipython_catch_exceptions(self, shell, etype, evalue, tb, tb_offset=None):
        info = etype, evalue, tb
        caller = self._compact_caller(
            tb, notebook=getattr(shell, "kernel", None) is not None
        )
        if caller is None or not hasattr(shell, "_showtraceback"):
            return shell.showtraceback(info, tb_offset=tb_offset)

        # Keep the original traceback for %tb and %debug. Send a real Jupyter
        # error output so clients still know that execution failed.
        message = shell.get_exception_only(info).rstrip()
        # A plugin may sit between the notebook cell and the Core.
        format_name = getattr(shell.compile, "format_code_name", None)
        label = None
        if format_name:
            while tb is not None:
                cell = format_name(tb.tb_frame.f_code.co_filename)
                if cell:
                    caller, label = tb, cell
                tb = tb.tb_next
        frame = traceback.extract_tb(caller, limit=1)[0]
        location = " ".join(label) if label else frame.filename
        lines = [
            f"{location}, line {frame.lineno}",
            frame.line or "",
            message,
            "Run %tb to see the full traceback.",
        ]
        shell._showtraceback(etype, evalue, lines)
        return lines

    def _catch_exceptions(self, etype, evalue, tb=None):
        with self._fmtcontext():
            if isinstance(etype, str):
                evalue = etype
                etype = Exception
            self.log.error(f"{etype.__name__}: {evalue}")
            if tb:
                caller = self._compact_caller(tb)
                frames = (
                    traceback.format_tb(caller, limit=1)
                    if caller
                    else traceback.format_tb(tb)
                )
                for frame in frames:
                    for line in frame.splitlines():
                        self.log.error(line)

    def _custom_warning(
        self,
        message,
        category,
        filename,
        lineno,
        file=None,
        line=None,
    ):
        recorder = getattr(warnings, "_showwarnmsg_impl", None)
        if getattr(sys.flags, "context_aware_warnings", False):
            get_context = getattr(warnings, "_get_context", None)
            context = get_context() if get_context is not None else None
            context_recorder = getattr(context, "log", None)
            if context_recorder is not None:
                context_recorder.append(
                    _current_warning_message(
                        message, category, filename, lineno, file, line
                    )
                )
                return None
        else:
            context_recorder = getattr(recorder, "__self__", None)
            if isinstance(context_recorder, list):
                context_recorder.append(
                    _current_warning_message(
                        message, category, filename, lineno, file, line
                    )
                )
                return None

        if _has_custom_warning_formatter():
            default_hook = getattr(warnings, "_showwarning_orig", None)
            if default_hook is not None:
                return default_hook(message, category, filename, lineno, file, line)

        from spectrochempy.utils.exceptions import SpectroChemPyImportWarning

        diagnostic = str(message)
        log_message = f"({category.__name__}) {diagnostic}"
        details = None
        if file is None:
            if isinstance(message, SpectroChemPyImportWarning):
                heading = "SpectroChemPy · Import"
                if message.origin:
                    origin = "OMNIC" if message.origin == "omnic" else message.origin
                    heading += f" · {origin}"
                details = {
                    "heading": heading,
                    "action": "Compare the units and coordinates before combining groups.",
                }
            elif (method := _matplotlib_warning_method()) is not None:
                heading = f"SpectroChemPy · Plot ({method})"
                source = f"Matplotlib · reported at {filename}:{lineno}"
                details = {"heading": heading, "source": source, "line": line}
                if diagnostic in {
                    f"Attempt to set non-positive {axis}lim on a log-scaled axis "
                    "will be ignored."
                    for axis in ("x", "y")
                }:
                    details["action"] = (
                        "A logarithmic axis needs positive limits. "
                        "If setting limits explicitly, use two positive values."
                    )
                log_message = f"{heading} · {source} {log_message}"

        extra = {}
        if details is not None:
            extra["scp_warning_details"] = {
                **details,
                "category": category.__name__,
                "message": diagnostic,
            }
        with self._fmtcontext():
            self._formatter(message)
            self.log.warning(log_message, extra=extra)
        return None

    def _formatter(self, *args):
        # do not format if not DEBUG mod
        if self.log_level != logging.DEBUG:
            return
        # We need a custom formatter (maybe there is a better way to do this suing
        # the logging library directly?)

        stack = inspect.stack()
        rootfolder = Path(__file__).parent
        st = 2
        if "_showwarnmsg" in stack[2][3] or stack[2][3] == "show_warning_message":
            st = 4 if self._from_warning_ else 3
            if stack[2][3] == "_showwarnmsg" and stack[3][3] == "show_warning_message":
                st += 1

        filename = Path(stack[st][1])
        try:
            module = filename.relative_to(rootfolder)
        except ValueError:
            module = filename
        line = stack[st][2]
        func = stack[st][3]

        # rotatingfilehandler formatter (DEBUG)
        formatter = logging.Formatter(
            f"<%(asctime)s:{module}/{func}::{line}> %(message)s"
        )
        if len(self.log.handlers) > 1:
            self.log.handlers[1].setFormatter(formatter)

    @contextmanager
    def _fmtcontext(self):
        if len(self.log.handlers) < 2:
            yield (self.log_format, None)
            return
        fmt = self.log_format, self.log.handlers[1].formatter
        try:
            yield fmt
        finally:
            self.log_format = fmt[0]
            self.log.handlers[1].setFormatter(fmt[1])

    # ----------------------------------------------------------------------------------
    # Initialisation of the configurables
    # ----------------------------------------------------------------------------------
    classes = tr.List(help="List of configurables")

    def _init_all_preferences(self):
        # Get preferences from the config files
        # ---------------------------------------------------------------------
        from spectrochempy.application._preferences.general_preferences import (
            GeneralPreferences,
        )
        from spectrochempy.application._preferences.plot_preferences import (
            PlotPreferences,
        )

        if not self.config:
            self.config = Config()

        configfiles = []
        if self.config_dir:
            lis = self.config_dir.iterdir()
            for fil in lis:
                if fil.suffix == ".py":
                    pyname = self.config_dir / fil
                    if self.reset_config:
                        # remove the py file to reset to defaults
                        pyname.unlink()
                    else:
                        configfiles.append(pyname)
                elif fil.suffix == ".json":
                    jsonname = self.config_dir / fil
                    if self.reset_config:
                        # remove the user json file to reset to defaults
                        jsonname.unlink()
                    else:
                        self.config_manager.ensure_file_is_valid(jsonname)
                        configfiles.append(jsonname)

            for cfgname in configfiles:
                self.load_config_file(cfgname)
                if cfgname not in self._loaded_config_files:
                    self._loaded_config_files.append(cfgname)

        self.general_preferences = GeneralPreferences(config=self.config, parent=self)
        self.plot_preferences = PlotPreferences(config=self.config, parent=self)
        self.classes = [GeneralPreferences, PlotPreferences]

    # ----------------------------------------------------------------------------------
    # Initialisation of the application
    # ----------------------------------------------------------------------------------
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        log_level = kwargs.pop("log_level", None)
        self._initialize()
        if log_level is not None:
            self.log_level = log_level

    def _initialize(self):
        # Initialize the API applications.
        # warning handler
        # ----------------
        self._ensure_warning_hook()

        # exception handler
        # -----------------
        ipy = get_ipython() if InteractiveShell.initialized() else None

        if ipy is not None:  # pragma: no cover
            ipy.set_custom_exc((Exception,), self._ipython_catch_exceptions)
        else:
            # if environ.get("SCPY_TESTING", 0) == 0 and "pytest" not in sys.argv[0]:
            #    # catch exception only when pytest is not running
            sys.excepthook = self._catch_exceptions

    def _ensure_warning_hook(self):
        """Install the SCP hook unless Python is actively recording warnings."""
        _install_warning_message_context()
        recorder = getattr(warnings, "_showwarnmsg_impl", None)
        default_hook = getattr(warnings, "_showwarning_orig", None)
        recording = isinstance(getattr(recorder, "__self__", None), list)
        if getattr(sys.flags, "context_aware_warnings", False):
            get_context = getattr(warnings, "_get_context", None)
            if get_context is not None:
                recording = getattr(get_context(), "log", None) is not None
        if (
            warnings.showwarning is default_hook
            and not recording
            and not _has_custom_warning_formatter()
        ):
            warnings.showwarning = self._custom_warning

    # ----------------------------------------------------------------------------------
    # Public methods and properties
    # ----------------------------------------------------------------------------------
    def start(self):
        """
        Start the SpectroChemPy application.

        MATPLOTLIB SETUP REMOVED: All matplotlib initialization is now lazy
        and happens on the first plot() call via lazy_ensure_mpl_config().

        This provides dramatic import performance improvements while preserving
        all existing functionality.

        Returns
        -------
        bool
            True if startup was successful, False otherwise.
        """
        # Initialize datadir before preferences (required for circular dependency)
        from spectrochempy.application.datadir import DataDir

        # datadir
        self.datadir = DataDir()

        # Get preferences from the config file and init everything
        self._init_all_preferences()

        # ❌ REMOVED: Snapshot user rcParams - now done lazily in plot_setup.py
        # from spectrochempy.core.plotters.plot_setup import _snapshot_user_rcparams
        # _snapshot_user_rcparams()

        # ❌ REMOVED: Force update of rcParams - now done lazily
        # import matplotlib as mpl
        # for rckey in mpl.rcParams:
        #     key = rckey.replace("_", "__").replace(".", "_").replace("-", "___")
        #     try:
        #         mpl.rcParams[rckey] = getattr(self.plot_preferences, key)
        #     except ValueError:
        #         mpl.rcParams[rckey] = getattr(self.plot_preferences, key).replace(
        #             "'",
        #             "",
        #         )
        #     except AttributeError:
        #         # print(f'{e} -> you may want to add it to PlotPreferences.py')
        #         pass

        # ❌ REMOVED: LaTeX font configuration - now done lazily
        # self.plot_preferences.set_latex_font(self.plot_preferences.font_family)

        # Eventually write default config file
        # --------------------------------------
        self.make_default_config_file()

        # ❌ REMOVED: Set default style - now done lazily
        # plt.style.use(["classic"])

        self.debug_(
            f"API loaded with log level set to "
            f"{logging.getLevelName(int(self.log_level))}- application is ready"
        )

        self._running = True
        return True

    def make_default_config_file(self, configurables=None):
        """Auto generate default config file."""
        # remove old configuration file spectrochempy_cfg.py
        # --------------------------------------------------
        fname = self.config_dir / "spectrochempy_cfg.py"  # Old configuration file
        fname2 = self.config_dir / "SpectroChemPy.cfg.py"
        if fname.exists() or fname2.exists():
            for file in list(self.config_dir.iterdir()):
                file.unlink()

        # create a configuration file for each configurables
        # --------------------------------------------------

        # first we will complete self.classes with a list of configurable in analysis
        if configurables:
            self.classes.extend(configurables)

        config_classes = list(self._classes_with_config_traits(self.classes))
        for cls in config_classes:
            name = cls.__name__
            fname = self.config_dir / f"{name}.py"
            if fname.exists() and not self.reset_config:
                continue
            """generate default config file from Configurables"""
            lines = [f"# Configuration file for SpectroChemPy::{name}"]
            lines.append("")
            lines.append("c = get_config()  # noqa")
            lines.append("")
            lines.append(cls.class_config_section([cls]))
            sfil = "\n".join(lines)
            self.log.info(f"Generating default config file: {fname}")
            with open(fname, "w") as fil:
                fil.write(sfil)

    # Logging methods
    def info_(self, msg, *args, **kwargs):
        """Format an info message."""
        with self._fmtcontext():
            self._formatter(msg)
            self.log.info(msg, *args, **kwargs)

    def debug_(self, msg, *args, **kwargs):
        """Format a debug message."""
        with self._fmtcontext():
            self._formatter(msg)
            self.log.debug("DEBUG | " + msg, *args, **kwargs)

    def error_(self, *args, **kwargs):
        """Format an error message."""
        if isinstance(args[0], Exception):
            e = args[0]
            etype = type(e)
            emessage = str(e)
        elif len(args) == 1 and isinstance(args[0], str):
            from spectrochempy.utils import exceptions

            etype = exceptions.SpectroChemPyError
            emessage = str(args[0])
        elif len(args) == 2:
            etype = args[0] if args else kwargs.get("type")
            emessage = args[1] if args and len(args) > 1 else kwargs.get("message")
        else:
            raise KeyError("wrong arguments have been passed to error_")
        self._catch_exceptions(etype, emessage, None)

    def warning_(self, msg, *args, **kwargs):
        """Format a warning message."""
        self._from_warning_ = True
        warnings.warn(msg, *args, **kwargs, stacklevel=2)
        self._from_warning_ = False

    def close_handlers(self):
        """
        Override to handle shutdown gracefully.

        During Python shutdown, traitlets' __del__ may try to access self.log
        after some internal state has been cleaned up, causing AttributeError.
        This override adds proper exception handling to prevent such errors.
        """
        from contextlib import suppress

        with suppress(Exception):
            if getattr(self, "_logging_configured", False):
                for handler in self.log.handlers:
                    with suppress(Exception):
                        handler.close()
                self._logging_configured = False


# --------------------------------------------------------------------------------------
# Setup environment - lazy initialization
# We defer calling setup_environment() until it's actually needed
# to avoid importing matplotlib at module load time

_no_display = None
_scpy_startup_loglevel = None
_is_pytest = None


def _get_environment():
    """Lazy initialization of environment settings."""
    global _no_display, _scpy_startup_loglevel, _is_pytest
    if _no_display is None:
        from .envsetup import setup_environment

        _no_display, _scpy_startup_loglevel, _is_pytest = setup_environment()

    # Also ensure app is fully started if not already
    global _app_started
    if not _app_started:
        app.start()
        _app_started = True
        if not _is_pytest and environ.get("DOC_BUILDING") is None:
            _start_update_check()

    return _no_display, _scpy_startup_loglevel, _is_pytest


_app_started = False


def _get_no_display():
    """Lazy accessor for NO_DISPLAY."""
    return _get_environment()[0]


class _NO_DISPLAY:
    """Lazy proxy for NO_DISPLAY that defers initialization."""

    def __bool__(self):
        return _get_no_display()

    def __repr__(self):
        return repr(_get_no_display())


# Module-level lazy variable
NO_DISPLAY = _NO_DISPLAY()


# Define an instance of the SpectroChemPy application.
# We defer full initialization until needed
app = SpectroChemPy(log_level=logging.WARNING)


# Lazily initialize app methods
def _get_error_():
    _get_environment()  # Ensure environment is set up
    return app.error_


def _get_info_():
    _get_environment()
    return app.info_


def _get_debug_():
    _get_environment()
    return app.debug_


def _get_warning_():
    _get_environment()
    return app.warning_


# Log levels
# ----------

DEBUG = logging.DEBUG
INFO = logging.INFO
WARNING = logging.WARNING
ERROR = logging.ERROR
CRITICAL = logging.CRITICAL


# --------------------------------------------------------------------------------------
# Add some utility functions and variables.
# --------------------------------------------------------------------------------------
def set_loglevel(level: str | int = logging.WARNING) -> None:
    """
    Set the logging level for SpectroChemPy.

    The level applies to the messages of the SpectroChemPy application (e.g.
    ``info_``, ``debug_``) and of the ``spectrochempy`` logger and its child loggers
    (core modules and plugins): only messages at or above this level are shown.
    The default level is ``WARNING``.

    Parameters
    ----------
    level : Union[str, int]
        Logging level (e.g. 'WARNING', 'DEBUG', etc. or logging constants)

    """
    from spectrochempy.application.preferences import preferences

    if isinstance(level, str):
        level = getattr(logging, level.upper())
    preferences.log_level = level


def get_loglevel() -> int:
    """
    Get current logging level.

    This is the level set with ``set_loglevel`` (default ``WARNING``), which
    governs the SpectroChemPy application messages and the ``spectrochempy``
    loggers.

    Returns
    -------
    int
        Current logging level

    """
    from spectrochempy.application.preferences import preferences

    return preferences.log_level


# --------------------------------------------------------------------------------------
# Check for new release in a separate thread
# --------------------------------------------------------------------------------------
import threading


def _start_update_check():
    """Lazily start the update check thread."""
    from .check_update import check_update
    from .info import version

    check_update_frequency = app.general_preferences.check_update_frequency
    notification_mode = app.general_preferences.update_notifications
    if check_update_frequency == "never" or notification_mode == "off":
        return
    DISPLAY_UPDATE = threading.Thread(
        target=check_update,
        args=(version, check_update_frequency, notification_mode),
        name="spectrochempy-update-check",
        daemon=True,
    )
    DISPLAY_UPDATE.start()


def _start_testdata_download():
    """Lazily start the test data download thread."""
    from .testdata import download_full_testdata_directory

    _get_environment()  # Ensure environment is set up
    DOWNLOAD_TESTDATA = threading.Thread(
        target=download_full_testdata_directory,
        args=(app.general_preferences.datadir,),
    )
    DOWNLOAD_TESTDATA.start()


# Background work starts only after lazy application initialization so importing
# SpectroChemPy remains free of network access and eager matplotlib setup.


# --------------------------------------------------------------------------------------
# Module-level lazy callable proxies
# These are module-level names so they satisfy static analysis (F822).
# They delegate to the app instance methods which are initialized lazily.
# --------------------------------------------------------------------------------------


def error_(*args, **kwargs):
    """Forward to the ``error_`` method on the application instance."""
    return _get_error_()(*args, **kwargs)


def info_(*args, **kwargs):
    """Forward to the ``info_`` method on the application instance."""
    return _get_info_()(*args, **kwargs)


def debug_(*args, **kwargs):
    """Forward to the ``debug_`` method on the application instance."""
    return _get_debug_()(*args, **kwargs)


def warning_(*args, **kwargs):
    """Forward to the ``warning_`` method on the application instance."""
    return _get_warning_()(*args, **kwargs)
