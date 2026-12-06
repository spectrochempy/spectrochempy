# ======================================================================================
# Copyright (©) 2015-2023 LCS - Laboratoire Catalyse et Spectrochimie, Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
import json
import re
import textwrap

from traitlets import TraitError

from spectrochempy.application.application import app
from spectrochempy.utils.decorators import warn_deprecated
from spectrochempy.utils.file import pathclean
from spectrochempy.utils.meta import Meta

__all__ = ["preferences"]


# ======================================================================================
# Management of the preferences
# ======================================================================================
class PreferencesSet(Meta):
    """Preferences setting."""

    def _ensure_app_ready(self):
        """Ensure the application is initialized before accessing preferences."""
        from spectrochempy.application.application import app as _app

        # Check if app has plot_preferences, if not trigger lazy init
        if not hasattr(_app, "plot_preferences"):
            from spectrochempy.application.application import _get_environment

            _get_environment()

    def __getitem__(self, key):
        # Lazy import to avoid triggering matplotlib at module load time
        from spectrochempy.application.application import error_

        # Ensure app is ready BEFORE accessing preferences
        self._ensure_app_ready()

        # search on the preferences
        if self.parent is not None:
            res = getattr(self.parent, f"{self.name}_{key}")
        elif hasattr(app.plot_preferences, key):
            res = getattr(app.plot_preferences, key)
        elif hasattr(app.general_preferences, key):
            res = getattr(app.general_preferences, key)
        else:
            alias = self._get_alias(key)
            if alias:
                if isinstance(alias, list):
                    res = PreferencesSet(
                        parent=self,
                        name=key,
                        **{n: getattr(self, f"{key}_{n}") for n in alias},
                    )
                else:
                    res = getattr(self, alias)
            else:
                res = super().__getitem__(key)
                if res is None:
                    error_(
                        f"not found {key}"
                    )  # key = key.replace('_','.').replace('...', '_').replace('..',
                    # '-')  #  # res = mpl.rcParams[key]

        return res

    def __setitem__(self, key, value):
        # Lazy import to avoid triggering matplotlib at module load time
        from spectrochempy.application.application import error_

        # Ensure app is ready before accessing preferences
        self._ensure_app_ready()

        # also change the corresponding preferences
        if hasattr(app.plot_preferences, key):
            try:
                setattr(app.plot_preferences, key, value)
            except TraitError:
                # Handle tuple -> list conversion for style traits
                # to avoid converting to string representation
                if isinstance(value, (tuple, list)):
                    value = list(value)
                else:
                    value = type(app.plot_preferences.traits()[key].default_value)(
                        value
                    )
                setattr(app.plot_preferences, key, value)
        elif hasattr(app.general_preferences, key):
            setattr(app.general_preferences, key, value)
        elif key in self.keys():
            newkey = f"{self.name}_{key}"
            setattr(app.plot_preferences, newkey, value)
            self.parent[newkey] = value
            return
        else:
            # try to find an alias for matplotlib values
            alias = self._get_alias(key)
            if alias:
                newkey = f"{alias}_{key}"
                setattr(app.plot_preferences, newkey, value)
                self.parent[newkey] = value
            else:
                error_(KeyError, f"`{key}` not found in the preferences")
            return

        super().__setitem__(key, value)

    # ----------------------------------------------------------------------------------
    # Private methods
    # ----------------------------------------------------------------------------------
    def _get_alias(self, key):
        alias = []
        lkeyp = len(key) + 1

        regex = r"[a-zA-Z0-9_]*(?:\b|_)" + key + "(?:\b|_)[a-zA-Z0-9_]*"
        for item in app.plot_preferences.trait_names():
            matches = re.match(regex, item)
            if matches is not None:
                alias.append(item)

        if alias:
            starts = any(par.startswith(key) for par in alias)
            # ends = any([par.endswith(key) for par in alias])

            if len(alias) > 1:
                if alias[0].endswith(key) and (not starts and self.parent is not None):
                    # it is a member of a group but we don't know which one:
                    raise KeyError(
                        f"Found several keys for {key}: {alias}, so it is ambiguous. "
                        f"Please choose on one of them"
                    )
                if any(par.startswith(key) for par in alias):
                    # we return the group of parameters
                    pars = []
                    for par in alias:
                        if par.startswith(key):
                            pars.append(par[lkeyp:])
                    return pars
            else:
                return alias[0][:-lkeyp]

        raise KeyError(f"{key} not found in preferences")

    # ----------------------------------------------------------------------------------
    # Public methods
    # ----------------------------------------------------------------------------------
    def reset(self, include_all=False):
        """
        Reset plot preferences to their defaults and remove the saved ones.

        After a reset, plot preferences have the values of a new session
        without saved preferences: the default value of each preference, and
        the default ``scpy`` style.
        """
        self._ensure_app_ready()
        config_dir = pathclean(app.general_preferences.cfg.config_dir)

        if include_all:
            # by default we do not delete general preferences
            f = config_dir / "GeneralPreferences.json"
            if f.exists():
                f.unlink()

        plot_preferences = app.plot_preferences
        with plot_preferences._batched_persistence():
            plot_preferences.reset()
            for name, value in plot_preferences.params(default=True).items():
                if name != "style":
                    setattr(plot_preferences, name, value)

        (config_dir / "PlotPreferences.json").unlink(missing_ok=True)

        self._data = {}

    def list_all(self):
        """
        List all plot parameters with their current and default value.

        ..versionadded:: 1.0.0
        """
        for key in app.plot_preferences.trait_names(config=True):
            self.help(key)

    def all(self):
        """
        List all plot parameters with their current and default value.

        .. deprecated:: 1.0.0
           Use :meth:`list_all` instead. Removal is governed by the
           SpectroChemPy deprecation policy.
        """
        warn_deprecated(
            "Preferences.all",
            replace="Preferences.list_all",
            since="1.0.0",
            policy=True,
            stacklevel=2,
        )
        self.list_all()

    def help(self, key):
        """
        Display information on a given parameter.

        Parameters
        ----------
        key : str
            Name of the parameter for which we want information.
        """
        from spectrochempy.utils.print import TBold
        from spectrochempy.utils.print import colored

        value = self[key]
        trait = app.plot_preferences.traits()[key]
        default = trait.default_value
        thelp = trait.help.replace("\n", " ").replace("\t", " ")
        previous = ""
        while thelp != previous:
            previous = thelp
            thelp = thelp.replace("  ", " ")
        help = "\n".join(
            textwrap.wrap(
                thelp, 100, initial_indent=" " * 20, subsequent_indent=" " * 20
            )
        )

        value = colored(value, "GREEN")
        default = colored(default, "BLUE")

        print(TBold(f"{key} = {value} \t[default: {default}]"))  # noqa: T201
        print(f"{help}\n")  # noqa: T201

    def makestyle(self, stylename="mydefault", to_mpl=False):
        """
        Save the current plotting preferences as a Matplotlib style.

        The snapshot includes supported Matplotlib preferences and SpectroChemPy
        settings, including values inherited from the active style. It does not
        capture Matplotlib's global runtime settings.

        Parameters
        ----------
        stylename : str, default: "mydefault"
            Style filename without a directory.
        to_mpl : bool, default: False
            Also register the style in Matplotlib's user style library.

        Notes
        -----
        Files are saved in ``~/.spectrochempy/stylesheets/`` by default, or in
        ``stylesheets/`` under a custom configuration directory such as
        ``SCP_CONFIG_HOME``. An explicitly configured ``preferences.stylesheets``
        directory is also supported. The installed package is never a destination.

        Returns
        -------
        stylename
            Name of the style

        Raises
        ------
        ValueError
            A text value cannot be represented faithfully in Matplotlib's
            line-based style format. Existing style files are left untouched.

        """
        # Lazy import to avoid triggering matplotlib at module load time
        import matplotlib as mpl

        from spectrochempy.application.application import error_

        if stylename.startswith("scpy"):
            error_(
                "Style name starting with `scpy` are READ-ONLY. Please use an another "
                "name."
            )
            return None

        from matplotlib import cbook
        from matplotlib.style.core import STYLE_BLACKLIST

        from spectrochempy.plotting._stylesheets import _SHIPPED_STYLES
        from spectrochempy.plotting._stylesheets import _style_value_text
        from spectrochempy.plotting._stylesheets import _user_stylesheets

        self._ensure_app_ready()
        if not stylename or pathclean(stylename).name != stylename or "\\" in stylename:
            raise ValueError("A style name must be a filename without a directory")
        plot_preferences = app.plot_preferences
        lines = []
        extra = []
        for name, value in plot_preferences.trait_values(config=True).items():
            if name in ("style", "stylesheets"):
                continue
            key = plot_preferences.to_rc_key(name)
            if key in mpl.rcParams:
                if key in STYLE_BLACKLIST or key in (
                    "text.hinting_factor",
                    "text.kerning_factor",
                ):
                    continue
                value = mpl.RcParams({key: value})[key]
                if key == "savefig.bbox" and value is None:
                    value = "standard"
                text = _style_value_text(value)
                if isinstance(value, str):
                    try:
                        if "\n" in value or "\r" in value:
                            raise ValueError("Multiline value")
                        decoded = cbook._strip_comment(text)
                        if decoded.startswith('"') and decoded.endswith('"'):
                            decoded = decoded[1:-1]
                        if decoded != value:
                            raise ValueError("Lossy style syntax")
                    except ValueError as exc:
                        raise ValueError(
                            f"{key} cannot be represented faithfully in a Matplotlib stylesheet"
                        ) from exc
                lines.append(f"{key:40s} : {text}\n")
            elif name not in (
                "mathtext_fallback_to_cm",
                "savefig_jpeg_quality",
            ):
                extra.append(f"##@{name:37s} : {json.dumps(value)}\n")
        txt = "".join(lines + extra)
        directory = pathclean(self.stylesheets)
        if directory.resolve().is_relative_to(_SHIPPED_STYLES.resolve().parents[1]):
            directory = _user_stylesheets(plot_preferences.cfg.config_dir)
        directory.mkdir(parents=True, exist_ok=True)
        filename = (
            stylename if stylename.endswith(".mplstyle") else f"{stylename}.mplstyle"
        )
        stylesheet = directory / filename
        stylesheet.write_text(txt, encoding="utf-8")

        if to_mpl:
            # make it also accessible to pyplot
            from matplotlib import pyplot as plt

            stylelib = pathclean(mpl.get_configdir()) / "stylelib" / filename
            stylelib.parent.mkdir(parents=True, exist_ok=True)
            stylelib.write_text(txt, encoding="utf-8")
            plt.style.reload_library()

        return stylename


preferences = PreferencesSet()
