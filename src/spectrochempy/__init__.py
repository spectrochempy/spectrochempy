# ======================================================================================
# Copyright (©) 2015-2027 LCS
# Laboratoire Catalyse et Spectrochimie, Caen, France.
#
# Authors:
# christian.fernandez@ensicaen.fr
# arnaud.travert@ensicaen.fr
#
# This software is a computer program whose purpose is to provide a framework
# for processing, analysing and modelling *Spectro*scopic
# data for *Chem*istry with *Py*thon (SpectroChemPy). It is is a cross
# platform software, running on Linux, Windows or OS X.
#
# This software is governed by the CeCILL-B license under French law and
# abiding by the rules of distribution of free software.  You can  use,
# modify and/ or redistribute the software under the terms of the CeCILL-B
# license as circulated by CEA, CNRS and INRIA at the following URL
# "http://www.cecill.info".
#
# As a counterpart to the access to the source code and  rights to copy,
# modify and redistribute granted by the license, users are provided only
# with a limited warranty  and the software's author,  the holder of the
# economic rights,  and the successive licensors  have only  limited
# liability.
#
# In this respect, the user's attention is drawn to the risks associated
# with loading,  using,  modifying and/or developing or reproducing the
# software by the user in light of its specific status of free software,
# that may mean  that it is complicated to manipulate,  and  that  also
# therefore means  that it is reserved for developers  and  experienced
# professionals having in-depth computer knowledge. Users are therefore
# encouraged to load and test the software's suitability as regards their
# requirements in conditions enabling the security of their systems and/or
# data to be ensured and,  more generally, to use and operate it in the
# same conditions as regards security.
#
# The fact that you are presently reading this means that you have had
# knowledge of the CeCILL-B license and that you accept its terms.
# ======================================================================================

# ======================================================================================
"""
SpectroChemPy API Module.

SpectroChemPy is a framework for processing, analyzing and modeling Spectroscopic data
for Chemistry with Python. It is a cross-platform software, running on Linux, Windows or OS X.

If you use SpectroChemPy in your work, please cite it: see ``spectrochempy.cite``
(text) or ``spectrochempy.__citation__`` (BibTeX).

This module serves as the main entry point for the SpectroChemPy package, providing:
- Configuration of warning filters
- Import of the public API
- Dynamic attribute access to NDDataset methods
"""

import lazy_loader as _lazy_loader

from spectrochempy.lazyimport.root_symbols import _submodule_names

# --------------------------------------------------------------------------------------
# Lazy loading of sub-packages
# --------------------------------------------------------------------------------------
# Store the original __getattr__ and __dir__ from lazy_loader
original_getattr, original_dir, *_ = _lazy_loader.attach(
    __name__, submodules=_submodule_names()
)

# Dictionary mapping top-level objects to their module paths

from spectrochempy.lazyimport.api_methods import _LAZY_IMPORTS
from spectrochempy.lazyimport.dataset_methods import _LAZY_DATASETS_IMPORTS
from spectrochempy.lazyimport.plot_profile import _PLOT_PROFILE_FUNCTIONS
from spectrochempy.utils.decorators import warn_deprecated

from . import application

# --------------------------------------------------------------------------------------
# Warning configurations
# --------------------------------------------------------------------------------------
application.start.set_warnings()

# --------------------------------------------------------------------------------------
# Plugin  manager
# --------------------------------------------------------------------------------------
from spectrochempy.plugins.features import KNOWN_PLUGIN_NAMESPACES
from spectrochempy.plugins.features import plugin_namespace_install_hint
from spectrochempy.plugins.features import plugin_reader_missing_stub
from spectrochempy.plugins.features import plugin_symbol_install_hint
from spectrochempy.plugins.manager import plugin_manager
from spectrochempy.plugins.registry import registry

_EMITTED_PLUGIN_ROOT_WARNINGS: set[str] = set()

# --------------------------------------------------------------------------------------
# Reserved public root symbols
# --------------------------------------------------------------------------------------
# The set of names that are public ``scp`` symbols and therefore can never be
# shadowed by a plugin-provided namespace, reader export or root export.  It
# is built from the existing sources of truth (lazy imports, NDDataset-method
# exports, plot-profile functions, core I/O namespaces and public submodules).
from spectrochempy.lazyimport.root_symbols import is_reserved_root_symbol
from spectrochempy.lazyimport.root_symbols import reserved_root_symbols


def __dir__():
    names = set(original_dir()) if callable(original_dir) else set()
    names.update(reserved_root_symbols())
    # Include already-discovered plugin readers, extensions, namespaces and
    # root exports without triggering entry-point scanning (dir() must be
    # side-effect free).  Plugin-provided names that collide with a reserved
    # public root symbol are not advertised: revealing an ambiguous name would
    # break the stability guarantee that ``dir(scp)`` documents.
    names.update(_reader_names())
    names.update(_extension_names())
    names.update(_root_export_names())
    names.update(_namespace_names())
    return sorted(names)


def _reader_names():
    reserved = reserved_root_symbols()
    return {f"read_{name}" for name in registry.available_readers} - reserved


def _namespace_names():
    from spectrochempy.plugins.features import EXPERIMENTAL_PLUGIN_NAMESPACES

    names = set(KNOWN_PLUGIN_NAMESPACES) | set(EXPERIMENTAL_PLUGIN_NAMESPACES)
    return names - reserved_root_symbols()


def _extension_names():
    reserved = reserved_root_symbols()
    names = set()
    for category in ("analysis", "simulation"):
        for entry_name in registry.extensions.list_category(category):
            names.add(entry_name)
    return names - reserved


def _root_export_names():
    reserved = reserved_root_symbols()
    names = set()
    for plugin in registry.available_plugins.values():
        names.update(getattr(plugin, "root_exports", {}))
    return names - reserved


def _normalise_root_export(plugin, alias, export):
    if isinstance(export, str):
        export = {"target": export}
    if not isinstance(export, dict):
        return None
    target = export.get("target", alias)
    namespace = export.get("namespace", getattr(plugin, "name", None))
    if not target or not namespace:
        return None
    return {
        "deprecated": bool(export.get("deprecated", False)),
        "namespace": namespace,
        "replacement": export.get("replacement", f"scp.{namespace}.{target}"),
        "target": target,
    }


def _plugin_root_export(name, namespace_cls):
    for plugin in plugin_manager.list_plugins():
        root_exports = getattr(plugin, "root_exports", {})
        if name not in root_exports:
            continue
        export = _normalise_root_export(plugin, name, root_exports[name])
        if export is None:
            continue
        if export["deprecated"] and name not in _EMITTED_PLUGIN_ROOT_WARNINGS:
            warn_deprecated(
                f"scp.{name}",
                kind="public API alias",
                replace=export["replacement"],
                since="0.10.0",
                policy=True,
                action="is deprecated",
                stacklevel=3,
            )
            _EMITTED_PLUGIN_ROOT_WARNINGS.add(name)
        namespace = namespace_cls(export["namespace"], plugin_manager, registry)
        return getattr(namespace, export["target"])
    return None


# Override __getattr__ to handle both submodules and direct class access
def __getattr__(name):
    """
    Lazily import modules or classes when accessed.

    This function enables direct access to classes like `scp.Coord`
    without importing them until they are actually used.
    """
    # Check plot profile functions first
    if name in _PLOT_PROFILE_FUNCTIONS:
        from spectrochempy.plotting import profile as _profile_module

        return getattr(_profile_module, name)

    # Public core symbols always win over plugin-provided symbols.  Resolve
    # reserved root symbols here so that a plugin I/O namespace, analysis
    # namespace, reader export or root export can never shadow them,
    # regardless of discovery order.
    if is_reserved_root_symbol(name):
        from spectrochempy.core.io_namespaces import _CORE_IO_NAMESPACES
        from spectrochempy.core.io_namespaces import _IONamespace

        if name in _CORE_IO_NAMESPACES:
            return _IONamespace(name)
        if name in _LAZY_IMPORTS:
            module_path = _LAZY_IMPORTS[name]
            module = __import__(module_path, fromlist=[name])
            return getattr(module, name)
        if name in _LAZY_DATASETS_IMPORTS:
            from spectrochempy.core.dataset.nddataset import NDDataset

            return getattr(NDDataset, name)
        # Remaining reserved names are public submodules: resolve them through
        # the lazy loader immediately, so that a plugin-provided namespace,
        # reader, extension or root export can never shadow them.
        return original_getattr(name)

    import sys

    from spectrochempy.plugins.features import EXPERIMENTAL_PLUGIN_NAMESPACES
    from spectrochempy.plugins.features import KNOWN_PLUGIN_NAMESPACES
    from spectrochempy.plugins.namespace import PluginNamespace
    from spectrochempy.plugins.namespace import PluginNamespaceModule

    # Handle known and experimental plugin namespaces *before* discovery so
    # that simply accessing ``scp.iris`` / ``scp.nmr`` / ``scp.cantera``
    # does not trigger loading of the actual plugin packages.
    if name in KNOWN_PLUGIN_NAMESPACES or name in EXPERIMENTAL_PLUGIN_NAMESPACES:
        module_key = f"spectrochempy.{name}"
        if module_key in sys.modules and isinstance(
            sys.modules[module_key], PluginNamespaceModule
        ):
            return sys.modules[module_key]

    # Ensure external plugins are discovered before resolving I/O namespaces
    # or plugin-provided functions so that plugin-contributed namespaces
    # (e.g. scp.topspin, scp.agilent) are registered alongside core ones.
    plugin_manager.discover()

    # Handle I/O namespaces (core + plugin-contributed)
    from spectrochempy.core.io_namespaces import _IONamespace
    from spectrochempy.core.io_namespaces import _is_io_namespace

    if _is_io_namespace(name):
        return _IONamespace(name)

    from spectrochempy.plugins.namespace import has_namespace

    if has_namespace(registry, name):
        module_key = f"spectrochempy.{name}"
        if module_key in sys.modules and isinstance(
            sys.modules[module_key], PluginNamespaceModule
        ):
            return sys.modules[module_key]
        return PluginNamespace(name, plugin_manager, registry)

    # Check root-level compatibility aliases before extensions so that
    # deprecated root exports emit DeprecationWarning (the namespaced API
    # accessed via PluginNamespace does not warn).
    root_export = _plugin_root_export(name, PluginNamespace)
    if root_export is not None:
        return root_export

    # Check plugin readers first (e.g., read_topspin from external plugins)
    if name.startswith("read_"):
        reader_name = name[len("read_") :]
        reader_info = registry.get_reader(reader_name)
        if reader_info:
            return reader_info["func"]
        stub = plugin_reader_missing_stub(reader_name)
        if stub:
            return stub

    for category in ("analysis", "simulation", "accessor"):
        extension_info = registry.extensions.get(category, name)
        if extension_info:
            return extension_info["obj"]

    if name in _LAZY_IMPORTS:
        module_path = _LAZY_IMPORTS[name]
        module = __import__(module_path, fromlist=[name])
        return getattr(module, name)

    # Look also NDDataset attribute which can be used as API methods
    if name in _LAZY_DATASETS_IMPORTS:
        from spectrochempy.core.dataset.nddataset import NDDataset

        return getattr(NDDataset, name)

    # Fall back to original __getattr__ for submodules
    try:
        return original_getattr(name)
    except AttributeError as err:
        # Check if this is a known plugin namespace
        hint = plugin_namespace_install_hint(name)
        if hint:
            from spectrochempy.plugins.deps import MissingPluginNamespaceError

            raise MissingPluginNamespaceError(hint) from err
        symbol_hint = plugin_symbol_install_hint(name)
        if symbol_hint:
            raise AttributeError(symbol_hint) from err
        raise AttributeError(
            f"module 'spectrochempy' has no attribute '{name}'"
        ) from err


# --------------------------------------------------------------------------------------
# Register pseudo-modules for ``from spectrochempy.<ns> import X`` support
# --------------------------------------------------------------------------------------
from spectrochempy.plugins.namespace import register_namespace_modules

register_namespace_modules()
