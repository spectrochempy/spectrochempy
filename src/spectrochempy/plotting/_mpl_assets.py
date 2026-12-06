# ======================================================================================
# Copyright © 2014–2026
# Laboratoire Catalyse et Spectrochimie (LCS),
# Université de Caen Normandie
# SPDX-License-Identifier: CECILL-B
# ======================================================================================

"""Remove identifiable copies left by older stylesheet installers."""

import hashlib
from pathlib import Path

from spectrochempy.plotting._legacy_stylesheets import _LEGACY_STYLESHEETS
from spectrochempy.utils._logging import debug_
from spectrochempy.utils._logging import warning_

_OBSOLETE_STYLESHEETS = {
    "mycustom.mplstyle": "9a6c66e8ee4fda8ac86a9e2e6c4fc385c86c39c1cad9be3a85d75e455b67971f",
}


def _remove_obsolete_stylesheets(stylelib, *, system=False):
    known = {name: set(hashes) for name, hashes in _LEGACY_STYLESHEETS.items()}
    for name, digest in _OBSOLETE_STYLESHEETS.items():
        known.setdefault(name, set()).add(digest)
    removed = False
    for name, digests in known.items():
        if system and name == "grayscale.mplstyle":
            continue
        path = stylelib / name
        try:
            if (
                not path.is_symlink()
                and path.is_file()
                and hashlib.sha256(path.read_bytes()).hexdigest() in digests
            ):
                path.unlink()
                debug_("Removed legacy stylesheet %s", path)
                removed = True
        except OSError as exc:
            warning_(f"Failed to remove legacy stylesheet {path}: {exc}")
    return removed


def ensure_mpl_assets_installed():
    """Migrate old copies when writable; plotting itself needs no installation."""
    import matplotlib as mpl

    try:
        removed = _remove_obsolete_stylesheets(Path(mpl.get_configdir()) / "stylelib")
        removed |= _remove_obsolete_stylesheets(
            Path(mpl.get_data_path()) / "stylelib", system=True
        )
        if removed:
            from matplotlib import pyplot as plt

            plt.style.reload_library()
    except Exception as exc:
        warning_(f"Failed to clean up legacy SpectroChemPy stylesheets: {exc}")
