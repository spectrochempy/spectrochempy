# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""
MCR-ALS constraint classes.

This module re-exports the public constraint classes for MCR-ALS. They
describe scientific prior knowledge about the concentration (``"C"``)
or spectral (``"St"``) profiles estimated by :class:`MCRALS
<spectrochempy.analysis.decomposition.mcrals.MCRALS>`.

Pass the constraints to ``MCRALS(constraints=...)`` to apply them during
fitting. For example, to fit non-negative concentrations and spectra::

    import spectrochempy as scp
    from spectrochempy.analysis import constraints

    model = scp.MCRALS(constraints=[
        constraints.NonNegative("C"),
        constraints.NonNegative("St"),
    ])

``ZeroRegion``, ``Selectivity``, ``FixedValues`` and ``ReferenceProfile``
can be constructed, but fitting with them raises ``NotImplementedError``.
"""

from spectrochempy.analysis.decomposition.mcrals_constraints import (  # noqa: F401
    Closure,
)
from spectrochempy.analysis.decomposition.mcrals_constraints import (  # noqa: F401
    ComponentPresence,
)
from spectrochempy.analysis.decomposition.mcrals_constraints import (  # noqa: F401
    Constraint,
)
from spectrochempy.analysis.decomposition.mcrals_constraints import (  # noqa: F401
    FixedValues,
)
from spectrochempy.analysis.decomposition.mcrals_constraints import (  # noqa: F401
    ModelProfile,
)
from spectrochempy.analysis.decomposition.mcrals_constraints import (  # noqa: F401
    Monotonic,
)
from spectrochempy.analysis.decomposition.mcrals_constraints import (  # noqa: F401
    NonNegative,
)
from spectrochempy.analysis.decomposition.mcrals_constraints import (  # noqa: F401
    ReferenceProfile,
)
from spectrochempy.analysis.decomposition.mcrals_constraints import (  # noqa: F401
    Selectivity,
)
from spectrochempy.analysis.decomposition.mcrals_constraints import (  # noqa: F401
    Trilinear,
)
from spectrochempy.analysis.decomposition.mcrals_constraints import (  # noqa: F401
    Unimodal,
)
from spectrochempy.analysis.decomposition.mcrals_constraints import (  # noqa: F401
    ZeroRegion,
)

__all__ = [
    "Closure",
    "ComponentPresence",
    "Constraint",
    "FixedValues",
    "ModelProfile",
    "Monotonic",
    "NonNegative",
    "ReferenceProfile",
    "Selectivity",
    "Trilinear",
    "Unimodal",
    "ZeroRegion",
]
