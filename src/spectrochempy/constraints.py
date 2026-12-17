# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Public profile constraints for MCR-ALS."""

from .analysis.constraints import Closure
from .analysis.constraints import ComponentPresence
from .analysis.constraints import Constraint
from .analysis.constraints import FixedValues
from .analysis.constraints import ModelProfile
from .analysis.constraints import Monotonic
from .analysis.constraints import NonNegative
from .analysis.constraints import ReferenceProfile
from .analysis.constraints import Selectivity
from .analysis.constraints import Trilinear
from .analysis.constraints import Unimodal
from .analysis.constraints import ZeroRegion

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
