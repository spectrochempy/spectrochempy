# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================

# ruff: noqa

__all__ = [
    "_base",
    "_cross_validation",
    "_validation_display",
    "constraints",
    "correlation_spectroscopy",
    "cross_validation",
    "crossdecomposition",
    "curvefitting",
    "decomposition",
    "evaluation",
    "integration",
    "kinetic",
    "model_selection",
    "peakfinding",
    "pipeline",
    "segmentation",
    "similarity",
]

from . import _base
from . import _cross_validation
from . import _validation_display
from . import constraints
from . import correlation_spectroscopy
from . import cross_validation
from . import crossdecomposition
from . import curvefitting
from . import decomposition
from . import evaluation
from . import integration
from . import kinetic
from . import model_selection
from . import peakfinding
from . import pipeline
from . import segmentation
from . import similarity
