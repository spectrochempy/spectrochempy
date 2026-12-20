"""Static interface for ``spectrochempy.tensor``."""

from typing import Any

from . import TensorPlugin as TensorPlugin
from .decompositions.cp import CP as _CP

def CP(**kwargs: Any) -> _CP: ...
