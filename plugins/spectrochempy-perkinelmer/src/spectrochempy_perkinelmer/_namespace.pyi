"""Static interface for ``spectrochempy.perkinelmer``."""

from typing import Any

from spectrochempy import NDDataset
from spectrochempy import ScpObjectList

from . import PerkinElmerPlugin as PerkinElmerPlugin

def read_perkinelmer(
    *paths: object, **kwargs: Any
) -> NDDataset | ScpObjectList | None: ...

read = read_perkinelmer
read_sp = read_perkinelmer
