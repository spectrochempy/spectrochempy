"""Static interface for ``spectrochempy.carroucell``."""

from os import PathLike
from typing import Any

from spectrochempy import NDDataset
from spectrochempy import ScpObjectList

from . import CarroucellPlugin as CarroucellPlugin

def read_carroucell(
    directory: str | PathLike[str] | None = None, **kwargs: Any
) -> NDDataset | ScpObjectList | None: ...

read = read_carroucell
