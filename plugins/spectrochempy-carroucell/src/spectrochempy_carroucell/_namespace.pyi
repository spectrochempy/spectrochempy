"""Static interface for ``spectrochempy.carroucell``."""

from typing import Any

from spectrochempy import NDDataset
from spectrochempy import ScpObjectList

from . import CarroucellPlugin as CarroucellPlugin

def read_carroucell(
    directory: object = None, **kwargs: Any
) -> NDDataset | ScpObjectList | None: ...

read = read_carroucell
