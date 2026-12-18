"""Matplotlib log locators with finite tick locations."""

import numpy as np
from matplotlib.ticker import LogLocator


class FiniteLogLocator(LogLocator):
    """Filter ticks outside the finite floating-point range."""

    def tick_values(self, vmin, vmax):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            locations = super().tick_values(vmin, vmax)
        return locations[np.isfinite(locations) & (locations > 0)]


class FiniteMinorLogLocator(FiniteLogLocator):
    """Return no minor ticks if LogLocator's AutoLocator fallback fails."""

    def tick_values(self, vmin, vmax):
        try:
            return super().tick_values(vmin, vmax)
        except (OverflowError, ValueError):
            return np.array([])
