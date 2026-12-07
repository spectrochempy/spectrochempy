# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Two-dimensional correlation spectroscopy."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from spectrochempy.core.dataset.coord import Coord
from spectrochempy.core.dataset.nddataset import NDDataset
from spectrochempy.utils._html import _details
from spectrochempy.utils._html import _table
from spectrochempy.utils._html import _unit_text
from spectrochempy.utils.print import _coordinate_identity

__all__ = ["Correlation2DResult", "correlation_spectroscopy"]


def _map_html(dataset):
    """Render bounded retained values before any full masked-array formatting."""
    if dataset.ndim != 2 or dataset.size <= 100:
        return dataset._repr_html_()
    row_count, column_count = (min(size, 4) for size in dataset.shape)
    coordinates = [
        dataset.coord(dim)
        if dataset.coordset is not None and dim in dataset.coordset.names
        else None
        for dim in dataset.dims
    ]
    coordinates = [
        None if getattr(coord, "_is_same_dim", False) else coord
        for coord in coordinates
    ]
    data, mask = dataset.data, dataset.mask
    rows = [
        (
            _coordinate_identity(coordinates[0], row),
            *[
                "masked"
                if np.ndim(mask) > 0 and mask[row, column]
                else data[row, column]
                for column in range(column_count)
            ],
        )
        for row in range(row_count)
    ]
    return (
        "<p>Leading preview only; inspect the retained map for complete values and coordinates.</p>"
        + _table(
            f"NDDataset preview — first {row_count} × {column_count} of {dataset.shape}; unit: {_unit_text(dataset.units)}",
            (
                f"{dataset.dims[0]} / {dataset.dims[1]}",
                *[
                    _coordinate_identity(coordinates[1], column)
                    for column in range(column_count)
                ],
            ),
            rows,
        )
    )


@dataclass(frozen=True)
class Correlation2DResult:
    """
    Maps returned by :func:`correlation_spectroscopy`.

    Attributes
    ----------
    synchronous : NDDataset
        Synchronous correlation map.
    asynchronous : NDDataset
        Asynchronous Hilbert–Noda correlation map.
    perturbation_dim : str
        Dimension used as the ordered perturbation sequence.
    """

    synchronous: NDDataset
    asynchronous: NDDataset
    perturbation_dim: str

    def _repr_html_(self):
        body = _table(
            "Correlation summary",
            ("Quantity", "Value"),
            [("Perturbation dimension", self.perturbation_dim)],
        )
        maps = (
            ("Synchronous", self.synchronous),
            ("Asynchronous", self.asynchronous),
        )
        body += _table(
            "Retained correlation maps",
            ("Map", "Shape", "Dimensions", "Unit"),
            [
                (name, dataset.shape, tuple(dataset.dims), _unit_text(dataset.units))
                for name, dataset in maps
            ],
        )
        body += "".join(
            _details(name + " map", _map_html(dataset)) for name, dataset in maps
        )
        return (
            '<div class="scp-output"><details open>'
            "<summary>Correlation2DResult</summary>" + body + "</details></div>"
        )


def correlation_spectroscopy(
    dataset: NDDataset,
    perturbation_dim: str = "y",
) -> Correlation2DResult:
    r"""
    Calculate synchronous and asynchronous 2D correlation spectra.

    Spectra are mean-centered along the perturbation dimension. For equally
    spaced perturbation values, the synchronous map is calculated as
    ``A.T @ A / (n - 1)``; the asynchronous map uses the Hilbert–Noda matrix
    ``N[i, j] = 1 / (pi * (j - i))`` for ``i != j`` and
    ``A.T @ N @ A / (n - 1)``. Unevenly spaced perturbation values are
    accepted and handled with weights that account for the actual intervals
    (see Notes). The asynchronous sign follows the input order of the
    perturbation sequence.

    The perturbation coordinate must be real numeric and strictly monotonic.
    It is treated as equally spaced when it is classified as linear by its
    SpectroChemPy ``Coord``. This classification follows the coordinate's
    ``sigdigits`` and ``linearize_below`` settings. A default ``Coord`` uses
    ``linearize_below=0.1`` and may normalize a near-linear source axis before
    this function sees it. Configure ``linearize_below`` when constructing
    the coordinate if source deviations must be taken into account.

    Parameters
    ----------
    dataset : NDDataset
        Two-dimensional spectral data. One dimension represents the ordered
        perturbation sequence; the other represents the spectral coordinate.
    perturbation_dim : str, default: "y"
        Dimension containing the perturbation sequence.

    Returns
    -------
    Correlation2DResult
        Result with ``synchronous`` and ``asynchronous`` NDDataset maps. Both
        maps use the input spectral coordinate on their ``y`` and ``x`` axes,
        and their units are the square of the input signal units.

    Raises
    ------
    TypeError
        If *dataset* is not an NDDataset or its values are not real numeric data.
    ValueError
        If the input is not two-dimensional, has fewer than two perturbation
        points, contains masked or non-finite values, or has a complex
        or non-monotonic perturbation coordinate.

    Notes
    -----
    The discrete Hilbert–Noda matrix assumes equally spaced perturbation
    points. When the perturbation coordinate is not classified as linear, the
    perturbation averages in Noda's integral definitions are evaluated with
    the trapezoidal rule (Noda, 2003). Spectrum ``j`` receives the weight
    ``w[j] = (t[j + 1] - t[j - 1]) / 2``, where the missing neighbours at both
    ends are replaced by ``t[0] - (t[1] - t[0])`` and
    ``t[-1] + (t[-1] - t[-2])``. The spectra are centered on their weighted
    mean ``sum_j w[j] y[j] / sum_j w[j]``, and with ``c = 1 / (t[-1] - t[0])``:

    - synchronous: ``c * sum_j w[j] a[j, nu1] a[j, nu2]``;
    - asynchronous: ``c * sum_j w[j] a[j, nu1] z[j, nu2]``, where
      ``z[j] = sum_{k != j} w[k] a[k] / (pi * (t[k] - t[j]))``.

    For equal spacing these expressions reduce exactly to the discrete
    formulas above.

    The weights use the perturbation values returned by ``Coord.data``. With
    the default ``rounding=True``, these values are rounded according to
    ``sigdigits``; create the coordinate with ``rounding=False`` when small
    irregular steps on a large offset (e.g. epoch times) must be kept.

    References
    ----------
    I. Noda, "Generalized Two-Dimensional Correlation Method Applicable to
    Infrared, Raman, and Other Types of Spectroscopy", Applied Spectroscopy
    47, 1329–1336 (1993), https://doi.org/10.1366/0003702934067694.

    I. Noda, "Two-Dimensional Correlation Analysis of Unevenly Spaced Spectral
    Data", Applied Spectroscopy 57, 1049–1051 (2003),
    https://doi.org/10.1366/000370203322259039.
    """
    if not isinstance(dataset, NDDataset):
        raise TypeError("dataset must be an NDDataset")
    if dataset.ndim != 2:
        raise ValueError("dataset must be two-dimensional")

    if not isinstance(perturbation_dim, str):
        raise TypeError("perturbation_dim must be a dimension name")

    dimensions = list(dataset.dims)
    if perturbation_dim not in dimensions:
        raise ValueError(
            f"perturbation_dim must be one of {tuple(dimensions)!r}, "
            f"got {perturbation_dim!r}"
        )

    perturbation_axis = dimensions.index(perturbation_dim)
    spectral_dim = dimensions[1 - perturbation_axis]
    perturbation_coord = dataset.coord(perturbation_dim)
    if not isinstance(perturbation_coord, Coord):
        raise ValueError("perturbation dimension must have a single Coord")
    if np.iscomplexobj(perturbation_coord.data):
        raise ValueError("perturbation coordinate must be real numeric data")
    try:
        perturbation_values = np.asarray(perturbation_coord.data, dtype=float)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("perturbation coordinate must be numeric") from exc

    if perturbation_values.ndim != 1 or not np.isfinite(perturbation_values).all():
        raise ValueError(
            "perturbation coordinate must be a finite one-dimensional axis"
        )
    if perturbation_values.size < 2:
        raise ValueError("at least two perturbation points are required")

    spacing = np.diff(perturbation_values)
    if not (np.all(spacing > 0.0) or np.all(spacing < 0.0)):
        raise ValueError("perturbation coordinate must be strictly monotonic")
    uniform = spacing.size == 1 or bool(perturbation_coord.linear)

    if np.any(dataset.mask):
        raise ValueError("dataset must not contain masked values")
    if np.iscomplexobj(dataset.data):
        raise TypeError("dataset values must be real numeric data")
    try:
        values = np.asarray(dataset.data, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("dataset values must be numeric") from exc
    if not np.isfinite(values).all():
        raise ValueError("dataset must contain only finite values")

    spectra = np.moveaxis(values, perturbation_axis, 0)
    n_perturbations = spectra.shape[0]

    if uniform:
        dynamic_spectra = spectra - spectra.mean(axis=0, keepdims=True)
        synchronous = dynamic_spectra.T @ dynamic_spectra / (n_perturbations - 1)

        indices = np.arange(n_perturbations)
        index_difference = indices[np.newaxis, :] - indices[:, np.newaxis]
        np.fill_diagonal(index_difference, 1)
        hilbert_noda = 1.0 / (np.pi * index_difference)
        np.fill_diagonal(hilbert_noda, 0.0)
        asynchronous = (dynamic_spectra.T @ hilbert_noda @ dynamic_spectra) / (
            n_perturbations - 1
        )
    else:
        synchronous, asynchronous = _uneven_correlation(spectra, perturbation_values)

    spectral_coord = dataset.coord(spectral_dim)

    def _spectral_coordset():
        if spectral_coord is None:
            return None
        return [deepcopy(spectral_coord), deepcopy(spectral_coord)]

    output_units = None if dataset.units is None else dataset.units**2

    synchronous_dataset = NDDataset(
        synchronous,
        coordset=_spectral_coordset(),
        title="Synchronous 2D-COS",
        units=output_units,
    )
    asynchronous_dataset = NDDataset(
        asynchronous,
        coordset=_spectral_coordset(),
        title="Asynchronous 2D-COS",
        units=output_units,
    )

    return Correlation2DResult(
        synchronous=synchronous_dataset,
        asynchronous=asynchronous_dataset,
        perturbation_dim=perturbation_dim,
    )


def _uneven_correlation(spectra, perturbation_values):
    """
    Compute 2D correlation maps for unevenly spaced perturbation values.

    Implements equations 3, 10 and 14-17 of Noda (2003): the perturbation
    averages are evaluated with the trapezoidal rule. Each spectrum is
    weighted by half the distance between its two neighbours; at both ends,
    the neighbouring interval is used. For equal spacing, the result is
    identical to the discrete Hilbert–Noda formulas.
    """
    t = perturbation_values
    padded = np.concatenate(([2.0 * t[0] - t[1]], t, [2.0 * t[-1] - t[-2]]))
    weights = (padded[2:] - padded[:-2]) / 2.0
    total_weight = weights.sum()

    mean_spectrum = weights @ spectra / total_weight
    dynamic_spectra = spectra - mean_spectrum
    weighted_spectra = dynamic_spectra * weights[:, np.newaxis]
    scale = 1.0 / (t[-1] - t[0])

    synchronous = scale * (weighted_spectra.T @ dynamic_spectra)

    perturbation_difference = t[np.newaxis, :] - t[:, np.newaxis]
    np.fill_diagonal(perturbation_difference, 1.0)
    hilbert_noda = weights[np.newaxis, :] / (np.pi * perturbation_difference)
    np.fill_diagonal(hilbert_noda, 0.0)
    asynchronous = scale * (weighted_spectra.T @ hilbert_noda @ dynamic_spectra)

    return synchronous, asynchronous
