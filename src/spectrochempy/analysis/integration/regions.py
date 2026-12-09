"""Ordered collections of physical region integrals with notebook display."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from dataclasses import field
from decimal import ROUND_HALF_EVEN
from decimal import Decimal
from decimal import localcontext
from types import SimpleNamespace

from spectrochempy.analysis.integration.region import _magnitude
from spectrochempy.analysis.integration.region import integrate_region
from spectrochempy.analysis.peakfinding.peakfinding import _peak_display_value
from spectrochempy.analysis.peakfinding.peakfinding import _peak_table_html
from spectrochempy.analysis.peakfinding.peakfinding import _peak_table_text
from spectrochempy.core.dataset.coordset import CoordSet
from spectrochempy.core.dataset.nddataset import _history_entry
from spectrochempy.core.units import Quantity

__all__ = ["RegionIntegrationResults", "integrate_regions"]
__dataset_methods__ = ["integrate_regions"]

_STATUS_LABELS = {
    "available": "Available",
    "not_requested": "Not requested",
    "incomplete_support": "Missing or invalid data",
    "numeric_range": "Outside numerical range",
    "insufficient_background": "Too few valid background samples",
}


def _with_unit(value, unit):
    return Quantity(value, unit) if value is not None and unit is not None else value


def _format_integral(value, uncertainty):
    if value is None or uncertainty is None or uncertainty == 0:
        text = _peak_display_value(value)
        return f"{text} ± 0" if value is not None and uncertainty == 0 else text
    value, uncertainty = Decimal(str(value)), Decimal(str(uncertainty))
    exponent = uncertainty.adjusted() - 1
    with localcontext() as context:
        context.rounding = ROUND_HALF_EVEN
        context.prec = max(28, value.adjusted() - exponent + 3)
        uncertainty = uncertainty.quantize(Decimal(1).scaleb(exponent))
        exponent = uncertainty.adjusted() - 1
        quantum = Decimal(1).scaleb(exponent)
        uncertainty = uncertainty.quantize(quantum)
        value = value.quantize(quantum)
        if exponent > 0 or exponent < -6:
            scale = (
                max(value.adjusted(), uncertainty.adjusted())
                if value
                else uncertainty.adjusted()
            )
            value = value.scaleb(-scale)
            uncertainty = uncertainty.scaleb(-scale)
            return f"({value:f} ± {uncertainty:f}) × 10^{scale}"
        return f"{value:f} ± {uncertainty:f}"


@dataclass(frozen=True, repr=False)
class RegionIntegrationResults:
    """
    Ordered region integrals with a native mixed-unit notebook table.

    Iterate or index this collection to access unchanged
    :class:`RegionIntegrationResult` objects. :attr:`rows` and :meth:`to_dict`
    return detached dictionaries containing region metadata and quantities.
    Individual entries of :attr:`rows` also support rich notebook display.
    Use :meth:`head` for a rich view of the first regions or :meth:`select`
    to choose regions by name.
    Display previews show at most ten regions. Positive uncertainties use two
    significant digits; integrals are rounded to the same decimal place.
    Other floating-point values use six significant digits. Zero uncertainty
    is shown as zero, with the integral using six significant digits.
    Python access preserves full precision. Display headings and statuses use
    readable labels; exported dictionaries retain their Python field names
    and status codes. The table shows region names; identifiers remain in Python
    rows. Bounds are displayed as one interval column per dimension.
    Validity and reason columns appear when any integral is unavailable.
    Each integral and its available uncertainty share one column, displayed as
    value ± uncertainty. The availability column appears only when a requested
    uncertainty cannot be computed.
    No Pandas dependency is required.

    Numerical validity describes the integration support, not scientific
    validity as an individual resonance area. Peak isolation is not assessed.
    """

    results: tuple
    _metadata: tuple = field(repr=False)
    _history: tuple = field(default=(), repr=False, compare=False)

    def __len__(self):
        return len(self.results)

    def __iter__(self):
        return iter(self.results)

    def __getitem__(self, index):
        return self.results[index]

    def head(self, n):
        """
        Return the first *n* regions as a new rich result collection.

        Parameters
        ----------
        n : int
            Number of regions to keep, following Python slicing semantics.

        Returns
        -------
        RegionIntegrationResults
            Selected regions with their original values, metadata and
            integration provenance. The source collection is unchanged.
        """
        return RegionIntegrationResults(
            self.results[:n],
            deepcopy(self._metadata[:n]),
            tuple(self.history_entries),
        )

    def select(self, label):
        """
        Return regions matching a name as a rich result collection.

        Parameters
        ----------
        label : str
            Exact region name to select. Repeated names retain every matching
            region in input order.

        Returns
        -------
        RegionIntegrationResults
            Matching regions with their original data and integration provenance.
            The source collection is unchanged.

        Raises
        ------
        KeyError
            No region has the requested name.
        TypeError
            The requested name is not a string.
        """
        if not isinstance(label, str):
            raise TypeError("label must be a string")
        indices = tuple(
            index for index, row in enumerate(self._metadata) if row["label"] == label
        )
        if not indices:
            raise KeyError(f"No region named {label!r}")
        return RegionIntegrationResults(
            tuple(self.results[index] for index in indices),
            deepcopy(tuple(self._metadata[index] for index in indices)),
            tuple(self.history_entries),
        )

    @property
    def rows(self):
        """
        Return detached dictionaries with unit-bearing data and notebook display.

        Each row supports normal dictionary access and a rich HTML table when
        displayed directly in a notebook. Use :meth:`to_dict` for plain dicts.
        """
        return [_RegionIntegrationRow(row) for row in self.to_dict()]

    @property
    def history_entries(self):
        """Return detached source history and collection provenance."""
        return deepcopy(list(self._history))

    def to_dict(self):
        """
        Return a list of detached Python dictionaries, retaining quantities.

        ``value`` and ``uncertainty`` use the integral unit; ``bounds`` and
        optional ``peak_position`` are mappings by native dimension. Each
        ``region_id`` is stable in input order. Individual results retain
        their original numerical fields and complete integration history.
        """
        rows = []
        for metadata, result in zip(self._metadata, self.results, strict=True):
            rows.append(
                {
                    **deepcopy(metadata),
                    "value": _with_unit(result.value, result.unit),
                    "unit": result.unit,
                    "uncertainty": _with_unit(result.uncertainty, result.unit),
                    "valid": result.valid,
                    "reason": result.reason,
                    "uncertainty_status": result.uncertainty_status,
                    "method": result.method,
                }
            )
        return rows

    @staticmethod
    def _display_table(rows):
        dims = tuple(rows[0]["bounds"]) if rows else ()
        positions = any(row["peak_position"] is not None for row in rows)
        names = {
            "label": "Region",
            "value": "Area" if len(dims) <= 1 else "Signed volume",
            "valid": "Numerically valid",
            "reason": "Unavailable reason",
            "uncertainty_status": "Uncertainty availability",
        }
        if rows and rows[0]["unit"] is not None:
            names["value"] += f" ({rows[0]['unit']:~P})"
        columns = [names["label"]]
        bounds_names = {}
        position_names = {}
        for dim in dims:
            name = "Bounds" if len(dims) == 1 else f"{dim} bounds"
            unit = getattr(rows[0]["bounds"][dim][0], "units", None)
            if unit is not None:
                name += f" ({unit:~P})"
            bounds_names[dim] = name
            columns.append(name)
            if positions:
                position_names[dim] = (
                    "Peak position" if len(dims) == 1 else f"{dim} peak position"
                )
                columns.append(position_names[dim])
        columns.extend(list(names.values())[1:])
        if all(row["valid"] for row in rows):
            columns.remove(names["valid"])
            columns.remove(names["reason"])
        if all(
            row["uncertainty_status"] in {"not_requested", "available"} for row in rows
        ):
            columns.remove(names["uncertainty_status"])
        display_rows = []
        for row in rows:
            display = {name: row[key] for key, name in names.items()}
            display[names["value"]] = _format_integral(
                getattr(row["value"], "magnitude", row["value"]),
                getattr(row["uncertainty"], "magnitude", row["uncertainty"]),
            )
            display[names["valid"]] = "Yes" if row["valid"] else "No"
            for key in ("reason", "uncertainty_status"):
                display[names[key]] = _STATUS_LABELS.get(row[key], row[key])
            for dim in dims:
                low, high = (
                    _peak_display_value(getattr(value, "magnitude", value))
                    for value in row["bounds"][dim]
                )
                display[bounds_names[dim]] = f"[{low}, {high}]"
                if positions:
                    display[position_names[dim]] = (row["peak_position"] or {}).get(dim)
            display_rows.append(display)
        return SimpleNamespace(columns=columns, to_dict=lambda: display_rows)

    def _summary(self):
        noun = "region" if len(self) == 1 else "regions"
        return f"Integration results — {len(self)} {noun}"

    def __repr__(self):
        return _peak_table_text(
            self._display_table(self.to_dict()), self._summary(), item_name="regions"
        )

    def _repr_html_(self):
        return _peak_table_html(
            self._display_table(self.to_dict()), self._summary(), item_name="regions"
        )


class _RegionIntegrationRow(dict):
    """A detached result dictionary with native notebook display."""

    def _repr_html_(self):
        return _peak_table_html(
            RegionIntegrationResults._display_table([self]),
            "Integration results — 1 region",
            item_name="regions",
        )


def integrate_regions(dataset, regions, *, noise_std=None, noise_bounds=None):
    """
    Integrate named physical regions and display a native notebook table.

    Parameters
    ----------
    dataset : NDDataset
        Real spectrum accepted by :func:`integrate_region`.
    regions : iterable of mappings
        Each entry requires ``bounds`` in the format of :func:`integrate_region`.
        Optional ``label`` is a string (default: ``Region 1``, ``Region 2``,
        etc., in input order); ``region_id`` is a unique string or integer
        (default: one-based input position). Optional ``peak_position``
        is a scalar for 1D, or a mapping of all native dimensions for ND.
        Numbers use coordinate units; compatible Pint quantities are converted.
        Positions are supplied annotations, not detected or refined peaks.
    noise_std : float or Quantity, optional
        Common per-sample standard deviation, forwarded to each integral.
    noise_bounds : mapping, optional
        Common background box, disjoint from each region's interpolation
        support. Mutually exclusive with noise_std.

    Returns
    -------
    RegionIntegrationResults
        Ordered individual results and detached unit-bearing table rows.
        Masked or non-finite integration support retains a row with
        ``valid=False``, ``value=None`` and an explicit ``reason``.

    Raises
    ------
    ValueError
        Malformed entries, bounds, coordinates or noise parameters. These
        errors are not converted into unavailable numerical results.

    Notes
    -----
    Every calculation delegates to :func:`integrate_region`, preserving its
    signed area, interpolation, masks, ND box semantics and uncertainty model.
    Overlapping windows are allowed and may count signal more than once.
    No baseline correction, detection, normalization or source mutation occurs.
    A numerically valid integral need not be a reliable individual resonance
    area: overlap, baseline, phase and window choice require scientific judgment.
    Empty input returns an empty collection without evaluating the dataset.

    Examples
    --------
    >>> import spectrochempy as scp
    >>> spectrum = scp.NDDataset([0, 1, 3], coordset=[scp.Coord([0, 1, 3])])
    >>> results = spectrum.integrate_regions([
    ...     {"label": "First", "bounds": {"x": (0, 1)}},
    ...     {"label": "Second", "bounds": {"x": (1, 3)}},
    ... ])
    >>> [result.value for result in results]
    [0.5, 4.0]
    """
    if noise_std is not None and noise_bounds is not None:
        raise ValueError("Specify at most one of noise_std and noise_bounds")
    if isinstance(regions, (str, bytes, Mapping)):
        raise ValueError("regions must be an iterable of region mappings")
    try:
        regions = tuple(regions)
    except TypeError as exc:
        raise ValueError("regions must be an iterable of region mappings") from exc

    results, metadata, records, identifiers = [], [], [], set()
    for index, region in enumerate(regions, start=1):
        if (
            not isinstance(region, Mapping)
            or "bounds" not in region
            or set(region) - {"bounds", "label", "region_id", "peak_position"}
        ):
            raise ValueError(
                f"Region {index} requires bounds and supported metadata keys"
            )
        identifier = region.get("region_id", index)
        if (
            isinstance(identifier, bool)
            or not isinstance(identifier, (str, int))
            or identifier in identifiers
        ):
            raise ValueError("region_id must be a unique string or integer")
        identifiers.add(identifier)
        label = region.get("label", f"Region {index}")
        if not isinstance(label, str):
            raise ValueError("Region label must be a string")
        result = integrate_region(
            dataset, region["bounds"], noise_std=noise_std, noise_bounds=noise_bounds
        )
        parameters = result.history_entries[-1]["parameters"]
        bounds_record = parameters["bounds"]
        bounds = {
            dim: tuple(
                _with_unit(
                    _magnitude(value, record["unit"], "bounds")[0], record["unit"]
                )
                for value in region["bounds"][dim]
            )
            for dim, record in bounds_record.items()
        }
        position = region.get("peak_position")
        position_record = None
        if position is not None:
            if dataset.ndim == 1 and not isinstance(position, Mapping):
                position = {dataset.dims[0]: position}
            if not isinstance(position, Mapping) or set(position) != set(dataset.dims):
                raise ValueError(
                    "peak_position must specify exactly the native dimensions"
                )
            converted, position_record = {}, {}
            for dim, value in position.items():
                coord = getattr(dataset, dim)
                if isinstance(coord, CoordSet):
                    coord = coord.default
                magnitude, requested = _magnitude(value, coord.units, "peak_position")
                converted[dim] = _with_unit(magnitude, coord.units)
                position_record[dim] = requested
            position = converted
        metadata.append(
            {
                "region_id": identifier,
                "label": label,
                "bounds": bounds,
                "peak_position": position,
            }
        )
        results.append(result)
        records.append(
            {
                "region_id": identifier,
                "label": label,
                **parameters,
                "peak_position": position_record,
            }
        )
    entry = _history_entry(
        operation="integrate_regions",
        parameters={"regions": records},
        message="Integrated physical regions",
    )
    return RegionIntegrationResults(
        tuple(results), tuple(metadata), (*dataset.history_entries, entry)
    )
