"""Shared, escaped HTML tables for retained scientific values."""

from html import escape

import numpy as np


def _text(value):
    if isinstance(value, np.ma.MaskedArray):
        if value.ndim == 0 and np.ma.is_masked(value):
            return "masked"
        with np.printoptions(precision=8, threshold=12, edgeitems=2):
            return str(value)
    if value is None:
        return "—"
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        if value != 0 and (abs(value) < 1e-4 or abs(value) >= 1e6):
            return np.format_float_scientific(
                value, precision=8, unique=False, trim="-"
            )
        return np.format_float_positional(
            value, precision=8, unique=False, fractional=False, trim="-"
        )
    if isinstance(value, np.ndarray):
        return np.array2string(value, precision=8, threshold=12, edgeitems=2)
    text = str(value)
    return text if len(text) <= 500 else text[:500] + "…"


def _unit_text(unit):
    return "not declared" if unit is None else format(unit, "~") or "dimensionless"


def _table(title, headers, rows):
    def cell(value, tag, role="col"):
        scope = f' scope="{role}"' if tag == "th" else ""
        return (
            f'<{tag}{scope} style="padding:0.25em 0.6em; text-align:left; '
            f'vertical-align:top">{escape(_text(value))}</{tag}>'
        )

    return (
        '<div style="overflow-x:auto"><table style="border-collapse:collapse">'
        f"<caption>{escape(title)}</caption><thead><tr>"
        + "".join(cell(h, "th") for h in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>"
            + "".join(
                cell(v, "th" if i == 0 else "td", "row") for i, v in enumerate(row)
            )
            + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def _details(title, body):
    return f"<details><summary>{escape(title)}</summary>{body}</details>"
