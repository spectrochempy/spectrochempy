# ======================================================================================
# Copyright (©) 2014-2026 Laboratoire Catalyse et Spectrochimie (LCS), Caen, France.
# CeCILL-B FREE SOFTWARE LICENSE AGREEMENT
# See full LICENSE agreement in the root directory.
# ======================================================================================
"""Jupyter notebook utilities for the SpectroChemPy package."""


def _display_warning(heading, category, message, action=None, source=None, line=None):
    """Publish one warning with equivalent rich and plain representations."""
    from html import escape

    from IPython.display import display

    text = f"{heading} — {category}: {message}"
    html = (
        '<div role="note" style="border-left:4px solid #d99016;'
        "padding:.6em 1em;margin:.4em 0;overflow-wrap:anywhere;"
        'background:rgba(217,144,22,.09)">'
        '<div style="font-size:.9em;margin-bottom:.3em">'
        f"<strong>Warning</strong> &nbsp; {escape(heading)}</div>"
        f"<div>{escape(message)}</div>"
    )
    if action:
        text += f"\n{action}"
        html += f'<div style="margin-top:.3em">{escape(action)}</div>'
    if source:
        text += f"\n{source}"
        html += f"<details><summary>{escape(category)} · {escape(source)}</summary>"
        if line:
            text += f"\n{line}"
            html += f"<code>{escape(line)}</code>"
        html += "</details>"
    display({"text/plain": text, "text/html": html + "</div>"}, raw=True)


def setup_jupyter_css():
    """Set up SpectroChemPy custom CSS for Jupyter notebooks."""
    from pathlib import Path

    from IPython.display import HTML
    from IPython.display import display

    try:
        # Get the custom.css location
        css_file = Path(__file__).parent.parent / "data" / "css" / "custom.css"
        if not css_file.exists():
            return

        # Load and display the CSS
        with open(css_file) as f:
            css = f.read()

        display(HTML(f"<style>{css}</style>"))

    except ImportError:
        # Jupyter not installed
        pass
