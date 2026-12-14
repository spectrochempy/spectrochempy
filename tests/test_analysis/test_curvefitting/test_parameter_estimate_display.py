"""Selected fitted estimates keep precise data and contextual names."""

from dataclasses import asdict

import pytest

from spectrochempy.analysis.curvefitting._parameter_snapshot import _ParameterEstimate
from spectrochempy.analysis.curvefitting._parameter_snapshot import _ReadOnlyEstimates
from spectrochempy.core.units import ur


@pytest.mark.parametrize(
    "status,label,error,reason",
    [
        ("available", "Available", 0.0123456789, None),
        ("available_first_order", "local first-order approximation", 0.0, None),
        ("fixed", "Fixed parameter", None, None),
        ("constant_relation", "Constant relation", None, None),
        ("first_order_flat", "Zero first-order sensitivity", None, None),
        ("source_unavailable", "Source covariance unavailable", None, "rank_deficient"),
        ("unsupported_relation", "Unsupported relation", None, None),
        ("<future_status>", "&lt;future status&gt;", None, "<unknown_reason>"),
    ],
)
def test_estimate_mime_is_named_escaped_and_preserves_codes(
    status, label, error, reason
):
    original = _ParameterEstimate(1.234567890123, ur.mV, "free", error, status, reason)
    records = _ReadOnlyEstimates({"<gain>": original, "other": original})
    estimate = records["<gain>"]
    bundle, _ = (
        pytest.importorskip("IPython.core.formatters")
        .DisplayFormatter()
        .format(estimate)
    )
    html = bundle["text/html"]
    assert "&lt;gain&gt;" in html and "<gain>" not in html
    assert "mV" in html and label in html
    assert "Uncertainty availability" in html
    assert "other" in records["other"]._repr_html_()
    assert "<gain>" in bundle["text/plain"]
    assert asdict(estimate) == asdict(original)
    assert estimate.value == 1.234567890123
    assert estimate.stderr == error
    assert estimate.uncertainty_status == status
    assert estimate.source_reason == reason
    assert "_display_name" not in original.__dict__
    assert "Unnamed" in original._repr_html_()
    if error is None:
        assert "—" in html
    if reason == "<unknown_reason>":
        assert "&lt;unknown_reason&gt;" in html and "<unknown_reason>" not in html
