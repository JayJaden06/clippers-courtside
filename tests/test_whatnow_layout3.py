"""What now? layout: minutes values live in the row labels, More evidence has one level of panels, captions wrap."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "src" / "courtside" / "web" / "views" / "what_now.py").read_text(encoding="utf-8")
CSS = (ROOT / "src" / "courtside" / "web" / "style.css").read_text(encoding="utf-8")


def test_minutes_values_are_in_the_labels_not_on_the_whiskers():
    chart = SRC.split("the bar is the on/off number", 1)[1].split("legend_only", 1)[0]
    assert 'textposition="outside"' not in chart
    assert "signed(v, 0)" in SRC.split("labels = [", 1)[1].split("]", 1)[0]


def test_more_evidence_has_no_panels_inside_panels_and_captions_wrap():
    more = SRC.split('with st.expander("Open chemistry and shooting"', 1)[1].split("What to watch next", 1)[0]
    assert 'st.expander("Details")' not in more
    assert '[data-testid="stCaptionContainer"] p {text-wrap: pretty}' in CSS
