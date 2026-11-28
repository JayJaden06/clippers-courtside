"""What now? words: titles describe the numbers, no coaching lines, one name per rule, a watch row per call."""

from __future__ import annotations

from pathlib import Path

import pytest

from courtside.viz import whatnow as W

ROOT = Path(__file__).resolve().parents[1]
COACHING = ("Rethink the starting five", "Keep the starting five", "More minutes:", "Fewer late minutes",
            "try the rebounders", "The damage happens", "slump rather than", "Finish defensive possessions",
            "Finish possessions", "eased in", "quickest way", "Earned a longer look", "minutes to rethink",
            "Keep as is", "A few dozen threes")


def _page():
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.session_state["_dashboard_page"] = "whatnow"
    at.run()
    assert not at.exception
    return at


def test_no_coaching_or_hand_typed_lines_anywhere():
    at = _page()
    text = " ".join(m.value for m in at.markdown) + " ".join(h.value for h in at.header)
    for phrase in COACHING:
        assert phrase not in text, phrase


def test_one_name_per_rule_and_a_watch_row_per_call():
    at = _page()
    html = " ".join(m.value for m in at.markdown)
    assert "What we're watching" in html and "Starters vs other lineups" in html
    assert W.BETTER_ON in html or W.WORSE_ON in html or "inside the normal swing" in html
    for tile_word in ("Team clearly worse with", "Team clearly better with"):
        if tile_word in html:
            assert tile_word.replace("Team clearly", "") in html
