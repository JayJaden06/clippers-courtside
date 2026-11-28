"""What now? color: orange means worse beyond the normal swing, nothing else; drawings follow their verdict."""

from __future__ import annotations

from pathlib import Path

from courtside.viz import graphics as G
from courtside.viz.graphics import PAGE

SRC = (Path(__file__).resolve().parents[1] / "src" / "courtside" / "web" / "views" / "what_now.py").read_text(
    encoding="utf-8")


def test_drawings_stay_ink_when_the_verdict_is_too_early():
    assert PAGE.bad not in G.missed_shots(.28, .31, .28, alarm=False)
    assert PAGE.bad in G.missed_shots(.28, .36, .28, alarm=True)
    calm = G.size_matchup("Wagler", 78, 175, 79, 210, .51, .49, alarm=False)
    assert PAGE.bad not in calm and PAGE.focus not in calm
    assert PAGE.focus not in G.turnover_strip(5, 3, 10, alarm=False)
    assert PAGE.bad not in G.height_matchup("Garland", 73, 190, 16, 27, 25, 25, alarm=False)


def test_focus_orange_is_gone_from_the_page():
    assert "FOCUS]" not in SRC and "color=FOCUS" not in SRC
