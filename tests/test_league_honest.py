"""Vs. the league: every sentence comes from the numbers, and ranks carry their uncertainty."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from courtside.viz import story as S

ROOT = Path(__file__).resolve().parents[1]


def _cr(change: dict) -> pd.DataFrame:
    return pd.DataFrame({"1st half": [10] * len(change), "2nd half": [10] * len(change),
                         "change (1H to 2H)": list(change.values())}, index=list(change))


def test_rank_band_widens_with_the_swing_and_respects_direction():
    ch = pd.Series(range(-15, 15), index=[f"T{i}" for i in range(30)], dtype=float)
    assert S.rank_band(ch, 0.0, 0.0) == (15, 15)
    lo, hi = S.rank_band(ch, 0.0, 3.0)
    assert lo < 15 < hi
    assert S.rank_band(ch, 0.0, 3.0, higher_better=False) == (S.rank_band(-ch, 0.0, 3.0))


def test_cards_follow_the_numbers_at_the_edges():
    worst30 = S.league_cards(_cr({"Net rating": 25, "Turnover rate": 30, "Defense": 12}))
    assert worst30[0].title == "After halftime vs. the league"
    assert worst30[1].small.startswith("No team falls off more")
    one_below = S.league_cards(_cr({"Net rating": 5, "Turnover rate": 29, "Defense": 1}))
    assert one_below[1].small.startswith("1 team falls off more")
    assert one_below[2].small.startswith("No team holds up better")
    mild = S.league_cards(_cr({"Net rating": 12, "Turnover rate": 9, "Defense": 3}))
    assert mild[1].title.startswith("Weakest after halftime") and mild[1].tone == "info"


def test_cards_give_the_plausible_range():
    cards = S.league_cards(_cr({"Net rating": 25, "Turnover rate": 20, "Defense": 3}),
                           {"Net rating": (19, 28)}, 18)
    assert "Likely between 19th and 28th after 18 games (normal swing)." in cards[0].small
    assert cards[0].viz == ("rank", 25, 30, 19, 28)


def _net(values, mine_at=0):
    df = pd.DataFrame({"value": values}).sort_values("value", ascending=False).reset_index()
    df["rank"] = range(1, len(df) + 1)
    df["is_team"] = df["index"] == mine_at
    return df


def test_lead_starts_with_the_clippers_and_uses_two_standard_errors():
    vals = [-9.7, -25.9, 11.3] + [1.0] * 27
    within = S.league_lead(_net(vals), 18, 8.6)  # swing = 2 x 8.6 = 17.2
    assert within.startswith("The Clippers' net rating changes by −9.7 per 100 possessions after halftime")
    assert "within the normal swing (±17), so it could still be chance" in within
    assert "Across the league, changes run from −25.9 to +11.3" in within and "29 of 30 teams" in within
    beyond = S.league_lead(_net(vals), 82, 2.0)  # swing = 4: the same change is now beyond it
    assert "beyond the normal swing (±4): more than chance" in beyond


def test_season_line_compares_ranges_not_ranks():
    assert "too early to say this is new" in S.season_contrast(25, 16, "2025-26", (20, 29), (6, 27))
    assert "this is new" in S.season_contrast(28, 5, "2025-26", (26, 30), (2, 9))
    assert "isn't new" in S.season_contrast(25, 23, "2025-26")


def test_rank_moves_names_big_moves_or_says_none():
    cr = pd.DataFrame({"1st half": [8, 10], "2nd half": [30, 12], "change": [1, 1]}, index=["Defense", "Pace"])
    assert S.rank_moves(cr) == "Defense fell from 8th before halftime to 30th after."
    flat = pd.DataFrame({"1st half": [8], "2nd half": [9], "change": [1]}, index=["Defense"])
    assert S.rank_moves(flat).startswith("No stat moves")


def test_page_has_no_hand_typed_claim():
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.session_state["_dashboard_page"] = "league"
    at.run()
    html = " ".join(m.value for m in at.markdown)
    assert "Most teams barely change" not in html and "The Clippers' net rating changes by" in html
    assert "How sure:" in " ".join(c.value for c in at.caption)
