"""What now?: every call clears the site's normal swing (2 standard errors) or says it's too early, tiles show the
number their rule uses, ratios never round onto their cutoff, and nothing claims a fact the data doesn't hold."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from courtside.viz import story as S
from courtside.viz import whatnow as W
from courtside.web.views.what_now import collapse_swing, how_sure

ROOT = Path(__file__).resolve().parents[1]


def test_same_rule_as_the_rest_of_the_site():
    assert W.SWING_Z == S.SWING_Z


def test_starting_five_needs_the_gap_to_beat_the_swing_and_flips_with_the_sign():
    few = W.StartingFive(list("ABCDE"), 6, 0, 0, 43, -53.9, 389, -6.9, False, h2_poss=90, rest_h2_poss=800)
    many = W.StartingFive(list("ABCDE"), 6, 0, 0, 430, -20.0, 389, -6.9, False, h2_poss=900, rest_h2_poss=8000)
    up = W.StartingFive(list("ABCDE"), 6, 0, 0, 430, 6.9, 389, -6.9, False, h2_poss=9000, rest_h2_poss=8000)
    assert many.call == "rethink" and up.call == "keep"
    assert few.call in ("rethink", "too early")
    tiny = W.StartingFive(list("ABCDE"), 6, 0, 0, 20, -20.0, 389, -6.9, False, h2_poss=40, rest_h2_poss=800)
    assert tiny.call == "too early"
    card = W.verdicts(tiny, None, [], W.ShootingDrop(pd.DataFrame(), 0, 0, .5, .55, .53, .35), "A B")[0]
    assert card.title == "Starting five: too early to tell" and card.tone == "info"
    assert card.big == "-20 vs -7" and "20 min" in card.small and "normal swing" in card.small


def test_ratio_never_rounds_onto_its_cutoff():
    assert W.times(1.47, 1.5) == "1.47x (just under the 1.5x bar)"
    assert W.times(1.497, 1.5) == "1.49x (just under the 1.5x bar)"
    assert W.times(1.2, 1.5) == "1.2x" and W.times(1.6, 1.5) == "1.6x"


def test_glass_inside_the_swing_is_too_early():
    rows = []
    for season, split, oreb, dreb in (("now", "H1", 27, 73), ("now", "H2", 32, 68), ("then", "H2", 28, 72)):
        rows.append({"season": season, "split": split, "game_id": f"{season}{split}", "opp_oreb": oreb,
                     "dreb": dreb, "opp_pts_2nd_chance": 10})
    gl = W.glass(pd.DataFrame(rows), "now", "then")
    assert gl.too_early and not gl.worse


def test_no_shooting_fix_when_the_team_already_shoots_above_the_league():
    c = W.Candidate("Max Strus", 284, "2026-27 with LAC", 200, .55, .44, 36, 80, .1, 5, ["threes"])
    above = W.ShootingDrop(pd.DataFrame(), 0, 0, .53, .535, .533, .35)
    below = W.ShootingDrop(pd.DataFrame(), 0, 0, .53, .50, .533, .30)
    assert W.fix_shooters([c], above) == []
    assert W.fix_shooters([c], below) == [] or c.fg3_pct - .30 >= 2 * W.rate_se(.44, 36)


def test_collapse_swing_is_wider_than_the_90_percent_range():
    k1 = {"boot_lo": -21.9, "boot_hi": 1.8, "net_change": -9.7}
    lo, hi = collapse_swing(k1)
    assert lo < -21.9 and hi > 1.8
    assert "could still be chance" in how_sure(k1, 18)
    assert "more than chance" in how_sure({"boot_lo": -20.0, "boot_hi": -10.0, "net_change": -15.0}, 82)


def test_page_has_no_hand_typed_claims():
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.session_state["_dashboard_page"] = "whatnow"
    at.run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    for typed in ("last full season", "It's not double teams", "Pair him with a strong rebounder", "is the lever",
                  "courtside all", "90% range"):
        assert typed not in html, typed
    assert "How sure:" in html
