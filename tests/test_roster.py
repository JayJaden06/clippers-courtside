"""Advice about the next games follows today's roster: nobody traded away is told to shoot, guard or play more."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from courtside.viz import dashboard_data as D

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def test_on_roster_keeps_only_todays_players():
    roster = pd.DataFrame({"player_id": [1, 2], "player_name": ["A", "B"]})
    df = pd.DataFrame({"player_id": [1, 2, 3], "player_name": ["A", "B", "Gone"]})
    assert list(D.on_roster(df, roster)["player_name"]) == ["A", "B"]
    assert len(D.on_roster(df, pd.DataFrame())) == 3  # no roster loaded: nothing is dropped
    assert D.on_roster(None, roster) is None


def test_roster_changes_names_who_left_and_who_just_arrived():
    roster = pd.DataFrame({"player_id": [1, 4], "player_name": ["Stays", "Newcomer"],
                           "how_acquired": ["Signed on 07/01/26", "Traded from DEN on 12/16/26"]})
    box = pd.DataFrame({"season": "2026-27", "team_abbreviation": "LAC", "split": "FULL", "game_id": "g",
                        "player_id": [1, 3], "player_name": ["Stays", "Traded Away"], "minutes": [300, 200]})
    games = pd.DataFrame({"season": "2026-27", "game_date": pd.to_datetime(["2026-10-22", "2026-12-20"])})
    gone, new = D.roster_changes(roster, box, games, "2026-27", "LAC")
    assert gone == ["Traded Away"] and new == ["Newcomer"]


def _real():
    pytest.importorskip("pyarrow")
    if not (PROCESSED / "roster.parquet").exists():
        pytest.skip("no committed roster")
    return pd.read_parquet(PROCESSED / "roster.parquet"), pd.read_parquet(PROCESSED / "player_box.parquet")


def test_game_plan_leans_only_on_the_current_roster():
    from courtside.analysis import gameplan as GP
    roster, box = _real()
    season = sorted(box["season"].unique())[-1]
    t = D.on_roster(GP.player_table(box, season, "LAC"), roster)
    assert set(t["player_id"].astype(int)) <= set(roster["player_id"].astype(int))
    everyone = GP.player_table(box, season, "LAC")
    assert len(t) <= len(everyone)


def test_pages_name_no_traded_player_in_advice():
    testing = pytest.importorskip("streamlit.testing.v1")
    roster, box = _real()
    season = sorted(box["season"].unique())[-1]
    lac = box[(box["season"] == season) & (box["team_abbreviation"] == "LAC")]
    gone = set(lac.loc[~lac["player_id"].astype(int).isin(set(roster["player_id"].astype(int))), "player_name"])
    if not gone:
        pytest.skip("nobody has left the roster this season")
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.session_state["_dashboard_page"] = "whatnow"
    at.run()
    assert not at.exception
    cards = " ".join(m.value for m in at.markdown if 'class="rcards"' in m.value)
    assert not any(name in cards for name in gone)  # "who plays well after halftime" is today's roster


def test_a_value_that_rounds_to_zero_never_reads_minus_zero():
    from courtside.web.theme import signed
    assert signed(-0.04) == "+0.0" and signed(-0.06) == "\u22120.1" and signed(-0.4, 0) == "+0"
