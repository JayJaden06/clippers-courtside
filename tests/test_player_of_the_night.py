"""Each played game names its best Clipper, says what he did well and how the night compares with his last five."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from courtside.analysis import gamereport as R

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def _box(rows: list[dict]) -> pd.DataFrame:
    base = dict(season="2026-27", team_abbreviation="LAC", player_id=1, player_name="A Guard", starter=True,
                minutes=30.0, fgm=5, fga=12, fg3m=1, fg3a=4, ftm=2, fta=2, oreb=1, dreb=3, ast=3, stl=1, blk=0,
                tov=2, pf=2, pts=13, plus_minus=0)
    return pd.DataFrame([{**base, **r} for r in rows])


def _games(n: int) -> pd.DataFrame:
    return pd.DataFrame({"season": "2026-27", "game_id": [f"g{i}" for i in range(n)],
                         "game_date": pd.date_range("2026-11-01", periods=n, freq="2D")})


def test_first_game_has_nothing_to_compare():
    box = _box([dict(game_id="g0", split="FULL")])
    s = R.player_of_the_night(box, _games(1), "g0")
    assert s.player_name == "A Guard" and s.games_before == 0 and "first game" in s.improved[0]


def test_a_big_night_is_a_season_high_and_up_on_his_last_five():
    rows = [dict(game_id=f"g{i}", split="FULL") for i in range(5)]
    rows.append(dict(game_id="g5", split="FULL", pts=31, fgm=12, fga=18, fg3m=4, fg3a=7, plus_minus=12))
    rows += [dict(game_id="g5", split="H1", pts=11, plus_minus=2), dict(game_id="g5", split="H2", pts=20, plus_minus=10)]
    s = R.player_of_the_night(_box(rows), _games(6), "g5")
    assert any(t.startswith("Season high: 31 points") for t in s.did_well)
    assert any("his best shooting night of the season" in t for t in s.did_well)
    assert any("up from 13.0 a game over his last five" in t for t in s.improved)
    assert s.halves.startswith("Did more after halftime: 11 points")


def test_every_played_game_names_the_top_game_score():
    if not (PROCESSED / "player_box.parquet").exists():
        pytest.skip("no committed data")
    box, games = pd.read_parquet(PROCESSED / "player_box.parquet"), pd.read_parquet(PROCESSED / "games.parquet")
    season = sorted(games["season"].unique())[-1]
    for gid in games.loc[games["season"] == season, "game_id"]:
        s = R.player_of_the_night(box, games, gid)
        lines = R.player_lines(box, gid, "LAC")
        regular = lines[lines["minutes"] >= R.POTN_MIN_MINUTES]
        assert s is not None and s.player_id == int((regular if len(regular) else lines).iloc[0]["player_id"]), gid
        assert s.did_well and s.improved, gid
        assert not any("0 block" in t or "0 steal" in t for t in s.did_well), gid


def test_the_player_of_the_night_played_fifteen_minutes():
    rows = [dict(game_id="g0", split="FULL", minutes=30.0, pts=14),
            dict(game_id="g0", split="FULL", player_id=2, player_name="B Bench", minutes=9.0, pts=16, fgm=7, fga=8)]
    s = R.player_of_the_night(_box(rows), _games(1), "g0")
    assert s.player_name == "A Guard"  # the bench player's hot nine minutes had the higher Game Score


def test_the_card_has_the_same_season_table_as_most_improved():
    rows = [dict(game_id=f"g{i}", split="FULL") for i in range(5)]
    rows.append(dict(game_id="g5", split="FULL", pts=31, fgm=12, fga=18, fg3m=4, fg3a=7, plus_minus=12))
    s = R.player_of_the_night(_box(rows), _games(6), "g5")
    table = {k: (now, was, up) for k, now, was, up in s.rows}
    assert table["Points"] == ("31", "13.0", True) and table["Minutes"] == ("30", "30", False)
    assert s.best == "His best game of the season" and s.season_gs is not None
    first = R.player_of_the_night(_box([dict(game_id="g0", split="FULL")]), _games(1), "g0")
    assert first.season_gs is None and dict((k, was) for k, _, was, _ in first.rows)["Points"] == "\u2014"
