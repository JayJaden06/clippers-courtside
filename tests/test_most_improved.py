"""Most improved of the night: a player whose season had been quiet, who clearly beat it in this game."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from courtside.analysis import gamereport as R

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

# (player_id, name, points in an ordinary game): two stars, two role players and two quiet bench players
PLAYERS = [(1, "A Star", 26), (2, "B Star", 22), (3, "C Role", 12), (4, "D Role", 10), (5, "E Quiet", 4),
           (6, "F Quiet", 5)]


def _line(gid: str, pid: int, name: str, pts: int) -> dict:
    fga = max(pts // 2 + 2, 3)
    return dict(season="2026-27", team_abbreviation="LAC", split="FULL", game_id=gid, player_id=pid,
                player_name=name, starter=pid <= 3, minutes=20.0, fgm=pts // 2 - pts // 8, fga=fga, fg3m=0, fg3a=0,
                ftm=pts - 2 * (pts // 2 - pts // 8), fta=pts - 2 * (pts // 2 - pts // 8), oreb=1, dreb=2, ast=2,
                stl=0, blk=0, tov=1, pf=2, pts=pts, plus_minus=0)


def _season(n: int, tonight: dict[int, dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``n`` ordinary games with a small wobble, then game ``g{n}`` where ``tonight`` overrides lines by player."""
    rows = [_line(f"g{i}", pid, name, pts + (i % 3) - 1) for i in range(n) for pid, name, pts in PLAYERS]
    for pid, name, pts in PLAYERS:
        rows.append({**_line(f"g{n}", pid, name, pts), **tonight.get(pid, {})})
    games = pd.DataFrame({"season": "2026-27", "game_id": [f"g{i}" for i in range(n + 1)],
                          "game_date": pd.date_range("2026-11-01", periods=n + 1, freq="2D")})
    return pd.DataFrame(rows), games


def test_a_quiet_player_with_a_big_night_is_the_pick():
    box, games = _season(8, {5: dict(pts=18, fgm=7, fga=10, ftm=4, fta=4, dreb=6, minutes=28.0)})
    m = R.most_improved(box, games, "g8")
    assert m is not None and m.player_name == "E Quiet"
    assert m.best == "His best game of the season" and m.games_before == 8
    assert m.rank >= 4 and m.rotation == 6
    stats = {k: (now, up) for k, now, _, up in m.rows}
    assert stats["Points"] == ("18", True) and stats["Turnovers"][1] is False


def test_a_star_beating_his_average_is_not_most_improved():
    box, games = _season(8, {1: dict(pts=40, fgm=15, fga=20, ftm=10, fta=10)})
    assert R.most_improved(box, games, "g8") is None


def test_the_player_of_the_night_is_skipped_and_early_season_has_no_pick():
    box, games = _season(8, {5: dict(pts=18, fgm=7, fga=10, ftm=4, fta=4, minutes=28.0)})
    assert R.most_improved(box, games, "g8", skip=5) is None
    early, early_games = _season(3, {5: dict(pts=18, fgm=7, fga=10, ftm=4, fta=4, minutes=28.0)})
    assert R.most_improved(early, early_games, "g3") is None


def test_on_the_committed_data():
    if not (PROCESSED / "player_box.parquet").exists():
        pytest.skip("no committed data")
    box, games = pd.read_parquet(PROCESSED / "player_box.parquet"), pd.read_parquet(PROCESSED / "games.parquet")
    season = sorted(games["season"].unique())[-1]
    for gid in games.loc[games["season"] == season, "game_id"]:
        potn = R.player_of_the_night(box, games, gid)
        m = R.most_improved(box, games, gid, skip=potn.player_id)
        if m is None:
            continue
        assert m.player_id != potn.player_id, gid
        assert m.rank > m.rotation / 2, gid  # his season was in the bottom half
        assert m.line.game_score - m.season_gs >= R.MIP_MIN_JUMP, gid
