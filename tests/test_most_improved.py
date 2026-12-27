"""Most improved of the night: whoever beat his own season the most, never one of the team's leading players."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from courtside.analysis import gamereport as R

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"

# (player_id, name, points in an ordinary game): three leaders, a role player and two bench players
PLAYERS = [(1, "A Star", 26), (2, "B Star", 22), (3, "C Star", 18), (4, "D Role", 10), (5, "E Quiet", 4),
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
    assert m.stars == ["A Star", "B Star", "C Star"]
    stats = {k: (now, up) for k, now, _, up in m.rows}
    assert stats["Points"] == ("18", True) and stats["Turnovers"][1] is False


def test_a_leader_is_never_the_pick_however_big_his_night():
    box, games = _season(8, {1: dict(pts=45, fgm=17, fga=22, ftm=11, fta=11), 6: dict(pts=7, fgm=3, ftm=1, fta=1)})
    m = R.most_improved(box, games, "g8")
    assert m is not None and m.player_name == "F Quiet"


def test_no_minutes_bar_and_someone_is_always_picked():
    box, games = _season(8, {6: dict(pts=9, fgm=4, fga=5, ftm=1, fta=1, minutes=6.0)})
    assert R.most_improved(box, games, "g8").player_name == "F Quiet"  # six minutes still counts
    quiet, quiet_games = _season(8, {})
    m = R.most_improved(quiet, quiet_games, "g8")  # an ordinary night for all: still a pick, honestly worded
    assert m is not None and m.player_name not in m.stars


def test_the_player_of_the_night_is_skipped_and_opening_night_has_no_pick():
    box, games = _season(8, {5: dict(pts=18, fgm=7, fga=10, ftm=4, fta=4, minutes=28.0)})
    assert R.most_improved(box, games, "g8", skip=5).player_name != "E Quiet"
    opener, opener_games = _season(0, {})
    assert R.most_improved(opener, opener_games, "g0") is None


def test_on_the_committed_data():
    if not (PROCESSED / "player_box.parquet").exists():
        pytest.skip("no committed data")
    box, games = pd.read_parquet(PROCESSED / "player_box.parquet"), pd.read_parquet(PROCESSED / "games.parquet")
    season = sorted(games["season"].unique())[-1]
    ids = list(games.loc[games["season"] == season].sort_values("game_date")["game_id"])
    for gid in ids[1:]:  # opening night has nothing to compare with
        potn = R.player_of_the_night(box, games, gid)
        m = R.most_improved(box, games, gid, skip=potn.player_id)
        assert m is not None, gid
        assert m.player_id != potn.player_id and m.player_name not in m.stars, gid
        assert len(m.stars) == R.MIP_STARS, gid
