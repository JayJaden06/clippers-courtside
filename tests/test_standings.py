import pandas as pd

from courtside.analysis import standings as T

LAC, LAL, GSW, BOS = 1610612746, 1610612747, 1610612744, 1610612738


def _game(gid, day, home, away, hs, as_, status=3, season="2026-27"):
    abbr = {LAC: "LAC", LAL: "LAL", GSW: "GSW", BOS: "BOS"}
    return {"season": season, "game_id": gid, "status": status, "tipoff_utc": pd.Timestamp(day, tz="UTC"),
            "home_id": home, "home": abbr[home], "away_id": away, "away": abbr[away], "home_score": hs,
            "away_score": as_}


def _schedule():
    return pd.DataFrame([
        _game("0012600001", "2026-10-05", LAC, LAL, 120, 100),  # preseason: doesn't count
        _game("0022600001", "2026-10-21", LAC, LAL, 110, 100),
        _game("0022600002", "2026-10-23", GSW, LAC, 120, 100),
        _game("0022600003", "2026-10-25", LAL, GSW, 99, 101),
        _game("0022600004", "2026-10-27", LAC, GSW, 90, 95),
        _game("0022600005", "2026-10-29", BOS, LAC, 100, 90),  # an East team: counts for the Clippers' record
        _game("0022600006", "2026-11-01", LAL, LAC, 0, 0, status=1),  # not played yet
        _game("0062600001", "2026-12-16", LAC, BOS, 130, 90),  # NBA Cup final: doesn't count
    ])


def test_regular_season_only():
    r = T.results(_schedule(), "2026-27")
    assert len(r) == 10  # five finished regular-season games, two rows each
    lac = r[r["team_id"] == LAC]
    assert lac["won"].tolist() == [True, False, False, False]  # BOS game: the Clippers row lost


def test_table_orders_by_pct_and_counts_games_back():
    t = T.table(_schedule(), "2026-27")
    assert list(t["team"]) == ["GSW", "LAC", "LAL"]  # the West only; BOS is in the East
    gsw, lac = t.iloc[0], t.iloc[1]
    assert (gsw["w"], gsw["l"], gsw["gb"]) == (3, 0, 0.0)
    assert (lac["w"], lac["l"]) == (1, 3) and lac["gb"] == 2.5
    assert lac["streak"] == "L3" and lac["last10"] == "1-3"
    east = T.table(_schedule(), "2026-27", west=False)
    assert list(east["team"]) == ["BOS"]


def test_streak_and_games_back():
    assert T.streak(pd.Series([True, False, False])) == "L2"
    assert T.streak(pd.Series([False, True])) == "W1"
    assert T.streak(pd.Series([], dtype=bool)) == ""
    assert T.games_back(6, 24, 15, 16) == 8.5


def test_place_line_names_the_line_being_chased():
    rows = [{"rank": i + 1, "team_id": 1000 + i, "team": f"T{i}", "w": 20 - i, "l": 10 + i} for i in range(15)]
    t = pd.DataFrame(rows)
    assert "playoff spot" in T.place_line(t, 1000)
    assert "in the play-in, 3 games behind 6th" in T.place_line(t, 1008)  # 11-19 vs 15-15
    assert "4 games behind 10th" in T.place_line(t, 1013)  # 7-23 vs 11-19
    assert T.place_line(t, 999) == ""


def test_record_path_and_longest_runs():
    games = pd.DataFrame({"season": "2026-27", "game_date": pd.date_range("2026-10-21", periods=7),
                          "opponent_abbreviation": "LAL", "is_home": True,
                          "result": ["W", "L", "L", "L", "W", "W", "L"], "team_pts": 100, "opp_pts": 90})
    p = T.record_path(games, "2026-27")
    assert p["over"].tolist() == [1, 0, -1, -2, -1, 0, -1]
    runs = T.longest_runs(p)
    assert (runs[False].length, runs[False].first_game, runs[False].last_game) == (3, 2, 4)
    assert runs[True].length == 2 and runs[True].first_game == 5


def test_remaining_games_and_the_chase():
    left = T.remaining(_schedule(), "2026-27", LAC)
    assert list(left["opp"]) == ["LAL"] and not left["home"].iloc[0]  # the unplayed game, at the Lakers
    rows = [{"rank": i + 1, "team_id": 1000 + i, "w": 20 - i, "l": 10 + i} for i in range(15)]
    t = pd.DataFrame(rows)
    assert T.chase(t, 1013) == 10 and T.chase(t, 1007) == 6 and T.chase(t, 1002) is None


def test_pace_need():
    assert T.pace_need(6, 24, 15 / 31) == (34, 18)  # 40 wins at .484 over 82
    w, l_ = T.pace_need(2, 40, 0.9)  # 74 wins needed, 40 games left: out of reach
    assert w > 82 - 42 and l_ == 0
