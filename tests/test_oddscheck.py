import pandas as pd

from courtside.analysis import oddscheck as O
from courtside.analysis import preview as P

LAC, LAL, GSW = 1610612746, 1610612747, 1610612744


def _game(gid, day, home, away, hs, as_, status=3):
    abbr = {LAC: "LAC", LAL: "LAL", GSW: "GSW"}
    return {"season": "2026-27", "game_id": gid, "status": status, "tipoff_utc": pd.Timestamp(day, tz="UTC"),
            "home_id": home, "home": abbr[home], "away_id": away, "away": abbr[away], "home_score": hs,
            "away_score": as_, "neutral": False}


def test_rebuild_uses_only_earlier_results():
    sched = pd.DataFrame([
        _game("0022600001", "2026-10-22 02:00", LAL, GSW, 130, 100),  # LAL +30 the night before
        _game("0022600002", "2026-10-23 03:00", LAC, LAL, 100, 110),  # LAC hosts LAL: LAL's +30 counts
        _game("0022600003", "2026-10-25 03:00", LAC, GSW, 120, 90),
    ])
    r = O.rebuild(sched, pd.DataFrame(columns=["season", "team_id", "team_name", "gp", "pts", "poss", "opp_pts"]),
                  "2026-27", "2025-26", LAC)
    assert list(r["opp"]) == ["LAL", "GSW"]
    first = r.iloc[0]  # LAC 0 games (strength 0), LAL one game at +30 with a 10-game prior of 0: 30/11
    assert abs(first["margin"] - (0 - 30 / 11 + P.HOME_POINTS)) < 1e-9
    assert not first["won"] and r.iloc[1]["won"]
    second = r.iloc[1]  # LAC -10 over 1 game; GSW -30 over 1 game; the game itself not counted
    assert abs(second["margin"] - (-10 / 11 - (-30 / 11) + P.HOME_POINTS)) < 1e-9


def test_grade_counts_picks_baseline_and_calibration():
    df = pd.DataFrame({"chance": [0.8, 0.3, 0.2, 0.6, 0.5], "won": [True, False, True, False, False]})
    g = O.grade(df)
    assert g.games == 5 and g.right == 2  # 0.8 won, 0.3 lost; 0.5 is no pick
    assert g.baseline_side == "lose" and g.baseline_right == 3
    assert abs(g.brier - ((0.2**2 + 0.3**2 + 0.8**2 + 0.6**2 + 0.5**2) / 5)) < 1e-9
    assert set(g.calibration["bucket"]) == {"Under 35%", "50-65%", "65% and up"}
    assert O.grade(pd.DataFrame(columns=["chance", "won"])) is None


class _PV:
    def __init__(self, chance):
        self.opponent, self.home, self.chance, self.margin, self.injury_edge = "PHI", True, chance, 0.0, 0.0


def test_log_changes_only_when_odds_do():
    up = pd.DataFrame({"game_id": ["0022600456"], "tipoff_utc": [pd.Timestamp("2026-12-28 02:00", tz="UTC")]})
    t0, t1 = pd.Timestamp("2026-12-27 15:00", tz="UTC"), pd.Timestamp("2026-12-27 18:00", tz="UTC")
    log = O.update_log(pd.DataFrame(), up, [_PV(0.4779)], t0)
    same = O.update_log(log, up, [_PV(0.47791)], t1)
    assert same["logged_at"].iloc[0] == t0  # a quiet refresh leaves the row (and the file) alone
    moved = O.update_log(log, up, [_PV(0.52)], t1)
    assert moved["chance"].iloc[0] == 0.52 and moved["logged_at"].iloc[0] == t1
    played = O.update_log(moved, up.iloc[0:0], [], t1)  # once played it's no longer upcoming: kept as it was
    assert played["chance"].iloc[0] == 0.52


def test_saved_odds_join_results():
    log = pd.DataFrame({"game_id": ["0022600456", "0022600464"], "opponent": ["PHI", "IND"], "home": [True, False],
                        "chance": [0.48, 0.30]})
    games = pd.DataFrame({"game_id": ["0022600456"], "game_date": [pd.Timestamp("2026-12-27")], "result": ["W"]})
    s = O.saved(log, games)
    assert list(s["opp"]) == ["PHI"] and s["won"].iloc[0]
