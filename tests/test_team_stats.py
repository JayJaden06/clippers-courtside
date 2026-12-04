"""Blown leads and What now? stick to team numbers: targets, the normal swing, and no player singled out."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from courtside.viz import halftime as H
from courtside.viz import whatnow as W

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"


def _halves(n: int = 12, h2_opp_fgm: int = 18) -> pd.DataFrame:
    """A season of identical games: opponents make 15 of 40 before halftime and ``h2_opp_fgm`` of 40 after."""
    base = dict(season="2026-27", pts=50, opp_pts=50, fgm=18, fga=40, fg3m=5, fg3a=14, ftm=8, fta=10, oreb=5, dreb=15,
                opp_fgm=15, opp_fga=40, opp_fg3m=4, opp_fg3a=12, opp_ftm=6, opp_fta=8, opp_oreb=5, opp_dreb=15,
                tov=6, tov_team=0, tov_live=3, possessions=50, opp_pts_off_tov=6, opp_pts_off_live_tov=4,
                opp_pts_off_dead_tov=2, pts_2nd_chance=6, opp_pts_2nd_chance=6, opp_pts_paint=20,
                opp_pts_fast_break=6)
    rows = []
    rng = np.random.default_rng(1)
    for g in range(n):
        for split in ("H1", "H2"):
            r = dict(base, game_id=f"g{g}", split=split)
            if split == "H2":
                r["opp_fgm"] = h2_opp_fgm + int(rng.integers(-1, 2))
            rows.append(r)
    return pd.DataFrame(rows)


def test_target_is_the_first_half_moved_by_the_league_shift():
    gh = _halves()
    ranks = pd.DataFrame([{"season": "2026-27", "metric": "opp_efg_pct", "split": "change", "league_mean": -0.01},
                          {"season": "2026-27", "metric": "opp_oreb_pct", "split": "change", "league_mean": 0.02}])
    s = H.stat(gh, "2026-27", "opp_efg", ranks)
    assert s.target == pytest.approx(s.h1 - 0.01)
    d = H.stat(gh, "2026-27", "dreb", ranks)  # defensive boards are the complement of the league's metric
    assert d.target == pytest.approx(d.h1 - 0.02)


def test_a_big_steady_gap_is_beyond_the_swing_and_a_tiny_one_is_not():
    big = H.stat(_halves(h2_opp_fgm=22), "2026-27", "opp_efg")
    assert big.gap > 0 and big.status == W.BEYOND and big.better is False
    small = H.stat(_halves(n=4, h2_opp_fgm=16), "2026-27", "opp_efg")
    assert small.status in (W.TOO_EARLY, W.BEYOND)
    same = H.stat(_halves(h2_opp_fgm=15), "2026-27", "opp_efg")
    assert same.status in (W.NO_GAP, W.TOO_EARLY) and abs(same.gap) < 0.02


def test_areas_are_sorted_by_worth_and_each_says_what_has_to_happen():
    a = H.areas(_halves(h2_opp_fgm=22), "2026-27")
    assert [x.worth for x in a] == sorted((x.worth for x in a), reverse=True)
    assert a[0].key == "defense" and a[0].fixable and a[0].worth > 0
    assert {x.key for x in a} == {"defense", "turnovers", "dreb", "oreb", "shooting", "fouls"}
    assert all(x.need for x in a)


def test_formats_use_a_real_minus_sign():
    assert H.fmt("margin", -3.4) == "−3.4"
    assert H.fmt("opp_efg", 0.587) == "59%"
    assert H.fmt_change("efg", -0.04) == "−4 pts"


@pytest.mark.skipif(not (PROCESSED / "game_halves.parquet").exists(), reason="needs the processed data")
def test_real_data_turnover_kinds_and_quarters_add_up():
    gh = pd.read_parquet(PROCESSED / "game_halves.parquet")
    ev = pd.read_parquet(PROCESSED / "turnover_events.parquet")
    season = str(gh["season"].max())
    n = int(gh[(gh["season"] == season) & (gh["split"].astype(str) == "H1")]["game_id"].nunique())
    kinds = H.turnover_kinds(ev, season, n)
    rate = H.stat(gh, season, "tov100")
    g2 = gh[(gh["season"] == season) & (gh["split"].astype(str) == "H2")]
    assert kinds["h2"].sum() * n == pytest.approx((g2["tov"] + g2["tov_team"]).sum(), abs=3)
    assert rate.h2 > 0
    q = H.quarters(gh, season)
    if len(q):
        assert list(q.index) == H.QUARTERS


def test_playing_well_shows_only_players_the_team_is_better_with():
    rot = pd.DataFrame({"player_name": ["A", "B", "C"], "h2_min_on": [80, 90, 10], "h2_on_off": [12.0, -9.0, 30.0],
                        "h2_swing": [10.0, 10.0, 40.0], "h2_mpg": [10, 12, 2]})
    w = H.playing_well(rot)
    assert list(w["player_name"]) == ["A"] and bool(w["sure"].iloc[0])


def _page(name: str):
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.session_state["_dashboard_page"] = name
    at.run()
    assert not at.exception, at.exception[0].value if at.exception else None
    return at


def test_neither_page_singles_out_a_player():
    import json
    focus = json.loads((ROOT / "reports" / "analysis.json").read_text(encoding="utf-8"))["meta"]["focus_player"]
    last = focus.split()[-1]
    for name in ("answer", "whatnow"):
        at = _page(name)
        text = " ".join(m.value for m in at.markdown) + " ".join(s.value for s in at.subheader)
        assert f"Is it {last}" not in text and f"{last}'s turnovers" not in text, name
        assert "his turnovers" not in text.lower(), name


def test_what_now_draws_a_different_picture_for_each_area():
    from courtside.viz import graphics as G
    court = G.paint_points(23.9, 28.5, 6.3, 8.8, 0.35, 0.37, alarm_paint=True)
    calm = G.paint_points(23.9, 28.5, 6.3, 8.8, 0.35, 0.37)
    assert "28.5" in court
    assert court.count(G.PAGE.bad) > calm.count(G.PAGE.bad)  # orange only beyond the swing (the hoop is always)
    blocks = G.points_per_ten(1.06, 1.49, alarm=True)
    assert "11 points" in blocks and "15 points" in blocks
    balls = G.makes_of_ten([("Threes, before halftime", 0.39, False), ("Threes, after", 0.34, False)])
    assert "3.9 of 10" in balls and "3.4 of 10" in balls
    src = (ROOT / "src" / "courtside" / "web" / "views" / "what_now.py").read_text(encoding="utf-8")
    for kind in ("G.paint_points", "G.points_per_ten", "go.Indicator", "G.makes_of_ten", "add_vrect", "worth_chart"):
        assert kind in src, kind


def test_side_panel_colors_only_a_change_beyond_the_swing():
    from courtside.web.theme import BAD, GOOD
    from courtside.web.ui import compare_panel
    noise = compare_panel("t", [("eFG", "54%", "53%", 0.54, 0.53, 0.4, 0.65, "", None)])
    assert BAD not in noise and GOOD not in noise  # a small move inside the swing stays gray
    assert BAD in compare_panel("t", [("eFG", "53%", "59%", 0.53, 0.59, 0.4, 0.65, "", False)])
    assert GOOD in compare_panel("t", [("eFG", "53%", "59%", 0.53, 0.59, 0.4, 0.65, "", True)])


def test_shot_zone_calls_need_a_move_beyond_the_swing():
    rng = np.random.default_rng(3)
    rows = []
    for g in range(30):
        for half, rim_p in (("H1", 0.55), ("H2", 0.85)):  # the rim swings far; threes barely move
            rows += [dict(season="2026-27", game_id=g, half=half, zone="At the rim", made=int(rng.random() < rim_p))
                     for _ in range(10)]
            rows += [dict(season="2026-27", game_id=g, half=half, zone="Three", made=int(rng.random() < 0.35))
                     for _ in range(10)]
    calls = H.zone_calls(pd.DataFrame(rows), "2026-27", higher_better=False)  # opponents' shots: more is worse
    assert calls["At the rim"] is False and calls["Three"] is None


def test_rebounding_grid_counts_the_clippers_boards():
    from courtside.viz import graphics as G
    assert "the Clippers grab 72 before halftime and 69 after" in G.missed_shots(0.72, 0.69, 0.71)


def test_home_players_tile_leads_with_the_team():
    text = " ".join(m.value for m in _page("games").markdown)
    assert "of the turnovers after halftime" not in text  # no single player's share up front
    assert "team turnovers a game, before and after halftime" in text
