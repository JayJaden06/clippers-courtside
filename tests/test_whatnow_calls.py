"""What now? calls: one list feeds tiles, watch table and text; claims are gated; generated words stay true."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from courtside.viz import whatnow as W

ROOT = Path(__file__).resolve().parents[1]


def test_one_list_feeds_every_surface():
    sf = W.StartingFive(list("ABCDE"), 6, 0, 0, 430, -20.0, 389, -6.9, False, h2_poss=900, rest_h2_poss=8000)
    sd = W.ShootingDrop(pd.DataFrame(), 0, 0, .53, .535, .533, .35, team_fga_h2=1500)
    cs = W.calls(sf, None, [], sd, "Darius Garland", k1={"boot_lo": -21.9, "boot_hi": 1.8, "net_change": -9.7})
    tiles = [c.verdict for c in cs if c.verdict]
    assert [c.title for c in tiles] == [c.title for c in W.verdicts(sf, None, [], sd, "Darius Garland")]
    assert W.summary_lines(sf, None, [], sd, "Darius Garland") == [c.sentence for c in cs[:2]]
    shoot = next(c for c in cs if c.watch.startswith("Second-half shooting"))
    assert shoot.status == W.NO_GAP  # 53.5 vs 53.3 on 1,500 shots is inside the swing
    assert W.closing_line(cs).startswith("Of 3 calls, 1 is beyond the normal swing today.")
    assert "is not, yet" in W.closing_line(cs)


def test_q4_rank_words_follow_the_rank():
    rot = pd.DataFrame({"player_id": [1, 2], "player_name": ["A B", "C D"], "q4_mpg": [7.3, 6.9], "q4_rank": [1, 2],
                        "h2_mpg": [10, 10], "gp": [10, 10], "h2_reb36": [5, 5], "earned": [False, False],
                        "struggling": [False, False], "h2_min_on": [100, 100], "h2_on_off": [0, 0],
                        "h2_swing": [20, 20], "mpg": [20, 20]})
    table = pd.DataFrame({"player_id": [2], "player_name": ["C D"], "gives_up_size": [True], "own_wt": [175],
                          "opp_wt": [210], "fg_pct": [.51], "rookie": [True], "attacked": [False]})
    d = W.Defense(table, 110.0, .49, 18)
    sd = W.ShootingDrop(pd.DataFrame(), 0, 0, .53, .535, .533, .35, team_fga_h2=1500)
    s = next(c.sentence for c in W.calls(None, None, [], sd, "A B", rot, d) if "gives up size" in c.sentence)
    assert "one of the three who play the most fourth-quarter minutes" in s and "plays the most" not in s


def test_page_headlines_are_gated():
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.session_state["_dashboard_page"] = "whatnow"
    at.run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "regulars shoot worse after halftime." not in html  # the ungated count is gone
    assert "Best duo after halftime" not in html and "should even out" not in html
    assert "The same, in sentences" not in [e.label for e in at.expander]
    assert "Of " in html and "beyond the normal swing today" in html
