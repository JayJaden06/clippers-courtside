"""Vs. the league: every ranked stat can be opened, reads in its own unit, and the tile says it ranks the change."""

from __future__ import annotations

from pathlib import Path

import pytest

from courtside.web.views.league import change_fmt, level_fmt

ROOT = Path(__file__).resolve().parents[1]


def test_per_100_stats_read_in_their_own_units():
    assert change_fmt("drtg")(14.98) == "+15.0 points allowed per 100 possessions"
    assert level_fmt("ortg")(107.3) == "107.3 points per 100 possessions"
    assert change_fmt("pf_per100")(4.3) == "+4.3 fouls per 100 possessions"


def test_every_new_stat_opens():
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.session_state["_dashboard_page"] = "league"
    at.run()
    for metric in ["ortg", "drtg", "oreb_pct", "pf_per100"]:
        at.button_group(key="league_metric").set_value(metric).run()
        assert not at.exception, metric
        assert any(m.label.startswith("Clippers' change after halftime") for m in at.metric), metric
