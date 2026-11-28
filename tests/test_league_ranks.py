"""Vs. the league rank chart: ring and dot, one label on a tie, the Clippers row highlighted, Pace explained."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_rank_section_for_every_season():
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.session_state["_dashboard_page"] = "league"
    at.run()
    for season in at.selectbox(key="league_season").options:
        at.selectbox(key="league_season").set_value(season).run()
        assert not at.exception, season
        tables = [d.value for d in at.dataframe]
        assert any("Pace (1st = fastest, not best)" in getattr(t, "index", []) for t in tables)
        assert any("Change (1H to 2H)" in getattr(t, "columns", []) for t in tables)
    src = (ROOT / "src" / "courtside" / "web" / "views" / "league.py").read_text(encoding="utf-8")
    assert 'symbol="circle-open"' in src and '"both halves"' in src and "climb 3+" in src
