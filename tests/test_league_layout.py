"""Vs. the league layout: the team table is full width with its unit in the header; pace has no change rank."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_tables_say_units_once_and_pace_has_no_change_rank():
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.session_state["_dashboard_page"] = "league"
    at.run()
    assert not at.exception
    frames = [d.value for d in at.dataframe]
    teams = next(f for f in frames if "Team" in f.columns)
    change_col = [c for c in teams.columns if c.startswith("Change (")][0]
    assert change_col == "Change (per 100 possessions)"
    assert not teams[change_col].str.contains("per 100").any()
    ranks = next(f for f in frames if "Pace (1st = fastest, not best)" in getattr(f, "index", []))
    assert ranks.loc["Pace (1st = fastest, not best)"].iloc[-1] == "—"
