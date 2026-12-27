"""The Players page shows today's whole roster: a full card with enough minutes, a newcomer card without."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
ROSTER = ROOT / "data" / "processed" / "roster.parquet"


def test_every_player_on_the_roster_has_a_card():
    testing = pytest.importorskip("streamlit.testing.v1")
    if not ROSTER.exists():
        pytest.skip("no committed data")
    roster = pd.read_parquet(ROSTER)
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.session_state["_dashboard_page"] = "players"
    at.run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    missing = [n for n in roster["player_name"] if f'title="{n}"' not in html]
    assert not missing, missing
    assert "Too few minutes in each half" in html or set(roster["player_name"]) <= set(
        at.selectbox(key="player_pick").options)
