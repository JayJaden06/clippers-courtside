"""What now? layout: how sure comes first, the right pill labels, the starting five in the open, no stale intro."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_layout_order_and_labels():
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.session_state["_dashboard_page"] = "whatnow"
    at.run()
    assert not at.exception
    html = [m.value for m in at.markdown]
    sure = next(i for i, h in enumerate(html) if "How sure:" in h)
    first_tiles = next(i for i, h in enumerate(html) if 'class="vcards"' in h)
    assert sure < first_tiles  # the caveat frames the calls
    joined = " ".join(html)
    assert "Their scorers" not in joined and "already give the answer" not in joined
    from courtside.web.ui import TOC_BY_TITLE, TOC_LABELS
    assert TOC_BY_TITLE["What to watch next"] == "What to watch" and TOC_LABELS["watch"] == "Their scorers"
