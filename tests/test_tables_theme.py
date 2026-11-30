"""Tables: a navy header site-wide (theme), and What now?'s tables tidy (no scroll, whole percents, real minus)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pandas as pd

from courtside.web.views.what_now import _signed, fit, tidy

ROOT = Path(__file__).resolve().parents[1]


def test_theme_gives_every_table_a_navy_header():
    theme = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
    assert theme["dataframeHeaderBackgroundColor"] == "#1d428a"
    assert theme["dataframeHeaderTextColor"] == "#ffffff"


def test_tidy_formats_and_tints_only_flagged_rows():
    df = pd.DataFrame({"on_off": [24.0, -28.0, 3.0], "fg": [0.5613, 0.44, 0.5]})
    html = tidy(df, {"on_off": _signed, "fg": "{:.0%}"}, {"on_off": pd.Series(["#2e6cb7", "#b64b20", ""])}).to_html()
    assert "+24.0" in html and "\u221228.0" in html and "56%" in html and "56.13%" not in html
    assert html.count("font-weight: 700") == 2
    assert fit(14) == 38 + 35 * 14
