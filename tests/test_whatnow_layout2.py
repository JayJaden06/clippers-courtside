"""What now? layout: no side-bar panel, balanced wraps."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "src" / "courtside" / "web" / "style.css").read_text(encoding="utf-8")
SRC = (ROOT / "src" / "courtside" / "web" / "views" / "what_now.py").read_text(encoding="utf-8")


def test_how_sure_panel_has_no_side_bar_and_text_wraps_balanced():
    rule = CSS.split(".nu-key.how-sure {", 1)[1].split("}", 1)[0]
    assert "border-left" not in rule and "border:" in rule
    assert re.search(r"text-wrap: pretty", CSS)

