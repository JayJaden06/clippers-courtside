"""What now? visual fixes: chips readable, headings in order, drawings never shrink their labels under 12px."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "src" / "courtside" / "web" / "views" / "what_now.py").read_text(encoding="utf-8")
CSS = (ROOT / "src" / "courtside" / "web" / "style.css").read_text(encoding="utf-8")


def _lum(h: str) -> float:
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= .03928 else ((x + .055) / 1.055) ** 2.4 for x in c]
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]


def test_outline_chips_read_on_the_dark_card():
    assert ".chip.out" in CSS and "chip_color" not in SRC  # no verdict hues on strengths
    card = _lum("#1b1b19")
    for ink in ("#f0efec", "#b9b7b0"):  # the chip text and the muted "too early" chip
        assert (_lum(ink) + .05) / (card + .05) >= 4.5, ink


def test_no_skipped_heading_and_drawings_keep_their_size():
    assert "<h4>Who forces them</h4>" not in SRC and "<h3>Who forces them</h3>" in SRC
    assert ".gfx svg {min-width: 600px}" in CSS
    assert re.search(r"\.v-title \{[^}]*line-height: 1\.35", CSS)
