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


def test_every_chip_color_reads_with_white_text():
    block = SRC.split("chip_color = {", 1)[1].split("}", 1)[0]
    colors = re.findall(r"#[0-9a-fA-F]{6}", block) + re.findall(r'background:(#[0-9a-fA-F]{6})">Small', SRC)
    assert colors and all(1.05 / (_lum(c) + .05) >= 4.5 for c in colors), colors


def test_no_skipped_heading_and_drawings_keep_their_size():
    assert "<h4>Who forces them</h4>" not in SRC and "<h3>Who forces them</h3>" in SRC
    assert ".gfx svg {min-width: 600px}" in CSS
    assert re.search(r"\.v-title \{[^}]*line-height: 1\.35", CSS)
