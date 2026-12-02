"""What now? layout: captions wrap without a stranded word."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = (ROOT / "src" / "courtside" / "web" / "style.css").read_text(encoding="utf-8")


def test_captions_wrap():
    assert '[data-testid="stCaptionContainer"] p {text-wrap: pretty}' in CSS
