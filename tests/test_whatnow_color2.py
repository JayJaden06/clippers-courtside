"""What now? color: tile mini-bars gray unless their call is decided; counts in ink; chips gated on the swing."""

from __future__ import annotations

from pathlib import Path

from courtside.viz.graphics import DARK, mini

ROOT = Path(__file__).resolve().parents[1]


def test_diverge_bars_take_color_only_when_flagged():
    flagged = mini(("diverge", (-54, -7), ("starters", "others"), (True, False)))
    assert flagged.count(DARK.bad) == 1 and DARK.gray in flagged
    legacy = mini(("diverge", (-54, -7), ("starters", "others")))
    assert legacy.count(DARK.bad) == 2  # without flags it still colors by sign


def test_who_forces_them_counts_are_ink():
    css = (ROOT / "src" / "courtside" / "web" / "style.css").read_text(encoding="utf-8")
    rule = css.split(".who-row .n {", 1)[1].split("}", 1)[0]
    assert "#b64b20" not in rule
