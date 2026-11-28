"""Vs. the league: each stat reads in its own unit; first-half levels aren't signed like changes."""

from __future__ import annotations

from courtside.web.views.league import change_fmt, level_fmt


def test_units_per_stat():
    assert change_fmt("net_rtg")(-9.7) == "−9.7 per 100 possessions"
    assert change_fmt("opp_ft_rate")(0.085) == "+8.5 free throws per 100 shots"
    assert change_fmt("efg_pct")(0.055) == "+5.5 percentage points"
    assert change_fmt("tov_pct")(-0.9) == "−0.9 percentage points"
    assert "pts" not in change_fmt("efg_pct")(0.01)


def test_levels_are_not_signed():
    assert level_fmt("efg_pct")(0.533) == "53.3%"
    assert level_fmt("opp_ft_rate")(0.226) == "23 free throws per 100 shots"
    assert level_fmt("tov_pct")(17.4) == "17.4% of plays"
