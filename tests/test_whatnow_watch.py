"""What now? ledger: a styled card, decided calls first, pills by direction, 'changes if' from today's status."""

from __future__ import annotations

import pandas as pd

from courtside.viz import whatnow as W
from courtside.web.views.what_now import status_pill, watch_card


def _calls():
    sd = W.ShootingDrop(pd.DataFrame(), 0, 0, .53, .535, .533, .35, team_fga_h2=1500)
    worse = W.StartingFive(list("ABCDE"), 6, 0, 0, 430, -20.0, 389, -6.9, False, h2_poss=900, rest_h2_poss=8000)
    early = W.StartingFive(list("ABCDE"), 6, 0, 0, 20, -20.0, 389, -6.9, False, h2_poss=40, rest_h2_poss=800)
    return W.calls(worse, None, [], sd, "A B"), W.calls(early, None, [], sd, "A B")


def test_changes_if_reads_from_where_the_call_stands():
    decided, undecided = (cs[0] for cs in _calls())
    assert decided.status == W.BEYOND and decided.flips.startswith("the gap goes back inside")
    assert undecided.status == W.TOO_EARLY and undecided.flips.startswith("the gap grows beyond")


def test_pills_take_color_only_for_decided_calls_by_direction():
    decided, undecided = (cs[0] for cs in _calls())
    assert 'class="wpill worse"' in status_pill(decided)
    assert 'class="wpill plain"' in status_pill(undecided)


def test_card_puts_decided_calls_first_and_ends_on_the_closing_line():
    cs = _calls()[1] + [_calls()[0][0]]
    html = watch_card(cs)
    assert "Changes if…" in html and "watch-foot" in html and W.closing_line(cs) in html
    first_row = html.split("<tbody>", 1)[1].split("</tr>", 1)[0]
    assert W.BEYOND in first_row
