"""A tracking-feed glitch on one player-game (matchup points well over his box score) is set aside, not fatal."""

from __future__ import annotations

import pandas as pd

from courtside.ingest import tracking


def test_overcounted_player_game_is_dropped_and_the_rest_kept():
    m = pd.DataFrame({"game_id": ["g1", "g1", "g1", "g2"], "off_player_id": [1, 1, 2, 1], "def_player_id": [9, 8, 9, 9],
                      "pts": [15.0, 12.0, 10.0, 18.0]})
    box = pd.DataFrame({"game_id": ["g1", "g1", "g2"], "player_id": [1, 2, 1], "split": ["FULL"] * 3,
                        "pts": [19.0, 10.0, 20.0]})
    kept, dropped = tracking.drop_overcounted(m, box)
    assert list(dropped.index) == [("g1", 1)] and dropped.iloc[0] == 8
    assert set(zip(kept["game_id"], kept["off_player_id"])) == {("g1", 2), ("g2", 1)}
    assert tracking.check_matchups(kept, box) > 0.7  # the rest passes the usual checks


def test_nothing_dropped_when_clean():
    m = pd.DataFrame({"game_id": ["g1"], "off_player_id": [1], "def_player_id": [9], "pts": [18.0]})
    box = pd.DataFrame({"game_id": ["g1"], "player_id": [1], "split": ["FULL"], "pts": [19.0]})
    kept, dropped = tracking.drop_overcounted(m, box)
    assert dropped.empty and len(kept) == 1
