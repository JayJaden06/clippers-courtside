"""A game whose box score isn't published yet is set aside until the next pull, instead of failing the refresh."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from courtside.config import Settings
from courtside.ingest import boxscores, games


def _games() -> pd.DataFrame:
    return pd.DataFrame({"game_id": ["g_old", "g_new"], "season": "2026-27", "overtime_periods": 0,
                         "game_date": pd.to_datetime(["2026-12-23", "2026-12-26"])})


def _fake_fetch(not_ready: set[str], error: type[Exception] = AttributeError):
    def fetch(client, kind, game_id, split):
        if game_id in not_ready:
            raise error("'NoneType' object has no attribute 'get'")  # what nba_api raised on Dec 26
        return {"game_id": game_id}
    return fetch


@pytest.fixture
def quiet_parse(monkeypatch):
    monkeypatch.setattr(boxscores, "parse_box", lambda raw, kind, split: ([], []))


def test_a_game_without_its_box_is_set_aside(monkeypatch, quiet_parse):
    monkeypatch.setattr(boxscores, "fetch_box", _fake_fetch({"g_new"}))
    ready, pending = boxscores.ready_games(None, _games(), today=date(2026, 12, 26))
    assert list(ready["game_id"]) == ["g_old"] and pending == ["g_new"]


def test_every_game_ready_sets_nothing_aside(monkeypatch, quiet_parse):
    monkeypatch.setattr(boxscores, "fetch_box", _fake_fetch(set()))
    ready, pending = boxscores.ready_games(None, _games(), today=date(2026, 12, 26))
    assert len(ready) == 2 and pending == []


def test_a_box_still_missing_days_later_fails_loudly(monkeypatch, quiet_parse):
    monkeypatch.setattr(boxscores, "fetch_box", _fake_fetch({"g_old"}))
    with pytest.raises(AttributeError):
        boxscores.ready_games(None, _games(), today=date(2026, 12, 27))


def test_other_errors_are_not_swallowed(monkeypatch, quiet_parse):
    monkeypatch.setattr(boxscores, "fetch_box", _fake_fetch({"g_new"}, error=RuntimeError))
    with pytest.raises(RuntimeError):
        boxscores.ready_games(None, _games(), today=date(2026, 12, 26))


def test_the_build_leaves_out_what_the_pull_set_aside(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path / "data")
    assert games.read_pending(settings) == set()
    games.write_pending(settings, ["g_new"])
    assert games.read_pending(settings) == {"g_new"}
    monkeypatch.setattr(games, "fetch_league_game_log", lambda *a, **k: {})
    monkeypatch.setattr(games, "parse_game_log", lambda raw: [])
    monkeypatch.setattr(games, "team_games", lambda rows, team_id, season: [])
    monkeypatch.setattr(games, "games_frame", lambda g: _games())
    assert list(games.load_games(None, settings, ["2026-27"])["game_id"]) == ["g_old"]
    assert len(games.load_games(None, settings, ["2026-27"], include_pending=True)) == 2
    games.write_pending(settings, [])  # the next pull found it published
    assert len(games.load_games(None, settings, ["2026-27"])) == 2
