"""Dashboard data functions on the committed processed tables, plus a headless run of the app."""

from __future__ import annotations

from pathlib import Path

import pytest

from courtside.viz import dashboard_data as D

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
pytestmark = pytest.mark.skipif(not (PROCESSED / "game_halves.parquet").exists(), reason="run courtside build")


@pytest.fixture(scope="module")
def data() -> D.DashboardData:
    return D.load(PROCESSED, ROOT / "reports" / "analysis.json")


def test_game_options_cover_every_game_newest_first(data):
    for season in data.seasons:
        opts = D.game_options(data.game_leads, season)
        assert len(opts) == (data.game_leads["season"] == season).sum()
        assert opts["label"].is_unique
    assert data.seasons[0] > data.seasons[-1]


def test_game_views_agree_with_the_box_score(data):
    leads = data.game_leads.set_index("game_id")
    for gid in D.game_options(data.game_leads, data.seasons[0])["game_id"]:
        table = D.game_half_table(data.game_halves, gid).set_index("stat")
        margin_change = int(table.loc["Margin", "2nd half"]) - int(table.loc["Margin", "1st half"])
        att = D.game_attribution(data.game_halves, gid)
        assert att["points"].sum() == pytest.approx(att["margin_change"].iloc[0])
        assert att["margin_change"].iloc[0] == margin_change
        assert int(table.loc["Margin", "1st half"]) == leads.loc[gid, "halftime_margin"]
        m = D.game_margin(data.margins, gid)
        assert m["margin"].iloc[-1] == leads.loc[gid, "final_margin"]


def test_game_turnovers_match_team_half_counts(data):
    gid = D.game_options(data.game_leads, data.seasons[0])["game_id"].iloc[0]
    tov = D.game_turnovers(data.turnovers, gid)
    gh = data.game_halves[(data.game_halves["game_id"] == gid)].assign(split=lambda d: d["split"].astype(str))
    for half, split in (("1st", "H1"), ("2nd", "H2")):
        row = gh[gh["split"] == split].iloc[0]
        assert (tov["half"] == half).sum() == row["tov"] + row["tov_team"]
    assert tov["clock"].str.match(r"^(Q[1-4]|OT\d) \d+:\d\d$").all()


def test_player_halves_shares_and_games(data):
    season = data.seasons[0]
    ph = D.player_halves(data.player_stats, season)
    assert (ph.groupby("player_id")["split"].nunique() == 2).all()
    assert ph["tov_share"].between(0, 1).all()
    games = D.player_games(data.player_stats, data.game_leads, season, "Darius Garland")
    totals = ph[ph["player_name"] == "Darius Garland"].set_index("split")["tov"]
    assert games["tov_h1"].sum() == totals["H1"] and games["tov_h2"].sum() == totals["H2"]


def test_league_view_is_ranked_with_one_clippers_row(data):
    lv = D.league_view(data.ranks, data.seasons[0], "net_rtg", "change")
    assert len(lv) == 30 and lv["is_team"].sum() == 1
    assert lv["rank"].tolist() == list(range(1, 31))
    assert lv["value"].is_monotonic_decreasing  # higher net-rating change is better
    cr = D.clippers_ranks(data.ranks, data.seasons[0])
    assert cr.index[0] == "Net rating" and cr.to_numpy().max() <= 30


def _app(page: str):
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.session_state["_dashboard_page"] = page
    at.run()
    assert not at.exception, (page, at.exception[0].value)
    return at


def test_answer_page_runs_and_what_if_toggles_work():
    at = _app("answer")
    # which parts get a switch follows the data (only what costs more than last season), so use whatever is there
    keys = [t.key for t in at.toggle if t.key and t.key.startswith("fix_")]
    assert "fix_garland" not in keys  # team numbers only: no switch for one player
    # the biggest fix starts on, so What if? never opens on two equal bars; What now? is the next step, not a button
    assert sum(at.toggle(key=k).value for k in keys) == (1 if keys else 0)
    assert not any("What needs to happen now" in b.label for b in at.button)
    for key in keys:
        if not at.toggle(key=key).disabled:
            at.toggle(key=key).set_value(True).run()
            assert not at.exception, (key, at.exception[0].value)
    assert any(m.label == "Second halves, per game" for m in at.metric)
    subs = [s.value for s in at.subheader]
    assert "Is it The Wall?" in subs
    assert "Turnovers: what's causing them" in subs and "Rebounding at both ends" in subs


def test_what_now_page_runs():
    at = _app("whatnow")
    # team numbers first: the fix list, then who plays well, then what to watch
    assert [h.value for h in at.header] == [
        "The fix list, biggest first", "Who plays well after halftime", "What to watch next"]
    page_html = " ".join(m.value for m in at.markdown)
    # a numbered block per area that needs a fix, a short card for each one already at target: six in all
    assert page_html.count('class="fix-head"') + page_html.count('class="hold-card"') == 6
    # each area's name is a heading (h3 under the section), and no panel title pretends to be one
    assert page_html.count('<h3 class="fix-name">') == page_html.count('class="fix-head"')
    assert "<h4>Before" not in page_html and page_html.count('<div class="cmp-title">') >= 1
    assert "double-teamed" not in page_html and "handle the ball" not in page_html
    # who plays well is a lean to watch, not a prescription
    assert "simplest lever" not in page_html


@pytest.mark.parametrize("page, key", [("replay", "game_season"), ("players", "player_season"),
                                       ("league", "league_season")])
def test_each_page_runs_for_every_season(page, key):
    at = _app(page)
    for season in at.selectbox(key=key).options:
        at.selectbox(key=key).set_value(season).run()
        assert not at.exception, (page, season, at.exception[0].value)


def test_league_page_every_stat():
    at = _app("league")
    for metric in ["net_rtg", "efg_pct", "opp_efg_pct", "tov_pct", "opp_ft_rate", "opp_oreb_pct"]:
        at.button_group(key="league_metric").set_value(metric).run()
        assert not at.exception, (metric, at.exception[0].value)


def test_replay_opens_the_game_passed_from_the_answer_page(data):
    from courtside.viz import story as S

    worst = S.worst_collapse(data.game_leads, data.seasons[0])
    testing = pytest.importorskip("streamlit.testing.v1")
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.session_state["_dashboard_page"] = "replay"
    at.session_state["jump_game"] = worst["game_id"]
    at.run()
    assert not at.exception
    pick = at.selectbox(key=f"pick_{data.seasons[0]}").value
    month, day, _, opp = worst["label"].split()
    assert pick.startswith(f"{month} {day} ·") and f" {opp} ·" in pick, pick


def test_games_page_opens_an_upcoming_game_plan(data):
    at = _app("replay")
    key = f"pick_{data.seasons[0]}"
    nxt = [o for o in at.selectbox(key=key).options if "next game" in o]
    if not nxt:
        pytest.skip("no upcoming games in the schedule")
    at.selectbox(key=key).set_value(nxt[0]).run()
    assert not at.exception, at.exception[0].value if at.exception else None
    assert any(h.value.startswith("How to beat") for h in at.header)
    assert at.toggle  # the game-plan checklist


def test_the_odds_are_described_as_injury_adjusted_everywhere(data):
    """The odds count the injury report (analysis.availability), so no method text may say they ignore injuries."""
    at = _app("replay")
    key = f"pick_{data.seasons[0]}"
    texts = [" ".join(m.value for m in at.markdown)]
    nxt = [o for o in at.selectbox(key=key).options if "next game" in o or "% to win" in o]
    if nxt:
        at.selectbox(key=key).set_value(nxt[0]).run()
        assert not at.exception
        texts.append(" ".join(m.value for m in at.markdown))
    text = " ".join(texts).lower()
    for wrong in ("no injuries", "doesn't know about injuries", "knows nothing about injuries"):
        assert wrong not in text, wrong
    assert "injury report" in text


def test_games_page_opens_with_the_intro_and_it_can_be_hidden(data):
    at = _app("replay")
    html = " ".join(m.value for m in at.markdown)
    assert "Clippers Courtside" in html and 'href="answer"' in html and 'href="league"' in html
    wins = int((data.games.loc[data.games["season"] == data.seasons[0], "result"] == "W").sum())
    assert f">{wins}-" in html
    next(b for b in at.button if b.label == "Hide intro").click().run()
    assert not at.exception
    assert "Clippers Courtside</div>" not in " ".join(m.value for m in at.markdown)


def test_names_in_finds_players_in_reading_order():
    full = {"Darius Garland": 1, "Kris Dunn": 2, "Zion Williamson": 3, "Derrick Jones Jr.": 4}
    last = {"Garland": 1, "Dunn": 2, "Jones Jr.": 4}
    assert D.names_in("More minutes: Dunn & Garland", full, last) == [2, 1]
    assert D.names_in("Best Clipper: Darius Garland", full, last) == [1]
    assert D.names_in("Zion Williamson scored on Jones Jr.", full, last) == [3, 4]
    assert D.names_in("Dunnigan and Garlands", full, last) == []  # whole words only


def test_every_clipper_has_a_photo_id(data):
    ids = D.player_ids(data)
    lac = data.player_box[(data.player_box["season"] == data.seasons[0])
                          & (data.player_box["team_abbreviation"] == "LAC")]["player_name"].unique()
    assert all(n in ids for n in lac)
    last = D.last_names(data.player_box, data.seasons[0], "LAC")
    assert len(set(last.values())) == len(last)


def test_next_up_banner_opens_the_game_plan(data):
    at = _app("replay")
    html = " ".join(m.value for m in at.markdown)
    if data.schedule.empty:
        pytest.skip("no schedule")
    assert 'class="nextup"' in html and "chance to win" in html
    next(b for b in at.button if b.label == "Open the game plan").click().run()
    assert not at.exception
    assert "next game" in at.selectbox(key=f"pick_{data.seasons[0]}").value


def test_players_page_shows_the_rotation_as_cards():
    at = _app("players")
    html = " ".join(m.value for m in at.markdown)
    assert html.count('class="pcard"') >= 5 and "of the plays after halftime" in html


def test_game_cards_show_the_matchup_in_both_teams_colors():
    assert D.is_light("#FFFFFF") and D.is_light("#EEE1C6") and not D.is_light("#1d428a")
    at = _app("replay")
    html = " ".join(m.value for m in at.markdown)
    assert html.count('class="gm"') >= 5 and "--opp:" in html


def test_drawings_have_their_numbers_beside_them():
    html = " ".join(m.value for m in _app("answer").markdown)
    assert '<div class="cmp-title">Half by half</div>' in html and html.count('class="cmp-row"') >= 4
    # quarters: a short table (the margin plus the numbers that slip most), every number in an expander
    tables = [m.value for m in _app("answer").markdown if '<table class="qtr">' in m.value]
    assert len(tables) == 2 and tables[0].count("<tr>") <= 1 + 1 + 3 < tables[1].count("<tr>")
    assert html.count('<h1 class="hero">') == 1  # the headline is the page's one h1
    players = " ".join(m.value for m in _app("players").markdown)
    assert players.count('class="slop-row"') >= 5 and ("Sloppier" in players or "Safer" in players)


def test_games_missing_spots_a_refresh_that_hasnt_run():
    import pandas as pd

    lac = 1610612746
    sched = pd.DataFrame({
        "game_id": ["0022600001", "0022600002", "0022600003", "0012600009"],
        "home_id": [lac, 1, lac, lac], "away_id": [2, lac, 3, 4],
        "tipoff_utc": pd.to_datetime(["2026-11-01 03:00", "2026-11-09 03:00", "2026-11-11 03:00",
                                      "2026-10-01 03:00"], utc=True)})
    games = pd.DataFrame({"game_id": ["0022600001"]})
    now = pd.Timestamp("2026-11-10 17:00", tz="UTC")
    missing = D.games_missing(sched, games, lac, now)
    # the Nov 9 game finished a day ago and isn't in; tonight's game and preseason don't count
    assert list(missing["game_id"]) == ["0022600002"]
    assert D.games_missing(sched, pd.DataFrame({"game_id": ["0022600001", "0022600002"]}), lac, now).empty


def test_text_from_the_data_cannot_become_markup():
    import pandas as pd

    df = D.clean_frame(pd.DataFrame({"player_name": ["Darius Garland", '<img src=x onerror="alert(1)">',
                                                     "De'Aaron Fox"],
                                     "unit": [("A", "<b>B</b>"), ("C",), ("D",)], "pts": [1, 2, 3]}))
    for v in list(df["player_name"]) + [x for u in df["unit"] for x in u]:
        assert not set(v) & set('<>"`')
    assert df["player_name"].iloc[2] == "De'Aaron Fox" and df["pts"].tolist() == [1, 2, 3]
    assert D.clean_text({"a": ["<x>", 1]}) == {"a": ["x", 1]}


def test_loaded_data_has_no_markup_characters(data):
    for name in ("player_box", "games", "schedule", "matchups"):
        df = getattr(data, name)
        for col in df.columns:
            if df[col].dtype == object or str(df[col].dtype) in ("str", "string"):
                assert not df[col].astype(str).str.contains('[<>"`]', regex=True).any(), (name, col)


def test_a_failing_page_shows_an_apology_not_an_error(monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    from courtside.web.views import games

    def broken():
        import streamlit as st
        st.markdown("half-drawn content")
        raise RuntimeError("something broke")

    monkeypatch.setattr(games, "page_replay", broken)
    at = testing.AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    at.run()  # a visitor: no forced page, no COURTSIDE_SHOW_ERRORS
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "isn't loading right now" in text and "half-drawn content" not in text
    assert any(b.label == "Try again" for b in at.button)


def test_team_colored_headers_are_readable_for_every_team():
    """Player and team names on team-colored cards read at 4.5:1 or better on every team's color (WCAG AA)."""
    for tid, color in D.TEAM_COLORS.items():
        top, deep, ink = D.card_colors(color)
        assert min(D.contrast(ink, top), D.contrast(ink, deep)) >= 4.5, (tid, color, top, ink)


def test_small_text_in_the_result_colors_is_readable():
    from courtside.web.theme import BAD_TEXT, GOOD_TEXT
    for text in (GOOD_TEXT, BAD_TEXT):
        for ground in ("#f6f5f1", "#ffffff", "#fbefe8"):  # the page, white cards, the selected game card
            assert D.contrast(text, ground) >= 4.5, (text, ground)


def test_switching_on_a_key_updates_the_win_chance_beside_the_keys(data):
    at = _app("replay")
    key = f"pick_{data.seasons[0]}"
    nxt = [o for o in at.selectbox(key=key).options if "next game" in o]
    if not nxt:
        pytest.skip("no upcoming games in the schedule")
    at.selectbox(key=key).set_value(nxt[0]).run()
    if not at.toggle or not any(t.key and t.key.startswith("plan_") for t in at.toggle):
        pytest.skip("no keys for this game")
    live = lambda: next(m.value for m in at.markdown if 'class="odds-live"' in m.value)  # noqa: E731
    assert "switch on a key" in live()
    note = lambda: next(m.value for m in at.markdown if "The forecast:" in m.value)  # noqa: E731
    forecast = note().split("<b>")[1].split("</b>")[0]
    next(t for t in at.toggle if t.key and t.key.startswith("plan_")).set_value(True).run()
    assert not at.exception
    assert "(1 key," in live() and "what-if" in live() and "→" in live()
    # the bar's forecast doesn't move with the keys; the what-if is labeled as one
    assert note().split("<b>")[1].split("</b>")[0] == forecast and "what-if" not in note()  # the what-if lives beside the keys only
    next(b for b in at.button if b.label == "Reset keys").click().run()
    assert not at.exception
    assert "switch on a key" in live()
    assert not any(t.value for t in at.toggle if t.key and t.key.startswith("plan_"))
