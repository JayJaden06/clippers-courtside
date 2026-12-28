"""Games: the intro, the Next up banner, every played game's report and every upcoming game's plan.
"""

from __future__ import annotations

import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from courtside.analysis import availability as A
from courtside.analysis import gameplan as GP
from courtside.analysis import gamereport as R
from courtside.analysis import oddscheck as O
from courtside.analysis import preview as P
from courtside.analysis.hypotheses import ordinal
from courtside.names import short
from courtside.viz import dashboard_data as D
from courtside.viz import graphics as G
from courtside.viz import story as S
from courtside.viz import whatnow as W
from courtside.web.context import current
from courtside.web.theme import (BAD, BAD_TEXT, BG, CLIPPERS, FOCUS, GOOD, GOOD_TEXT, GRAY, H1C, H2C, INK_MARK, LIGHT, MUTED_BAR,
                                  TONE_COLOR, _minus, signed, text_tone)
from courtside.web.ui import (COURT_LINES, PHOTO_COL, answer_cards, hero_court, clicked, face, fill_toc, heading, next_step, page_top, picture,
                              section, show, with_photos)


def _step_game(key: str, labels: list[str], step: int) -> None:
    """Previous / next game buttons."""
    cur = st.session_state.get(key, labels[-1])
    i = labels.index(cur) if cur in labels else len(labels) - 1
    st.session_state[key] = labels[max(0, min(len(labels) - 1, i + step))]


def _set_game(key: str, label: str) -> None:
    st.session_state[key] = label


def _upcoming(season: str) -> tuple[pd.DataFrame, list, pd.DataFrame, float | None]:
    """Games left this season, their previews, the team table, and the season's second-half shooting cost."""
    ctx = current()
    data = ctx.data
    season_now = ctx.season_now
    season_prev = ctx.season_prev
    settings = ctx.settings
    if season != season_now or data.schedule.empty or data.league_periods.empty:
        return pd.DataFrame(), [], pd.DataFrame(), None
    att = data.attribution.get(season_now)
    shooting = float(att.set_index("factor").loc["shooting", "per_game"]) if att is not None else None
    up, previews, teams = O.upcoming(data.schedule, data.league_periods, data.player_season, data.injuries,
                                     season_now, season_prev, settings.team_id, shooting)
    return up, previews, teams, shooting


FORM_GAMES = 10


def form_strip(games: pd.DataFrame) -> str:
    """The last ten results as a row of W and L marks, oldest first: blue for a win, orange for a loss (the
    letter carries it too, so the row reads without color)."""
    last = games.sort_values("game_date").tail(FORM_GAMES)
    if last.empty:
        return ""
    marks = "".join(f'<span class="fm {"w" if r == "W" else "l"}">{r}</span>' for r in last["result"])
    return f'<div class="form" aria-label="Last {len(last)} games"><span class="fm-lbl">Last {len(last)}</span>{marks}</div>'


def _hide_intro() -> None:
    st.session_state["intro_hidden"] = True


def _show_intro() -> None:
    st.session_state["intro_full"] = True


def _intro_line() -> None:
    """The welcome, folded to one line after the first view of a visit."""
    with st.container(key="intro_line"):
        left, right = st.columns([5, 1], vertical_alignment="center")
        left.markdown("<div class='intro-line'><b>Clippers Courtside</b> · a fan-made tracker of the Clippers' "
                      "season, built from the NBA's own play-by-play and updated after every game.</div>",
                      unsafe_allow_html=True)
        right.button("About this site", icon=":material/info:", on_click=_show_intro, width="stretch",
                     type="tertiary")


def intro() -> None:
    """The welcome at the top of the landing page: the title in the navy band, then one tile per page."""
    _intro()


def _intro() -> None:
    """What this is, and one live tile per page."""
    ctx = current()
    data = ctx.data
    season_now = ctx.season_now
    settings = ctx.settings
    g = data.games[data.games["season"] == season_now]
    wins, losses = int((g["result"] == "W").sum()), int((g["result"] == "L").sum())
    last = pd.to_datetime(g["game_date"]).max()
    lc = data.game_leads.loc[data.game_leads["season"] == season_now, "lead_class"]
    blown, leads = int((lc == "blown_lead").sum()), int(lc.isin(["blown_lead", "held_lead"]).sum())
    hl = (S.headline(data.analysis, data.comparison, data.games, season_now)
          if not data.comparison.empty and season_now in set(data.comparison["season"]) else None)
    h1, h2 = (hl["h1_per_game"], hl["h2_per_game"]) if hl else (np.nan, np.nan)
    sh = D.season_halves(data.game_halves)
    tov = None  # the team's turnovers a game before and after halftime: the Players tile leads with the team
    if season_now in sh.index.get_level_values(0):
        h_ = sh.loc[season_now]
        n_ = max(int(h_.loc["H1", "games"]), 1)
        tov = (h_.loc["H1", "tov_all"] / n_, h_.loc["H2", "tov_all"] / n_)
    rk = data.ranks[(data.ranks["season"] == season_now) & data.ranks["is_team"]
                    & (data.ranks["metric"] == "net_rtg") & (data.ranks["split"] == "H2")]["rank"]

    tiles = [("games-list", "Games", f"{wins}-{losses}",
              form_strip(g) + "Pick any game below: a report for each one played, a game plan for each one coming up.",
              None, None, "info")]
    if leads:
        tiles.append(("answer", "Blown leads", f"{blown} of {leads}",
                      f"games they led by {settings.lead_threshold}+ early and still lost. Why the second half goes "
                      "wrong.", ("dots", blown, leads), None,
                      "bad" if blown * 2 >= leads else "info"))
    if not np.isnan(h2):
        tiles.append(("what-now", "What now?", f"{signed(h2)} per game",
                      "after halftime. What the numbers say has to change.",
                      ("pair", h1, h2, "1st half", "2nd half"), None, "bad" if h2 < h1 else "good"))
    if tov is not None:
        tiles.append(("players", "Players", f"{tov[0]:.1f} → {tov[1]:.1f}",
                      "team turnovers a game, before and after halftime. How each player's ball security changes.",
                      None, None, "info"))
    if len(rk):
        r = int(rk.iloc[0])
        tiles.append(("league", "Vs. the league", f"{ordinal(r)} of 30",
                      "in the second half. How every team changes after halftime.", ("rank", r, 30), None,
                      "bad" if r > 20 else "good" if r <= 10 else "warn"))

    with st.container(key="band_hero_intro"):
        hero_court()
        st.markdown(f'<div class="kicker">LA Clippers · {season_now} season · updated through {last:%b} {last.day}'
                    '</div><div class="hero">Clippers Courtside</div>'
                    '<div class="lede">A fan-made tracker of the Clippers\' season, built from the NBA\'s own '
                    'play-by-play data. It began with one question (why do they keep losing leads after halftime?) '
                    'and now follows every game. It updates the morning after each game. Start anywhere:</div>',
                    unsafe_allow_html=True)
    html = "".join(
        f'<a class="vcard" href="{"#" + slug if slug == "games-list" else slug}" target="_self">'
        + (f'<img class="v-img" src="{img}" alt="" loading="lazy">' if img else "")
        + f'<div class="v-title"><span class="v-dot" style="background:{TONE_COLOR.get(tone, GRAY)}"></span>'
          f'{title}</div><div class="v-big">{_minus(big)}</div>'
        + (f'<div class="v-mini">{G.mini(viz, tone)}</div>' if viz else "")
        + f'<div class="v-small">{small}</div></a>'
        for slug, title, big, small, viz, img, tone in tiles)
    st.markdown(f'<div class="vcards intro">{html}</div>', unsafe_allow_html=True)
    left, right = st.columns([5, 1], vertical_alignment="center")
    with left:
        with st.expander("How it works"):
            st.markdown(
                "- **Data:** every play of every Clippers game, pulled from stats.nba.com with the open-source "
                "[nba_api](https://github.com/swar/nba_api) package, compared with last season and the rest of "
                "the league.\n"
                "- **Updates:** each morning, a refresh pulls the newest games and reruns everything. Every page "
                "and every number moves with it.\n"
                "- **Odds** for upcoming games come from a simple team-strength model, adjusted for who's on the "
                "NBA's official injury report. It knows nothing about rest or travel, and it isn't a betting line.\n"
                "- Not affiliated with the NBA or the Clippers. Words you don't know? Try the "
                "**What do these words mean?** button.")
    right.button("Hide intro", icon=":material/close:", on_click=_hide_intro, width="stretch", type="tertiary")



def _future_label(t: pd.Timestamp, pv, j: int) -> str:
    """How an upcoming game reads in the game picker (the banner's button opens it by this label)."""
    return (f"{t:%b} {t.day} · {'vs' if pv.home else '@'} {pv.opponent} · "
            f"{'next game, ' if j == 0 else ''}{pv.chance:.0%} to win")


def _plan_players(pv) -> pd.DataFrame:
    """The Clippers the keys can lean on: on today's roster and not listed Out for this game."""
    ctx = current()
    t = D.on_roster(GP.player_table(ctx.data.player_box, ctx.season_now, ctx.settings.team_abbreviation),
                    ctx.data.roster)
    out = pv.team_out if len(getattr(pv, "team_out", pd.DataFrame())) else pd.DataFrame()
    if len(out) and {"player_name", "status"} <= set(out.columns):
        gone = set(out.loc[out["status"].astype(str).str.lower() == "out", "player_name"].map(A.name_key))
        t = t[~t["player_name"].map(A.name_key).isin(gone)]
    return t


def next_up(box, up: pd.DataFrame, previews: list, teams: pd.DataFrame, shooting: float | None) -> None:
    """The next game as a banner: both logos, when and where, the win chance, and the top key to it."""
    ctx = current()
    data = ctx.data
    season_now = ctx.season_now
    settings = ctx.settings
    if not previews:
        return
    pv, g = previews[0], up.iloc[0]
    t = g["tipoff_utc"].tz_convert("America/Los_Angeles")
    opp_id = int(g["away_id"] if pv.home else g["home_id"])
    players = _plan_players(pv)
    misc = data.team_misc[data.team_misc["season"] == season_now] if len(data.team_misc) else pd.DataFrame(
        columns=["team_id", "opp_pts_paint"])
    keys = GP.game_plan(pv, teams, misc, players, shooting)
    key = (f'<div class="nu-key">The key: <b>{keys[0].title}</b>, worth about {signed(keys[0].points)} a game. '
           f'{keys[0].why}</div>') if keys else ""
    when = f"{t:%a %b} {t.day} · {t:%I:%M %p}".replace(" 0", " ") + f" PT · {pv.arena}"
    with box:
        st.markdown(
            f'<div class="nextup" style="--opp:{D.team_color(opp_id)}">{COURT_LINES}'
            f'<div class="nu-kicker">Next up · {when}</div>'
            f'<div class="nu-row"><img src="{D.logo_url(settings.team_id)}" alt="Clippers">'
            f'<span class="nu-at">{"vs" if pv.home else "@"}</span><img src="{D.logo_url(opp_id)}" alt="">'
            f'<span class="nu-name">{pv.opponent_name}</span>'
            f'<div class="nu-chance"><b>{pv.chance:.0%}</b><span>chance to win</span></div></div>{key}</div>',
            unsafe_allow_html=True)
        st.button("Open the game plan", icon=":material/sports_basketball:", key="open_next_up",
                  on_click=_set_game, args=(f"pick_{season_now}", _future_label(t, pv, 0)))


SMALL_UNIT_MIN = 4  # minutes together; below this a five-man unit's score is mostly noise


def _unit_rows(units, names: dict) -> str:
    """The outscored five-man units as rows (faces, the five names, the score and minutes) instead of one run-on
    sentence."""
    ids = {v: k for k, v in names.items()}
    return "".join(
        '<div class="u-row"><div class="u-faces">'
        + "".join(f'<img src="{D.headshot_url(ids[n], small=True)}" alt="" title="{n}" loading="lazy">'
                  for n in unit if n in ids)
        + f'</div><div class="u-pm">{signed(pm, 0)}</div><div class="u-min">{mins:.0f} min'
        + ('<span class="small-n">small sample</span>' if mins < SMALL_UNIT_MIN else '') + '</div>'
        f'<div class="u-who">{", ".join(short(n) for n in unit)}</div></div>'
        for unit, pm, mins in units)


def page_replay() -> None:
    ctx = current()
    data = ctx.data
    focus = ctx.focus
    focus_last = ctx.focus_last
    season_now = ctx.season_now
    settings = ctx.settings
    full_intro = not st.session_state.get("intro_hidden") and (
        not st.session_state.get("intro_seen") or bool(st.session_state.get("intro_full")))
    folded = not full_intro and not st.session_state.get("intro_hidden")
    if full_intro:
        intro()  # the welcome, with the title in the navy band
    else:  # once you're exploring, the page keeps its navy title band, and the welcome folds to one line under it
        page_top("Games", "Every game this season: the report for games played, the game plan for games coming "
                 "up. Updates after each game.")
        if folded:
            _intro_line()
    if not st.session_state.get("intro_hidden"):
        st.session_state["intro_seen"] = True
        st.markdown('<div id="games-list"></div>', unsafe_allow_html=True)
    banner = st.container()
    if full_intro:
        page_top("Games", "Every game this season: the report for games played, the game plan for games coming up. "
                 "Updates after each game.", show_kicker=False, band=False)
    leads = data.game_leads.set_index("game_id")
    g_all = data.games.set_index("game_id")
    season = st.session_state.get("game_season", data.seasons[0])
    if season not in data.seasons:
        season = data.seasons[0]
    options = D.game_options(data.game_leads, season).iloc[::-1].reset_index(drop=True)  # oldest first
    strip = leads.loc[options["game_id"]].reset_index()
    gi = g_all.reindex(strip["game_id"])
    entries = [{"kind": "past", "gid": g, "date": pd.Timestamp(d), "home": bool(h), "opp": o, "opp_id": int(oid),
                "status": f"{r} {int(tp)}-{int(op)}", "won": r == "W",
                "label": f"{pd.Timestamp(d):%b} {pd.Timestamp(d).day} · {'vs' if h else '@'} {o} · {r} {int(tp)}-{int(op)}"}
               for g, d, h, o, oid, r, tp, op in zip(strip["game_id"], gi["game_date"], gi["is_home"],
                                                     gi["opponent_abbreviation"], gi["opponent_id"], gi["result"],
                                                     gi["team_pts"], gi["opp_pts"])]
    up, previews, teams, shooting = _upcoming(season)
    for j, (pv, (_, g)) in enumerate(zip(previews, up.iterrows())):
        t = g["tipoff_utc"].tz_convert("America/Los_Angeles")
        entries.append({"kind": "future", "idx": j, "date": t, "home": pv.home, "opp": pv.opponent,
                        "opp_id": int(g["away_id"] if pv.home else g["home_id"]), "status": f"{pv.chance:.0%} to win",
                        "won": None, "label": _future_label(t, pv, j)})
    labels = [e["label"] for e in entries]
    n_past = len(strip)
    xs = pd.to_datetime(strip["game_date"]).dt.strftime("%b %d").str.replace(" 0", " ") + " " + strip[
        "opponent_abbreviation"]
    by_x = dict(zip(xs, labels[:n_past]))
    pick_key = f"pick_{season}"
    st.session_state.setdefault(pick_key, labels[n_past - 1] if n_past else labels[0])  # the latest result
    jump = st.session_state.pop("jump_game", None)
    if jump in set(strip["game_id"]):
        st.session_state[pick_key] = labels[list(strip["game_id"]).index(jump)]
    x = clicked(st.session_state.get(f"strip_{season}"), "x", f"strip_click_{season}")  # a click on the strip
    if x in by_x:
        st.session_state[pick_key] = by_x[x]
    if st.session_state[pick_key] not in labels:
        st.session_state[pick_key] = labels[n_past - 1] if n_past else labels[0]
    # the Next up banner, unless that game's plan is already the one open below it
    next_label = labels[n_past] if len(labels) > n_past else None
    # the big banner greets a first view; after that the next game is the marked card in the strip below
    if season == season_now and full_intro and st.session_state[pick_key] != next_label:
        next_up(banner, up, previews, teams, shooting)

    # ---- the game picker: pinned to the top of the page while scrolling
    with st.container(key="gamebar"):
        c_season, c_prev, c_pick, c_next, c_logo = st.columns([1.2, 0.45, 4, 0.45, 0.5], vertical_alignment="center",
                                                                gap="small")
        c_season.selectbox("Season", data.seasons, key="game_season", label_visibility="collapsed")
        c_prev.button("◀", key="prev_game", on_click=_step_game, args=(pick_key, labels, -1), help="Previous game",
                      width="stretch")
        pick = c_pick.selectbox("Game", labels, key=pick_key, label_visibility="collapsed")
        c_next.button("▶", key="next_game", on_click=_step_game, args=(pick_key, labels, 1), help="Next game",
                      width="stretch")
        idx = labels.index(pick)
        entry = entries[idx]
        c_logo.image(D.logo_url(entry["opp_id"], dark=False), width=36)
        nav_ = st.container()  # the On this page pills, filled once the report or plan is drawn

    # ---- the schedule around this game: played games and the ones coming up
    lo = max(0, min(idx - 3, len(entries) - 7))
    window = entries[lo:lo + 7]
    cols = st.columns(len(window), gap="small")
    for k, (col, e) in enumerate(zip(cols, window), start=lo):
        sel = k == idx
        with col.container(border=True, key="gcard_sel" if sel else f"gcard_{k}"):
            oc = D.team_color(e["opp_id"])
            st.markdown(f'<div class="gm" style="--opp:{oc}"><img class="lac" src="{D.logo_url(settings.team_id)}" '
                        f'alt="Clippers"><img class="opp" src="{D.logo_url(e["opp_id"], dark=not D.is_light(oc))}" '
                        f'alt="{e["opp"]}"></div>', unsafe_allow_html=True)
            res = "w" if e["won"] else "l" if e["won"] is False else "up"  # a filled badge for a result
            is_next = e["kind"] == "future" and e["idx"] == 0 and season == season_now
            st.markdown('<div class="gc">' + ('<div class="gc-next">Next up</div>' if is_next else "")
                        + f'<div class="gc-date">{e["date"]:%a %b} {e["date"].day}</div>'
                        f'<div class="gc-opp">{"vs" if e["home"] else "@"} {e["opp"]}</div>'
                        f'<div class="gc-status {res}">{e["status"]}</div></div>',
                        unsafe_allow_html=True)
            st.button("Showing" if sel else (f'{e["opp"]} report' if e["kind"] == "past" else f'{e["opp"]} plan'), key=f"open_{k}",
                      on_click=_set_game, args=(pick_key, e["label"]), disabled=sel, width="stretch")

    if entry["kind"] == "future":
        _game_plan(up.iloc[entry["idx"]], previews[entry["idx"]], teams, shooting)
        next_step(ctx.pages["answer"], "Where these keys come from: why the Clippers keep losing leads after "
                                       "halftime.")
        fill_toc(nav_)
        return

    gid = entry["gid"]
    row = leads.loc[gid]
    where = "Home, Intuit Dome" if bool(g_all.loc[gid, "is_home"]) else "Away"
    st.markdown(f'<div class="kicker">{pd.Timestamp(row["game_date"]):%A, %B} {pd.Timestamp(row["game_date"]).day} · '
                f'{where}</div>', unsafe_allow_html=True)

    with st.expander("Season at a glance: every game from halftime to the final (click one to open it)"):
        fig = go.Figure()
        for xx, h, f, blown in zip(xs, strip["halftime_margin"], strip["final_margin"],
                                   strip["lead_class"] == "blown_lead"):
            fig.add_trace(go.Scatter(x=[xx, xx], y=[h, f], mode="lines",
                                     line=dict(color=BAD if blown else LIGHT, width=3), hoverinfo="skip",
                                     showlegend=False))
        fig.add_trace(go.Scatter(x=xs, y=strip["halftime_margin"], mode="markers", name="At halftime",
                                 marker=dict(color=H1C, size=11, line=dict(color=BG, width=1.5)),
                                 hovertemplate="%{x}<br>At halftime: %{y:+d}<extra></extra>"))
        fig.add_trace(go.Scatter(x=xs, y=strip["final_margin"], mode="markers", name="Final",
                                 marker=dict(color=H2C, size=11, symbol="diamond", line=dict(color=BG, width=1.5)),
                                 hovertemplate="%{x}<br>Final: %{y:+d}<extra></extra>"))
        fig.add_hline(y=0, line=dict(color=GRAY, width=1))
        if len(strip) > 20:
            fig.update_xaxes(showticklabels=False)
        show(fig, 230, key=f"strip_{season}", select=True, yaxis_title="Clippers margin")
        st.caption("Halftime (●) to final (◆). Orange = a blown early lead.")

    halves = data.game_halves[(data.game_halves["game_id"] == gid)
                              & data.game_halves["split"].astype(str).isin(["H1", "H2"])]
    att = D.game_attribution(data.game_halves, gid)
    mq = D.game_margin(data.margins, gid).groupby("period")[["team_score", "opp_score"]].max()
    team_q = mq["team_score"].diff().fillna(mq["team_score"]).astype(int).tolist()
    opp_q = mq["opp_score"].diff().fillna(mq["opp_score"]).astype(int).tolist()
    opp = row["opponent_abbreviation"]
    names = data.player_box.drop_duplicates("player_id").set_index("player_id")["player_name"].to_dict()
    lines = R.player_lines(data.player_box, gid, "LAC")
    opp_lines = R.player_lines(data.player_box, gid, opp)
    factors = R.vs_normal(data.game_halves, gid)
    seg = data.segments[data.segments["game_id"] == gid] if len(data.segments) else pd.DataFrame()
    game_units = R.units(seg, names)
    plays = data.plays[data.plays["game_id"] == gid] if len(data.plays) else pd.DataFrame()
    run_against, run_for = R.biggest_runs(data.margins, gid)
    if len(plays) and len(seg):
        run_against = R.describe_run(run_against, plays, seg, names) if run_against else None
        run_for = R.describe_run(run_for, plays, seg, names) if run_for else None
    game_def = R.defenders_for_game(data.matchups, gid, "LAC") if len(data.matchups) else pd.DataFrame()
    sbox = data.player_box[(data.player_box["season"] == season) & (data.player_box["team_abbreviation"] == "LAC")
                           & (data.player_box["split"].astype(str) == "FULL")].groupby("player_name")[
        ["minutes", "fga", "fta", "tov", "oreb", "dreb", "fgm", "fg3m"]].sum().reset_index()
    sd_ = W.defenders(data.matchups, data.hustle, data.bio, season, "LAC") if len(data.matchups) and len(
        data.bio) else None
    season_def = sd_.table if sd_ is not None else None
    lvs = R.levers(factors, lines, sbox, game_def, season_def, game_units) if len(factors) else []

    # ---- the result
    opp_id_ = int(g_all.loc[gid, "opponent_id"])
    st.markdown(_matchup_banner(opp_id_, opp, row["final_margin"] > 0, int(g_all.loc[gid, "team_pts"]),
                                int(g_all.loc[gid, "opp_pts"])), unsafe_allow_html=True)
    # the scoreboard is its own white card, so it skips the panel padding and runs the full width
    st.markdown(G.scoreboard("LAC", opp, team_q, opp_q, row["final_margin"] > 0,
                             team_logo=D.logo_url(settings.team_id, dark=False),
                             opp_logo=D.logo_url(opp_id_, dark=False), team_color="#1d428a",
                             opp_color=D.team_color(opp_id_)).replace('<div class="gfx">',
                                                                      '<div class="gfx" style="padding:0">', 1),
                unsafe_allow_html=True)
    with st.container(border=True):
        if len(factors):  # the answer first: the report's headline
            st.markdown(f'<div class="verdict-head">{R.verdict(factors, lvs)}</div>', unsafe_allow_html=True)
        tag = S.LEAD_TAG.get(row["lead_class"], "")
        if tag:
            st.badge(tag, color="orange" if row["lead_class"] == "blown_lead" else "blue")
        st.markdown(f'<div class="story">{S.game_story(row, halves, att, first_half_clause=False)}</div>', unsafe_allow_html=True)

    # ---- the tiles: best, worst, the runs, turnovers
    tiles = []  # the best and toughest nights live in Who played well, ranked, so they aren't repeated here
    for run, title, tone in ((run_against, f"Biggest {opp} run", "bad"), (run_for, "Biggest Clippers run", "good")):
        if run is not None:
            who = ", ".join(short(n) for n in run.unit) if run.unit else "?"
            tiles.append(W.Verdict(title, run.label, f"{R.run_window(run)}. On the floor: {who}.", tone, "runs",
                                   ("diverge", (run.team_pts, -run.opp_pts), ("LAC", opp))))
    tiles.append(S.game_cards(row, halves, data.turnovers, focus_last)[-1])
    answer_cards(tiles)

    # ---- the replay, with the runs shaded
    heading("How it played out", "runs")
    m = D.game_margin(data.margins, gid)
    end = max(48.0, float(m["minute"].max()))
    blown = row["lead_class"] == "blown_lead"
    line_color = CLIPPERS  # the Clippers' own margin, in the Clippers' color
    show_tov = st.toggle("Show Clippers turnovers on the chart", value=True,
                         help=f"Orange diamonds are {focus}'s turnovers; gray circles are everyone else's.")
    fig = go.Figure()
    for run, color in ((run_against, "rgba(217,89,38,0.16)"), (run_for, "rgba(57,135,229,0.16)")):
        if run is not None:
            fig.add_vrect(x0=run.start / 60, x1=run.end / 60, fillcolor=color, line_width=0, layer="below",
                          annotation_text=("LAC " if not run.against else f"{opp} ") + run.label,
                          annotation_position="top left", annotation_font_size=12)
    fig.add_vline(x=24, line=dict(color=GRAY, width=1, dash="dot"))
    fig.add_hline(y=0, line=dict(color=GRAY, width=1))
    custom = np.column_stack([m["team_score"], m["opp_score"], m["period"]])
    fig.add_trace(go.Scatter(x=m["minute"], y=m["margin"], mode="lines", line=dict(color=LIGHT, width=1.5, shape="hv"),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=m["minute"], y=m["margin"], mode="lines", line=dict(color=line_color, width=2.5, shape="hv"),
        customdata=custom, name="Clippers margin",
        hovertemplate="Minute %{x:.1f}<br>LAC %{customdata[0]} – " + opp + " %{customdata[1]}"
                      "<br>Margin %{y:+d}<extra></extra>"))
    if show_tov:
        tm = S.turnover_markers(data.turnovers, data.margins, gid, focus_last)
        for is_focus, name, symbol, color, size in ((False, "Other turnovers", "circle", GRAY, 9),
                                                    (True, f"{focus_last} turnovers", "diamond", FOCUS, 12)):
            sub = tm[tm["is_focus"] == is_focus]
            fig.add_trace(go.Scatter(
                x=sub["minute"], y=sub["margin"], mode="markers", name=name,
                marker=dict(symbol=symbol, color=color, size=size, line=dict(color=BG, width=1.2)),
                customdata=np.column_stack([sub["who"], sub["sub_type"], sub["kind"], sub["pts_off"]]),
                hovertemplate="<b>%{customdata[0]}</b>: %{customdata[1]}<br>%{customdata[2]}"
                              "<br>Opponent scored %{customdata[3]} off it<extra></extra>"))
    stops = S.replay_frames(m, step_seconds=60)
    frames = []
    for t in stops:
        cut = m[m["minute"] <= t]
        last = cut.iloc[-1] if len(cut) else m.iloc[0]
        frames.append(go.Frame(
            name=f"{t:.1f}", traces=[1],
            data=[go.Scatter(x=cut["minute"], y=cut["margin"], customdata=custom[: len(cut)])],
            layout=dict(title=dict(text=f"Minute {t:.0f} · LAC {int(last['team_score'])} – "
                                        f"{opp} {int(last['opp_score'])}"))))
    fig.frames = frames
    fig.update_layout(
        title=dict(text=f"Final · LAC {int(m['team_score'].iloc[-1])} – {opp} {int(m['opp_score'].iloc[-1])}",
                   x=0, font=dict(size=15)),
        updatemenus=[dict(type="buttons", showactive=False, x=1, xanchor="right", y=1.18, direction="left", buttons=[
            dict(label="▶ Replay", method="animate",
                 args=[None, dict(frame=dict(duration=25, redraw=True), transition=dict(duration=0),
                                  fromcurrent=False, mode="immediate")]),
            dict(label="❚❚", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
        ])],
    )
    n_ot = int(row["overtime_periods"])
    fig.update_xaxes(range=[0, end + 0.8], tickvals=[0, 12, 24, 36, 48] + [50.5 + 5 * i for i in range(n_ot)],
                     ticktext=["Start", "Q2", "Half", "Q4", "End of Q4"]
                     + [("OT" if i == 0 else f"{i + 1}OT") for i in range(n_ot)])
    lim = max(10, float(m["margin"].abs().max()) + 4)
    show(fig, 430, yaxis=dict(title="Clippers ahead ↑ / behind ↓", range=[-lim, lim]))
    st.caption("Shaded: the biggest run each way. Press ▶ Replay to watch it unfold; hover a turnover for who, "
               "what and what it cost.")
    with st.expander("Inside the runs"):
        for run in (run_against, run_for):
            if run is None:
                continue
            side = f"{opp} run" if run.against else "Clippers run"
            scorers = ", ".join(f"{n} {v}" for n, v in run.opp_scorers) or "nobody"
            st.markdown(f"**{side} {run.label}** ({R.run_window(run)}). On the floor for LAC: "
                        f"{', '.join(run.unit) or '?'}. Clippers turnovers: {', '.join(run.turnovers) or 'none'}; "
                        f"missed shots: {run.misses}; {opp} offensive rebounds: {run.opp_orebs}. "
                        f"{opp} points: {scorers}.")

    # ---- what decided it, and what needed to happen
    if len(factors):
        won = row["final_margin"] > 0
        heading("What decided it" if won else "What needed to happen", "decided")
        st.markdown(f'<div class="takeaway">Compared with their average game this season '
                    f'({signed(factors.attrs["normal_margin"])} a game), here\'s where this one was better or worse.'
                    "</div>", unsafe_allow_html=True)
        fz = factors[factors["factor"] != "residual"]
        better = fz[fz["points"] >= 0.5].sort_values("points", ascending=False)
        worse = fz[fz["points"] <= -0.5].sort_values("points")
        top = float(fz["points"].abs().max() or 1)

        def ledger(rows: pd.DataFrame, color: str, title: str, empty: str) -> str:
            items = "".join(
                f'<div class="ledger-row"><div class="lname">{n}</div><div class="lbar"><span style="width:'
                f'{100 * abs(v) / top:.0f}%;background:{color}"></span></div>'
                f'<div class="lval" style="color:{text_tone(color)}">{signed(v)}</div></div>'
                for n, v in zip(rows["name"], rows["points"]))
            return (f'<div class="ledger"><div class="lhead" style="color:{text_tone(color)}">{title}</div>'
                    + (items or f'<div class="lempty">{empty}</div>') + "</div>")

        normal, final = factors.attrs["normal_margin"], factors.attrs["margin"]
        st.markdown(f'<div class="ledger-sum">A normal night: <b>{signed(normal)}</b> &nbsp;→&nbsp; this game: '
                    f'<b style="color:{GOOD_TEXT if final > 0 else BAD_TEXT}">{signed(final, 0)}</b></div>',
                    unsafe_allow_html=True)
        left_, right_ = st.columns(2, gap="large")
        left_.markdown(ledger(better, GOOD, "▲ Better than a normal night", "Nothing stood out."),
                       unsafe_allow_html=True)
        right_.markdown(ledger(worse, BAD, "▼ Worse than a normal night", "Nothing stood out."),
                        unsafe_allow_html=True)
        with st.expander("How these points are worked out"):
            st.caption("Points each part of the game was worth compared with their average game this season. Better "
                       "and worse add up to the difference between the two margins (plus a little the bookkeeping "
                       "can't place).")
        if not won and lvs:
            st.markdown("**The fixes, biggest first**")
            st.markdown('<div class="takeaway">Each number is how many points that part of the game cost them '
                        "compared with their average game this season, not the points scored. The five-man units "
                        "are different: the score while each group was on the floor.</div>", unsafe_allow_html=True)
            this_, normal_ = factors.attrs.get("this", {}), factors.attrs.get("normal", {})

            def fix_text(lv) -> str:
                if lv.units:
                    return _unit_rows(lv.units, names)
                parts = [R.stat_line(lv.factor, this_, normal_, opp)] + lv.suggestions
                return ". ".join(p for p in parts if p) + "." if any(parts) else "—"

            answer_cards([W.Verdict(lv.title, f"−{lv.points:.0f}" if lv.units else f"−{lv.points:.1f} pts", fix_text(lv),
                                    "bad", "decided") for lv in lvs], link=False, big_size="1.5rem")

    # ---- who was out, then who played
    _who_was_out(gid, opp, opp_id_, lines, opp_lines)
    _player_of_the_night(gid)
    heading("Who played well", "players")
    if len(lines):
        st.markdown('<div class="takeaway">Ranked by Game Score, a one-number summary of a box score (points, '
                    "rebounds, assists, shooting and turnovers together); 10 is a good night. The best three, and "
                    f"the toughest two among players with {TOUGH_MIN}+ minutes; everyone who played is in the Box "
                    "score at the bottom.</div>", unsafe_allow_html=True)

        def player_card(r_) -> W.Verdict:
            return W.Verdict(
                f"{r_.player_name}{' · starter' if r_.starter else ''}", f"{r_.game_score:.1f}",
                f"{int(r_.pts)} pts · {int(r_.reb)} reb · {int(r_.ast)} ast · {int(r_.tov)} TO · "
                f"{int(r_.fgm)}/{int(r_.fga)} FG in {r_.minutes:.0f} min · {signed(r_.plus_minus, 0)} on the floor.",
                "good" if r_.game_score >= 10 else "bad" if r_.game_score < 3 else "info", "players",
                ("share", max(r_.game_score, 0) / 25, 10 / 25), D.headshot_url(r_.player_id))

        ranked = list(lines.itertuples())  # player_lines sorts best Game Score first
        best3 = ranked[:3]
        # a toughest night needs real minutes: five garbage-time minutes aren't a verdict on anyone
        tough = [r_ for r_ in ranked[3:] if r_.minutes >= TOUGH_MIN][-2:]
        answer_cards([player_card(r_) for r_ in best3 + tough], link=False, big_size="1.5rem")

    # ---- who guarded whom
    mu = R.matchups_for_game(data.matchups, gid, "LAC", opp_lines) if len(data.matchups) else pd.DataFrame()
    heading("Who guarded whom", "matchups")
    if mu.empty:
        st.info("Player tracking for this game isn't published yet (it usually appears a few hours after the game).")
    else:
        st.markdown(f'<div class="takeaway">{opp}\'s top scorers, and what they scored against each Clippers '
                    "defender.</div>", unsafe_allow_html=True)
        opp_id = int(g_all.loc[gid, "opponent_id"])
        tc = D.team_color(opp_id)
        cards = []
        for (scorer, total), grp in mu.groupby(["scorer", "scorer_pts"], sort=False):
            pid = opp_lines.loc[opp_lines["player_name"] == scorer, "player_id"]
            other = int(total - grp["pts"].sum())
            rows = "".join(
                f'<div class="sc-row"><img src="{face(d) or ""}" alt=""><div class="who">Guarded by '
                f'<b>{short(d)}</b><br><span style="opacity:.65">{int(m_)}/{int(a_)} shooting, '
                f'{pp:.0f} possessions</span></div><div class="pts" style="color:{BAD_TEXT if p_ >= 10 else INK_MARK}">'
                f'{int(p_)}</div></div>'
                for d, p_, m_, a_, pp in zip(grp["defender"], grp["pts"], grp["fgm"], grp["fga"], grp["poss"]))
            cards.append(
                f'<div class="scard"><div class="sc-top" style="{_card_style(tc)}">'
                f'<img class="logo" src="{D.logo_url(opp_id, dark=not D.is_light(tc))}" alt="">'
                + (f'<img class="face" src="{D.headshot_url(int(pid.iloc[0]))}" alt="">' if len(pid) else "")
                + f'<div class="sc-name">{scorer}</div></div><div class="sc-pts">{int(total)}<span>pts</span></div>'
                + rows
                + (f'<div class="sc-foot">The other {other}: other defenders, transition or the line.</div>'
                   if other > 0 else '<div class="sc-foot"></div>') + "</div>")
        st.markdown(f'<div class="scards" style="--cols:{min(len(cards), 3)}">{"".join(cards)}</div>',
                    unsafe_allow_html=True)
        st.caption("Points scored while each Clipper was his main defender (player tracking). Fast breaks and "
                   "scrambles with no clear defender aren't counted.")

    # ---- five-man units
    if len(game_units):
        heading("Which lineups worked", "units")
        ids_by_name = {v: k for k, v in names.items()}
        gu = game_units[game_units["seconds"] >= 120].sort_values("plus_minus", ascending=False)
        show_units = pd.concat([gu.head(3), gu.tail(3)]).drop_duplicates(subset=["team"])
        rows_html = []
        for u in show_units.itertuples():
            faces = "".join(f'<img src="{D.headshot_url(ids_by_name[n])}" alt="{n}" title="{n}">' for n in u.unit
                            if n in ids_by_name)
            color = GOOD if u.plus_minus > 0 else BAD if u.plus_minus < 0 else GRAY
            small = '<span class="small-n">small sample</span>' if u.minutes < SMALL_UNIT_MIN else ""
            rows_html.append(
                f'<div class="lineup"><div class="faces">{faces}</div>'
                f'<div class="who">{", ".join(short(n) for n in u.unit)}</div>'
                f'<div class="min">{u.minutes:.0f} min{small}</div>'
                f'<div class="pm" style="color:{text_tone(color)}">{signed(u.plus_minus, 0)}</div></div>')
        st.markdown('<div class="takeaway">The best and worst five-man units (2+ minutes together): points scored '
                    "minus allowed while they shared the floor. Under 4 minutes is marked as a small sample: a "
                    "couple of possessions can swing it.</div>" + "".join(rows_html), unsafe_allow_html=True)
        with st.expander("Every unit, as a chart"):
            gu2 = gu.sort_values("plus_minus")
            fig = go.Figure(go.Bar(
                y=[", ".join(short(n) for n in u_) for u_ in gu2["unit"]], x=gu2["plus_minus"],
                orientation="h", marker_color=[GOOD if v > 0 else BAD if v < 0 else MUTED_BAR for v in gu2["plus_minus"]],
                text=[f"{signed(v, 0)} in {mm:.0f} min" for v, mm in zip(gu2["plus_minus"], gu2["minutes"])],
                textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:+d}<extra></extra>"))
            lim = float(gu2["plus_minus"].abs().max() or 1) * 1.6
            fig.add_vline(x=0, line=dict(color=INK_MARK, width=1))
            fig.update_xaxes(range=[-lim, lim], title="Points scored minus allowed with that five on the floor")
            show(fig, 90 + 32 * len(gu2), showlegend=False)

    # ---- the details
    with st.expander("What changed after halftime in this game"):
        a = att.set_index("factor")
        fig = go.Figure(go.Bar(
            x=a["points"], y=[S.FACTOR_PLAIN[f][0] for f in a.index], orientation="h",
            marker_color=[GRAY if f == "residual" else GOOD if v >= 0 else BAD for f, v in a["points"].items()],
            customdata=[S.FACTOR_PLAIN[f][1] for f in a.index],
            hovertemplate="<b>%{y}</b>: %{x:+.1f} pts<br>%{customdata}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.add_vline(x=0, line=dict(color=GRAY, width=1))
        show(fig, 300, xaxis_title=f"Points vs the first half (total {signed(a['margin_change'].iloc[0], 0)})")
    with st.expander("Box score"):
        cols = ["player_name", "starter", "minutes", "pts", "reb", "ast", "stl", "blk", "tov", "pf", "fgm", "fga",
                "fg3m", "fg3a", "ftm", "fta", "plus_minus", "game_score"]
        st.dataframe(with_photos(lines[cols].round(1)), hide_index=True, width="stretch", column_config=PHOTO_COL)
        if len(game_def):
            st.markdown("**Each Clippers defender's night (tracking)**")
            st.dataframe(with_photos(game_def[["def_player", "main_assignment", "poss", "pts", "fgm", "fga"]].round(1),
                                     "def_player"), hide_index=True, width="stretch", column_config=PHOTO_COL)
    with st.expander("Before vs after halftime: every stat (table)"):
        st.dataframe(D.game_half_table(data.game_halves, gid), hide_index=True, width="stretch",
                     column_config={"stat": st.column_config.TextColumn("", width="medium")})
    with st.expander("Every Clippers turnover in this game"):
        st.dataframe(with_photos(D.game_turnovers(data.turnovers, gid), "player"), hide_index=True, width="stretch",
                     column_config=PHOTO_COL)
    final_ = int(row["final_margin"])
    next_step(ctx.pages["answer"], f"{'Won' if final_ > 0 else 'Lost'} by {abs(final_)}. Why the second half keeps "
                                   "deciding Clippers games, across the whole season:")
    fill_toc(nav_)


TAPE = [  # the matchup, row by row: (label, the Clippers' stat, the opponent's stat it runs into); ranks, 1st = best
    ("Overall (net rating)", "net", "net"),
    ("Clippers scoring vs their defense", "ortg", "drtg"),
    ("Clippers defense vs their scoring", "drtg", "ortg"),
    ("Clippers shooting vs their shooting defense", "efg", "opp_efg"),
    ("Clippers shooting defense vs their shooting", "opp_efg", "efg"),
    ("Clippers ball security vs their pressure", "tov_pct", "opp_tov_pct"),
    ("Clippers pressure vs their ball security", "opp_tov_pct", "tov_pct"),
    ("Clippers offensive boards vs their defensive boards", "oreb_pct", "opp_oreb_pct"),
    ("Clippers defensive boards vs their offensive boards", "opp_oreb_pct", "oreb_pct"),
    ("Clippers free throws vs their fouling", "ft_rate", "opp_ft_rate"),
]


def _line_text(p: pd.Series) -> str:
    fg = f"{int(p.fgm)}/{int(p.fga)} FG" + (f" · {int(p.fg3m)}/{int(p.fg3a)} 3PT" if p.fg3a else "")
    return f'{fg} · {p.minutes:.0f} min · {signed(p.plus_minus, 0)} on the floor{" · starter" if p.starter else ""}'


def _matchup_banner(opp_id: int, opp: str, won: bool, pts: int, opp_pts: int) -> str:
    """A played game's banner: the Clippers on their blue, the opponent on their own color, the result between."""
    ctx = current()
    names_ = dict(zip(ctx.data.league_periods["team_id"].astype(int), ctx.data.league_periods["team_name"]))
    top, deep, ink = D.card_colors(D.team_color(opp_id))
    return (f'<div class="matchup" style="--tc:{top};--td:{deep};--ink:{ink}">'
            f'<div class="mu-side lac"><img src="{D.logo_url(ctx.settings.team_id)}" alt=""><span>LA Clippers</span></div>'
            f'<div class="mu-res {"w" if won else "l"}">{"W" if won else "L"} {pts}-{opp_pts}</div>'
            f'<div class="mu-side opp"><span>{names_.get(opp_id, opp)}</span>'
            f'<img src="{D.logo_url(opp_id, dark=ink == D.CARD_LIGHT_INK)}" alt=""></div></div>')


def _pair_card(kicker: str, player_id: int | None, name: str, line: str, body: str) -> str:
    """One of the two side-by-side cards: a label, the headshot in a banner, the name and line, then the body."""
    photo = (f'<img src="{D.headshot_url(player_id, small=False)}" alt="">' if player_id is not None else "")
    tone = "best" if kicker == "Player of the night" else "mip"
    return (f'<div class="pair-card"><div class="pc-kicker {tone}">{kicker}</div><div class="pair-photo">{photo}</div>'
            f'<div class="pair-body"><div class="hc-name">{name}</div>'
            + (f'<div class="hc-n">{line}</div>' if line else "") + f'{body}</div></div>')


def _card_body(s: R.Standout, lead: str) -> str:
    """What both cards show, in the same order: a sentence, tonight against his season, then the three notes."""
    rows = "".join(f'<tr class="{"up" if up else ""}"><th>{k}</th><td>{now}</td><td>{avg}</td></tr>'
                   for k, now, avg, up in s.rows)
    li = lambda xs: "".join(f"<li>{x}</li>" for x in xs)  # noqa: E731
    return (f'<p class="mip-lead">{lead}</p><table class="mip-table"><thead><tr><th></th><th>Tonight</th>'
            f'<th>His season</th></tr></thead><tbody>{rows}</tbody></table><div class="potn-notes">'
            f'<div><h4>What he did well</h4><ul>{li(s.did_well)}</ul></div>'
            f'<div><h4>Against his last five</h4><ul>{li(s.improved)}</ul></div>'
            + (f'<div><h4>Before and after halftime</h4><p>{s.halves}</p></div>' if s.halves else "") + '</div>')


def _player_of_the_night(gid: str) -> None:
    """The game's best Clipper (left) and its most improved (right), side by side in matching cards."""
    ctx = current()
    data = ctx.data
    s = R.player_of_the_night(data.player_box, data.games, gid, "LAC")
    if s is None:
        return
    heading("Players of the night", "potn")
    gs = f"<b>{s.line.game_score:.1f}</b>"
    if s.season_gs is None:
        lead = f"The team's best Game Score, {gs}, in his first game for the Clippers this season."
    else:
        lead = ((f"{s.best}: the" if s.best else "The") + f" team's best Game Score, {gs}, against his season "
                f"average of {s.season_gs:.1f}.")
    left = _pair_card("Player of the night", s.player_id, s.player_name, _line_text(s.line), _card_body(s, lead))

    m = R.most_improved(data.player_box, data.games, gid, "LAC", skip=s.player_id)
    if m is None:
        right = _pair_card("Most improved", None, "No pick tonight", "",
                           '<p class="mip-lead">Nobody else has an earlier game this season to compare with.</p>')
    else:
        q, jump = m.line, m.line.game_score - m.season_gs
        if jump > 0:
            lead = ((f"{m.best}: a" if m.best else "A") + f" Game Score of <b>{q.game_score:.1f}</b>, {jump:.1f} "
                    f"above his season average of {m.season_gs:.1f}.")
        else:
            lead = (f"Nobody beat his usual tonight. He came closest, with a Game Score of <b>{q.game_score:.1f}</b> "
                    f"against his season average of {m.season_gs:.1f}.")
        right = _pair_card("Most improved", m.player_id, m.player_name, _line_text(q), _card_body(m, lead))
    stars = f" ({', '.join(m.stars)})" if m is not None and m.stars else ""
    st.markdown(
        f'<div class="pair">{left}{right}</div><p class="pair-note">Player of the night: the top Game Score among '
        f'players with {R.POTN_MIN_MINUTES}+ minutes. Most improved: the biggest step up from his own season '
        f'average, measured against his usual ups and downs, from anyone but the team\'s {R.MIP_STARS} leading '
        f'players{stars} and the Player of the night. Game Score counts points, shooting, rebounds, assists, steals, '
        f'blocks, turnovers and fouls. "His season" is his earlier games for the Clippers this season; bold rows '
        f'are the ones he beat.</p>', unsafe_allow_html=True)


def _faces(lean: list[tuple[str, int, str]]) -> str:
    """Small round headshots with name and the stat behind each pick."""
    return "".join(
        f'<div class="lean"><img src="{D.headshot_url(pid)}" alt=""><div><b>{short(name)}</b>'
        f'<br><span>{stat}</span></div></div>' for name, pid, stat in lean)


def _rating_line(who: str, t: pd.Series) -> str:
    """A net rating in words: "They're outscored by 5.7 points per 100 possessions (24th of 30): they score 110.2
    (20th) and allow 115.9 (25th)." """
    net = float(t["net"])
    lead = (f"{who} outscore teams by {net:.1f}" if net >= 0 else f"{who}'re outscored by {-net:.1f}")
    return (f"{lead} points per 100 possessions ({P._ord(t['net_rank'])} of 30): they score {t['ortg']:.1f} "
            f"({P._ord(t['ortg_rank'])}) and allow {t['drtg']:.1f} ({P._ord(t['drtg_rank'])}).")


def _card_style(team_hex: str) -> str:
    """CSS variables for a team-colored card header whose text reads at 4.5:1 or better (D.card_colors)."""
    top, deep, ink = D.card_colors(team_hex)
    return f"--tc:{top};--td:{deep};--ink:{ink}"


TOUGH_MIN = 12  # minutes before a night can be called one of the toughest


def _out_row(name: str, player_id, status: str, reason: str, note: str, right: str = "") -> str:
    """One player on an injury report: face, name, status, the report's reason, and a line about him."""
    pic = D.headshot_url(int(player_id), small=True) if pd.notna(player_id) else face(name)
    return ('<div class="sc-row">' + (f'<img src="{pic}" alt="">' if pic else '<span class="o-blank"></span>')
            + f'<div class="who"><b>{name}</b> <span class="o-status o-{status.lower()}">{status}</span><br>'
            f'<span style="opacity:.65">{reason}</span><br><span class="o-why">{note}</span></div>'
            f'<div class="pts">{right}</div></div>')


def _out_card(team: str, logo: str, color: str, right: str, rows: list[str]) -> str:
    """A team's injury-report card: a team-colored header, then one row per player."""
    return (f'<div class="scard"><div class="o-top" style="{_card_style(color)}">'
            f'<img src="{logo}" alt=""><span>{team}</span><b>{right}</b></div>'
            + ("".join(rows) or '<div class="sc-foot">Nobody listed.</div>') + '<div class="sc-foot"></div></div>')


def _reason(text: str | None) -> str:
    return re.sub(r"^Injury/Illness\s*-\s*", "", text or "").strip() or "Not given"


def _who_was_out(gid: str, opp: str, opp_id: int, lines: pd.DataFrame, opp_lines: pd.DataFrame) -> None:
    """A played game: who was on the league's last injury report before tip-off, and whether each one played."""
    ctx = current()
    data, tid, season_now = ctx.data, ctx.settings.team_id, ctx.season_now
    gi = data.game_injuries
    rep = gi[(gi["game_id"] == gid) & gi["status"].isin(A.STATUS_WEIGHT)
             & ~gi["reason"].fillna("").str.startswith("G League")] if len(gi) else gi
    if gi.empty or not (gi["game_id"] == gid).any():
        return  # no report kept for this game (an older season, or one the league didn't post)
    heading("Who was out", "missing")
    st.markdown("<div class='takeaway'>From the NBA's last injury report before tip-off, and whether each player "
                "ended up playing.</div>", unsafe_allow_html=True)
    season_prev = ctx.season_prev
    allp = data.player_season.assign(k=lambda d: d["player_name"].map(A.name_key))
    now = allp[allp["season"] == season_now]
    prev = allp[allp["season"] == season_prev].sort_values("gp").drop_duplicates("k", keep="last").set_index("k")
    ids = dict(zip(allp["k"], allp["player_id"]))
    if len(data.roster):
        ids.update(zip(data.roster["player_name"].map(A.name_key), data.roster["player_id"]))

    def card(team_name: str, team: str, title: str, logo: str, color: str, box: pd.DataFrame) -> str:
        played = {A.name_key(n): r for n, r in zip(box["player_name"], box.itertuples())}
        avg = now[now["team_abbreviation"] == team].set_index("k")
        rows, sat = [], 0
        for r in rep[rep["team_name"] == team_name].itertuples():
            k = A.name_key(r.player_name)
            if k in played:
                b = played[k]
                note = f"Played anyway: {b.minutes:.0f} min, {int(b.pts)} pts."
            else:
                sat += 1
                note = "Didn't play."
            if k in avg.index:
                note += f" Averages {avg.loc[k, 'pts']:.1f} pts in {avg.loc[k, 'min']:.0f} min this season."
            elif k in prev.index:
                note += (f" Hasn't played this season; averaged {prev.loc[k, 'pts']:.1f} pts in "
                         f"{prev.loc[k, 'min']:.0f} min last season.")
            else:
                note += " Hasn't played this season."
            rows.append(_out_row(r.player_name, ids.get(k), r.status, _reason(r.reason), note))
        return _out_card(title, logo, color, f"{sat} sat out" if rows else "", rows)

    oc = D.team_color(opp_id)
    names_ = {int(t): n for t, n in zip(data.league_periods["team_id"], data.league_periods["team_name"])}
    st.markdown('<div class="scards" style="--cols:2">'
                + card(names_.get(tid, "LA Clippers"), "LAC", "Clippers", D.logo_url(tid, dark=True), "#1d428a", lines)
                + card(names_.get(opp_id, ""), opp, names_.get(opp_id, opp), D.logo_url(opp_id, dark=not D.is_light(oc)),
                       oc, opp_lines)
                + "</div>", unsafe_allow_html=True)


def _whos_out(pv, opp_id: int) -> None:
    """Both teams' players on the league's injury report for this game, with what each one's absence is worth."""
    ctx = current()
    tid = ctx.settings.team_id
    section("Who's out", "out",
            "From the NBA's official injury report. Each player's value is how much his team's scoring margin "
            "changes when he sits, counting only the part of him already in the team's numbers.")
    if not pv.injury_report:
        st.info("The league hasn't posted an injury report for this game yet (it comes out the day before). Until "
                "then the odds assume both teams at their usual strength.", icon=":material/schedule:")
        return

    def card(team: str, logo: str, color: str, out: pd.DataFrame) -> str:
        total = min(float(out["expected"].sum()), A.TEAM_CAP) if len(out) else 0.0
        rows = []
        # G League assignments and two-way call-ups aren't injuries and never move the odds: one line for them all
        g_league = out[out["reason"].fillna("").str.startswith("G League")] if len(out) else out
        for r in out.drop(index=g_league.index).itertuples():
            reason = _reason(r.reason)
            note = A.explain(r)
            if r.expected >= 0.05:
                note += (f" Worth {r.worth:.1f} pts" + (f", counted at {A.STATUS_WEIGHT[r.status]:.0%} because he's "
                                                       f"{r.status.lower()}" if r.status != "Out" else "") + ".")
            rows.append(_out_row(r.player_name, r.player_id, r.status, reason, note,
                                 "−" + format(r.expected, ".1f") if r.expected >= 0.05 else ""))
        if len(g_league):
            rows.append(f'<div class="sc-foot">Also listed, on G League assignment or two-way deals (no effect on the '
                        f'odds): {", ".join(g_league["player_name"])}.</div>')
        return _out_card(team, logo, color, "−" + format(total, ".1f") + " pts" if total >= 0.05 else "no effect",
                         rows)

    oc = D.team_color(opp_id)
    st.markdown('<div class="scards" style="--cols:2">'
                + card("Clippers", D.logo_url(tid, dark=True), "#1d428a", pv.team_out)
                + card(pv.opponent_name, D.logo_url(opp_id, dark=not D.is_light(oc)), oc, pv.opp_out) + "</div>",
                unsafe_allow_html=True)
    st.caption(f"Out counts fully, Doubtful {A.STATUS_WEIGHT['Doubtful']:.0%}, Questionable "
               f"{A.STATUS_WEIGHT['Questionable']:.0%}. Value: on/off (team margin per 48 minutes with him on the "
               f"floor minus off it, this season and last, shrunk toward zero), times his share of the minutes "
               f"already in the team rating; never negative, at most {A.PLAYER_CAP:.0f} points a player and "
               f"{A.TEAM_CAP:.0f} a team. Late scratches after the morning update aren't included.")


def _reset_keys(keys: list[str]) -> None:
    """Switch every game-plan key off (the odds go back to the forecast)."""
    for k in keys:
        st.session_state[k] = False


def _pct(v: float) -> str:
    return f"{v:.0%}"


def _odds_check() -> None:
    """How good are the odds? The saved odds once games are graded, and the rebuilt ones for the season so far."""
    ctx = current()
    data = ctx.data
    rebuilt = O.rebuild(data.schedule, data.league_periods, ctx.season_now, ctx.season_prev, ctx.settings.team_id)
    g = O.grade(rebuilt)
    if g is None:
        return
    kept = O.saved(data.odds_log, data.games[data.games["season"] == ctx.season_now]) if len(data.odds_log) else None
    gk = O.grade(kept) if kept is not None else None
    base = f"picking the Clippers to {g.baseline_side} every game"
    verdict = ("better than" if g.right > g.baseline_right else "the same as" if g.right == g.baseline_right
               else "worse than")
    lean = g.calibration.assign(gap=g.calibration["actual"] - g.calibration["predicted"])
    kind = ("too kind to the Clippers: in every range they won less often than the odds said" if (lean["gap"] < 0).all()
            else "too hard on the Clippers: in every range they won more often than the odds said"
            if (lean["gap"] > 0).all() else "off in both directions, depending on the range")
    section("How good are these odds?", "oddscheck",
            f"Rebuilt for the {g.games} games played so far, the odds picked the winner in <b>{g.right}</b> "
            f"({_pct(g.right / g.games)}): {verdict} {base} ({g.baseline_right}). They've been {kind}.")
    left, right = st.columns([1.6, 1], gap="large", vertical_alignment="center")
    with left:
        cal = g.calibration
        fig = go.Figure()
        fig.add_trace(go.Bar(x=cal["bucket"], y=cal["predicted"], name="The odds said", marker_color=LIGHT,
                             text=[_pct(v) for v in cal["predicted"]], textposition="outside", cliponaxis=False,
                             hovertemplate="%{x}: odds averaged %{y:.0%}<extra></extra>"))
        fig.add_trace(go.Bar(x=cal["bucket"], y=cal["actual"], name="They actually won", marker_color=CLIPPERS,
                             text=[_pct(v) for v in cal["actual"]], textposition="outside", cliponaxis=False,
                             customdata=cal["games"],
                             hovertemplate="%{x}: won %{y:.0%} of %{customdata} games<extra></extra>"))
        fig.update_xaxes(ticktext=[f"{b}<br>({n} game{'s' if n != 1 else ''})" for b, n in zip(cal["bucket"], cal["games"])],
                         tickvals=cal["bucket"], title="Win chance before the game")
        fig.update_yaxes(range=[0, 1.12], tickformat=".0%", title="")
        show(fig, 320, barmode="group")
    with right:
        rows = [("Picked the winner", f"{g.right} of {g.games}"),
                (f"Picking the Clippers to {g.baseline_side} every game", f"{g.baseline_right} of {g.games}"),
                ("Average miss (Brier score)", f"{g.brier:.3f}"), ("A coin flip's", "0.250")]
        saved_line = (f"Saved before tip-off: <b>{gk.right} of {gk.games}</b> picked right "
                      f"(Brier {gk.brier:.3f})." if gk is not None else
                      "From now on, each refresh saves the odds before tip-off, and those games are graded here as "
                      "they're played.")
        st.markdown('<div class="cmp race"><div class="cmp-title">The scorecard</div>'
                    + "".join(f'<div class="race-row"><span>{k}</span><b>{v}</b></div>' for k, v in rows)
                    + f'<div class="race-need">{saved_line}</div></div>', unsafe_allow_html=True)
    st.caption("Rebuilt odds: the same model run again for each past game using only results from before it, with "
               "each team's average score margin in place of the possession ratings the live odds use, and no injury "
               f"report, so they're close to what the site would have said, not a copy. {g.games} games is a small "
               "sample: a few results can move every number here. Brier score: the average squared gap between the "
               "chance and the result (0 is perfect).")


def _game_plan(game: pd.Series, pv, teams: pd.DataFrame, shooting: float | None) -> None:
    """An upcoming game: the odds, a checklist of keys that updates them, matchups, and the tale of the tape."""
    ctx = current()
    data = ctx.data
    focus_last = ctx.focus_last
    season_now = ctx.season_now
    settings = ctx.settings
    tid = settings.team_id
    tip = game["tipoff_utc"].tz_convert("America/Los_Angeles")
    opp_id = int(game["away_id"] if pv.home else game["home_id"])
    st.markdown(f'<div class="kicker">{tip:%a %b} {tip.day} · {tip:%I:%M %p}'.replace(" 0", " ") + " PT · "
                f'{pv.arena} · {"home" if pv.home else "away"}</div>'
                f'<div class="hero">Clippers {"vs" if pv.home else "at"} {pv.opponent_name}</div>',
                unsafe_allow_html=True)
    lac, opp = pv.lac, pv.opp
    players = _plan_players(pv)
    misc = data.team_misc[data.team_misc["season"] == season_now] if len(data.team_misc) else pd.DataFrame(
        columns=["team_id", "opp_pts_paint"])
    keys = GP.game_plan(pv, teams, misc, players, shooting)
    gone, new = D.roster_changes(data.roster, data.player_box, data.games, season_now, "LAC")

    # ---- the odds, live with the keys picked below
    odds = st.empty()
    h2h = P.head_to_head(data.games, season_now, pv.opponent)
    played = data.games[(data.games["season"] == season_now)].sort_values("game_date")
    w_, l_ = int((played["result"] == "W").sum()), int((played["result"] == "L").sum())
    last5 = played.tail(5)
    record = f" Record {w_}-{l_}" + (f", {int((last5['result'] == 'W').sum())}-{int((last5['result'] == 'L').sum())} "
                                    "in the last 5." if len(played) > 5 else ".")
    tiles = [
        W.Verdict("Clippers this season", signed(lac["net"]), _rating_line("They", lac) + record,
                  "bad" if lac["net"] < 0 else "good", "plan", ("rank", int(lac["net_rank"]), 30), D.logo_url(tid)),
        W.Verdict(f"{pv.opponent} this season", signed(opp["net"]), _rating_line("They", opp),
                  "bad" if opp["net"] > lac["net"] else "good", "plan", ("rank", int(opp["net_rank"]), 30),
                  D.logo_url(opp_id)),
    ]
    if len(h2h):
        wins = int((h2h["result"] == "W").sum())
        tiles.append(W.Verdict(
            "Against them this season", f"{wins}-{len(h2h) - wins}",
            "; ".join(f"{r.game_date:%b} {r.game_date.day} {'vs' if r.is_home else 'at'} {pv.opponent}: "
                      f"{'won' if r.result == 'W' else 'lost'} {int(r.team_pts)}-{int(r.opp_pts)}"
                      for r in h2h.itertuples()) + ".", "info", "plan"))

    section(f"How to beat the {pv.opponent_name.split(' ')[-1]}", "plan",
            "The keys to this game from both teams' season numbers. Switch them on and the win chance updates "
            "right here.")
    if gone or new:  # the players named below come from today's roster only
        st.caption("Players named here are on today's roster and not listed out."
                   + (f" No longer with the team: {', '.join(gone)}." if gone else "")
                   + (f" New: {', '.join(new)}, named once they've played {D.NEW_MINUTES} Clippers minutes."
                      if new else ""))
    live = st.empty()  # the running win chance, filled once the keys are read
    chosen = []
    if keys:
        for j, k in enumerate(keys):
            with st.container(border=True, key=f"key_{k.kind}"):
                c1, c2, c3 = st.columns([1.15, 2.4, 1.45], vertical_alignment="center", gap="medium")
                on = c1.toggle(k.title, value=False, key=f"plan_{game['game_id']}_{k.kind}")
                c1.markdown(f'<div class="kval">+{k.points:.1f} pts a game<br><span>{k.chance:.0%} to win with '
                            f"this alone</span></div>", unsafe_allow_html=True)
                c2.markdown(f'<div class="kwhy">{k.why}</div>', unsafe_allow_html=True)
                c3.markdown(_faces(k.lean_on), unsafe_allow_html=True)
                if on:
                    chosen.append(k)
        st.caption("Keys overlap a little (a turnover avoided can also be a shot that misses), so several together "
                   "are a best case.")
    else:
        st.write("Nothing in either team's numbers points to a specific key: it's about playing their usual game.")
    pts = sum(k.points for k in chosen)
    chance = P.win_chance(pv.margin + pts)
    if keys:  # feedback where the switches are, not only in the odds bar a screen above
        with live.container():
            left_, right_ = st.columns([5, 1], vertical_alignment="center")
            left_.markdown(
                '<div class="odds-live" aria-live="polite">Forecast <b>' + f"{pv.chance:.0%}</b>"
                + (f' <span class="arrow">→</span> if they do {"this" if len(chosen) == 1 else "these"}: '
                   f'<b class="up">{chance:.0%}</b> <span class="hint">({len(chosen)} '
                   f'key{"s" if len(chosen) != 1 else ""}, +{pts:.1f} pts a game; a what-if, not the forecast)</span>'
                   if chosen else '<span class="hint">switch on a key below to see what it&#39;s worth</span>')
                + "</div>", unsafe_allow_html=True)
            if chosen:
                right_.button("Reset keys", icon=":material/restart_alt:", key=f"reset_{game['game_id']}",
                              on_click=_reset_keys, args=([f"plan_{game['game_id']}_{k.kind}" for k in keys],),
                              width="stretch", type="tertiary")
    with odds.container():
        picture(G.odds_bar("LAC", pv.opponent, pv.chance, pv.margin, team_logo=D.logo_url(tid, dark=False),
                           opp_logo=D.logo_url(opp_id, dark=False)), max_width="900px")
        st.markdown(f'<div class="odds-note">The forecast: <b>{pv.chance:.0%}</b>. Models this simple pick about two '
                    "in three NBA games right.</div>"
                    + (f'<div class="odds-note">Injuries: {abs(pv.injury_edge):.1f} points in '
                       f'{"the Clippers&#39;" if pv.injury_edge > 0 else pv.opponent + "&#39;s"} favor, already '
                       f'included (both at full strength: {P.win_chance(pv.margin - pv.injury_edge):.0%}). '
                       '<a href="#out">Who&#39;s out</a></div>' if abs(pv.injury_edge) >= 0.5 else ""),  # under half a point is noise
                    unsafe_allow_html=True)
        answer_cards(tiles, link=False)

    _whos_out(pv, opp_id)  # after the keys, so the odds and the keys sit together

    # ---- matchups
    # 30+ tracked possessions, so there are enough Clippers to give each scorer his own (the biggest scorer picks
    # first from the 100+ group; see who_to_watch)
    defenders = W.defenders(data.matchups, data.hustle, data.bio, season_now, "LAC",
                            min_poss=30) if len(data.matchups) else None
    watch = P.who_to_watch(data.player_season, data.bio, season_now, pv.opponent,
                           D.on_roster(defenders.table, data.roster) if defenders is not None else None)
    longs = P.long_rotation(data.player_season, data.bio, season_now, pv.opponent)
    if len(watch):
        section("Matchups: who guards their scorers", "watch",
                f"{pv.opponent}'s top scorers this season, and a different Clipper for each. Size comes first: among "
                "the Clippers close to his size, the one allowing the fewest points per possession (player tracking), "
                "with the biggest scorer choosing first.")
        tc = D.team_color(opp_id)
        cards = []
        for r in watch.itertuples():
            size = (f"{G._ft_in(r.height_in)}, {r.weight_lb:.0f} lb · " if pd.notna(r.height_in)
                    and pd.notna(r.weight_lb) else "")
            listed = (pv.opp_out[pv.opp_out["player_name"].map(A.name_key) == A.name_key(r.player_name)]
                      if len(pv.opp_out) else pv.opp_out)
            flag = (f'<span class="o-status o-{listed.iloc[0]["status"].lower()}" style="margin-left:.4rem">'
                    f'{listed.iloc[0]["status"]} tonight</span>' if len(listed) else "")
            guard = ""
            if r.guard_with:
                vs = ""
                if pd.notna(r.guard_pts100) and defenders is not None:
                    avg = defenders.team_pts100
                    vs = (f"allows {r.guard_pts100:.0f} pts per 100 possessions (team average: {avg:.0f})"
                          if r.guard_pts100 <= avg else
                          # the size match isn't a stopper: say so rather than imply he is
                          f"the closest size match, though he allows {r.guard_pts100:.0f} pts per 100 possessions, "
                          f"more than the team average ({avg:.0f}): no Clipper near his size has done better")
                guard = (f'<div class="sc-row"><img src="{face(r.guard_with) or ""}" alt=""><div class="who">'
                         f'Guard him with <b>{r.guard_with}</b><br><span style="opacity:.65">{vs}</span></div></div>')
            cards.append(
                f'<div class="scard"><div class="sc-top" style="{_card_style(tc)}">'
                f'<img class="logo" src="{D.logo_url(opp_id, dark=not D.is_light(tc))}" alt="">'
                f'<img class="face" src="{D.headshot_url(int(r.player_id))}" alt="">'
                f'<div class="sc-name">{r.player_name}</div></div>'
                f'<div class="sc-pts">{r.pts:.1f}<span>ppg</span>{flag}</div>'
                f'<div class="sc-foot" style="padding-top:.1rem">{size}{r.reb:.1f} reb, {r.ast:.1f} ast in '
                f'{r.min:.0f} min</div>{guard}<div class="sc-foot"></div></div>')
        st.markdown(f'<div class="scards" style="--cols:{min(len(cards), 3)}">{"".join(cards)}</div>',
                    unsafe_allow_html=True)
        focus_here = (not len(data.roster) or A.name_key(settings.focus_player)
                      in set(data.roster["player_name"].map(A.name_key)))
        if len(longs) >= P.LONG_ROTATION and focus_here:
            st.warning(f"{pv.opponent} plays {len(longs)} players between 6'6\" and 6'10\" in its top eight "
                       f"({', '.join(longs)}). {focus_last} turns it over about twice as often against defenders "
                       "that size: get him the ball on the move or off screens.", icon=":material/height:")
        elif longs:
            st.caption(f"{pv.opponent}'s 6'6\"-6'10\" rotation players: {', '.join(longs)}.")

    # ---- tale of the tape
    section("Tale of the tape", "tape", "Each Clippers strength against the part of their game it runs into, as "
            "league ranks (1st = best). Further right is better; the gap shows who has the edge.")
    fig = go.Figure()
    labels = [x[0] for x in TAPE]
    for name, row_, color, where, pick in (("LAC", lac, CLIPPERS, "top center", 1),
                                           (pv.opponent, opp, LIGHT, "bottom center", 2)):
        cols_ = [t[pick] for t in TAPE]
        fig.add_trace(go.Scatter(
            x=[row_[f"{c}_rank"] for c in cols_], y=labels, mode="markers+text", name=name,
            text=[P._ord(row_[f"{c}_rank"]) for c in cols_], textposition=where,
            marker=dict(color=color, size=14, line=dict(color=BG, width=1.5)),
            hovertemplate="%{y}: %{text}<extra>" + name + "</extra>"))
    for lab, c, oc in TAPE:
        fig.add_shape(type="line", x0=lac[f"{c}_rank"], x1=opp[f"{oc}_rank"], y0=lab, y1=lab,
                      line=dict(color=LIGHT, width=3), layer="below")
    fig.update_xaxes(range=[31, 0], tickvals=[30, 20, 10, 1], ticktext=["30th", "20th", "10th", "1st"],
                     title="League rank this season")
    fig.update_yaxes(autorange="reversed")
    show(fig, 90 + 58 * len(TAPE))  # room above and below each row, so the two rank labels never touch

    _odds_check()

    with st.expander("How the odds and the game plan are worked out"):
        st.markdown(
            f"- **Team strength** is points scored minus allowed per 100 possessions this season, blended with last "
            f"season's while the sample is small: (games x this season + {P.PRIOR_GAMES} x last season) / "
            f"(games + {P.PRIOR_GAMES}).\n"
            f"- **Expected margin** = the difference in strength x expected possessions / 100, plus "
            f"{P.HOME_POINTS:.0f} points for the home team.\n"
            f"- **Win chance** treats the final margin as landing within about {P.MARGIN_SD:.1f} points of that, the "
            "usual spread of an NBA game.\n"
            "- **Keys** only appear when the numbers point to them; each rule (and how its points are counted) is "
            "written at the top of src/courtside/analysis/gameplan.py.\n"
            f"- **Injuries:** each player on the NBA's injury report counts for his on/off value times the share "
            f"of him already in his team's rating (Out 100%, Doubtful {A.STATUS_WEIGHT['Doubtful']:.0%}, "
            f"Questionable {A.STATUS_WEIGHT['Questionable']:.0%}), at most {A.PLAYER_CAP:.0f} points a player and "
            f"{A.TEAM_CAP:.0f} a team. Who's out lists each one.\n"
            "- It doesn't know about rest or travel, and isn't betting advice. Models this simple pick roughly two in "
            "three NBA games correctly.")
        st.dataframe(teams[["team_name", "gp", "net", "prior_net", "blend_net", "pace"]].sort_values(
            "blend_net", ascending=False).round(1), hide_index=True, width="stretch")
