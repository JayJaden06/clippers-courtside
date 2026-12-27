"""Blown leads: why they lose leads after halftime, ranked, with the theories checked.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from courtside.viz import dashboard_data as D
from courtside.viz import graphics as G
from courtside.viz import halftime as H
from courtside.viz import story as S
from courtside.viz import whatnow as W
from courtside.web.context import current
from courtside.web.theme import BAD, GOOD, GRAY, H1C, INK_MARK, MUTED_BAR, signed
from courtside.web.ui import TOC_LABELS, answer_cards, hero_court, compare_panel, fill_toc, glossary_button, heading, next_step, picture, section, show, toc_slot


NOISE = 0.3  # points a game: below this a part of the game can't be told from noise in a small sample
SETTLED_GAMES = 25  # before this many games, the ranking carries a small-sample caveat


STATUS_BADGE = {S.NEW: "orange", S.SAME: "violet", S.SIMILAR: "gray", S.BETTER: "blue"}


VERDICT_MARK = {"Worse than last season": "▼ Worse than last season", "Better than last season": "▲ Better than last season",
                "About the same": "= About the same"}


SHOTS_SAID = {"At the rim": "shots at the rim", "Short range": "short-range shots", "Mid-range": "mid-range shots",
              "Three": "threes"}
SHOT_SAME = 0.01  # within a percentage point a zone counts as steady


def _headline(h1: float, top: str | None) -> str:
    """The page's headline, from the first-half margin and the top reason: it says what the numbers say."""
    first = ("They're ahead for a half." if h1 >= 2.5 else "They're about even for a half." if h1 > -2.5
             else "They're behind early.")
    then = {"shooting": "Then the shots stop falling.", "opp_shooting": "Then opponents start scoring.",
            "turnovers": "Then the ball gets loose.", "rebounding": "Then the boards slip away.",
            "free_throws": "Then the fouls pile up."}.get(top or "", "Then it falls apart.")
    return f"{first} {then}"


def _shots_title(tbl: pd.DataFrame, side: str) -> str:
    """The shot section's title, from the zones: a claim only when a zone actually moved."""
    z = D.shot_zones(tbl, str(tbl["season"].iloc[0]))
    ch = z["mean_h2"] - z["mean_h1"]
    if side == "opp":
        return "Where opponents start scoring" if ch.max() > SHOT_SAME else "Opponents' shots, half by half"
    return "Where the shots stop falling" if ch.min() < -SHOT_SAME else "Their own shots, half by half"


def _shot_section(tbl: pd.DataFrame, side: str, cost: float | None = None) -> None:
    """A half-by-half shot map with its zone panel and a takeaway written from the zones."""
    season = str(tbl["season"].iloc[0])
    z = D.shot_zones(tbl, season)
    ch = (z["mean_h2"] - z["mean_h1"]).sort_values()
    who = "Opponents'" if side == "opp" else "Their"
    moved = ch.index[-1] if side == "opp" else ch.index[0]  # the biggest jump in make rate
    steady = ch.abs().idxmin()
    # what each zone's change is worth: make-rate change x shots a game after halftime x points a make
    n_g_ = max(tbl["game_id"].nunique(), 1)
    worth = pd.Series({zn: (r.mean_h2 - r.mean_h1) * r.size_h2 / n_g_ * (3 if zn == "Three" else 2)
                       for zn, r in z.iterrows()})
    costly = worth.idxmax() if side == "opp" else worth.idxmin()  # the zone that cost the Clippers the most points
    if abs(ch[moved]) > SHOT_SAME:
        def said(zn: str) -> str:
            return (f"<b>{SHOTS_SAID[zn]}</b> go from {z.loc[zn, 'mean_h1']:.0%} before halftime to "
                    f"<b>{z.loc[zn, 'mean_h2']:.0%}</b> after")
        # ``cost``: what this side's shooting costs in section 1's ranking, so the zone and the total read as one
        whose = "opponents' shooting" if side == "opp" else "their own shooting"
        of_all = (f" of the {cost:.1f} that {whose} costs in all" if cost and cost >= abs(worth[costly]) + 0.05
                  else "")
        # the rest of that total: the other zones, plus a shift toward the rim when there is one
        rim = z.loc["At the rim"] if "At the rim" in z.index else None
        if of_all and rim is not None and rim["size_h2"] >= 1.15 * rim["size_h1"]:
            of_all += (f"; the rest comes from the other zones and from more shots at the rim "
                       f"({rim['size_h1'] / n_g_:.1f} → {rim['size_h2'] / n_g_:.1f} a game), where shots go in most")
        if costly != moved and abs(worth[costly]) >= 0.3:
            lead = (f"{who} {said(costly)}, on {z.loc[costly, 'size_h2'] / n_g_:.1f} shots a game: the biggest "
                    f"cost, about {abs(worth[costly]):.1f} points a game{of_all}. The biggest jump is {SHOTS_SAID[moved]} "
                    f"({z.loc[moved, 'mean_h1']:.0%} → {z.loc[moved, 'mean_h2']:.0%}) on fewer shots "
                    f"({z.loc[moved, 'size_h2'] / n_g_:.1f} a game).")
        else:
            lead = f"{who} {said(moved)}"
            lead += (f"; {SHOTS_SAID[steady]} hold about steady ({z.loc[steady, 'mean_h1']:.0%} → "
                     f"{z.loc[steady, 'mean_h2']:.0%})." if steady != moved else ".")
    else:
        lead = f"{who} shooting holds about steady in every zone after halftime."
    st.markdown(f'<div class="takeaway">{lead}</div>', unsafe_allow_html=True)
    pts = lambda h: list(zip(tbl.loc[tbl["half"] == h, "loc_x"], tbl.loc[tbl["half"] == h, "loc_y"],  # noqa: E731
                             tbl.loc[tbl["half"] == h, "made"]))
    zones = [(zn, r.mean_h1, r.mean_h2, int(r.size_h1), int(r.size_h2)) for zn, r in z.iterrows()]
    n_g = max(tbl["game_id"].nunique(), 1)
    # for opponents, a higher make rate is worse for the Clippers
    calls = H.zone_calls(tbl, season, higher_better=side != "opp")
    map_col, zone_col = st.container(key=f"stack_shots_{side}").columns([2.35, 1], gap="medium",
                                                                       vertical_alignment="center")
    with map_col:
        picture(G.shot_map(pts("H1"), pts("H2"), zones, higher_is_better=side != "opp", calls=calls))
    zone_col.markdown(compare_panel("Zone by zone", [
        (zn, f"{r.mean_h1:.0%}", f"{r.mean_h2:.0%}", r.mean_h1, r.mean_h2, 0.2, 0.75,
         f"{r.size_h1 / n_g:.1f} → {r.size_h2 / n_g:.1f} shots a game", calls.get(zn)) for zn, r in z.iterrows()]),
        unsafe_allow_html=True)
    with st.expander("Details" if side == "opp" else "Details on their own shots"):
        st.markdown(
            ("- Every opponent field-goal attempt against the Clippers this season" if side == "opp" else
             "- Every Clippers field-goal attempt this season")
            + " from the NBA's shot charts; overtime left out.\n"
            "- Zones: *at the rim* is the restricted area, *short range* the rest of the paint, *three* includes "
            "the corners.\n- "
            + "; ".join(f"{zn}: {int(r.size_h1)} shots before halftime, {int(r.size_h2)} after"
                        for zn, r in z.iterrows()) + ".")


QTR = {"Q1": "1st", "Q2": "2nd", "Q3": "3rd", "Q4": "4th"}


QUARTER_ROWS = [  # label, quarters() column, format, halftime.SPECS key (for its normal swing)
    ("Opponents' shooting (eFG%)", "opp_efg", "{:.0%}", "opp_efg"),
    ("Paint points allowed", "opp_paint", "{:.1f}", "opp_paint"),
    ("Fast-break points allowed", "opp_fast", "{:.1f}", "opp_fast"),
    ("Points allowed off turnovers", "opp_off_tov", "{:.1f}", "opp_off_tov"),
    ("Turnovers", "tov", "{:.1f}", "tov"),
    ("Defensive rebounds (share of their misses)", "dreb", "{:.0%}", "dreb"),
    ("Opponents' free throws per 100 shots", "opp_fta100", "{:.0f}", "opp_fta100"),
    ("Clippers' shooting (eFG%)", "efg", "{:.0%}", "efg"),
]
QUARTER_TOP = 3  # rows in the short table, besides the score margin


def _quarter_table(q: pd.DataFrame, rows: list[tuple], calls: dict[str, bool | None]) -> str:
    """An HTML table of quarters (a real table, so screen readers can walk it). A second-half cell is orange
    only when that number is worse after halftime beyond its normal swing."""
    head = "".join(f"<th>{QTR[k]} qtr</th>" for k in q.index)
    body = []
    for label, col, f, key in rows:
        cells = []
        for k in q.index:
            v = f.format(q.loc[k, col]).replace("-", "\u2212")
            alarm = k in ("Q3", "Q4") and calls.get(key) is False
            cells.append(f'<td class="{"q-bad" if alarm else ""}">{v}</td>')
        body.append(f"<tr><th scope=\"row\">{label}</th>{''.join(cells)}</tr>")
    return (f'<table class="qtr"><thead><tr><th></th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>')


def _quarter_section(q: pd.DataFrame, gh: pd.DataFrame, season: str, ranks: pd.DataFrame) -> None:
    """The score margin quarter by quarter, and the few team numbers that slip most after halftime."""
    worst = q["margin"].idxmin()
    h1 = q.loc[["Q1", "Q2"], "margin"].sum()
    st.markdown(f'<div class="takeaway">First halves: <b>{signed(h1)}</b> a game. Third quarters '
                f'<b>{signed(q.loc["Q3", "margin"])}</b>, fourth quarters <b>{signed(q.loc["Q4", "margin"])}</b>. '
                f"The worst stretch is the {QTR[worst]} quarter.</div>", unsafe_allow_html=True)
    left, right = st.columns([1, 1.35], gap="large", vertical_alignment="center")
    with left:
        fig = go.Figure(go.Bar(
            x=[f"{QTR[k]} quarter" for k in q.index], y=q["margin"],
            marker_color=[H1C if k in ("Q1", "Q2") else INK_MARK for k in q.index],
            text=[signed(v) for v in q["margin"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{x}: %{y:+.1f} points a game<extra></extra>"))
        fig.add_hline(y=0, line=dict(color=INK_MARK, width=1))
        lim = float(q["margin"].abs().max()) * 1.4 + 0.5
        fig.update_yaxes(range=[-lim, lim], title="Score margin, a game")
        show(fig, 300, showlegend=False)
    # the numbers that slip most after halftime, each measured against its own normal swing
    stats = {key: H.stat(gh, season, key, ranks) for *_, key in QUARTER_ROWS}
    calls = {k: s.better for k, s in stats.items()}
    slip = sorted((r for r in QUARTER_ROWS if stats[r[3]].gap > 0 and stats[r[3]].swing > 0),
                  key=lambda r: -stats[r[3]].gap / stats[r[3]].swing)[:QUARTER_TOP]
    margin = ("Score margin, a game", "margin", "{:+.1f}", "margin")
    calls["margin"] = H.stat(gh, season, "margin", ranks).better
    with right:
        st.markdown("**The numbers that slip most after halftime**")
        st.markdown(_quarter_table(q, [margin] + slip, calls), unsafe_allow_html=True)
    n_q = int(q["games"].iloc[0])
    st.caption(f"Gray bars = first half, dark = second half. Per game, over the {n_q} games logged quarter by "
               "quarter; overtime left out. The table picks the numbers furthest past their target after halftime, "
               "each against its own normal swing; orange only beyond it.")
    with st.expander("Every number, quarter by quarter"):
        st.markdown(_quarter_table(q, [margin] + QUARTER_ROWS, calls), unsafe_allow_html=True)


def _turnover_section(gh: pd.DataFrame, events: pd.DataFrame, season: str, n_games: int) -> None:
    """What kind of turnovers they make in each half, and what each one costs."""
    rate, cost = H.stat(gh, season, "tov100"), H.stat(gh, season, "pts_per_tov")
    kinds = H.turnover_kinds(events, season, n_games) if len(events) else pd.DataFrame()
    ld = H.live_dead(gh, season)
    more = rate.h2 - rate.h1
    count = ("more often" if more >= 0.5 else "less often" if more <= -0.5 else "about as often")
    pricier = cost.h2 - cost.h1 >= H.TOV_COST_UP
    lead = (f"They turn it over {count} after halftime ({H.fmt('tov100', rate.h1)} → "
            f"{H.fmt('tov100', rate.h2)} per 100 plays), {'but' if more < 0.5 and pricier else 'and'} "
            f"opponents score <b>{H.fmt('pts_per_tov', cost.h1)} → {H.fmt('pts_per_tov', cost.h2)}</b> points off "
            "each one.")
    if len(kinds):
        top = kinds.index[0]
        lead += (f" The costliest kind after halftime: <b>{top.split(' (')[0].lower()}</b>, "
                 f"{kinds.loc[top, 'pts_h2']:.1f} points a game for the other team.")
    st.markdown(f'<div class="takeaway">{lead}</div>', unsafe_allow_html=True)
    left, right = st.columns([1.35, 1], gap="large", vertical_alignment="center")
    with left:
        if len(kinds):
            fig = go.Figure()
            for col, pts_col, color, label in (("h1", "pts_h1", H1C, "Before halftime"),
                                               ("h2", "pts_h2", INK_MARK, "After halftime")):
                fig.add_trace(go.Bar(
                    y=kinds.index, x=kinds[col], orientation="h", name=label, marker_color=color,
                    text=[f"{v:.1f}" for v in kinds[col]], textposition="outside", cliponaxis=False,
                    customdata=kinds[pts_col],
                    hovertemplate="%{y}: %{x:.1f} a game " + label.lower()
                                  + ", %{customdata:.1f} points off them<extra></extra>"))
            fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.06)
            fig.update_yaxes(autorange="reversed")
            fig.update_xaxes(title="Turnovers a game, by kind", range=[0, float(kinds[["h1", "h2"]].max().max()) * 1.3])
            st.markdown("**What kind of turnovers, each half**")
            show(fig, 120 + 48 * len(kinds))
    live, dead, off = (H.stat(gh, season, k) for k in ("live_pts", "dead_pts", "opp_off_tov"))
    right.markdown(compare_panel("What a turnover costs", [
        ("Steals (live ball), points allowed each", f"{live.h1:.2f}", f"{live.h2:.2f}", live.h1, live.h2, 0.5, 2.0,
         f"{ld.loc['H1', 'live']:.1f} → {ld.loc['H2', 'live']:.1f} a game", live.better),
        ("Dead balls, points allowed each", f"{dead.h1:.2f}", f"{dead.h2:.2f}", dead.h1, dead.h2, 0.5, 2.0,
         f"{ld.loc['H1', 'dead']:.1f} → {ld.loc['H2', 'dead']:.1f} a game", dead.better),
        ("Points allowed off turnovers, a game", f"{off.h1:.1f}", f"{off.h2:.1f}", off.h1, off.h2, 4, 16, "",
         off.better),
        ("Turnovers per 100 plays", H.fmt("tov100", rate.h1), H.fmt("tov100", rate.h2), rate.h1, rate.h2, 8, 22, "",
         rate.better),
    ]), unsafe_allow_html=True)
    st.caption("Kinds come from the play-by-play; a steal is a live-ball turnover, the rest stop play. Points allowed "
               "are what the other team scores on the trip right after. Overtime left out.")


def _boards_section(gh: pd.DataFrame, season: str, prev: str) -> None:
    """Rebounding at both ends: second chances for and against, before and after halftime."""
    o, d = H.stat(gh, season, "oreb", prev=prev), H.stat(gh, season, "dreb", prev=prev)
    o2, d2 = H.stat(gh, season, "own_2nd"), H.stat(gh, season, "opp_2nd")
    st.markdown(f'<div class="takeaway">On offense they grab back <b>{H.fmt("oreb", o.h1)} → '
                f'{H.fmt("oreb", o.h2)}</b> of their own misses; on defense <b>{H.fmt("dreb", d.h1)} → '
                f'{H.fmt("dreb", d.h2)}</b> of the other team\'s. Second-chance points: {o2.h1:.1f} → {o2.h2:.1f} a '
                f"game for, {d2.h1:.1f} → {d2.h2:.1f} against.</div>", unsafe_allow_html=True)
    left, right = st.container(key="stack_boards").columns([1.25, 1], gap="large", vertical_alignment="center")
    with left:
        st.markdown("**Of every 100 shots the other team misses, how many the Clippers grab**")
        picture(G.missed_shots(d.h1, d.h2, d.prev_h2 if d.prev_h2 == d.prev_h2 else d.h1, alarm=d.better is False))
    right.markdown(compare_panel("Both ends of the floor", [
        (o.label, H.fmt("oreb", o.h1), H.fmt("oreb", o.h2), o.h1, o.h2, 0.1, 0.45, "", o.better),
        (d.label, H.fmt("dreb", d.h1), H.fmt("dreb", d.h2), d.h1, d.h2, 0.55, 0.9, "", d.better),
        (o2.label, f"{o2.h1:.1f}", f"{o2.h2:.1f}", o2.h1, o2.h2, 0, 14, "", o2.better),
        (d2.label, f"{d2.h1:.1f}", f"{d2.h2:.1f}", d2.h1, d2.h2, 0, 14, "", d2.better),
    ]), unsafe_allow_html=True)


def page_answer() -> None:
    ctx = current()
    TOC = ctx.toc
    data = ctx.data
    season_now = ctx.season_now
    season_prev = ctx.season_prev
    settings = ctx.settings
    PAGE_LEAGUE = ctx.pages["league"]
    PAGE_REPLAY = ctx.pages["replay"]
    PAGE_WHATNOW = ctx.pages["whatnow"]
    hl = S.headline(data.analysis, data.comparison, data.games, season_now) if not data.comparison.empty else None
    att_now, att_prev = data.attribution.get(season_now), data.attribution.get(season_prev)
    res = {r["id"]: r for r in data.analysis.get("results", [])}
    sh = D.season_halves(data.game_halves)
    reasons = (S.ranked_reasons(att_now, att_prev, sh.loc[season_now])
               if att_now is not None and att_prev is not None else [])
    top = reasons[0].factor if reasons else None
    last_game = pd.to_datetime(data.game_leads.loc[data.game_leads["season"] == season_now, "game_date"]).max()
    title = _headline(hl["h1_per_game"] if hl else 0.0, top)
    with st.container(key="band_hero_answer"):
        hero_court()
        st.markdown(f'<div class="kicker">LA Clippers · {season_now} season · through {last_game:%b} '
                    f'{last_game.day}</div><h1 class="hero">{title}</h1>', unsafe_allow_html=True)
        if hl:
            first = reasons[0] if reasons else None
            st.markdown(
                f'<div class="lede">{hl["wins"]}-{hl["losses"]}, and {hl["blown"]} of {hl["leads"]} early leads '
                "blown. "
                + (f"The biggest reason: <b>{first.name.split(',')[0].lower()}</b>, {-first.per_game:.1f} points a game "
                   f"after halftime, {S.share_text(first.share)}. " if first and first.per_game < 0 else "")
                + "Below: when it slips, and the team numbers behind it.</div>", unsafe_allow_html=True)
            glossary_button()
    if hl:
        with st.container(key="band_navy_answer"):
            h_ = D.season_halves(data.game_halves).loc[season_now]
            court_col, num_col = st.columns([1.55, 1], gap="medium", vertical_alignment="center")
            with court_col:
                picture(G.court_halves(hl["h1_per_game"], hl["h2_per_game"]))
            call = {k: H.stat(data.game_halves, season_now, k, data.ranks).better for k in ("margin", "efg", "fg3")}
            num_col.markdown(compare_panel("Half by half", [
                ("Score margin, a game", signed(hl["h1_per_game"]), signed(hl["h2_per_game"]),
                 hl["h1_per_game"], hl["h2_per_game"], -10, 10, "first half → second half", call["margin"]),
                ("Shooting accuracy (eFG%)", f'{h_.loc["H1", "efg_pct"]:.0%}', f'{h_.loc["H2", "efg_pct"]:.0%}',
                 h_.loc["H1", "efg_pct"], h_.loc["H2", "efg_pct"], 0.40, 0.65, "", call["efg"]),
                ("Three-point shooting", f'{h_.loc["H1", "fg3_pct"]:.0%}', f'{h_.loc["H2", "fg3_pct"]:.0%}',
                 h_.loc["H1", "fg3_pct"], h_.loc["H2", "fg3_pct"], 0.25, 0.50, "", call["fg3"]),
            ]), unsafe_allow_html=True)

    hurts = [r for r in reasons if r.per_game < 0]
    helps = [r for r in reasons if r.per_game >= 0]

    # ---------------------------------------------------------- the 60-second version
    if hl and reasons:
        with st.expander("Read the 60-second version as text"):
            st.markdown("\n".join(f"- {line}" for line in S.sixty_seconds(reasons, {k: v for k, v in res.items() if k != "H3"}, hl, season_prev)),
                        unsafe_allow_html=True)
    nav_ = toc_slot("answer")

    # ---------------------------------------------------------- 1. ranked reasons (costs and helps)
    total_help = sum(r.per_game for r in helps)
    n_games = int(hl["games"]) if hl else 0
    caveat = (f" {n_games} games in, so read this as a lead, not a verdict: anything within ±{NOISE:.1f} a game is "
              "too small to call." if hl and n_games < SETTLED_GAMES else "")
    num = iter(range(1, 20))
    section(f"{next(num)}. Why they blow leads, ranked", "reasons",
            "Each part of the game, after halftime: <b>dark = this season</b>, gray = last season. Left of zero "
            "costs them points, right of zero helps. Orange marks a cost and blue a help big enough to call." + caveat
            if reasons else "")
    if reasons:
        ordered = hurts + sorted(helps, key=lambda r: -r.per_game)
        # parts too small to tell from noise keep their bar but lose their rank
        ranked_, small_ = [r for r in ordered if abs(r.per_game) >= NOISE], [r for r in ordered if abs(r.per_game) < NOISE]
        ordered = ranked_ + small_
        names = [f"{i}. {r.name}" for i, r in enumerate(ranked_, 1)] + [f"{r.name} (too small to call)" for r in small_]
        fig = go.Figure()
        now_color = [BAD if r.per_game <= -NOISE else GOOD if r.per_game >= NOISE else INK_MARK for r in ordered]
        for label, vals, color in ((f"This season ({season_now})", [r.per_game for r in ordered], now_color),
                                   (f"Last season ({season_prev})", [r.prev_per_game for r in ordered], MUTED_BAR)):
            fig.add_trace(go.Bar(
                y=names, x=vals, orientation="h", name=label, marker_color=color, showlegend=False,
                # the top row names its series right on the bar (no legend: its swatch would take the first bar's color)
                text=[f"{signed(v)} a game" + (f" · {label.split(' (')[0].lower()}" if i == 0 else "")
                      for i, v in enumerate(vals)], textposition="outside", cliponaxis=False,
                customdata=[r.detail for r in ordered],
                hovertemplate="<b>%{y}</b><br>" + label + ": %{x:+.1f} points a game after halftime"
                              "<br>%{customdata}<extra></extra>"))
        lo = min(min(r.per_game, r.prev_per_game) for r in ordered)
        hi = max(max(r.per_game, r.prev_per_game) for r in ordered)
        fig.add_vline(x=0, line=dict(color=INK_MARK, width=1))
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="Points a game after halftime  (← costs them · helps them →)",
                         range=[min(lo, 0) * 1.45 - 0.8, max(hi, 0) * 1.45 + 1.8], zeroline=False)
        show(fig, 110 + 62 * len(ordered))
        if helps and hl:
            st.caption(f"The ones right of zero hide part of the drop: without them, second halves would be "
                       f"{signed(hl['h2_per_game'] - total_help)} a game instead of {signed(hl['h2_per_game'])}.")
        with st.expander("Details for each reason"):
            for label, r in zip(names, ordered):  # the same numbering as the chart: noise isn't ranked
                verb = f"costs **{-r.per_game:.1f} points a game**" if r.per_game < 0 else \
                    f"gains **{r.per_game:.1f} points a game**"
                st.markdown(f"**{label}** {verb} after halftime. {r.detail} "
                            f"Last season: {signed(r.prev_per_game)} a game.")
                st.badge(r.status, color=STATUS_BADGE[r.status])
            if att_now is not None:
                residual = att_now.set_index("factor").loc["residual", "per_game"]
                st.markdown("Less than 0.1 a game can't be placed in any one part." if abs(residual) < 0.05
                            else f"A further {signed(residual)} a game can't be placed in any one part.")

    # ---------------------------------------------------------- when it slips, quarter by quarter
    q = H.quarters(data.game_halves, season_now)
    if len(q):
        section(f"{next(num)}. When it slips, quarter by quarter", "quarters")
        _quarter_section(q, data.game_halves, season_now, data.ranks)

    # ---------------------------------------------------------- the team numbers behind it, in the ranking's order
    heading(f"{next(num)}. The team numbers behind it", "behind", toc=False)
    chart_order = [r for r in hurts + sorted(helps, key=lambda r: -r.per_game) if abs(r.per_game) >= NOISE]
    rank = {r.factor: i for i, r in enumerate(chart_order, 1)}
    by_factor = {r.factor: r for r in reasons}

    def rank_chip(factor: str) -> None:
        """Where this part of the game sits in section 1's ranking, right under its heading."""
        r = by_factor.get(factor)
        if r is None:
            return
        if factor in rank:
            kind, said = (("worse", "costs") if r.per_game < 0 else ("better", "helps"))
            text = f"#{rank[factor]} in the ranking · {said} {abs(r.per_game):.1f} points a game after halftime"
        else:
            kind, text = "plain", f"Too small to call · {signed(r.per_game)} a game after halftime"
        st.markdown(f'<div class="rank-chip"><span class="wpill {kind}">{text}</span></div>',
                    unsafe_allow_html=True)

    def turnovers_part() -> None:
        st.subheader("Turnovers: what's causing them", anchor="turnovers")
        TOC.append((TOC_LABELS["turnovers"], "turnovers"))
        rank_chip("turnovers")
        _turnover_section(data.game_halves, data.turnovers, season_now, n_games or 1)

    # the shot map: whoever's shooting moved the most
    cur_opp = data.opp_shots[data.opp_shots["season"] == season_now] if len(data.opp_shots) else data.opp_shots
    cur_own = data.shots[data.shots["season"] == season_now] if len(data.shots) else data.shots
    opp_first = top == "opp_shooting" and len(cur_opp) > 0
    shot_factor = "opp_shooting" if opp_first else "shooting"

    def shots_part() -> None:
        main_, side_ = (cur_opp, "opp") if opp_first else (cur_own, "own")
        st.subheader(_shots_title(main_, side_), anchor="shots")
        TOC.append((TOC_LABELS["shots"], "shots"))
        rank_chip(shot_factor)
        r_ = by_factor.get(shot_factor)
        _shot_section(main_, side_, cost=-r_.per_game if r_ and r_.per_game < 0 else None)
        if opp_first and len(cur_own):
            with st.expander("The Clippers' own shots, before and after halftime"):
                _shot_section(cur_own, "own")

    def boards_part() -> None:
        st.subheader("Rebounding at both ends", anchor="boards")
        TOC.append((TOC_LABELS["boards"], "boards"))
        rank_chip("rebounding")
        _boards_section(data.game_halves, season_now, season_prev)

    parts = [("turnovers", turnovers_part), ("rebounding", boards_part)]
    if opp_first or len(cur_own):
        parts.append((shot_factor, shots_part))
    # the biggest cost first, then the rest the way section 1 lists them (unranked parts last)
    listed = [r.factor for r in chart_order] + [r.factor for r in reasons if r.factor not in rank]
    for _, draw in sorted(parts, key=lambda p: listed.index(p[0]) if p[0] in listed else len(listed)):
        draw()

    # ---------------------------------------------------------- theories
    section(f"{next(num)}. The popular theories, checked", "theories")
    cards = [c for c in S.answer_cards(data.analysis) if c.id != "H3"]  # team theories only
    d_card = S.defense_card(reasons)
    theories = ([d_card] if d_card else []) + S.theory_cards(cards)
    answer_cards(theories, link=False, big_size="1.3rem", cols=len(theories))  # one row: no empty slot
    with st.expander("The full answer to each theory"):
        for card in cards:
            st.markdown(f"**{card.question}** {card.answer}. {card.text}")

    # ---------------------------------------------------------- The Wall
    ft = D.opp_ft_by_half(data.game_halves)
    wall = S.wall_check(ft)
    if wall is not None:
        st.subheader("Is it The Wall?", anchor="wall")
        dome = ft[(ft["where"] == "home") & (ft["season"] >= S.INTUIT_DOME_FIRST_SEASON)]
        by = dome.groupby("split")[["ftm", "fta"]].sum()
        st.markdown(f'<div class="takeaway"><b>{wall.big}.</b> {wall.small}</div>', unsafe_allow_html=True)
        picture(G.wall_court(by.loc["H1", "ftm"] / by.loc["H1", "fta"], by.loc["H2", "ftm"] / by.loc["H2", "fta"]),
                max_width="900px")
        st.link_button("See the full Intuit Dome study", settings.wall_study_url, icon=":material/open_in_new:")
        with st.expander("Each season, at home and on the road"):
            order = sorted(ft["season"].unique(), reverse=True)
            x = [f"{s_}<br>{'At Intuit Dome' if w_ == 'home' else 'On the road'}" for s_ in order
                 for w_ in ("home", "road")]
            fig = go.Figure()
            for split, color, label in (("H1", H1C, "Before halftime"), ("H2", INK_MARK, "After halftime")):
                rows = [ft[(ft["season"] == s_) & (ft["where"] == w_) & (ft["split"] == split)]
                        for s_ in order for w_ in ("home", "road")]
                vals = [float(r_["ft_pct"].iloc[0]) if len(r_) else None for r_ in rows]
                att = [int(r_["fta"].iloc[0]) if len(r_) else 0 for r_ in rows]
                fig.add_trace(go.Bar(x=x, y=vals, name=label, marker_color=color, customdata=att,
                                     text=[f"{v:.0%}" if v is not None else "" for v in vals],
                                     textposition="outside",
                                     hovertemplate="%{x}<br>" + label + ": %{y:.1%} on %{customdata} free throws"
                                                   "<extra></extra>"))
            fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.06)
            fig.update_yaxes(tickformat=".0%", range=[0, 1.12], title="Opponents' free throws made")
            show(fig, 320)
        with st.expander("Details"):
            st.markdown(
                "- Teams switch baskets at halftime, so visitors face The Wall for only one half. The box score "
                "doesn't record which end a team shot at, so this checks whether opponents miss more after "
                "halftime at home at all. "
                + ("They do, by more than chance would explain." if wall.big == "Maybe" else "They don't.") + "\n"
                "- Includes late free throws from intentional fouls.\n"
                "- The home-court study looks at every arena since 2013-14: visitors' free-throw shooting at "
                "Intuit Dome isn't consistently worse than at other arenas.")

    # ---------------------------------------------------------- since last season
    if not data.comparison.empty and season_prev in data.attribution:
        heading(f"{next(num)}. What changed since last season", "changes")
        comp = data.comparison.set_index("season")
        cur, prev = comp.loc[season_now], comp.loc[season_prev]
        cur_leads = int(cur["blown_leads"] + cur["held_leads"])
        prev_leads = int(prev["blown_leads"] + prev["held_leads"])
        # the same noise line as the ranked chart: a part too small to call isn't "new" or "the same"
        real = [r for r in reasons if abs(r.per_game) >= NOISE or abs(r.prev_per_game) >= NOISE]
        new = [r.name for r in real if r.status == S.NEW and r.per_game < 0]
        less_help = [r.name for r in real if r.status == S.NEW and r.per_game >= 0]
        same = [r.name for r in real if r.status == S.SAME]
        better = [r.name for r in real if r.status == S.BETTER]
        n_now = int(hl["games"]) if hl else 0
        answer_cards([
            W.Verdict("Early leads blown", f"{int(cur['blown_leads'])} of {cur_leads}",
                      f"{cur['blown_leads'] / max(cur_leads, 1):.0%} this season; last season "
                      f"{int(prev['blown_leads'])} of {prev_leads} ({prev['blown_leads'] / max(prev_leads, 1):.0%})."
                      + (f" {n_now} games in, one or two results can swing this." if n_now < SETTLED_GAMES else ""),
                      "bad", "changes",
                      ("pair", prev["blown_leads"] / max(prev_leads, 1), cur["blown_leads"] / max(cur_leads, 1),
                       "last year", "now")),
            W.Verdict("Second halves, a game", signed(cur["margin_h2_per_game"]),
                      f"Last season: {signed(prev['margin_h2_per_game'])} a game.", "bad"
                      if cur["margin_h2_per_game"] < prev["margin_h2_per_game"] else "good", "changes",
                      ("diverge", (prev["margin_h2_per_game"], cur["margin_h2_per_game"]), ("last year", "now"))),
        ] + [W.Verdict(title, " · ".join(names), sub, tone, "changes")
             for title, names, sub, tone in (
                 ("New this season", new, "Worse than last season by a point a game or more.", "bad"),
                 ("Helping less than last season", less_help, "Still a plus after halftime, but a smaller one.",
                  "warn"),
                 ("Same as last season", same, "Hurt then, hurts now.", "warn"),
                 ("Better than last season", better, "Hurts less than it did.", "good")) if names],
            link=False, big_size="1.15rem")
        with st.expander("Every stat, this season vs last (table)"):
            rows = S.scorecard(sh, season_now, season_prev)
            table = pd.DataFrame([{
                "": r.stat, f"{season_prev} 1st half": r.prev_h1, f"{season_prev} 2nd half": r.prev_h2,
                f"{season_now} 1st half": r.cur_h1, f"{season_now} 2nd half": r.cur_h2,
                "This season's 2nd-half drop-off": VERDICT_MARK[r.verdict]} for r in rows])
            st.dataframe(table, hide_index=True, width="stretch", height=38 + 35 * len(table))
            st.caption("The last column compares how much each stat changes from 1st to 2nd half this season with "
                       "the same change last season. Opponent free throws include late fouls by a team already "
                       "behind.")

    # ---------------------------------------------------------- 5. what if
    if hl and reasons:
        heading(f"{next(num)}. What if they fixed it?", "whatif")
        st.write("Switch a problem back to last season's level and see what their second halves would look like.")
        fixable = [r for r in hurts if r.prev_per_game - r.per_game >= 0.1]
        best = max(fixable, key=lambda r: r.prev_per_game - r.per_game, default=None)
        left, right = st.columns([1, 1.2], gap="large")
        with left:
            # the biggest fix starts switched on, so the chart opens on a difference rather than two equal bars
            fixed = {r.factor for r in fixable
                     if st.toggle(f"{r.name.split(',')[0]} back to last season: {signed(r.prev_per_game)} instead of "
                                  f"{signed(r.per_game)} a game", key=f"fix_{r.factor}", help=r.name,
                                  value=r is best)}
            if best is not None:
                st.caption(f"{best.name.split(',')[0]} starts switched on: it's the biggest fix. Flip any switch.")
            else:
                st.markdown('<div class="takeaway">Nothing to switch: every part that costs points costs about what '
                            "it did last season, or less.</div>", unsafe_allow_html=True)
            # why a part that costs points has no switch: putting it back to last season changes nothing.
            # Names like "Turnovers, Clippers vs opponents" are cut to "turnovers" so the list reads cleanly.
            short = lambda r: r.name.split(",")[0] if r.name.startswith("Clippers") else (  # noqa: E731
                r.name.split(",")[0][0].lower() + r.name.split(",")[0][1:])
            listed = lambda xs: xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]  # noqa: E731
            no_switch = [r for r in hurts if r not in fixable and abs(r.per_game) >= NOISE]
            cheaper = [short(r) for r in no_switch if r.per_game - r.prev_per_game >= 0.1]
            same = [short(r) for r in no_switch if r.per_game - r.prev_per_game < 0.1]
            if same:
                st.caption(f"No switch for {listed(same)}: {'it costs' if len(same) == 1 else 'they cost'} about the "
                           "same as last season, so going back changes nothing.")
            if cheaper:
                st.caption(f"No switch for {listed(cheaper)}: {'it costs' if len(cheaper) == 1 else 'they cost'} less "
                           "than last season, so going back would make things worse.")
        new_h2 = S.what_if(hl["h2_per_game"], reasons, fixed)
        if fixable:
            with right:
                st.metric("Second halves, per game", signed(new_h2), border=True, delta_color="off",
                          delta=f"{new_h2 - hl['h2_per_game']:+.1f} vs today" if new_h2 != hl["h2_per_game"] else None)
                fig = go.Figure(go.Bar(
                    y=["Today", "With your fixes", "1st halves (for reference)"],
                    x=[hl["h2_per_game"], new_h2, hl["h1_per_game"]], orientation="h",
                    marker_color=[BAD if hl["h2_per_game"] < 0 else GOOD, BAD if new_h2 < 0 else GOOD, GRAY],
                    text=[signed(v) for v in (hl["h2_per_game"], new_h2, hl["h1_per_game"])], textposition="outside",
                    hovertemplate="%{y}: %{x:+.1f} per game<extra></extra>"))
                fig.add_vline(x=0, line=dict(color=GRAY, width=1))
                lim = max(abs(hl["h2_per_game"]), abs(new_h2), abs(hl["h1_per_game"]), 2) * 1.35
                fig.update_xaxes(range=[-lim, lim], title="Score margin per game")
                fig.update_yaxes(autorange="reversed")
                show(fig, 220, showlegend=False)
        st.caption("Bookkeeping, not a prediction: real games don't change one thing at a time.")

    # ---------------------------------------------------------- 6. every stat
    heading(f"{next(num)}. Every stat, before and after halftime", "stats")
    with st.expander("Open the full stat sheet", icon=":material/table:"):
        sheet = D.full_stat_sheet(data.ranks, season_now)
        st.dataframe(sheet, hide_index=True, width="stretch", height=38 + 35 * len(sheet))
    st.caption("League ranks: 1st = best of 30 teams. The change rank compares each team's second half with its own "
               "first half. These come from the league's own team stats, so every team is measured the same way; "
               "they can differ slightly from the box-score totals above.")
    st.caption("Data: stats.nba.com via the open-source nba_api package; not affiliated with the NBA or the Clippers. "
               "[The full method and findings](https://github.com/JayJaden06/clippers-courtside/blob/main/reports/"
               "findings.md), rewritten after every game.")
    if hl and reasons:  # the ways on, once the argument has been made
        st.markdown('<div class="takeaway"><b>Where to go from here</b></div>', unsafe_allow_html=True)
        b1, b3 = st.columns(2)
        worst = S.worst_collapse(data.game_leads, season_now)
        if worst is not None and b1.button(f"Watch the worst collapse ({worst['label']})", icon=":material/play_arrow:",
                                            type="primary", width="stretch"):
            st.session_state["jump_game"] = worst["game_id"]
            st.switch_page(PAGE_REPLAY)
        if b3.button("Compare with all 30 teams →", icon=":material/leaderboard:", width="stretch"):
            st.switch_page(PAGE_LEAGUE)
    fill_toc(nav_)
    next_step(PAGE_WHATNOW, "What has to change after halftime: a target for each team number, and what hitting it "
                            "is worth.")
