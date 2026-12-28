"""Vs. the league: every team's first-half level and second-half change, and the Clippers' ranks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from courtside.analysis import standings as T
from courtside.analysis.hypotheses import ordinal
from courtside.viz import dashboard_data as D
from courtside.viz import story as S
from courtside.web.context import current
from courtside.web.theme import BAD, BG, CLIPPERS, FOCUS, GOOD, GRAY, H1C, INK_MARK, LIGHT, signed
from courtside.web.ui import answer_cards, next_step, page_top, section, show


# per stat: how a first-half level reads, and how a change reads (its unit in words)
PER_100 = {"ortg": "points per 100 possessions", "drtg": "points allowed per 100 possessions",
           "pf_per100": "fouls per 100 possessions"}  # stats already counted per 100 trips


def level_fmt(metric: str):
    if metric == "net_rtg":
        return lambda v: f"{signed(v)} per 100 possessions"
    if metric in PER_100:
        return lambda v: f"{v:.1f} {PER_100[metric]}"
    if metric == "tov_pct":
        return lambda v: f"{v:.1f}% of plays"
    if metric == "opp_ft_rate":
        return lambda v: f"{100 * v:.0f} free throws per 100 shots"
    return lambda v: f"{v:.1%}"


def change_fmt(metric: str):
    if metric == "net_rtg":
        return lambda v: f"{signed(v)} per 100 possessions"
    if metric in PER_100:
        return lambda v: f"{signed(v)} {PER_100[metric]}"
    if metric == "opp_ft_rate":
        return lambda v: f"{signed(100 * v)} free throws per 100 shots"
    if metric == "tov_pct":
        return lambda v: f"{signed(v)} percentage points"
    return lambda v: f"{signed(100 * v)} percentage points"


def _team_names() -> dict[int, str]:
    data = current().data
    return dict(zip(data.league_periods["team_id"].astype(int), data.league_periods["team_name"]))


def _standings_table(t: pd.DataFrame, team_id: int) -> str:
    """The standings as a table: the Clippers' row tinted, a solid rule under 6th and a dashed one under 10th."""
    names = _team_names()
    rows = []
    for r in t.itertuples():
        cls = " ".join(c for c in ("mine" if r.team_id == team_id else "",
                                   "cut-po" if r.rank == T.PLAYOFF_SPOTS + 1 else "",
                                   "cut-pi" if r.rank == T.PLAY_IN_LAST + 1 else "") if c)
        rows.append(f'<tr class="{cls}"><td class="rk">{r.rank}</td><td class="tm"><img src="'
                    f'{D.logo_url(r.team_id, dark=False)}" alt="">{names.get(r.team_id, r.team)}</td>'
                    f'<td>{r.w}</td><td>{r.l}</td><td>{f"{r.pct:.3f}".removeprefix("0")}</td>'
                    f'<td>{"—" if r.gb == 0 else f"{r.gb:g}"}</td><td>{r.last10}</td><td>{r.streak}</td></tr>')
    return ('<table class="stand"><thead><tr><th></th><th class="tm">Team</th><th>W</th><th>L</th><th>Pct</th>'
            '<th>Behind</th><th>Last 10</th><th>Streak</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>")


def _standings(season: str) -> None:
    """The Western Conference standings, from the league schedule's final scores."""
    ctx = current()
    west = T.table(ctx.data.schedule, season)
    if west.empty:
        return
    section("Standings", "standings", T.place_line(west, ctx.settings.team_id))
    left, right = st.columns([1.75, 1], gap="medium")
    left.markdown(_standings_table(west, ctx.settings.team_id), unsafe_allow_html=True)
    right.markdown(_race_panel(west, season), unsafe_allow_html=True)
    st.caption("Top 6 go to the playoffs (solid line); 7th to 10th play in for the last two spots (dashed line). "
               "Behind = games behind 1st. Ties are ordered by win percentage, then wins: the NBA's tiebreak rules "
               "aren't applied.")
    with st.expander("The Eastern Conference"):
        st.markdown(_standings_table(T.table(ctx.data.schedule, season, west=False), ctx.settings.team_id),
                    unsafe_allow_html=True)


UP_NEXT = 5


def _race_panel(west: pd.DataFrame, season: str) -> str:
    """Beside the table: the spot they're chasing, what it would take, and who's next (with their records)."""
    ctx = current()
    tid = ctx.settings.team_id
    me = west[west["team_id"] == tid]
    if me.empty:
        return ""
    w, l_ = int(me["w"].iloc[0]), int(me["l"].iloc[0])
    left = T.SEASON_GAMES - w - l_
    goal = T.chase(west, tid)
    out = ['<div class="cmp race"><div class="cmp-title">'
           + (f"The race for {ordinal(goal)}" if goal else "Holding a top-6 spot") + "</div>"]
    rows = [("Games left", str(left))]
    if goal:
        ref = west.iloc[goal - 1]
        back = T.games_back(w, l_, int(ref["w"]), int(ref["l"]))
        rows.append((f"Behind {ordinal(goal)}", f"{back:g} game{'' if back == 1 else 's'}"))
    else:
        ref = west.iloc[T.PLAYOFF_SPOTS]  # 7th: the team behind them
        ahead = T.games_back(int(ref["w"]), int(ref["l"]), w, l_)
        rows.append(("Ahead of 7th", f"{ahead:g} game{'' if ahead == 1 else 's'}"))
    out += [f'<div class="race-row"><span>{k}</span><b>{v}</b></div>' for k, v in rows]
    if goal and left:
        need_w, need_l = T.pace_need(w, l_, float(ref["pct"]))
        at = f"{ordinal(goal)} place's pace right now ({f'{ref.pct:.3f}'.removeprefix('0')})"
        out.append('<div class="race-need">' + (
            f"To finish at {at}, they'd need to go <b>{need_w}-{need_l}</b> the rest of the way "
            f"({f'{need_w / left:.3f}'.removeprefix('0')})." if need_w <= left else
            f"Even winning every game left wouldn't reach {at}.") + " That pace will move as the season goes.</div>")
    nxt = T.remaining(ctx.data.schedule, season, tid).head(UP_NEXT)
    if len(nxt):
        res = T.results(ctx.data.schedule, season)
        rec = res.groupby("team_id")["won"].agg(["sum", "count"])
        out.append('<div class="race-sub">Up next</div>')
        for g in nxt.itertuples():
            d = g.date.tz_convert("America/Los_Angeles")
            r_ = (f"{int(rec.loc[g.opp_id, 'sum'])}-{int(rec.loc[g.opp_id, 'count'] - rec.loc[g.opp_id, 'sum'])}"
                  if g.opp_id in rec.index else "0-0")
            out.append(f'<div class="race-game"><span class="d">{d:%b} {d.day}</span><span class="o">'
                       f'{"vs" if g.home else "@"} <img src="{D.logo_url(g.opp_id, dark=False)}" alt="">{g.opp}'
                       f'</span><span class="r">{r_}</span></div>')
    return "".join(out) + "</div>"


def _run_text(run: T.Run) -> str:
    return (f"{'Won' if run.won else 'Lost'} {run.length} straight, {run.start:%b} {run.start.day} to "
            f"{run.end:%b} {run.end.day}")


def _season_record(season: str) -> None:
    """The season game by game: how far over or under .500 they were after each one, longest runs shaded."""
    path = T.record_path(current().data.games, season)
    if path.empty:
        return
    last = path.iloc[-1]
    over = int(last["over"])
    runs = T.longest_runs(path)
    said = [f"{int(last['w'])}-{int(last['l'])} after {len(path)} games, "
            + ("exactly .500." if over == 0 else f"{abs(over)} game{'s' if abs(over) != 1 else ''} "
               f"{'over' if over > 0 else 'under'} .500.")]
    for won in (False, True):
        r_ = runs[won]
        if r_ is not None and r_.length >= 2:
            said.append(f"Longest {'winning' if won else 'losing'} streak: {r_.length} "
                        f"({r_.start:%b} {r_.start.day} to {r_.end:%b} {r_.end.day}).")
    section("Season record", "record", " ".join(said))
    fig = go.Figure()
    for won, fill in ((False, "rgba(217,89,38,0.10)"), (True, "rgba(57,135,229,0.10)")):
        r_ = runs[won]
        if r_ is not None and r_.length >= 2:
            fig.add_vrect(x0=r_.first_game - 0.5, x1=r_.last_game + 0.5, fillcolor=fill, line_width=0, layer="below",
                          annotation_text=_run_text(r_), annotation_position="top left",
                          annotation_font=dict(size=12, color=INK_MARK))
    fig.add_hline(y=0, line=dict(color=GRAY, width=1), annotation_text=".500", annotation_position="top right",
                  annotation_font=dict(size=12, color=INK_MARK))
    where = ["vs" if h else "@" for h in path["home"]]
    fig.add_trace(go.Scatter(
        x=path["n"], y=path["over"], mode="lines+markers", showlegend=False, line=dict(color=CLIPPERS, width=2.5),
        marker=dict(size=12, color=[GOOD if w else BAD for w in path["won"]],
                    symbol=["triangle-up" if w else "triangle-down" for w in path["won"]],
                    line=dict(color=BG, width=1)),
        customdata=np.column_stack([path["date"].dt.strftime("%b %d").str.replace(" 0", " "), where, path["opp"],
                                    np.where(path["won"], "W", "L"), path["pts"], path["opp_pts"], path["w"],
                                    path["l"]]),
        hovertemplate="Game %{x}, %{customdata[0]}: %{customdata[1]} %{customdata[2]}<br>"
                      "%{customdata[3]} %{customdata[4]}-%{customdata[5]} · record %{customdata[6]}-%{customdata[7]}"
                      "<extra></extra>"))
    lo, hi = min(int(path["over"].min()), 0), max(int(path["over"].max()), 0)
    fig.update_yaxes(range=[lo - 2, hi + 3], title="Games over .500", zeroline=False)
    fig.update_xaxes(title="Game", range=[0.5, len(path) + 0.5])
    show(fig, 320)
    st.caption("Each mark is a game: ▲ blue = a win, ▼ orange = a loss. The line is wins minus losses so far; "
               "shading marks the longest losing and winning streaks.")


def page_league() -> None:
    ctx = current()
    data = ctx.data
    PAGE_WHATNOW = ctx.pages["whatnow"]
    season_now_ = st.session_state.get("league_season", data.seasons[0])
    se_net, games_ = D.change_swing(data.game_halves, season_now_, "net_rtg")
    net_all = D.league_view(data.ranks, season_now_, "net_rtg", "change")
    page_top("Vs. the league", S.league_lead(net_all, games_, se_net), season=season_now_)  # from the data
    # every ranked stat (pace excepted: faster isn't better), so whatever a tile or sentence names can be opened
    stat_names = {"net_rtg": "Overall (net rating)", "ortg": "Scoring", "drtg": "Defense",
                  "efg_pct": "Shooting accuracy", "opp_efg_pct": "Opponents' shooting", "tov_pct": "Turnovers",
                  "oreb_pct": "Offensive rebounding", "opp_oreb_pct": "Second chances given up",
                  "opp_ft_rate": "Fouling (opponent free throws)", "pf_per100": "Fouls"}
    band = st.container(key="band_navy_league")  # the season picker and the key cards share the navy band
    season_l = band.columns([1, 5])[0].selectbox("Season", data.seasons, index=0, key="league_season")
    cr = D.clippers_ranks(data.ranks, season_l)
    label_to_metric = {v: k for k, v in D.METRIC_LABELS.items()}
    bands = {}
    for label in cr.index:
        m_ = label_to_metric.get(label)
        se_, n_g = D.change_swing(data.game_halves, season_l, m_) if m_ else (float("nan"), 0)
        if se_ == se_ and n_g:
            all_ = D.league_view(data.ranks, season_l, m_, "change").set_index("team_name")
            mine = all_.loc[all_["is_team"], "value"].iloc[0]
            bands[label] = S.rank_band(all_["value"], mine, S.SWING_Z * se_,  # the site's one rule: 2 SE
                                       D.better_direction(m_) != "lower is better")
    with band:
        answer_cards(S.league_cards(cr, bands, games_))
        prev = data.seasons[data.seasons.index(season_l) + 1] if data.seasons.index(season_l) + 1 < len(
            data.seasons) else None
        if prev is not None and "Net rating" in cr.index:
            se_p, _ = D.change_swing(data.game_halves, prev, "net_rtg")
            prev_all = D.league_view(data.ranks, prev, "net_rtg", "change").set_index("team_name")
            prev_band = (S.rank_band(prev_all["value"], prev_all.loc[prev_all["is_team"], "value"].iloc[0],
                                     S.SWING_Z * se_p) if se_p == se_p else None)
            note = S.season_contrast(int(cr.loc["Net rating"].iloc[-1]),
                                     int(D.clippers_ranks(data.ranks, prev).loc["Net rating"].iloc[-1]), prev,
                                     bands.get("Net rating"), prev_band)
            st.markdown(f'<div class="nu-key">{note}</div>', unsafe_allow_html=True)
        st.caption("How sure: a likely range covers what chance alone could do (two standard errors, as everywhere "
                   "on this site). Only the Clippers have game-by-game halves, so their game-to-game spread stands "
                   "in for every team's.")
    _standings(season_l)
    _season_record(season_l)
    section("How every team changes after halftime", "teams",
            "Pick a stat. Each logo is a team: <b>left = worse after halftime, right = better</b>; higher = "
            "better in first halves. Clippers ringed in orange.")
    metric = st.pills("Stat", list(stat_names), default="net_rtg", format_func=stat_names.get, key="league_metric")
    metric = metric or "net_rtg"
    flip = D.better_direction(metric) == "lower is better"
    sign = -1 if flip else 1  # so right and up always mean better
    ch = D.league_view(data.ranks, season_l, metric, "change").set_index("team_name")
    h1 = D.league_view(data.ranks, season_l, metric, "H1").set_index("team_name")
    ids = data.ranks[data.ranks["season"] == season_l].drop_duplicates("team_name").set_index("team_name")["team_id"]
    q = ch.join(h1[["value", "league_mean"]].add_suffix("_h1")).assign(team_id=ids)
    q["x"] = sign * q["value"]
    q["y"] = sign * (q["value_h1"] - q["league_mean_h1"])
    pct = metric not in ("net_rtg", "tov_pct", *PER_100)
    scale = 100 if pct else 1
    fmt, lvl = change_fmt(metric), level_fmt(metric)  # a change is signed; a first-half level is not
    q[["x", "y"]] *= scale
    xr = float(q["x"].abs().max()) * 1.18 or 1
    yr = float(q["y"].abs().max()) * 1.22 or 1
    fig = go.Figure()
    corner = dict(showarrow=False, font=dict(size=13, color=INK_MARK), opacity=0.75)
    for x_, y_, xa, ya, text in ((-xr, yr, "left", "top", "Strong starts, fade late"),
                                 (xr, yr, "right", "top", "Strong, and get stronger"),
                                 (-xr, -yr, "left", "bottom", "Slow starts, get worse"),
                                 (xr, -yr, "right", "bottom", "Slow starts, finish strong")):
        fig.add_annotation(x=x_, y=y_, xanchor=xa, yanchor=ya, text=f"<b>{text}</b>", **corner)
    fig.add_shape(type="rect", x0=-xr, x1=0, y0=-yr, y1=yr, fillcolor="rgba(217,89,38,0.06)", line_width=0,
                  layer="below")
    fig.add_shape(type="rect", x0=0, x1=xr, y0=-yr, y1=yr, fillcolor="rgba(57,135,229,0.06)", line_width=0,
                  layer="below")
    se_m, _ = D.change_swing(data.game_halves, season_l, metric)
    if se_m == se_m:  # the band a change can move by chance: inside it, a team's change could be no change at all
        sw_ = S.SWING_Z * se_m  # two standard errors, the site's normal swing
        fig.add_shape(type="rect", x0=-sw_ * scale, x1=sw_ * scale, y0=-yr, y1=yr, fillcolor="rgba(59,63,76,0.07)",
                      line_width=0, layer="below")
        fig.add_annotation(x=0, y=-yr, yanchor="bottom", text="normal swing", showarrow=False,
                           font=dict(size=11, color=INK_MARK), bgcolor="rgba(255,255,255,0.9)", borderpad=2)
    fig.add_vline(x=0, line=dict(color=GRAY, width=1))
    fig.add_hline(y=0, line=dict(color=GRAY, width=1, dash="dot"))
    lac = q[q["is_team"]]
    fig.add_trace(go.Scatter(x=lac["x"], y=lac["y"], mode="markers", hoverinfo="skip", showlegend=False,
                             marker=dict(size=46, color="rgba(0,0,0,0)", line=dict(color=FOCUS, width=3))))
    fig.add_trace(go.Scatter(
        x=q["x"], y=q["y"], mode="markers", showlegend=False, marker=dict(size=30, opacity=0),
        customdata=np.column_stack([q.index, [fmt(v) for v in q["value"]], q["rank"],
                                    [lvl(v) for v in q["value_h1"]], [lvl(v) for v in q["league_mean_h1"]]]),
        hovertemplate="<b>%{customdata[0]}</b><br>Change after halftime: %{customdata[1]} "
                      "(%{customdata[2]} of 30)<br>First halves: %{customdata[3]} (league %{customdata[4]})"
                      "<extra></extra>"))
    for name, r_ in q.iterrows():
        fig.add_layout_image(source=D.logo_url(int(r_["team_id"]), dark=False), xref="x", yref="y", x=r_["x"], y=r_["y"],
                             xanchor="center", yanchor="middle", sizex=xr * 0.11, sizey=yr * 0.11,
                             sizing="contain", layer="above")
    fig.update_xaxes(range=[-xr, xr], showticklabels=False, showgrid=False,
                     title="← worse after halftime            better after halftime →")
    fig.update_yaxes(range=[-yr, yr], showticklabels=False, showgrid=False,
                     title="← worse first halves      better first halves →")
    row = q[q["is_team"]].iloc[0]
    left, right = st.columns([2, 1], gap="large")
    with left:
        show(fig, 620)
        st.caption("Center lines: no change at halftime (solid), league-average first half (dotted). Hover a logo "
                   "for the numbers.")
    with right:
        st.metric(f"Clippers' change after halftime, {stat_names[metric].lower()}", f"{ordinal(int(row['rank']))} "
                  "of 30", border=True,
                  help="Rank of the change from first half to second half, not of the level. 1st = improves the "
                       "most.")
        # the delta's color says better or worse, whichever way the stat runs
        st.metric("Clippers' change after halftime", fmt(row["value"]), border=True,
                  delta=("better than the league" if sign * (row["value"] - row["league_mean"]) > 0
                         else "worse than the league"),
                  delta_color="blue" if sign * (row["value"] - row["league_mean"]) > 0 else "orange", delta_arrow="off",
                  help=f"League average change: {fmt(row['league_mean'])}.")
    # full width and tall enough for all 30 rows: the Clippers' row is in view without scrolling inside the table
    with st.expander("Every team, ranked"):
        ranked = q.sort_values("rank").reset_index()
        unit = fmt(0).split(" ", 1)[1]  # said once, in the header, not on every row
        table = pd.DataFrame({"logo": [D.logo_url(int(t), dark=False) for t in ranked["team_id"]],
                              "Team": ranked["team_name"], "Rank": ranked["rank"],
                              f"Change ({unit})": [fmt(v).split(" ", 1)[0] for v in ranked["value"]]})
        mine_ = ranked["is_team"].to_numpy()  # the Clippers' row stands out
        st.dataframe(table.style.apply(lambda r: ["background-color: #e6ecf7; font-weight: 700" if mine_[r.name]
                                                  else "" for _ in r], axis=1),
                     hide_index=True, width="stretch", height=38 + 35 * len(table),
                     column_config={"logo": st.column_config.ImageColumn("", width="small")})

    section("Where the Clippers rank on everything", "ranks",
            "Their level in each half, ranked against the league (not the change, as above): ring = first halves, "
            "dot = second halves; right = better. The dot turns blue when they climb 3+ places after halftime and "
            "orange when they drop 3+.")
    stats = [x for x in cr.index if x != "Pace (possessions)"]
    st.markdown(f'<div class="takeaway"><b>{S.rank_moves(cr)}</b></div>', unsafe_allow_html=True)
    fig = go.Figure()
    for name in stats:
        a, b = cr.loc[name, cr.columns[0]], cr.loc[name, cr.columns[1]]
        fig.add_trace(go.Scatter(x=[a, b], y=[name, name], mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=BAD if b > a + 2 else GOOD if b < a - 2 else LIGHT, width=3)))
    h1r, h2r = cr.loc[stats, cr.columns[0]], cr.loc[stats, cr.columns[1]]
    moved = [BAD if b > a + 2 else GOOD if b < a - 2 else GRAY for a, b in zip(h1r, h2r)]
    # second half: a filled dot colored by the move; first half: a ring drawn on top, so a tie still shows both
    # the legend's 2nd-half swatch is neutral: the dots themselves are blue, orange or gray by the move
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="2nd half (colored by the move)",
                             legendrank=2, marker=dict(color=GRAY, size=13)))
    fig.add_trace(go.Scatter(x=h2r, y=stats, mode="markers", name="2nd half", showlegend=False,
                             marker=dict(color=moved, size=13, line=dict(color=BG, width=1.5)),
                             text=[ordinal(int(v)) for v in h2r],
                             hovertemplate="%{y}: %{text} of 30<extra>2nd half</extra>"))
    fig.add_trace(go.Scatter(x=h1r, y=stats, mode="markers", name="1st half", legendrank=1,
                             marker=dict(symbol="circle-open", color=H1C, size=15, line=dict(width=2.5)),
                             text=[ordinal(int(v)) for v in h1r],
                             hovertemplate="%{y}: %{text} of 30<extra>1st half</extra>"))
    # name the marks on the top row, right above them; one label when both halves share a rank
    if h1r.iloc[0] == h2r.iloc[0]:
        fig.add_annotation(x=h1r.iloc[0], y=stats[0], text="both halves", showarrow=False, yshift=17,
                           font=dict(size=12, color=INK_MARK))
    else:
        for x_, label in ((h1r.iloc[0], "1st half"), (h2r.iloc[0], "2nd half")):
            fig.add_annotation(x=x_, y=stats[0], text=label, showarrow=False, yshift=17,
                               font=dict(size=12, color=INK_MARK))
    fig.update_xaxes(range=[30.5, 0.5], tickvals=[30, 20, 10, 1], ticktext=["30th", "20th", "10th", "1st"],
                     title="League rank (1st = best)")
    fig.update_yaxes(autorange="reversed")
    show(fig, 90 + 38 * len(stats))
    st.caption("Orange: they drop 3+ places after halftime. Blue: they climb 3+. Gray: within 2.")
    with st.expander("The ranks as a table"):
        shown = cr.map(ordinal)
        if "Pace (possessions)" in shown.index:  # a change in pace isn't better or worse, so it has no rank
            shown.loc["Pace (possessions)", shown.columns[-1]] = "—"
        st.dataframe(shown.rename(index={"Pace (possessions)": "Pace (1st = fastest, not best)"},
                                  columns={"change (1H to 2H)": "Change (1H to 2H)"}),
                     width="stretch", height=38 + 35 * len(cr))
    next_step(PAGE_WHATNOW, "So what has to change? What the numbers point to.")
