"""What now?: what has to change after halftime, as team numbers with a target each.

No player is singled out. Each area of the game is judged on one team number: where it is after halftime, the
target (the team's own first-half level, moved by the league's usual halftime shift), what hitting it is worth,
and whether the gap is beyond the normal swing yet. The one player view is positive only: who the team does best
with after halftime.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from courtside.viz import dashboard_data as D
from courtside.viz import graphics as G
from courtside.viz import halftime as H
from courtside.viz import whatnow as W
from courtside.web.context import current
from courtside.web.theme import BAD, GOOD, H1C, INK_MARK, MUTED_BAR, signed
from courtside.web.ui import (answer_cards, face, fill_toc, next_step, page_top, picture, section, show, toc_slot,
                              track)

REPO = "https://github.com/JayJaden06/clippers-courtside"


def status_pill(c) -> str:
    """A call's status as a pill: blue or orange tint only for a decided call, by its direction; outline otherwise."""
    kind = ("better" if c.better else "worse") if c.status == W.BEYOND and c.better is not None else "plain"
    return f'<span class="wpill {kind}">{c.status}</span>'


def watch_card(cs) -> str:
    """The page's ledger: every call, decided ones first, in a navy-headed card that ends on the closing line."""
    rows = sorted(cs, key=lambda c: c.status != W.BEYOND)  # stable: tile order within each group
    split = sum(c.status == W.BEYOND for c in cs)
    body = "".join(
        f'<tr{" class=\"split\"" if i == split and 0 < split < len(rows) else ""}><td>{c.watch}</td>'
        f'<td class="num">{c.today}</td><td>{c.flips}</td><td>{status_pill(c)}</td></tr>'
        for i, c in enumerate(rows))
    return ('<div class="watch-card"><table class="watch"><thead><tr><th>What we\'re watching</th>'
            '<th class="num">Today</th><th>Changes if…</th><th>Status</th></tr></thead>'
            f'<tbody>{body}</tbody></table><div class="watch-foot">{W.closing_line(cs)}</div></div>')


def collapse_swing(k1: dict) -> tuple[float, float]:
    """The drop's range at the site's normal swing (2 standard errors), from the analysis's 90% bootstrap range."""
    mid = (k1["boot_lo"] + k1["boot_hi"]) / 2
    se = (k1["boot_hi"] - k1["boot_lo"]) / (2 * 1.645)
    return mid - W.SWING_Z * se, mid + W.SWING_Z * se


def how_sure(k1: dict, n_games: int) -> str:
    """One line from the data: is the collapse itself beyond what chance can do yet?"""
    lo, hi = collapse_swing(k1)
    line = (f"How sure: after {n_games} games the Clippers' net rating changes by {signed(k1['net_change'])} per 100 "
            f"possessions after halftime, with a normal swing of {signed(lo)} to {signed(hi)}. ")
    if lo < 0 < hi:
        return line + ("That includes zero, so the change itself could still be chance; the calls below are what to "
                       "watch, not proof.")
    return line + f"That excludes zero: the {'drop' if hi < 0 else 'rise'} is more than chance."


def _signed(v, d: int = 1) -> str:
    return "" if v != v else f"{v:+.{d}f}".replace("-", "−")


def tidy(df: pd.DataFrame, fmt: dict, tint: dict | None = None):
    """A data table's look: real minus signs and whole percents (fmt: column -> formatter), and blue or orange
    text only where a row's call is decided (tint: column -> Series of BAD_TEXT / GOOD_TEXT / "")."""
    st_ = df.style.format(fmt, na_rep="")
    for col, colors in (tint or {}).items():
        st_ = st_.apply(lambda s, c=colors: [f"color: {x}; font-weight: 700" if x else "" for x in c], subset=[col])
    return st_


def fit(n: int) -> int:
    """Tall enough to show every row: no scrolling inside a 14-row table."""
    return 38 + 35 * n


# ------------------------------------------------------------ the fix list

def stat_color(s: H.Stat) -> str:
    """Orange or blue only for a gap beyond the normal swing; gray inside it."""
    return MUTED_BAR if s.better is None else GOOD if s.better else BAD


def target_panel(stats: list[H.Stat]) -> str:
    """Before -> after halftime for each stat, on a track whose ring sits at the target inside its normal swing."""
    out = ['<div class="cmp"><div class="cmp-title">Before → after halftime</div>']
    for s in stats:
        lo = min(s.target - s.swing, s.h2, s.h1)
        hi = max(s.target + s.swing, s.h2, s.h1)
        pad = 0.2 * (hi - lo or 1)
        color = stat_color(s)
        out.append(f'<div class="cmp-row"><div class="cmp-top"><span class="cmp-label">{s.label}</span>'
                   f'<span class="cmp-vals"><span class="b">{H.fmt(s.key, s.h1)}</span> → '
                   f'<span style="color:{color if s.better is not None else "inherit"}">{H.fmt(s.key, s.h2)}</span>'
                   f'</span></div>' + track(s.target, s.h2, lo - pad, hi + pad, color, band=s.swing)
                   + f'<div class="cmp-sub">target {H.fmt(s.key, s.target)} · normal swing '
                   f'±{H.fmt_change(s.key, s.swing).lstrip("+")}</div></div>')
    return "".join(out) + "</div>"


QTR = ["1st", "2nd", "3rd", "4th"]
THIN_MINUTES = 10  # second-half minutes a game: below this an on/off number is a lean at most


def _alarm(s: H.Stat) -> bool:
    """Orange only for a stat that's worse than its target beyond the normal swing."""
    return s.better is False


def worth_chart(areas: list[H.Area]) -> None:
    """Where the points are: one lollipop per area, the points a game hitting its target is worth."""
    ys = [a.name for a in areas]
    color = [stat_color(a.stat) for a in areas]  # gray until a gap is beyond the normal swing
    ws = [a.worth for a in areas]
    fig = go.Figure(go.Bar(x=ws, y=ys, orientation="h", width=0.1, marker_color=color, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=ws, y=ys, mode="markers+text",
        marker=dict(size=20, color=color, line=dict(color="#ffffff", width=2)),
        text=["on target" if abs(w) < 0.05 else f"already {-w:.1f} better" if w < 0 else f"{signed(w)} a game"
              for w in ws],
        textposition=["middle left" if w < -0.05 else "middle right" for w in ws],
        textfont=dict(size=14, color=INK_MARK), cliponaxis=False, customdata=[a.status for a in areas],
        hovertemplate="%{y}: %{x:+.1f} points a game if it hit its target (%{customdata})<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=MUTED_BAR, width=1))
    hi = max([a.worth for a in areas] + [1]) * 1.35
    lo = min([a.worth for a in areas] + [0]) * 1.5 - 1.2  # room for a label left of a negative dot
    fig.update_xaxes(range=[lo, hi], title="Points a game if this one number hit its target")
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=14))
    show(fig, 90 + 46 * len(areas), showlegend=False)


def _stat(a: H.Area, key: str) -> H.Stat | None:
    return next((s for s in [a.stat] + a.support if s.key == key), None)


def _bullets(stats: list[tuple[H.Stat, str]]) -> None:
    """Bullet gauges: the bar is after halftime, the dark line the target, the pale band its normal swing."""
    fig = go.Figure()
    n = len(stats)
    for i, (s, title) in enumerate(stats):
        k = 100 if s.spec.kind == "pct" else 1
        lo = min(s.target - 2 * s.swing, s.h2) * k
        hi = max(s.target + 2 * s.swing, s.h2) * k
        pad = 0.1 * (hi - lo)
        top = 1 - i / n
        ink = stat_color(s)
        fig.add_trace(go.Indicator(
            mode="number+gauge", value=s.h2 * k, title=dict(text=title, font=dict(size=14)),
            number=dict(suffix="%" if k == 100 else "", valueformat=".0f" if k == 100 else ".1f",
                        font=dict(size=34, color=ink, family="Barlow Condensed, sans-serif", weight=800)),
            domain=dict(x=[0.4, 0.88], y=[top - 1 / n + 0.12, top - 0.12]),
            gauge=dict(shape="bullet", axis=dict(range=[lo - pad, hi + pad], tickfont=dict(size=12)),
                       bar=dict(color=ink, thickness=0.4), bgcolor="rgba(0,0,0,0)", borderwidth=0,
                       steps=[dict(range=[(s.target - s.swing) * k, (s.target + s.swing) * k], color="#e3e0d8")],
                       threshold=dict(line=dict(color=INK_MARK, width=4), thickness=0.85, value=s.target * k))))
    show(fig, 120 + 95 * n, margin=dict(l=8, r=40, t=20, b=8))


def _panel(svg: str, max_width: str) -> None:
    """A drawing on a white card that fills its column (so every fix's picture lines up at the same edges); the
    drawing itself stays at most ``max_width`` wide, centered in the card."""
    picture(svg.replace("<svg viewBox", f'<svg style="max-width:{max_width};display:block;margin:0 auto" viewBox', 1))


def area_graphic(a: H.Area, q: pd.DataFrame) -> list[str]:
    """A different picture for each area of the game, drawn from its own numbers. Returns the notes that go with
    it (its key and any orange it shows), for the text column beside it."""
    notes: list[str] = []
    if a.key == "defense":
        paint, fast, three = _stat(a, "opp_paint"), _stat(a, "opp_fast"), _stat(a, "opp_fg3")
        _panel(G.paint_points(paint.h1, paint.h2, fast.h1, fast.h2, three.h1, three.h2,
                              alarm_paint=_alarm(paint), alarm_fast=_alarm(fast), alarm_three=_alarm(three)), "450px")
    elif a.key == "turnovers":
        cost = _stat(a, "pts_per_tov")
        _panel(G.points_per_ten(cost.h1, cost.h2, alarm=_alarm(cost)), "680px")
    elif a.key == "dreb":
        notes.append("Bar = after halftime now · dark line = target · pale band = its normal swing.")
        _bullets([(a.stat, "Defensive rebounds<br><span style='font-size:12px'>share of their misses</span>"),
                  (_stat(a, "opp_2nd"), "Second-chance points<br><span style='font-size:12px'>allowed a game</span>")])
    elif a.key == "oreb" and len(q):
        fig = go.Figure()
        fig.add_vrect(x0=1.5, x1=3.5, fillcolor="#e9eef7", line_width=0, layer="below",
                      annotation_text="after halftime", annotation_position="top left",
                      annotation_font=dict(size=13, color=INK_MARK))
        for col, name, color, dash in (("oreb", "Their own misses grabbed back", INK_MARK, "solid"),
                                       ("dreb", "The other team's misses grabbed", MUTED_BAR, "dot")):
            fig.add_trace(go.Scatter(
                x=QTR, y=q[col], mode="lines+markers+text", name=name, line=dict(color=color, width=3, dash=dash),
                marker=dict(size=11, color=color), text=[f"{v:.0%}" for v in q[col]], textposition="top center",
                textfont=dict(size=13, color=color),
                hovertemplate="%{x} quarter: %{y:.1%}<extra>" + name + "</extra>"))
        fig.update_yaxes(tickformat=".0%", range=[0, 1], title="Rebounds grabbed, by quarter")
        fig.update_xaxes(ticksuffix=" qtr")
        show(fig, 330)
    elif a.key == "shooting":
        fg3, ft = _stat(a, "fg3"), _stat(a, "ft")
        _panel(G.makes_of_ten([("Threes, before halftime", fg3.h1, False), ("Threes, after", fg3.h2, _alarm(fg3)),
                               ("Free throws, before", ft.h1, False), ("Free throws, after", ft.h2, _alarm(ft))]),
               "700px")
    elif a.key == "fouls" and len(q):
        fig = go.Figure(go.Bar(
            x=[f"{x} quarter" for x in QTR], y=q["opp_fta100"], marker_color=[H1C, H1C, INK_MARK, INK_MARK],
            text=[f"{v:.0f}" for v in q["opp_fta100"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{x}: opponents shoot %{y:.0f} free throws per 100 shots<extra></extra>"))
        fig.update_yaxes(range=[0, float(q["opp_fta100"].max()) * 1.3], title="Opponents' free throws per 100 shots")
        show(fig, 320, showlegend=False)
        notes.append("Gray = first half, dark = second half. Free throws rise for every team late in games, once "
                     "the bonus starts; the target allows for that.")
    # a piece of the picture can be beyond its own swing while the area's main number isn't yet: say so
    drawn = {"defense": ("opp_paint", "opp_fast", "opp_fg3"), "turnovers": ("pts_per_tov",), "shooting": ("fg3", "ft")}
    alarmed = [s for k in drawn.get(a.key, ()) if (s := _stat(a, k)) is not None and _alarm(s) and s is not a.stat]
    if alarmed and a.stat.better is None:
        names = " and ".join(s.label.split(",")[0].lower() for s in alarmed)
        notes.append(f"Orange marks {names}: worse after halftime beyond {'their' if len(alarmed) > 1 else 'its'} "
                     f"own normal swing. The area's main number, {a.stat.label.split(' (')[0].lower()}, isn't there "
                     f"yet ({a.status.lower()}).")
    return notes


def worth_line(a: H.Area) -> str:
    if a.worth >= 0.05:
        return f"Hitting the target is worth about <b>{a.worth:.1f} points a game</b> after halftime."
    if a.worth <= -0.05:
        return f"Already {-a.worth:.1f} points a game better than its target after halftime."
    return "On target after halftime."


def exact(s: H.Stat, v: float) -> str:
    """A value one decimal finer than the page's usual, so a threshold never rounds onto today's number."""
    return f"{v:.1%}" if s.spec.kind == "pct" else f"{v:.2f}" if s.spec.kind == "ratio" else f"{v:.1f}"


def flips(s: H.Stat) -> str:
    """What would change this stat's status, at the normal swing."""
    worse_side = s.target - s.swing if s.spec.higher_better else s.target + s.swing
    better_side = s.target + s.swing if s.spec.higher_better else s.target - s.swing
    word = "under" if s.spec.higher_better else "over"
    back = "over" if s.spec.higher_better else "under"
    if s.status == W.BEYOND and not s.better:
        return f"it gets back {back} {exact(s, worse_side)}"
    if s.status == W.BEYOND:
        return f"it falls {word} {exact(s, better_side)}"
    return f"it goes {word} {exact(s, worse_side)}"


def as_call(a: H.Area) -> W.Call:
    s = a.stat
    return W.Call(s.label, exact(s, s.h2).replace("-", "−"), flips(s), s.status,
                  a.need, better=s.better)


def page_whatnow() -> None:
    ctx = current()
    data = ctx.data
    meta = ctx.meta
    season_now = ctx.season_now
    season_prev = ctx.season_prev
    settings = ctx.settings
    n_games = int(meta.get("games", 0))
    page_top("What has to change after halftime",
             f"{n_games} games in: the team numbers that slip after halftime, a target for each, and what hitting "
             "it is worth. Team stats only.")
    nav_ = toc_slot("whatnow")
    res = {r["id"]: r for r in data.analysis.get("results", [])}
    areas = H.areas(data.game_halves, season_now, data.ranks, season_prev)
    fix = [a for a in areas if a.fixable]

    with st.container(key="band_navy_whatnow"):
        if "H1" in res:  # how sure comes first: it frames every number below it
            st.markdown(f'<div class="nu-key how-sure">{how_sure(res["H1"]["key"], n_games)}</div>',
                        unsafe_allow_html=True)
        if fix:
            answer_cards([W.Verdict(
                a.name, f"{H.fmt(a.stat.key, a.stat.h2)} · target {H.fmt(a.stat.key, a.stat.target)}",
                f"{a.stat.label} after halftime now, and its target. Worth about {a.worth:.1f} points a game. "
                f"{a.status}.", "bad" if a.better is False else "info", f"fix-{a.key}",
                ("swing", a.stat.target, a.stat.h2, a.stat.swing)) for a in fix[:3]], cols=3)
        else:
            st.markdown('<div class="nu-key how-sure">Every team number is at or better than its target after '
                        "halftime right now.</div>", unsafe_allow_html=True)
    with st.expander("Read it as text instead"):
        st.markdown("\n".join(f"- **{a.name}** ({a.status.lower()}): {a.need} {worth_line(a)}" for a in areas),
                    unsafe_allow_html=True)

    # ------------------------------------------------------------ the fix list
    section("The fix list, biggest first", "fixes",
            (f"<b>{len(fix)} of {len(areas)}</b> areas are worse after halftime than their target"
             + (f"; {sum(a.status == W.BEYOND for a in fix)} of them beyond the normal swing." if fix else ".")
             + " The target is the team's own first-half number, moved by however much the average team's moves "
             "after halftime."))
    st.markdown("**Where the points are**")
    worth_chart(areas)
    st.caption("Each worth assumes that one number hits its target and nothing else changes. The areas overlap (a "
               "turnover can become a fast-break layup), so the worths don't add up to the whole drop. Orange or "
               "blue only when the gap is beyond the normal swing.")
    if fix:  # the key to every panel below, before the first one
        st.caption("In each fix below: ring = target, pale band = its normal swing (two standard errors, from "
                   "resampling the season's games), dot = after halftime now.")
    q = H.quarters(data.game_halves, season_now)
    for i, a in enumerate(fix, 1):
        st.markdown(f'<div class="fix-head" id="fix-{a.key}"><span class="fix-n">{i}</span>'
                    f'<h3 class="fix-name">{a.name}</h3>{status_pill(a)}</div>', unsafe_allow_html=True)
        # every fix reads the same way: the words and numbers on the left, its picture on the right, so the
        # pictures line up down the page instead of zigzagging
        with st.container(key=f"fixblock_{a.key}"):
            words, pic = st.columns([1, 1.15], gap="large", vertical_alignment="center")
            with pic:
                notes = area_graphic(a, q)
            words.markdown(f'<div class="takeaway">{a.need}</div><div class="fix-worth">{worth_line(a)}</div>'
                           + target_panel([a.stat])
                           + "".join(f'<div class="fix-note">{n}</div>' for n in notes), unsafe_allow_html=True)
    hold = [a for a in areas if not a.fixable]
    if hold:  # at or better than target: one short card each, no fix to draw
        st.markdown('<h3 class="hold-head">Holding up after halftime</h3>', unsafe_allow_html=True)
        for start in range(0, len(hold), 3):
            for col, a in zip(st.columns(3, gap="medium"), hold[start:start + 3]):
                s = a.stat
                col.markdown(
                    f'<div class="hold-card" id="fix-{a.key}"><div class="hold-top"><h4 class="fix-name">{a.name}'
                    f'</h4>{status_pill(a)}</div><div class="hold-vals">{s.label}: <b>{H.fmt(s.key, s.h1)} → '
                    f'{H.fmt(s.key, s.h2)}</b> · target {H.fmt(s.key, s.target)}</div>'
                    f'<div class="hold-need">{a.need}</div></div>', unsafe_allow_html=True)

    # ------------------------------------------------------------ who plays well after halftime
    well = H.playing_well(D.on_roster(W.rotation(data.player_box, data.onoff, data.bio, season_now,
                                                 settings.team_abbreviation), data.roster)
                          if len(data.onoff) else None)
    thin = int((well["h2_mpg"].round() < THIN_MINUTES).sum()) if len(well) else 0  # as the cards show it
    section("Who plays well after halftime", "well",
            ("The team does best after halftime with these players on the floor (points per 100 trips with him on, "
             "minus with him off). Worth watching whether their second-half minutes grow"
             + (f"; {thin} of them play under {THIN_MINUTES} minutes a game after halftime, so this is a lean, "
                "not a plan." if thin else ".")
             if len(well) else "No player's second-half minutes stand out yet."))
    if len(well):
        roster = (data.roster.set_index("player_name") if len(data.roster)
                  else pd.DataFrame(columns=["number", "position"]))
        cards = []
        for r in well.itertuples():
            info = roster.loc[r.player_name] if r.player_name in roster.index else None
            num = f"#{info['number']}" if info is not None and str(info["number"]).strip() else ""
            chip = ('<span class="chip out">Beyond the swing</span>' if r.sure else
                    '<span class="chip out muted">Too early to be sure</span>')
            cards.append(
                f'<div class="pcard"><div class="pc-top"><span class="pc-num">{num}</span>'
                f'<span class="pc-pos">{info["position"] if info is not None else ""}</span>'
                f'<img src="{face(r.player_name) or ""}" alt="" loading="lazy"></div><div class="pc-body">'
                f'<div class="pc-name">{r.player_name}</div><div class="pc-status"><b>{signed(r.h2_on_off, 0)}</b> '
                f'per 100 with him on<br>{r.h2_mpg:.0f} min a game after halftime</div>'
                f'<div class="chips">{chip}</div></div></div>')
        st.markdown(f'<div class="rcards" style="--cols:{min(len(cards), 5)}">{"".join(cards)}</div>',
                    unsafe_allow_html=True)
        st.caption("Players with 40+ second-half minutes; only the ones the team is better with are shown. "
                   "On/off numbers depend on who else is on the floor, so read them as a lean, not proof.")

    # ------------------------------------------------------------ what would change this
    cs = [as_call(a) for a in areas]
    if "H1" in res:
        lo, hi = collapse_swing(res["H1"]["key"])
        cs.append(W.Call("The second-half change itself (net rating)", signed(res["H1"]["key"]["net_change"]),
                         "the normal swing stops including zero" if lo < 0 < hi else "the normal swing includes zero",
                         W.TOO_EARLY if lo < 0 < hi else W.BEYOND, "", better=None if lo < 0 < hi else hi > 0))
    section("What to watch next", "watch",
            "Every number above, today, and what would change its status at the normal swing.")
    st.markdown(watch_card(cs), unsafe_allow_html=True)
    st.caption(f"Everything on this page reruns after each game. [The rules behind every target]({REPO}/blob/main/"
               "src/courtside/viz/halftime.py) are written out in the code.")
    next_step(ctx.pages["replay"], "Back to the games: watch these numbers play out, one game at a time.")
    fill_toc(nav_)
