"""Team numbers before and after halftime: what slips, what's behind it, and what would fix it.

No player is singled out. Every number here is the team's, summed over its games:
- Each stat compares the second half with the first.
- The target is the team's own first-half level, moved by however much the average team's number moves after
  halftime (some stats, like free throws, rise for everyone once teams reach the bonus).
- The normal swing is two standard errors of the change, found by resampling the team's games. A gap bigger
  than that is "beyond the swing"; a smaller one could still be chance.
- "Worth" is the points a game the team would gain if that one stat hit its target and nothing else changed.
  The areas overlap (a turnover can become a fast-break layup), so the worths don't add up to the whole drop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from courtside.viz.whatnow import BEYOND, NO_GAP, TOO_EARLY

SWING_Z = 2.0  # the site's normal swing: two standard errors (the same as story.SWING_Z and whatnow.SWING_Z)
BOOT = 2000  # resamples of the season's games for each standard error
TOV_COST_UP = 0.2  # points a turnover: a rise this big in what a kind of turnover costs counts as "costs more"
QUARTERS = ["Q1", "Q2", "Q3", "Q4"]

Col = Callable[[pd.DataFrame], pd.Series]


@dataclass(frozen=True)
class Spec:
    label: str
    num: Col
    den: Col | None  # None: a per-game count
    higher_better: bool
    kind: str  # "pct", "pg" (a game, one decimal), "ratio" (two decimals) or "per100"
    league: str | None = None  # league_half_ranks metric with the same meaning, for the league's halftime shift
    league_flip: bool = False  # the league metric is the complement (defensive boards = 1 - opp. offensive boards)


def _tov(d: pd.DataFrame) -> pd.Series:
    return d["tov"] + d["tov_team"]


SPECS: dict[str, Spec] = {
    "margin": Spec("Score margin, a game", lambda d: d["pts"] - d["opp_pts"], None, True, "signed"),
    "efg": Spec("Shooting accuracy (eFG%)", lambda d: d["fgm"] + 0.5 * d["fg3m"], lambda d: d["fga"], True, "pct",
                "efg_pct"),
    "fg3": Spec("Three-point shooting", lambda d: d["fg3m"], lambda d: d["fg3a"], True, "pct"),
    "ft": Spec("Free-throw shooting", lambda d: d["ftm"], lambda d: d["fta"], True, "pct"),
    "opp_efg": Spec("Opponents' shooting (eFG%)", lambda d: d["opp_fgm"] + 0.5 * d["opp_fg3m"],
                    lambda d: d["opp_fga"], False, "pct", "opp_efg_pct"),
    "opp_fg3": Spec("Opponents' three-point shooting", lambda d: d["opp_fg3m"], lambda d: d["opp_fg3a"], False, "pct"),
    "opp_paint": Spec("Paint points allowed, a game", lambda d: d["opp_pts_paint"], None, False, "pg"),
    "opp_fast": Spec("Fast-break points allowed, a game", lambda d: d["opp_pts_fast_break"], None, False, "pg"),
    "tov100": Spec("Turnovers per 100 plays", lambda d: 100 * _tov(d), lambda d: d["possessions"], False, "per100",
                   "tov_pct"),
    "pts_per_tov": Spec("Points allowed per turnover", lambda d: d["opp_pts_off_tov"], _tov, False, "ratio"),
    "live_share": Spec("Turnovers that are steals (live ball)", lambda d: d["tov_live"], _tov, False, "pct"),
    "tov": Spec("Turnovers, a game", _tov, None, False, "pg"),
    "live_pts": Spec("Points allowed per steal", lambda d: d["opp_pts_off_live_tov"], lambda d: d["tov_live"],
                     False, "ratio"),
    "dead_pts": Spec("Points allowed per dead-ball turnover", lambda d: d["opp_pts_off_dead_tov"],
                     lambda d: _tov(d) - d["tov_live"], False, "ratio"),
    "opp_off_tov": Spec("Points allowed off turnovers, a game", lambda d: d["opp_pts_off_tov"], None, False, "pg"),
    "oreb": Spec("Offensive rebounds (share of own misses)", lambda d: d["oreb"], lambda d: d["oreb"] + d["opp_dreb"],
                 True, "pct", "oreb_pct"),
    "dreb": Spec("Defensive rebounds (share of their misses)", lambda d: d["dreb"],
                 lambda d: d["dreb"] + d["opp_oreb"], True, "pct", "opp_oreb_pct", league_flip=True),
    "own_2nd": Spec("Second-chance points, a game", lambda d: d["pts_2nd_chance"], None, True, "pg"),
    "opp_2nd": Spec("Second-chance points allowed, a game", lambda d: d["opp_pts_2nd_chance"], None, False, "pg"),
    "opp_fta100": Spec("Opponents' free throws per 100 shots", lambda d: 100 * d["opp_fta"], lambda d: d["opp_fga"],
                       False, "per100", "opp_ft_rate"),
}


def fmt(key: str, v: float) -> str:
    """A stat's value in its own unit, with a real minus sign."""
    if v != v:
        return "–"
    kind = SPECS[key].kind
    s = (f"{v:.0%}" if kind == "pct" else f"{v:.2f}" if kind == "ratio" else f"{v:+.1f}" if kind == "signed"
         else f"{v:.0f}" if kind == "per100" else f"{v:.1f}")
    return s.replace("-", "−")


def fmt_change(key: str, v: float) -> str:
    """A change in a stat's unit: percentage points for a rate."""
    kind = SPECS[key].kind
    s = (f"{100 * v:+.0f} pts" if kind == "pct" else f"{v:+.2f}" if kind == "ratio" else f"{v:+.1f}")
    return s.replace("-", "−")


@dataclass
class Stat:
    key: str
    h1: float
    h2: float
    swing: float  # two standard errors of the second-half change
    league_shift: float = 0.0  # how much the average team's number moves after halftime
    prev_h1: float = float("nan")  # last season, for context
    prev_h2: float = float("nan")

    @property
    def spec(self) -> Spec:
        return SPECS[self.key]

    @property
    def label(self) -> str:
        return self.spec.label

    @property
    def target(self) -> float:
        """The first-half level, moved by the league's usual halftime shift."""
        return self.h1 + self.league_shift

    @property
    def gap(self) -> float:
        """How far the second half sits from the target, signed so that positive is worse."""
        d = self.h2 - self.target
        return -d if self.spec.higher_better else d

    @property
    def beyond(self) -> bool:
        return abs(self.h2 - self.target) > self.swing

    @property
    def status(self) -> str:
        if self.gap > 0:
            return BEYOND if self.beyond else TOO_EARLY
        return BEYOND if self.beyond else NO_GAP

    @property
    def better(self) -> bool | None:
        """Which way a decided stat points: True better than its target, False worse, None inside the swing."""
        return None if not self.beyond else self.gap < 0


def _games(gh: pd.DataFrame, season: str, split: str) -> pd.DataFrame:
    g = gh[(gh["season"] == season) & (gh["split"].astype(str) == split)]
    return g.set_index("game_id").sort_index()


def _parts(g: pd.DataFrame, spec: Spec) -> tuple[np.ndarray, np.ndarray]:
    num = spec.num(g).astype(float).to_numpy()
    den = np.ones(len(g)) if spec.den is None else spec.den(g).astype(float).to_numpy()
    return num, den


def _value(num: np.ndarray, den: np.ndarray) -> float:
    d = den.sum()
    return float(num.sum() / d) if d else float("nan")


def stat(gh: pd.DataFrame, season: str, key: str, ranks: pd.DataFrame | None = None,
         prev: str | None = None, a: str = "H1", b: str = "H2") -> Stat:
    """One stat in two parts of the game (default: the halves), with its normal swing from resampled games."""
    spec = SPECS[key]
    g1, g2 = _games(gh, season, a), _games(gh, season, b)
    ids = g1.index.intersection(g2.index)
    g1, g2 = g1.loc[ids], g2.loc[ids]
    n1, d1 = _parts(g1, spec)
    n2, d2 = _parts(g2, spec)
    v1, v2 = _value(n1, d1), _value(n2, d2)
    swing = float("nan")
    if len(ids) >= 2:
        idx = np.random.default_rng(0).integers(0, len(ids), (BOOT, len(ids)))
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = n2[idx].sum(1) / d2[idx].sum(1) - n1[idx].sum(1) / d1[idx].sum(1)
        swing = SWING_Z * float(np.nanstd(boot))
    shift = 0.0
    if spec.league and ranks is not None and len(ranks) and (a, b) == ("H1", "H2"):
        lg = ranks[(ranks["season"] == season) & (ranks["metric"] == spec.league) & (ranks["split"] == "change")]
        if len(lg):
            shift = float(lg["league_mean"].iloc[0]) * (-1 if spec.league_flip else 1)
            shift *= 100 if spec.kind == "per100" and spec.league == "opp_ft_rate" else 1
    p1 = p2 = float("nan")
    if prev:
        q1, q2 = _games(gh, prev, a), _games(gh, prev, b)
        if len(q1) and len(q2):
            p1, p2 = _value(*_parts(q1, spec)), _value(*_parts(q2, spec))
    return Stat(key, v1, v2, swing, shift, p1, p2)


def zone_calls(shots: pd.DataFrame, season: str, higher_better: bool) -> dict[str, bool | None]:
    """For each shot zone, whether the after-halftime make rate moved beyond its normal swing.

    True: better beyond the swing, False: worse beyond it, None: inside it. The swing comes from resampling
    the season's games, the same way as every other stat on the site."""
    s = shots[(shots["season"] == season) & shots["half"].isin(["H1", "H2"])]
    out: dict[str, bool | None] = {}
    if s.empty:
        return out
    ids = pd.Index(sorted(s["game_id"].unique()))
    idx = np.random.default_rng(0).integers(0, len(ids), (BOOT, len(ids)))
    for zone, z in s.groupby("zone"):
        t = z.groupby(["game_id", "half"])["made"].agg(["sum", "size"]).unstack("half").reindex(ids).fillna(0)
        m1, n1 = t[("sum", "H1")].to_numpy(float), t[("size", "H1")].to_numpy(float)
        m2, n2 = t[("sum", "H2")].to_numpy(float), t[("size", "H2")].to_numpy(float)
        if not n1.sum() or not n2.sum():
            out[zone] = None
            continue
        change = m2.sum() / n2.sum() - m1.sum() / n1.sum()
        with np.errstate(invalid="ignore", divide="ignore"):
            boot = m2[idx].sum(1) / n2[idx].sum(1) - m1[idx].sum(1) / n1[idx].sum(1)
        swing = SWING_Z * float(np.nanstd(boot))
        out[zone] = None if abs(change) <= swing else bool((change > 0) == higher_better)
    return out


# ------------------------------------------------------------- the areas of the game, and what would fix each

@dataclass
class Area:
    key: str
    name: str
    stat: Stat  # the number the area is judged on
    support: list[Stat] = field(default_factory=list)  # the numbers behind it
    worth: float = 0.0  # points a game if the stat hit its target and nothing else changed
    need: str = ""  # what has to happen, in a sentence, from the numbers

    @property
    def status(self) -> str:
        return self.stat.status

    @property
    def better(self) -> bool | None:
        return self.stat.better

    @property
    def fixable(self) -> bool:
        """Worse after halftime than its target (beyond the swing or not yet)."""
        return self.stat.gap > 0


def _worst(stats: list[Stat]) -> Stat:
    """The supporting stat that moved most the wrong way, measured against its own swing."""
    return max(stats, key=lambda s: s.gap / s.swing if s.swing and s.swing == s.swing else s.gap)


def _pg(gh: pd.DataFrame, season: str, split: str, col: Col) -> float:
    g = _games(gh, season, split)
    return float(col(g).sum() / max(len(g), 1))


KINDS = {"bad_pass": "Bad passes", "lost_ball": "Lost balls (stripped or fumbled)", "offensive_foul": "Offensive fouls",
         "violation": "Travels and other violations", "shot_clock": "Shot-clock violations"}


def areas(gh: pd.DataFrame, season: str, ranks: pd.DataFrame | None = None, prev: str | None = None) -> list[Area]:
    """Six areas of the game, each judged on one team number, with a target and what hitting it is worth.

    Sorted by worth, biggest first: the top of the list is where the most points are."""
    s = {k: stat(gh, season, k, ranks, prev) for k in SPECS}
    h2 = lambda col: _pg(gh, season, "H2", col)  # noqa: E731
    out = []

    # defense: opponents' shots
    d = s["opp_efg"]
    sup = [s["opp_paint"], s["opp_fast"], s["opp_fg3"]]
    w = _worst(sup)
    where = {"opp_paint": "in the paint", "opp_fast": "on fast breaks", "opp_fg3": "from three"}[w.key]
    out.append(Area(
        "defense", "Defense: opponents' shots", d, sup,
        d.gap * h2(lambda g: g["opp_fga"]) * 2,
        (f"Hold opponents to about <b>{fmt('opp_efg', d.target)}</b> shooting after halftime (now "
         f"{fmt('opp_efg', d.h2)}). The extra comes mostly {where}: {fmt(w.key, w.h1)} before halftime, "
         f"{fmt(w.key, w.h2)} after." if d.gap > 0 else
         f"Opponents shoot {fmt('opp_efg', d.h2)} after halftime against a target of "
         f"{fmt('opp_efg', d.target)}: nothing to fix here right now.")))

    # turnovers: how many, and what each one costs
    rate, cost = s["tov100"], s["pts_per_tov"]
    poss = h2(lambda g: g["possessions"])
    now = h2(lambda g: g["opp_pts_off_tov"])
    w_tov = now - rate.target / 100 * poss * cost.target  # both back on target, second-half possessions
    key = cost if cost.gap / (cost.swing or 1) >= rate.gap / (rate.swing or 1) else rate
    live = s["live_share"]
    ld = live_dead(gh, season)
    up_live = ld.loc["H2", "live_pts"] - ld.loc["H1", "live_pts"]
    up_dead = ld.loc["H2", "dead_pts"] - ld.loc["H1", "dead_pts"]
    if key is cost and cost.gap > 0:
        need = (f"Make turnovers cost less: opponents score <b>{fmt('pts_per_tov', cost.h2)}</b> points off each "
                f"one after halftime, {fmt('pts_per_tov', cost.h1)} before. ")
        pair = lambda c: f"{ld.loc['H1', c]:.2f} → {ld.loc['H2', c]:.2f}"  # noqa: E731
        if up_live >= TOV_COST_UP and up_dead >= TOV_COST_UP:
            need += (f"Steals and dead balls both cost more ({pair('live_pts')} and {pair('dead_pts')} points "
                     "each), so the fix is the defense right after a turnover: getting back and matched up.")
        elif up_live >= up_dead:
            need += (f"Steals cost the most ({pair('live_pts')} points each) and start fast breaks, so the fix is "
                     "safer passes.")
        else:
            need += (f"Dead-ball turnovers cost the most ({pair('dead_pts')} points each), so the fix is setting "
                     "the defense after a whistle.")
    elif rate.gap > 0:
        need = (f"Turn it over less: <b>{fmt('tov100', rate.h2)}</b> turnovers per 100 plays after halftime, "
                f"{fmt('tov100', rate.h1)} before.")
    else:
        need = (f"{fmt('tov100', rate.h2)} turnovers per 100 plays after halftime and "
                f"{fmt('pts_per_tov', cost.h2)} points allowed off each: no worse than before it.")
    out.append(Area("turnovers", "Turnovers", key, [rate, cost, live, s["opp_off_tov"]], w_tov, need))

    # defensive rebounding: finishing the other team's possessions
    dr = s["dreb"]
    misses = h2(lambda g: g["opp_fga"] - g["opp_fgm"])
    per_board = _value(*_parts(_games(gh, season, "H2"), Spec("", lambda g: g["opp_pts_2nd_chance"],
                                                                 lambda g: g["opp_oreb"], True, "ratio")))
    out.append(Area(
        "dreb", "Defensive rebounding", dr, [s["opp_2nd"]], dr.gap * misses * per_board,
        (f"Finish defensive trips: grab about <b>{fmt('dreb', dr.target)}</b> of the other team's misses after "
         f"halftime (now {fmt('dreb', dr.h2)}). Second-chance points allowed go from "
         f"{fmt('opp_2nd', s['opp_2nd'].h1)} to {fmt('opp_2nd', s['opp_2nd'].h2)} a game." if dr.gap > 0 else
         f"They grab {fmt('dreb', dr.h2)} of the other team's misses after halftime, on target.")))

    # offensive rebounding: second chances of their own
    orb = s["oreb"]
    own_miss = h2(lambda g: g["fga"] - g["fgm"])
    own_board = _value(*_parts(_games(gh, season, "H2"), Spec("", lambda g: g["pts_2nd_chance"],
                                                                 lambda g: g["oreb"], True, "ratio")))
    out.append(Area(
        "oreb", "Offensive rebounding", orb, [s["own_2nd"]], orb.gap * own_miss * own_board,
        (f"Crash the offensive glass: grab about <b>{fmt('oreb', orb.target)}</b> of their own misses after "
         f"halftime (now {fmt('oreb', orb.h2)})." if orb.gap > 0 else
         f"Already a strength after halftime: they grab back {fmt('oreb', orb.h2)} of their own misses "
         f"({fmt('oreb', orb.h1)} before). Keep it.")))

    # their own shots
    sh = s["efg"]
    sup = [s["fg3"], s["ft"]]
    w = _worst(sup)
    out.append(Area(
        "shooting", "Shots falling", sh, sup, sh.gap * h2(lambda g: g["fga"]) * 2,
        (f"Get the shots falling: about <b>{fmt('efg', sh.target)}</b> shooting after halftime (now "
         f"{fmt('efg', sh.h2)})." if sh.gap > 0 else
         f"Their shooting holds after halftime ({fmt('efg', sh.h1)} → {fmt('efg', sh.h2)}).")
        + (f" {w.label}: {fmt(w.key, w.h1)} before halftime, {fmt(w.key, w.h2)} after." if w.gap > 0 else "")))

    # fouls: free throws given away
    ft = s["opp_fta100"]
    opp_ft = _value(*_parts(_games(gh, season, "H2"), Spec("", lambda g: g["opp_ftm"], lambda g: g["opp_fta"],
                                                              True, "pct")))
    out.append(Area(
        "fouls", "Fouls", ft, [], ft.gap / 100 * h2(lambda g: g["opp_fga"]) * opp_ft,
        (f"Foul less: opponents get <b>{fmt('opp_fta100', ft.h2)}</b> free throws per 100 shots after halftime. "
         f"A typical team that fouls like the Clippers do before halftime would give up about "
         f"{fmt('opp_fta100', ft.target)}." if ft.gap > 0 else
         f"Opponents get {fmt('opp_fta100', ft.h2)} free throws per 100 shots after halftime, no more than a "
         "typical team's rise once the bonus starts.")))
    return sorted(out, key=lambda a_: -a_.worth)


# ------------------------------------------------------------- what's causing the turnovers

def turnover_kinds(events: pd.DataFrame, season: str, n_games: int) -> pd.DataFrame:
    """Each kind of Clippers turnover a game before and after halftime, and the points opponents score off it.

    Overtime is left out. Index: the plain-English kind."""
    t = events[(events["season"] == season) & (events["is_team"] == True) & (events["period"] <= 4)]  # noqa: E712
    t = t.assign(half=np.where(t["period"] <= 2, "H1", "H2"))
    g = t.groupby(["category", "half"]).agg(n=("pts_off", "size"), pts=("pts_off", "sum")).unstack(fill_value=0)
    out = pd.DataFrame({
        "h1": g[("n", "H1")] / n_games, "h2": g[("n", "H2")] / n_games,
        "pts_h1": g[("pts", "H1")] / n_games, "pts_h2": g[("pts", "H2")] / n_games,
    }).reindex(list(KINDS)).fillna(0)
    out.index = [KINDS[k] for k in out.index]
    return out.sort_values("pts_h2", ascending=False)


def live_dead(gh: pd.DataFrame, season: str) -> pd.DataFrame:
    """Steals (live ball) vs dead-ball turnovers in each half: a game, and points allowed off each one."""
    rows = {}
    for split in ("H1", "H2"):
        g = _games(gh, season, split)
        n = max(len(g), 1)
        live, all_ = g["tov_live"].sum(), _tov(g).sum()
        rows[split] = {"live": live / n, "dead": (all_ - live) / n,
                       "live_pts": g["opp_pts_off_live_tov"].sum() / max(live, 1),
                       "dead_pts": g["opp_pts_off_dead_tov"].sum() / max(all_ - live, 1)}
    return pd.DataFrame(rows).T


# ------------------------------------------------------------- quarter by quarter

def quarters(gh: pd.DataFrame, season: str) -> pd.DataFrame:
    """The team's numbers in each quarter, for the games logged by quarter. Empty when there are none."""
    rows = {}
    for q in QUARTERS:
        g = _games(gh, season, q)
        if g.empty:
            return pd.DataFrame()
        n = len(g)
        rows[q] = {
            "games": n, "margin": (g["pts"] - g["opp_pts"]).sum() / n,
            "efg": _value(*_parts(g, SPECS["efg"])), "opp_efg": _value(*_parts(g, SPECS["opp_efg"])),
            "tov": _tov(g).sum() / n, "opp_off_tov": g["opp_pts_off_tov"].sum() / n,
            "opp_paint": g["opp_pts_paint"].sum() / n, "opp_fast": g["opp_pts_fast_break"].sum() / n,
            "dreb": _value(*_parts(g, SPECS["dreb"])), "opp_fta": g["opp_fta"].sum() / n,
            "opp_fta100": _value(*_parts(g, SPECS["opp_fta100"])),
            "oreb": _value(*_parts(g, SPECS["oreb"])), "own_2nd": g["pts_2nd_chance"].sum() / n,
        }
    return pd.DataFrame(rows).T


# ------------------------------------------------------------- who plays well after halftime

def playing_well(rot: pd.DataFrame | None, n: int = 5, min_minutes: float = 40) -> pd.DataFrame:
    """The players the team does best with after halftime: positive on/off only, nobody ranked from the bottom.

    ``rot`` is ``whatnow.rotation``. ``sure`` marks a gap beyond its normal swing."""
    if rot is None or rot.empty:
        return pd.DataFrame()
    r = rot[(rot["h2_min_on"] >= min_minutes) & (rot["h2_on_off"] > 0)].copy()
    r["sure"] = r["h2_on_off"] >= r["h2_swing"]
    return r.sort_values("h2_on_off", ascending=False).head(n).reset_index(drop=True)
