"""One game, explained: who played well, what decided it, who guarded whom, the runs, and what needed to happen.

Everything is computed from the processed tables, with written-down rules, so every report
updates as games come in:

- **Best and worst players** by Game Score (John Hollinger's one-number box-score summary:
  PTS + 0.4 FGM - 0.7 FGA - 0.4 missed FT + 0.7 OREB + 0.3 DREB + STL + 0.7 AST + 0.7 BLK
  - 0.4 PF - TOV), with plus-minus alongside. "Worst" only considers players with 12+ minutes.
- **What decided it**: the game is compared with the team's average game this season (every
  other game), using the exact margin decomposition from :mod:`courtside.analysis.decompose`:
  shooting, opponent shooting, turnovers, rebounding, free throws and possessions. The parts add
  up to the difference between this game's margin and an average game's.
- **What needed to happen** (losses): the factors that were worse than normal, biggest first, and
  whether getting them back to normal would have covered the margin. Each comes with suggestions
  that follow simple rules (below) about who should have played more or less.
- **Runs**: the biggest stretch each way, from the running score, with the five Clippers who were
  on the floor most of it (from :mod:`courtside.transform.stints`), the turnovers and missed
  shots in it, and who scored for the opponent.

Suggestion rules:
- turnovers worse than normal: name players with 3+ turnovers, and the regular ball-handlers with
  the lowest turnover rate this season who played under 30 minutes;
- rebounding worse than normal: name the season's best rebounders per 36 who played under 20 minutes;
- shooting worse than normal: name players 15+ points of eFG below their season on 6+ shots;
- opponent shooting worse than normal: name the matchup that gave up the most points and the
  season's stingiest defender who could take it;
- free throws worse than normal: name players with 5+ fouls;
- any five-man unit that was outscored by 6+ in 3+ minutes is flagged, and any that was +6 or better.
These describe the box score and play-by-play; they don't see injuries, foul trouble or coaching plans.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from courtside.names import distinct, short
from courtside.analysis.decompose import FACTORS, decompose

WORST_MIN_MINUTES = 12
LEVER_MIN_POINTS = 2.0
UNIT_MIN_SECONDS, UNIT_SWING = 180, 6
RUN_MIN = 8
RUN_MAX_SECONDS = 420  # a "run" is a burst: the biggest swing inside any 7 minutes of game clock
NOT_LEVERS = {"pace", "residual"}  # not something a team can fix
FACTOR_NAMES = {
    "shooting": "Clippers' shooting",
    "opp_shooting": "Opponents' shooting",
    "turnovers": "Turnovers, Clippers vs opponents",
    "rebounding": "Second chances, Clippers vs opponents",
    "free_throws": "Free throws, Clippers vs opponents",
    "pace": "Number of possessions",
    "residual": "Can't tell",
}


def game_score(b: pd.DataFrame) -> pd.Series:
    return (b["pts"] + 0.4 * b["fgm"] - 0.7 * b["fga"] - 0.4 * (b["fta"] - b["ftm"]) + 0.7 * b["oreb"]
            + 0.3 * b["dreb"] + b["stl"] + 0.7 * b["ast"] + 0.7 * b["blk"] - 0.4 * b["pf"] - b["tov"])


def player_lines(player_box: pd.DataFrame, game_id: str, team: str) -> pd.DataFrame:
    """Box score for one team in one game with Game Score, best first. Players who didn't play are left out."""
    b = player_box[(player_box["game_id"] == game_id) & (player_box["team_abbreviation"] == team)
                   & (player_box["split"].astype(str) == "FULL") & (player_box["minutes"] > 0)].copy()
    b["reb"] = b["oreb"] + b["dreb"]
    b["game_score"] = game_score(b)
    b["efg"] = (b["fgm"] + 0.5 * b["fg3m"]) / b["fga"].where(b["fga"] > 0)
    return b.sort_values("game_score", ascending=False).reset_index(drop=True)


def best_and_worst(lines: pd.DataFrame) -> tuple[pd.Series | None, pd.Series | None]:
    if lines.empty:
        return None, None
    regular = lines[lines["minutes"] >= WORST_MIN_MINUTES]
    return lines.iloc[0], (regular.iloc[-1] if len(regular) else lines.iloc[-1])


# ------------------------------------------------------------------ what decided it

def vs_normal(game_halves: pd.DataFrame, game_id: str) -> pd.DataFrame:
    """Each factor's points in this game compared with the team's average other game this season."""
    full = game_halves[game_halves["split"].astype(str) == "FULL"]
    season = full.loc[full["game_id"] == game_id, "season"].iloc[0]
    this = full[full["game_id"] == game_id].iloc[0]
    others = full[(full["season"] == season) & (full["game_id"] != game_id)]
    if others.empty:
        return pd.DataFrame(columns=["factor", "name", "points"])
    avg = others.select_dtypes("number").mean()
    d = decompose(avg, this)
    rows = [{"factor": f, "name": FACTOR_NAMES[f], "points": d[f]} for f in FACTORS]
    out = pd.DataFrame(rows)
    out.attrs["margin"] = float(this["pts"] - this["opp_pts"])
    out.attrs["normal_margin"] = float(avg["pts"] - avg["opp_pts"])
    cols = [c for c in STAT_COLS if c in this.index]
    out.attrs["this"] = {c: float(this[c]) for c in cols}  # for the plain-numbers line on each fix
    out.attrs["normal"] = {c: float(avg[c]) for c in cols}
    return out


STAT_COLS = ("efg_pct", "opp_efg_pct", "tov", "opp_tov", "oreb", "opp_oreb", "fta", "opp_fta")


def stat_line(factor: str, this: dict, normal: dict, opp: str) -> str:
    """The plain numbers behind a factor's points: this game against their average game this season."""
    t, n = this, normal
    try:
        if factor == "shooting":
            return f"They shot {t['efg_pct']:.0%} eFG; their usual is {n['efg_pct']:.0%}"
        if factor == "opp_shooting":
            return f"{opp} shot {t['opp_efg_pct']:.0%} eFG; opponents usually shoot {n['opp_efg_pct']:.0%} against them"
        if factor == "turnovers":
            return (f"{t['tov']:.0f} turnovers to {opp}'s {t['opp_tov']:.0f}; usually {n['tov']:.0f} to "
                    f"{n['opp_tov']:.0f}")
        if factor == "rebounding":
            return (f"Offensive rebounds {t['oreb']:.0f} to {opp}'s {t['opp_oreb']:.0f}; usually {n['oreb']:.0f} to "
                    f"{n['opp_oreb']:.0f}")
        if factor == "free_throws":
            return (f"Free throws attempted {t['fta']:.0f} to {opp}'s {t['opp_fta']:.0f}; usually {n['fta']:.0f} to "
                    f"{n['opp_fta']:.0f}")
    except KeyError:
        pass
    return ""


# ------------------------------------------------------------------ who guarded whom

def matchups_for_game(matchups: pd.DataFrame, game_id: str, team: str, opp_lines: pd.DataFrame,
                      top: int = 3) -> pd.DataFrame:
    """For the opponent's top scorers: who guarded them most, and how many points they scored on each defender."""
    m = matchups[(matchups["game_id"] == game_id) & (matchups["def_team"] == team)]
    if m.empty or opp_lines.empty:
        return pd.DataFrame()
    rows = []
    for r in opp_lines.sort_values("pts", ascending=False).head(top).itertuples():
        mine = m[m["off_player_id"] == r.player_id].sort_values("partial_poss", ascending=False)
        for d in mine.head(3).itertuples():
            rows.append({"scorer": r.player_name, "scorer_pts": r.pts, "defender": d.def_player,
                         "defender_id": d.def_player_id, "poss": d.partial_poss, "pts": d.pts,
                         "fgm": d.fgm, "fga": d.fga})
    return pd.DataFrame(rows)


def defenders_for_game(matchups: pd.DataFrame, game_id: str, team: str) -> pd.DataFrame:
    """Each Clippers defender's night: possessions guarded, points allowed, and the player he guarded most."""
    m = matchups[(matchups["game_id"] == game_id) & (matchups["def_team"] == team)]
    if m.empty:
        return pd.DataFrame()
    g = m.groupby(["def_player_id", "def_player"]).agg(poss=("partial_poss", "sum"), pts=("pts", "sum"),
                                                       fgm=("fgm", "sum"), fga=("fga", "sum")).reset_index()
    main = m.sort_values("partial_poss", ascending=False).drop_duplicates("def_player_id").set_index(
        "def_player_id")["off_player"]
    g["main_assignment"] = g["def_player_id"].map(main)
    g["pts100"] = 100 * g["pts"] / g["poss"].where(g["poss"] > 0)
    return g.sort_values("pts", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ runs

@dataclass
class Run:
    start: float
    end: float
    team_pts: int
    opp_pts: int
    against: bool  # True = the opponent's run
    unit: list[str] = field(default_factory=list)  # Clippers on the floor most of the run
    turnovers: list[str] = field(default_factory=list)
    misses: int = 0
    opp_scorers: list[tuple[str, int]] = field(default_factory=list)
    opp_orebs: int = 0

    @property
    def label(self) -> str:
        return f"{self.opp_pts}-{self.team_pts}" if self.against else f"{self.team_pts}-{self.opp_pts}"


def _clock(elapsed: float) -> str:
    """'Q3 8:10' from seconds since tip-off."""
    if elapsed < 2880:
        q, into = int(elapsed // 720) + 1, elapsed % 720
        left = 720 - into
    else:
        q, into = 5 + int((elapsed - 2880) // 300), (elapsed - 2880) % 300
        left = 300 - into
    name = f"Q{q}" if q <= 4 else ("OT" if q == 5 else f"{q - 4}OT")
    return f"{name} {int(left // 60)}:{int(left % 60):02d}"


def run_window(run: Run) -> str:
    return f"{_clock(run.start)} to {_clock(run.end)}"


def biggest_runs(margins: pd.DataFrame, game_id: str,
                 max_seconds: float = RUN_MAX_SECONDS) -> tuple[Run | None, Run | None]:
    """The biggest swing against the Clippers and in their favor, each within ``max_seconds`` of game clock."""
    m = margins[margins["game_id"] == game_id].sort_values("elapsed")
    if m.empty:
        return None, None
    el, mg = m["elapsed"].to_numpy(), m["margin"].to_numpy()
    ts, os_ = m["team_score"].to_numpy(), m["opp_score"].to_numpy()

    def best(sign: int) -> Run | None:
        best_val, best_ij, i0 = 0, None, 0
        for j in range(len(mg)):
            while el[j] - el[i0] > max_seconds:
                i0 += 1
            window = sign * (mg[j] - mg[i0:j + 1])
            k = int(np.argmax(window))
            if window[k] > best_val:
                best_val, best_ij = window[k], (i0 + k, j)
        if best_ij is None or best_val < RUN_MIN:
            return None
        i, j = best_ij
        return Run(float(el[i]), float(el[j]), int(ts[j] - ts[i]), int(os_[j] - os_[i]), against=sign < 0)

    return best(-1), best(+1)


def describe_run(run: Run, plays: pd.DataFrame, segments: pd.DataFrame, names: dict[int, str]) -> Run:
    """Fill in who was on the floor, the turnovers, misses and opponent scorers during the run."""
    p = plays[(plays["elapsed"] > run.start) & (plays["elapsed"] <= run.end)]
    team = p[p["is_team"]]
    opp = p[~p["is_team"] & p["team_id"].notna()]
    run.turnovers = list(team.loc[team["action_type"] == "Turnover", "player_name"].dropna())
    run.misses = int((team["action_type"] == "Missed Shot").sum())
    made = opp[opp["action_type"].isin(["Made Shot", "Free Throw"]) & ~opp["description"].str.contains("MISS", na=False)]
    pts = made.assign(v=np.where(made["action_type"] == "Free Throw", 1, made["shot_value"].fillna(2)))
    run.opp_scorers = [(n, int(v)) for n, v in pts.groupby("player_name")["v"].sum().sort_values(
        ascending=False).items()][:3]
    shots = p[p["action_type"].isin(["Missed Shot", "Free Throw", "Rebound"])]
    prev_miss_team = None
    for r in shots.itertuples():
        if r.action_type == "Missed Shot" or (r.action_type == "Free Throw" and "MISS" in (r.description or "")):
            prev_miss_team = r.team_id
        elif r.action_type == "Rebound" and not r.is_team and r.team_id == prev_miss_team and pd.notna(r.team_id):
            run.opp_orebs += 1
    seg = segments[(segments["end"] > run.start) & (segments["start"] < run.end)].copy()
    if len(seg):
        seg["overlap"] = np.minimum(seg["end"], run.end) - np.maximum(seg["start"], run.start)
        unit = seg.groupby("team")["overlap"].sum().idxmax()
        run.unit = [names.get(int(x), x) for x in unit.split("-") if x]
    return run


# ------------------------------------------------------------------ five-man units

def units(segments: pd.DataFrame, names: dict[int, str]) -> pd.DataFrame:
    """Each Clippers five-man unit in the game: minutes and plus-minus."""
    if segments.empty:
        return pd.DataFrame(columns=["team", "seconds", "unit", "minutes", "pts", "opp_pts", "plus_minus"])
    g = segments.groupby("team").agg(seconds=("seconds", "sum"), pts=("pts", "sum"), opp_pts=("opp_pts", "sum"))
    g = g.reset_index()
    g["unit"] = g["team"].map(lambda s: [names.get(int(x), x) for x in s.split("-") if x])
    g["minutes"] = g["seconds"] / 60
    g["plus_minus"] = g["pts"] - g["opp_pts"]
    return g.sort_values("seconds", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ what needed to happen

@dataclass
class Lever:
    factor: str
    title: str
    points: float  # points lost against a normal night (positive number)
    suggestions: list[str]
    # for the five-man units entry: (the five names, plus-minus, minutes), worst first, so the page can draw rows
    units: list[tuple[tuple[str, ...], int, float]] = field(default_factory=list)


def _short(name: str) -> str:
    return short(name)


def levers(factors: pd.DataFrame, lines: pd.DataFrame, season_box: pd.DataFrame, game_defenders: pd.DataFrame,
           season_defense: pd.DataFrame | None, game_units: pd.DataFrame) -> list[Lever]:
    """The parts of the game that were worse than normal, biggest first, each with rule-based suggestions.

    ``season_box``: season totals per player for the team (player_name, minutes, fga, fta, tov, oreb, dreb,
    fgm, fg3m, games). ``season_defense``: the ``whatnow.defenders`` table (pts100 by defender), or None.
    """
    out: list[Lever] = []
    sb = season_box.copy()
    sb["plays"] = sb["fga"] + 0.44 * sb["fta"] + sb["tov"]
    sb["tov_pct"] = sb["tov"] / sb["plays"].where(sb["plays"] > 0)
    sb["reb36"] = 36 * (sb["oreb"] + sb["dreb"]) / sb["minutes"].where(sb["minutes"] > 0)
    sb["efg"] = (sb["fgm"] + 0.5 * sb["fg3m"]) / sb["fga"].where(sb["fga"] > 0)
    sb["play_share"] = sb["plays"] / sb["plays"].sum()
    mins = lines.set_index("player_name")["minutes"]
    fixable = factors[~factors["factor"].isin(NOT_LEVERS) & (factors["points"] <= -LEVER_MIN_POINTS)]
    for r in fixable.sort_values("points").itertuples():
        tips: list[str] = []
        if r.factor == "turnovers":
            heavy = lines[lines["tov"] >= 3]
            tips += [f"{_short(x.player_name)} had {int(x.tov)} turnovers" for x in heavy.itertuples()]
            safe = sb[(sb["play_share"] >= 0.08)].sort_values("tov_pct")
            safe = safe[(safe["player_name"].map(mins).fillna(0) < 30)
                        & ~safe["player_name"].isin(set(heavy["player_name"]))].head(2)
            tips += [f"More ball-handling for {_short(x.player_name)} (turns it over on {x.tov_pct:.0%} of plays "
                     f"this season; played {mins.get(x.player_name, 0):.0f} min)" for x in safe.itertuples()]
        elif r.factor == "rebounding":
            reb = sb[(sb["minutes"] >= 40)].sort_values("reb36", ascending=False)
            reb = reb[reb["player_name"].map(mins).fillna(0) < 20].head(2)
            tips += [f"More minutes for {_short(x.player_name)} ({x.reb36:.1f} rebounds per 36 this season; played "
                     f"{mins.get(x.player_name, 0):.0f} min)" for x in reb.itertuples()]
        elif r.factor == "shooting":
            j = lines.merge(sb[["player_name", "efg"]].rename(columns={"efg": "season_efg"}), on="player_name",
                            how="left")
            cold = j[(j["fga"] >= 6) & (j["efg"] <= j["season_efg"] - 0.15)]
            tips += [f"{_short(x.player_name)} shot {int(x.fgm)}/{int(x.fga)} (season eFG {x.season_efg:.0%})"
                     for x in cold.itertuples()]
            fga, fgm = int(lines["fga"].sum()), int(lines["fgm"].sum())
            if not tips and fga:  # nobody far below his usual: the misses were spread around, so say where
                threes = (f", {int(lines['fg3m'].sum())}/{int(lines['fg3a'].sum())} from three"
                          if {"fg3m", "fg3a"} <= set(lines.columns) else "")
                tips.append(f"Spread across the team: {fgm}/{fga} overall{threes}")
                most = j[j["fga"] >= 4].assign(miss=lambda d: d["fga"] - d["fgm"]).sort_values(
                    "miss", ascending=False).head(2)
                tips += [f"{_short(x.player_name)} {int(x.fgm)}/{int(x.fga)}" for x in most.itertuples()]
        elif r.factor == "opp_shooting" and len(game_defenders):
            worst = game_defenders.iloc[0]
            tip = (f"{_short(worst['def_player'])} gave up {int(worst['pts'])} points, mostly guarding "
                   f"{worst['main_assignment']}")
            if season_defense is not None and len(season_defense):
                stingy = season_defense[season_defense["player_name"] != worst["def_player"]].sort_values(
                    "pts100").head(1)
                if len(stingy):
                    who = distinct(stingy["player_name"].iloc[0], str(worst["main_assignment"]))
                    tip += f"; {who} allows the fewest points per possession this season"
            tips.append(tip)
        elif r.factor == "free_throws":
            fouls = lines[lines["pf"] >= 5]
            tips += [f"{_short(x.player_name)} had {int(x.pf)} fouls" for x in fouls.itertuples()]
        out.append(Lever(r.factor, r.name, -float(r.points), tips))
    bad = game_units[(game_units["seconds"] >= UNIT_MIN_SECONDS) & (game_units["plus_minus"] <= -UNIT_SWING)]
    if len(bad):
        bad = bad.sort_values("plus_minus")
        title = "A five-man unit that got outscored" if len(bad) == 1 else f"{len(bad)} five-man units that got outscored"
        out.append(Lever("unit", title, float(-bad["plus_minus"].sum()),
                         [f"{', '.join(_short(n) for n in u.unit)}: {u.plus_minus:+d} in {u.minutes:.0f} min"
                          for u in bad.itertuples()],
                         [(tuple(u.unit), int(u.plus_minus), float(u.minutes)) for u in bad.itertuples()]))
    return out


def _lower_first(name: str) -> str:
    return name if name.startswith("Clippers") else name[0].lower() + name[1:]


def verdict(factors: pd.DataFrame, lvs: list[Lever]) -> str:
    """One sentence: would a normal night on the worst parts have changed the result?"""
    margin = factors.attrs.get("margin", 0.0)
    if margin > 0:
        good = factors[~factors["factor"].isin(NOT_LEVERS) & (factors["points"] >= LEVER_MIN_POINTS)].sort_values(
            "points", ascending=False)
        if good.empty:
            return f"Won by {margin:.0f} on a fairly normal night."
        return (f"Won by {margin:.0f}. What went better than usual: "
                + "; ".join(f"{_lower_first(n)} ({p:+.1f})" for n, p in zip(good["name"], good["points"])) + ".")
    need = -margin + 1
    acc, used = 0.0, []
    for lv in [x for x in lvs if x.factor != "unit"]:
        acc += lv.points
        used.append(lv.title)
        if acc >= need:
            break
    names = " and ".join(_lower_first(u) for u in used)
    if used and acc >= need:
        return (f"Lost by {-margin:.0f}. A normal night on {names} would have been worth about {acc:.0f} points: "
                "enough to win.")
    if used:
        return (f"Lost by {-margin:.0f}. Even a normal night on {names} (about {acc:.0f} points) "
                "wouldn't have covered it.")
    return f"Lost by {-margin:.0f}, with no single part of the game far below normal."


# ------------------------------------------------------------------ player of the night

LAST_N = 5  # "his last five": the games before this one that a night is compared with
WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}
SHOOT_MIN_FGA = 8  # shots before a shooting night counts as one
POTN_MIN_MINUTES = 15  # minutes before a player can be the Player of the night


@dataclass
class Standout:
    """One Clipper's night (the Player of the night, or the Most improved), and what stood out, from the box scores."""
    player_id: int
    player_name: str
    line: pd.Series  # his box score for the game, with reb, game_score and efg
    did_well: list[str] = field(default_factory=list)  # the night against his own season so far
    improved: list[str] = field(default_factory=list)  # the night against his last five games
    halves: str = ""  # before vs after halftime
    games_before: int = 0
    season_gs: float | None = None  # his average Game Score in his earlier games this season
    best: str = ""  # "His best game of the season", "His best game since Nov 20", or ""
    rows: list[tuple[str, str, str, bool]] = field(default_factory=list)  # stat, tonight, season average, better?
    stars: list[str] = field(default_factory=list)  # Most improved only: the team leaders left out, by name


def _when(d: pd.Timestamp) -> str:
    return f"{d:%b} {d.day}"


def _num(v: float) -> str:
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}"


def player_of_the_night(player_box: pd.DataFrame, games: pd.DataFrame, game_id: str,
                        team: str = "LAC") -> Standout | None:
    """The team's top Game Score in ``game_id`` among players with POTN_MIN_MINUTES+ (anyone, if nobody did),
    and how the night compares with his earlier games this season."""
    lines = player_lines(player_box, game_id, team)
    if lines.empty:
        return None
    regular = lines[lines["minutes"] >= POTN_MIN_MINUTES]  # a hot few minutes off the bench isn't the night's best
    p = (regular if len(regular) else lines).iloc[0]
    return describe(player_box, games, game_id, p, team, f"Led the team with a Game Score of {p.game_score:.1f}")


def season_rows(p: pd.Series, before: pd.DataFrame) -> list[tuple[str, str, str, bool]]:
    """His box score tonight beside his averages over ``before`` (earlier games): (stat, tonight, average, better?).
    With no earlier games the average reads as a dash and nothing counts as better."""
    sign = lambda v: f"{v:+.0f}".replace("-", "\u2212")  # noqa: E731
    has = len(before) > 0
    avg = lambda c: before[c].mean() if has else float("nan")  # noqa: E731
    fmt = lambda v, f: format(v, f) if has else "\u2014"  # noqa: E731
    efg = (before["fgm"].sum() + 0.5 * before["fg3m"].sum()) / before["fga"].sum() if has and before["fga"].sum() else None
    reb = (before["oreb"] + before["dreb"]).mean() if has else float("nan")
    stocks = avg("stl") + avg("blk")
    rows = [("Game Score", f"{p.game_score:.1f}", fmt(avg("game_score"), ".1f"), p.game_score > avg("game_score")),
            ("Points", f"{int(p.pts)}", fmt(avg("pts"), ".1f"), p.pts > avg("pts")),
            ("Rebounds", f"{int(p.reb)}", fmt(reb, ".1f"), p.reb > reb),
            ("Assists", f"{int(p.ast)}", fmt(avg("ast"), ".1f"), p.ast > avg("ast")),
            ("Steals + blocks", f"{int(p.stl + p.blk)}", fmt(stocks, ".1f"), p.stl + p.blk > stocks),
            ("Turnovers", f"{int(p.tov)}", fmt(avg("tov"), ".1f"), p.tov < avg("tov"))]
    if p.fga:
        rows.append(("Shooting (eFG)", f"{p.efg:.0%}", f"{efg:.0%}" if efg is not None else "\u2014",
                     efg is not None and p.efg > efg))
    rows += [("On the floor", sign(p.plus_minus), sign(avg("plus_minus")) if has else "\u2014",
              p.plus_minus > avg("plus_minus")),
             ("Minutes", f"{p.minutes:.0f}", fmt(avg("minutes"), ".0f"), p.minutes > avg("minutes"))]
    return [(k, now, was, bool(up)) for k, now, was, up in rows]


def describe(player_box: pd.DataFrame, games: pd.DataFrame, game_id: str, p: pd.Series, team: str = "LAC",
             fallback: str = "") -> Standout:
    """Everything a player card says about one player's night: the season table, what he did well, how it
    compares with his last five, and his halves, each against his own earlier games this season."""
    dates = pd.to_datetime(games.drop_duplicates("game_id").set_index("game_id")["game_date"])
    day = dates.get(game_id)
    mine = player_box[(player_box["player_id"] == p.player_id) & (player_box["season"] == p.season)
                      & (player_box["team_abbreviation"] == team) & (player_box["split"].astype(str) == "FULL")
                      & (player_box["minutes"] > 0)].copy()
    mine["date"] = mine["game_id"].map(dates)
    before = mine[mine["date"] < day].sort_values("date") if day is not None else mine.iloc[0:0]
    before = before.assign(reb=before["oreb"] + before["dreb"], game_score=game_score(before),
                           efg=(before["fgm"] + 0.5 * before["fg3m"]) / before["fga"].where(before["fga"] > 0))
    s = Standout(int(p.player_id), p.player_name, p, games_before=len(before))
    reb, efg = int(p.reb), p.efg

    # ---- what he did well: the night against his own season so far (biggest gaps first)
    notes: list[tuple[float, str]] = []
    if len(before) >= 3 and p.pts > before["pts"].max():
        notes.append((10, f"Season high: {int(p.pts)} points (his best before was {int(before['pts'].max())})"))
    elif len(before) and p.pts - before["pts"].mean() >= 5:
        notes.append(((p.pts - before["pts"].mean()) / 2, f"{int(p.pts)} points, {p.pts - before['pts'].mean():.0f} "
                      f"more than his average ({before['pts'].mean():.1f})"))
    if p.fga >= SHOOT_MIN_FGA and efg >= 0.55:
        shot = f"{int(p.fgm)} of {int(p.fga)}" + (f", {int(p.fg3m)} of {int(p.fg3a)} from three"
                                                  if p.fg3a >= 3 else "")
        better = before[(before["fga"] >= SHOOT_MIN_FGA) & (before["efg"] > efg)]
        since = (f"his best shooting night since {_when(better['date'].iloc[-1])}" if len(better) else
                 "his best shooting night of the season" if len(before) >= 3 else "")
        notes.append((8 * efg, f"Efficient: {shot}" + (f", {since}" if since else "")))
    if reb >= 8 and (not len(before) or reb - before["reb"].mean() >= 3):
        avg = f", {before['reb'].mean():.1f} is his average" if len(before) else ""
        notes.append((reb / 2, f"{reb} rebounds ({int(p.oreb)} offensive){avg}"))
    if p.ast >= 5 and (not len(before) or p.ast - before["ast"].mean() >= 2):
        notes.append((p.ast / 1.5, f"{int(p.ast)} assists to {int(p.tov)} turnover{'s' if p.tov != 1 else ''}"))
    if p.stl + p.blk >= 3:
        parts = [f"{int(v)} {w}{'s' if v != 1 else ''}" for v, w in ((p.stl, "steal"), (p.blk, "block")) if v]
        notes.append(((p.stl + p.blk) * 1.5, "Defense: " + " and ".join(parts)))
    if p.tov == 0 and p.fga + p.ast >= 15:
        notes.append((5, f"No turnovers on {int(p.fga)} shots and {int(p.ast)} assists"))
    if p.plus_minus >= 10:
        notes.append((p.plus_minus / 3, f"+{int(p.plus_minus)} with him on the floor"))
    s.did_well = [t for _, t in sorted(notes, key=lambda n: -n[0])[:3]] or [
        fallback or f"A Game Score of {p.game_score:.1f}"]

    # ---- what improved: the night against his last five
    if not len(before):
        s.improved = ["His first game for the Clippers this season, so nothing to compare yet."]
    else:
        l5 = before.tail(LAST_N)
        n = len(l5)
        last = f"his last {WORDS.get(n, n)}" if n > 1 else "his game before"
        ups: list[tuple[float, str]] = []
        if p.game_score - l5["game_score"].mean() >= 4:
            ups.append((p.game_score - l5["game_score"].mean(),
                        f"Game Score {p.game_score:.1f}, up from {l5['game_score'].mean():.1f} over {last}"))
        if p.pts - l5["pts"].mean() >= 4:
            ups.append((p.pts - l5["pts"].mean(), f"{int(p.pts)} points, up from {l5['pts'].mean():.1f} a game over "
                        f"{last}"))
        l5_efg = (l5["fgm"].sum() + 0.5 * l5["fg3m"].sum()) / l5["fga"].sum() if l5["fga"].sum() else None
        if p.fga >= 5 and l5_efg is not None and efg - l5_efg >= 0.08:
            ups.append((20 * (efg - l5_efg), f"Shot {efg:.0%} (eFG) after {l5_efg:.0%} over {last}"))
        if l5["tov"].mean() - p.tov >= 1.5:
            ups.append((l5["tov"].mean() - p.tov, f"{int(p.tov)} turnover{'s' if p.tov != 1 else ''}, down from "
                        f"{l5['tov'].mean():.1f} a game over {last}"))
        if p.minutes - l5["minutes"].mean() >= 6:
            ups.append((1, f"{p.minutes:.0f} minutes, up from {l5['minutes'].mean():.0f} over {last}"))
        s.improved = [t for _, t in sorted(ups, key=lambda u: -u[0])[:2]] or [
            f"About his usual night: a Game Score of {l5['game_score'].mean():.1f} a game over {last}."]

    # ---- before and after halftime
    h = player_box[(player_box["game_id"] == game_id) & (player_box["player_id"] == p.player_id)
                   & (player_box["split"].astype(str).isin(["H1", "H2"]))].copy()
    h.index = h["split"].astype(str)
    if {"H1", "H2"} <= set(h.index):
        p1, p2 = int(h.loc["H1", "pts"]), int(h.loc["H2", "pts"])
        pm1, pm2 = h.loc["H1", "plus_minus"], h.loc["H2", "plus_minus"]
        sign = lambda v: f"{v:+.0f}".replace("-", "\u2212")  # noqa: E731
        lead = ("Did more after halftime" if p2 > p1 else "Did most of it before halftime" if p1 > p2
                else "Even across both halves")
        s.halves = (f"{lead}: {p1} points and {sign(pm1)} on the floor before halftime, "
                    f"{p2} and {sign(pm2)} after.")

    # ---- the season table, and where tonight ranks among his games
    s.rows = season_rows(p, before)
    if len(before):
        s.season_gs = float(before["game_score"].mean())
        better = before[before["game_score"] >= p.game_score]
        if p.game_score > s.season_gs:
            if better.empty and len(before) >= 2:
                s.best = "His best game of the season"
            elif 0 < len(better) <= 2:
                s.best = f"His best game since {_when(better['date'].iloc[-1])}"
    return s


# ------------------------------------------------------------------ most improved of the night

MIP_STARS = 3  # the team's leading players by season Game Score, left out: the pick is for everyone else
MIP_STAR_GAMES = 3  # games played before a player can count as one of the leaders
MIP_ACTIVE_GAMES = 10  # a leader has played in one of the team's last this-many games (traded or long-gone don't)
MIP_SD_FLOOR = 3.0  # a steady player's spread is taken as at least this, so a small bump on a quiet line isn't huge


def _ord(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def leaders(season_box: pd.DataFrame) -> tuple[list[int], list[str]]:
    """The team's MIP_STARS leading players: best average Game Score over the whole season (MIP_STAR_GAMES+ games),
    among those still on the team (on the floor in one of its last MIP_ACTIVE_GAMES games). The same names on every
    report of the season, so a star isn't the pick on a night he's back from injury or the others sat."""
    last = season_box.drop_duplicates("game_id").nlargest(MIP_ACTIVE_GAMES, "date")["date"].min()
    per = season_box.groupby("player_id").agg(n=("game_score", "size"), gs=("game_score", "mean"),
                                             last=("date", "max"), name=("player_name", "last"))
    top = per[(per["n"] >= MIP_STAR_GAMES) & (per["last"] >= last)].sort_values("gs", ascending=False)[:MIP_STARS]
    return list(top.index), list(top["name"])


def most_improved(player_box: pd.DataFrame, games: pd.DataFrame, game_id: str, team: str = "LAC",
                  skip: int | None = None) -> Standout | None:
    """The player who most beat his own season so far, judged on Game Score (points, shooting, rebounds, assists,
    steals, blocks, turnovers and fouls) against his earlier games for ``team`` this season, measured in his usual
    ups and downs. Everyone who played and has an earlier game counts, whatever his minutes, except the team's
    MIP_STARS leading players (see ``leaders``) and ``skip`` (the Player of the night). Someone is always picked when
    anyone is eligible; if nobody beat his average, it's whoever came closest."""
    lines = player_lines(player_box, game_id, team)
    if lines.empty:
        return None
    season = lines["season"].iloc[0]
    dates = pd.to_datetime(games.drop_duplicates("game_id").set_index("game_id")["game_date"])
    day = dates.get(game_id)
    if day is None:
        return None
    b = player_box[(player_box["season"] == season) & (player_box["team_abbreviation"] == team)
                   & (player_box["split"].astype(str) == "FULL") & (player_box["minutes"] > 0)].copy()
    b["date"] = b["game_id"].map(dates)
    b["game_score"] = game_score(b)
    star_ids, star_names = leaders(b)
    b = b[b["date"] < day]
    if b.empty:
        return None
    per = b.groupby("player_id").agg(n=("game_score", "size"), gs=("game_score", "mean"),
                                    sd=("game_score", "std"))

    best: tuple[float, pd.Series] | None = None
    for _, p in lines.iterrows():
        pid = p.player_id
        if pid == skip or pid in star_ids or pid not in per.index:
            continue
        r = per.loc[pid]
        z = (p.game_score - r.gs) / max(r.sd if pd.notna(r.sd) else 0.0, MIP_SD_FLOOR)
        if best is None or z > best[0]:
            best = (z, p)
    if best is None:
        return None

    s = describe(player_box, games, game_id, best[1], team)
    s.stars = star_names
    return s
