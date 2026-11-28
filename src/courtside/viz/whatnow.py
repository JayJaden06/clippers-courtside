"""'What needs to happen now': lineup, ball-handling and returning-player questions.

Every verdict here comes from a simple, written-down rule applied to the
processed tables, so it changes with the data:

- a player "helps the shooting" if his second-half eFG% is at or above the
  league's second-half average (on 20+ second-half shots), and "helps from
  three" at 36%+ on 20+ second-half threes;
- he is "safe with the ball" at a second-half turnover rate of 12% or lower,
  and "helps on the glass" at 9+ rebounds per 36 second-half minutes;
- a sample under 150 second-half minutes is flagged as small;
- the starting five "isn't the problem" if its second-half net rating is at
  least 5 points per 100 better than everyone else's second-half minutes, and
  "is part of the problem" if it's that much worse; either way the gap has to
  beat the normal swing, or it's "too early to tell";
- the focus player "should handle less, for now" if his second-half turnover
  rate is at least 1.5x his own rate from last season and the rise beats the
  normal swing; within a quarter of that bar it's a "close call".

The normal swing is two standard errors everywhere on the site (story.SWING_Z):
a change smaller than that is what the games bounce around by anyway. Net
ratings use a points-per-possession spread of POSS_SD; rates use the binomial
spread on their own attempts.

Minutes, defense, matchups and chemistry (tracking data is full-game only):

- one rule for minutes, second-half on/off (team per 100 with him on, minus
  off): he has "earned a longer look" at +10 or better on 40+ minutes while
  averaging under 20 a game, and "fewer late minutes" at -10 or worse on 60+
  minutes; both only when the on/off beats its normal swing;
- a defender "gets scored on" if opponents shoot 5+ percentage points better
  against him than against the team as a whole (on 30+ shots), and "gives up
  size" if the players he guards average 25+ lb more than he weighs;
- the second-half glass "got worse" if opponents rebound 3+ points more of
  their misses after halftime than they did last season, beyond the normal
  swing ("too early to tell" when it's 3+ points but inside the swing);
- a player counts as "returning" only while he has under 200 minutes this
  season; past that his own numbers this season speak for him;
- "bigger defenders bother him" if the focus player turns it over at least 1.5x
  as often per possession against defenders 6'6" and taller as against shorter
  ones (on 8+ such turnovers); "teams are trapping him" if a second defender
  (not the one guarding him) gets 10+ points more of his turnovers as steals
  than for his teammates. Public data does not log double teams, so the second
  rule is a proxy: it counts steals by any other defender.

These describe what the numbers point to. They are not a coaching plan, and
they can't account for health, chemistry in the locker room, or anything the
cameras don't track.
"""

from __future__ import annotations

import re

from dataclasses import dataclass, field

import pandas as pd

from courtside.names import short

LEAGUE_SHOOTING_MIN_FGA = 20
THREE_PCT_GOOD, THREE_MIN_ATT = 0.36, 20
SAFE_TOV_PCT = 0.12
GLASS_REB36 = 9.0
SMALL_SAMPLE_MIN = 150
STARTERS_MARGIN = 5.0
LOAD_RATIO = 1.5
EARNED_ON_OFF, EARNED_MIN, EARNED_MPG = 10.0, 40, 20
STRUGGLE_MIN = 60
ATTACKED_FG, ATTACKED_MIN_FGA = 0.05, 30
HEAVIER_BY = 25
GLASS_WORSE = 0.03
LONG_IN = 78  # 6'6"
LENGTH_RATIO, LENGTH_MIN_TOV = 1.5, 8
TRAP_MARGIN = 0.10
SWING_Z = 2.0  # the site's normal swing: two standard errors (the same as story.SWING_Z)
POSS_SD = 1.1  # spread of points scored on one possession, for the standard error of a net rating
RETURN_MAX_MIN = 200  # minutes this season after which a player is back, not "returning"


def net_se(poss: float) -> float:
    """Standard error of a net rating (per 100) over ``poss`` possessions at each end."""
    return 100 * POSS_SD * (2 / max(poss, 1)) ** 0.5


def rate_se(p: float, n: float) -> float:
    """Standard error of a rate ``p`` measured on ``n`` attempts."""
    return (p * (1 - p) / n) ** 0.5 if n and 0 < p < 1 else float("nan")


def times(r: float, cut: float) -> str:
    """A ratio in words that never rounds onto its cutoff: 1.47 against 1.5 reads "1.47x (just under 1.5x)"."""
    if r != r:
        return "?"
    if r < cut <= round(r, 1):
        return f"{int(r * 100) / 100:.2f}x (just under the {cut:g}x bar)"  # rounded down, so never "1.50x"
    return f"{r:.1f}x"

# one name per rule, used by the tiles, the chart legend and the text version alike
BETTER_ON, WORSE_ON, INSIDE = "Team clearly better with him on", "Team clearly worse with him on", "Inside the normal swing"

COUNTS = ["minutes", "fgm", "fga", "fg3m", "fg3a", "fta", "oreb", "dreb", "tov", "pts", "plus_minus", "ast"]


def _rates(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    g["efg"] = (g["fgm"] + 0.5 * g["fg3m"]) / g["fga"].where(g["fga"] > 0)
    g["fg3_pct"] = g["fg3m"] / g["fg3a"].where(g["fg3a"] > 0)
    g["plays"] = g["fga"] + 0.44 * g["fta"] + g["tov"]
    g["tov_pct"] = g["tov"] / g["plays"].where(g["plays"] > 0)
    g["reb36"] = 36 * (g["oreb"] + g["dreb"]) / g["minutes"].where(g["minutes"] > 0)
    return g


def box_halves(player_box: pd.DataFrame, season: str, team: str) -> pd.DataFrame:
    """Season totals by player and half from the team's box scores, with rates."""
    b = player_box[(player_box["season"] == season) & (player_box["team_abbreviation"] == team)
                   & player_box["split"].astype(str).isin(["H1", "H2"])]
    g = b.assign(split=b["split"].astype(str)).groupby(["player_name", "split"])[COUNTS].sum()
    return _rates(g)


# ------------------------------------------------------------------ shooting

@dataclass
class ShootingDrop:
    table: pd.DataFrame  # player_name, efg_h1, efg_h2, fga_h1, fga_h2, change
    n_worse: int
    n_players: int
    team_h1: float
    team_h2: float
    league_h2: float
    team_fg3_h2: float = float("nan")


def shooting_drop(player_box: pd.DataFrame, season: str, team: str, league_h2: float,
                  min_minutes: float = 40) -> ShootingDrop:
    h = box_halves(player_box, season, team)
    w = h.reset_index().pivot(index="player_name", columns="split", values=["efg", "fga", "minutes"])
    w.columns = [f"{a}_{b.lower()}" for a, b in w.columns]
    w = w[(w["minutes_h1"] >= min_minutes) & (w["minutes_h2"] >= min_minutes)].copy()
    w["change"] = w["efg_h2"] - w["efg_h1"]
    team_tot = h.groupby(level="split")[["fgm", "fg3m", "fga", "fg3a"]].sum()
    team = (team_tot["fgm"] + 0.5 * team_tot["fg3m"]) / team_tot["fga"]
    return ShootingDrop(w.sort_values("change").reset_index(), int((w["change"] < 0).sum()), len(w),
                        float(team["H1"]), float(team["H2"]), league_h2,
                        float(team_tot.loc["H2", "fg3m"] / team_tot.loc["H2", "fg3a"]))


# ------------------------------------------------------------ returning players

@dataclass
class Candidate:
    name: str
    this_season_minutes: float
    sample: str  # e.g. "2025-26, all teams" or "2026-27 with LAC"
    h2_minutes: float
    efg: float
    fg3_pct: float
    fg3a: float
    fga: float
    tov_pct: float
    reb36: float
    helps: list[str] = field(default_factory=list)
    small_sample: bool = False
    mpg: float = float("nan")  # minutes per game in that sample (whole game)
    games: int = 0


def _pick_sample(rows: list[tuple[str, pd.Series]]) -> tuple[str, pd.Series] | None:
    """The most recent sample with enough second-half minutes, else the largest one."""
    if not rows:
        return None
    big = [r for r in rows if r[1]["minutes"] >= SMALL_SAMPLE_MIN]
    return big[0] if big else max(rows, key=lambda r: r[1]["minutes"])


# Returning players, found from today's roster: missed at least this share of the games since he joined,
# and played real minutes before (this many a game, over this many games, in a recent season).
MISSED_SHARE, PRIOR_MPG, PRIOR_GAMES = 0.25, 10.0, 20


def acquired_on(how: str) -> pd.Timestamp | None:
    """'Traded from TOR on 09/14/26' -> 2026-09-14; None for draft picks and anything without a date."""
    m = re.search(r"on (\d{2}/\d{2}/\d{2,4})", how or "")
    return pd.to_datetime(m.group(1), format="%m/%d/%y" if len(m.group(1)) == 8 else "%m/%d/%Y") if m else None


def prior_mpg(history: pd.DataFrame, player_id: int) -> float:
    """Minutes a game in his most recent season with PRIOR_GAMES+ games (any team); 0 if none."""
    h = history[history["player_id"] == player_id] if len(history) else history
    seasons = sorted(h["season"].unique(), reverse=True) if len(h) else []
    for s_ in seasons:
        rows = h[h["season"] == s_]
        gp = int(rows["games"].max())
        if gp >= PRIOR_GAMES:
            return float(rows["minutes"].sum()) / gp
    return 0.0


def returning(roster: pd.DataFrame, player_box: pd.DataFrame, games: pd.DataFrame, history: pd.DataFrame,
              season: str, team: str, extra: list[str] | tuple = ()) -> list[str]:
    """Players on today's roster who are out or just back: they've missed MISSED_SHARE+ of the team's games
    since joining and played PRIOR_MPG+ minutes a game in a recent season. Healthy players who simply
    don't get minutes rarely meet the second rule. Rebuilt from the data on every refresh."""
    dates = pd.to_datetime(games.loc[games["season"] == season, "game_date"])
    full = player_box[(player_box["season"] == season) & (player_box["team_abbreviation"] == team)
                      & (player_box["split"].astype(str) == "FULL") & (player_box["minutes"] > 0)]
    played = full.merge(games[["game_id", "game_date"]], on="game_id", how="left")
    out = []
    for r in roster.itertuples():
        since = acquired_on(r.how_acquired)
        possible = int((dates >= since).sum()) if since is not None else len(dates)
        if possible == 0:
            continue
        mine = played[played["player_id"] == r.player_id]
        if since is not None:
            mine = mine[pd.to_datetime(mine["game_date"]) >= since]
        missed = possible - mine["game_id"].nunique()
        if float(mine["minutes"].sum()) >= RETURN_MAX_MIN:  # he's back: his own numbers this season speak for him
            continue
        if missed >= max(1.0, MISSED_SHARE * possible) and prior_mpg(history, r.player_id) >= PRIOR_MPG:
            out.append(r.player_name)
    return out + [n for n in extra if n not in out]


def candidates(history: pd.DataFrame, player_box: pd.DataFrame, season: str, team: str, names: list[str],
               league_h2: float) -> list[Candidate]:
    cur = box_halves(player_box, season, team)
    full = player_box[(player_box["season"] == season) & (player_box["team_abbreviation"] == team)
                      & (player_box["split"].astype(str) == "FULL") & (player_box["minutes"] > 0)]
    hist = history[history["split"] == "H2"].copy() if len(history) else history
    out = []
    for name in names:
        rows = []
        mins_now = float(cur.loc[name, "minutes"].sum()) if name in cur.index.get_level_values(0) else 0.0
        mine = full[full["player_name"] == name]
        if (name, "H2") in cur.index:
            rows.append((f"{season} with {team}", cur.loc[(name, "H2")],
                         (float(mine["minutes"].sum()), len(mine))))
        if len(hist):
            for s, r in hist[hist["player_name"] == name].sort_values("season", ascending=False).set_index(
                    "season").iterrows():
                season_rows = history[(history["player_name"] == name) & (history["season"] == s)]
                gp = int(season_rows["games"].max()) if "games" in season_rows else 0
                rows.append((f"{s}, all teams", _rates(r[COUNTS].astype(float).to_frame().T).iloc[0],
                             (float(season_rows["minutes"].sum()), gp)))
        picked = _pick_sample([(lab, r) for lab, r, _ in rows])
        if picked is None:
            continue
        label, r = picked
        tot_min, gp = next(x for lab, _, x in rows if lab == label)
        helps = []
        if r["fga"] >= LEAGUE_SHOOTING_MIN_FGA and r["efg"] >= league_h2:
            helps.append("shooting")
        if r["fg3a"] >= THREE_MIN_ATT and r["fg3_pct"] >= THREE_PCT_GOOD:
            helps.append("threes")
        if r["tov_pct"] <= SAFE_TOV_PCT:
            helps.append("ball security")
        if r["reb36"] >= GLASS_REB36:
            helps.append("rebounding")
        out.append(Candidate(name, mins_now, label, float(r["minutes"]), float(r["efg"]), float(r["fg3_pct"]),
                             float(r["fg3a"]), float(r["fga"]), float(r["tov_pct"]), float(r["reb36"]), helps,
                             float(r["minutes"]) < SMALL_SAMPLE_MIN, tot_min / gp if gp else float("nan"), gp))
    return out


# ------------------------------------------------------------- ball handling

@dataclass
class BallLoad:
    tov_pct_h2: float
    prior_tov_pct_h2: float
    play_share_h2: float
    tov_share_h2: float
    pts_per_game: float
    net_with: float
    net_without: float
    min_with: float
    min_without: float
    safest: pd.DataFrame  # other players with real second-half volume, lowest turnover rate first
    should_handle_less: bool
    plays_h2: float = 0.0  # his second-half plays this season (the sample behind tov_pct_h2)

    @property
    def ratio(self) -> float:
        return self.tov_pct_h2 / self.prior_tov_pct_h2 if self.prior_tov_pct_h2 else float("nan")

    @property
    def swing(self) -> float:
        """How far his second-half rate can move by chance on this many plays."""
        return SWING_Z * rate_se(self.tov_pct_h2, self.plays_h2)

    @property
    def close_call(self) -> bool:
        """Not flagged, but within a quarter of the bar: worth watching, not acting on."""
        return not self.should_handle_less and self.ratio >= LOAD_RATIO - 0.25


def ball_load(player_box: pd.DataFrame, lineups: pd.DataFrame, h3_key: dict, season: str, team: str,
              focus: str, n_games: int) -> BallLoad:
    h = box_halves(player_box, season, team).reset_index()
    h2 = h[h["split"] == "H2"].copy()
    h2["play_share"] = h2["plays"] / h2["plays"].sum()
    others = h2[(h2["player_name"] != focus) & (h2["play_share"] >= 0.08) & (h2["minutes"] >= 40)]
    last = short(focus)
    reg = lineups[(lineups["season"] == season) & (lineups["split"] == "REG")]
    has = reg["group_name"].str.contains(last, regex=False)
    w, wo = reg[has], reg[~has]
    net = lambda d: 100 * (d["pts"].sum() - d["opp_pts"].sum()) / max(d["poss"].sum(), 1)  # noqa: E731
    mine = h2[h2["player_name"] == focus]
    plays = float(mine["plays"].iloc[0]) if len(mine) else 0.0
    rise = h3_key["tov_pct_h2"] - h3_key["prior_h2_tov_pct"]
    return BallLoad(
        h3_key["tov_pct_h2"], h3_key["prior_h2_tov_pct"], h3_key["play_share_h2"], h3_key["tov_share_h2"],
        h3_key["excess_pts"] / max(n_games, 1), net(w), net(wo), float(w["min"].sum()), float(wo["min"].sum()),
        others.sort_values("tov_pct")[["player_name", "tov_pct", "play_share", "minutes"]].reset_index(drop=True),
        h3_key["tov_pct_h2"] >= LOAD_RATIO * h3_key["prior_h2_tov_pct"]
        and rise >= SWING_Z * rate_se(h3_key["tov_pct_h2"], plays),
        plays,
    )


# ------------------------------------------------------------- starting five

@dataclass
class StartingFive:
    names: list[str]
    games_together: int
    h1_min: float
    h1_net: float
    h2_min: float
    h2_net: float
    rest_h2_min: float
    rest_h2_net: float
    not_the_problem: bool
    h2_pm: float = 0.0  # raw second-half plus-minus, season total
    rest_h2_pm: float = 0.0
    h2_poss: float = 0.0
    rest_h2_poss: float = 0.0

    @property
    def swing(self) -> float:
        """How far the starters-vs-others gap can move by chance on these possessions."""
        return SWING_Z * (net_se(self.h2_poss) ** 2 + net_se(self.rest_h2_poss) ** 2) ** 0.5

    @property
    def call(self) -> str:
        """'keep', 'rethink' or 'too early': the gap has to clear both the margin and the normal swing."""
        gap, bar = self.h2_net - self.rest_h2_net, max(STARTERS_MARGIN, self.swing)
        if self.h2_min <= 0:
            return "too early"
        return "keep" if gap >= bar else "rethink" if gap <= -bar else "too early"


def starting_five(player_box: pd.DataFrame, lineups: pd.DataFrame, season: str, team: str) -> StartingFive | None:
    b = player_box[(player_box["season"] == season) & (player_box["team_abbreviation"] == team)
                   & (player_box["split"].astype(str) == "FULL") & player_box["starter"]]
    groups = b.groupby("game_id")["player_name"].apply(lambda s: tuple(sorted(s)))
    if groups.empty:
        return None
    five = groups.value_counts().index[0]
    l = lineups[lineups["season"] == season]
    is5 = l["group_name"].apply(lambda g: all(n.split(" ", 1)[-1] in g for n in five))

    def net(d: pd.DataFrame) -> tuple[float, float]:
        return float(d["min"].sum()), 100 * (d["pts"].sum() - d["opp_pts"].sum()) / max(d["poss"].sum(), 1)

    h1m, h1n = net(l[is5 & (l["split"] == "H1")])
    h2m, h2n = net(l[is5 & (l["split"] == "H2")])
    rm, rn = net(l[~is5 & (l["split"] == "H2")])
    pm = lambda d: float(d["pts"].sum() - d["opp_pts"].sum())  # noqa: E731
    sf = StartingFive(list(five), int((groups == five).sum()), h1m, h1n, h2m, h2n, rm, rn, False,
                      pm(l[is5 & (l["split"] == "H2")]), pm(l[~is5 & (l["split"] == "H2")]),
                      float(l.loc[is5 & (l["split"] == "H2"), "poss"].sum()),
                      float(l.loc[~is5 & (l["split"] == "H2"), "poss"].sum()))
    sf.not_the_problem = sf.call == "keep"
    return sf


# ------------------------------------------------------------- minutes

def _team_box(player_box: pd.DataFrame, season: str, team: str) -> pd.DataFrame:
    b = player_box[(player_box["season"] == season) & (player_box["team_abbreviation"] == team)]
    return b.assign(split=b["split"].astype(str))


def _bio_by_id(bio: pd.DataFrame, season: str | None = None) -> pd.DataFrame:
    """Latest height/weight per player; ``rookie`` taken from ``season`` when given."""
    latest = bio.sort_values("season").drop_duplicates("player_id", keep="last").set_index("player_id")
    if season is not None:
        this = bio[bio["season"] == season].drop_duplicates("player_id").set_index("player_id")["rookie"]
        latest["rookie"] = this.reindex(latest.index).fillna(False).astype(bool)
    return latest


def rotation(player_box: pd.DataFrame, onoff: pd.DataFrame, bio: pd.DataFrame, season: str, team: str,
             min_minutes: float = 30) -> pd.DataFrame:
    """Who plays how much, when, and how the score moves with them on the floor after halftime."""
    b = _team_box(player_box, season, team)
    played = b[(b["split"] == "FULL") & (b["minutes"] > 0)]
    mins = b.pivot_table(index="player_id", columns="split", values="minutes", aggfunc="sum").fillna(0)
    gp = played.groupby("player_id").size()
    r = pd.DataFrame({"gp": gp})
    r["player_name"] = played.drop_duplicates("player_id").set_index("player_id")["player_name"]
    r["minutes"] = mins["FULL"].reindex(r.index)
    for col, split in (("mpg", "FULL"), ("h2_mpg", "H2"), ("q4_mpg", "Q4")):
        r[col] = (mins[split].reindex(r.index) if split in mins else 0) / r["gp"]
    h2 = b[b["split"] == "H2"].groupby("player_id")[["oreb", "dreb", "minutes"]].sum().reindex(r.index)
    r["h2_reb36"] = 36 * (h2["oreb"] + h2["dreb"]) / h2["minutes"].where(h2["minutes"] > 0)
    o = onoff[(onoff["season"] == season) & (onoff["split"] == "H2")].set_index("player_id")
    r["h2_min_on"] = o["min_on"].reindex(r.index).fillna(0)
    r["h2_net_on"] = o["net_rtg_on"].reindex(r.index)
    r["h2_on_off"] = o["net_on_off"].reindex(r.index)
    # Plus-minus with him on the floor after halftime (from the on-court rating and possessions).
    r["h2_pm"] = (o["net_rtg_on"] * o["poss_on"] / 100).reindex(r.index)
    r["h2_pm_pg"] = r["h2_pm"] / r["gp"]
    r["rookie"] = _bio_by_id(bio, season)["rookie"].reindex(r.index).fillna(False).astype(bool) if len(bio) else False
    # one rule for both flags: second-half on/off, beyond its normal swing
    poss_on, poss_off = o["poss_on"].reindex(r.index), o["poss_off"].reindex(r.index)
    r["h2_swing"] = SWING_Z * 100 * POSS_SD * (2 / poss_on.clip(lower=1) + 2 / poss_off.clip(lower=1)) ** 0.5
    bar = r["h2_swing"].clip(lower=EARNED_ON_OFF)
    r["earned"] = (r["h2_on_off"] >= bar) & (r["h2_min_on"] >= EARNED_MIN) & (r["mpg"] < EARNED_MPG)
    r["struggling"] = (r["h2_on_off"] <= -bar) & (r["h2_min_on"] >= STRUGGLE_MIN)
    r["q4_rank"] = r["q4_mpg"].rank(ascending=False, method="first").astype(int)
    r = r[r["minutes"] >= min_minutes]
    return r.sort_values("mpg", ascending=False).reset_index()


# ------------------------------------------------------------- defense

@dataclass
class Defense:
    table: pd.DataFrame  # one row per defender
    team_pts100: float
    team_fg: float
    games: int


def defenders(matchups: pd.DataFrame, hustle: pd.DataFrame, bio: pd.DataFrame, season: str, team: str,
              min_poss: float = 100) -> Defense | None:
    """Who each defender guarded, how big they were, and how much they scored."""
    d = matchups[(matchups["season"] == season) & (matchups["def_team"] == team)].copy()
    if d.empty:
        return None
    b = _bio_by_id(bio, season)
    d["off_wt"] = d["off_player_id"].map(b["weight_lb"])
    d["off_ht"] = d["off_player_id"].map(b["height_in"])

    def one(z: pd.DataFrame) -> pd.Series:
        known = z[z["off_wt"].notna()]
        w = known["partial_poss"].sum()
        return pd.Series({
            "poss": z["partial_poss"].sum(), "pts": z["pts"].sum(), "fgm": z["fgm"].sum(), "fga": z["fga"].sum(),
            "shooting_fouls": z["shooting_fouls"].sum(),
            "opp_wt": (known["off_wt"] * known["partial_poss"]).sum() / w if w else float("nan"),
            "opp_ht": (known["off_ht"] * known["partial_poss"]).sum() / w if w else float("nan"),
        })

    t = d.groupby(["def_player_id", "def_player"]).apply(one, include_groups=False).reset_index()
    t = t.rename(columns={"def_player_id": "player_id", "def_player": "player_name"})
    t["pts100"] = 100 * t["pts"] / t["poss"]
    t["fg_pct"] = t["fgm"] / t["fga"].where(t["fga"] > 0)
    t["own_wt"] = t["player_id"].map(b["weight_lb"])
    t["own_ht"] = t["player_id"].map(b["height_in"])
    t["rookie"] = t["player_id"].map(b["rookie"]).fillna(False).astype(bool)
    hu = hustle[(hustle["season"] == season) & (hustle["team_abbreviation"] == team)]
    hu = hu.groupby("player_id")[["minutes", "contested_shots", "deflections", "def_box_outs"]].sum()
    for col in ("contested_shots", "deflections", "def_box_outs"):
        t[f"{col}_36"] = t["player_id"].map(36 * hu[col] / hu["minutes"].where(hu["minutes"] > 0))
    t["hustle_min"] = t["player_id"].map(hu["minutes"])
    t["def_box_outs"] = t["player_id"].map(hu["def_box_outs"])
    team_pts100 = 100 * d["pts"].sum() / d["partial_poss"].sum()
    team_fg = d["fgm"].sum() / d["fga"].sum()
    t["attacked"] = (t["fg_pct"] >= team_fg + ATTACKED_FG) & (t["fga"] >= ATTACKED_MIN_FGA)
    t["wt_gap"] = t["opp_wt"] - t["own_wt"]
    t["gives_up_size"] = t["wt_gap"] >= HEAVIER_BY
    t = t[t["poss"] >= min_poss].sort_values("poss", ascending=False).reset_index(drop=True)
    return Defense(t, float(team_pts100), float(team_fg), int(d["game_id"].nunique()))


@dataclass
class Glass:
    opp_oreb_h1: float
    opp_oreb_h2: float
    prior_opp_oreb_h2: float
    opp_2nd_h1: float  # opponent second-chance points per game
    opp_2nd_h2: float
    prior_opp_2nd_h2: float
    worse: bool
    too_early: bool = False  # 3+ points worse, but inside the normal swing
    swing: float = float("nan")


def glass(game_halves: pd.DataFrame, season: str, prior: str) -> Glass:
    g = game_halves.assign(split=game_halves["split"].astype(str))

    def half(s: str, split: str) -> tuple[float, float, float]:
        x = g[(g["season"] == s) & (g["split"] == split)]
        chances = float(x["opp_oreb"].sum() + x["dreb"].sum())
        return (x["opp_oreb"].sum() / max(chances, 1),
                x["opp_pts_2nd_chance"].sum() / max(x["game_id"].nunique(), 1), chances)

    (o1, p1, _), (o2, p2, n2), (po2, pp2, pn2) = half(season, "H1"), half(season, "H2"), half(prior, "H2")
    swing = SWING_Z * (rate_se(o2, n2) ** 2 + rate_se(po2, pn2) ** 2) ** 0.5
    bigger = o2 >= po2 + GLASS_WORSE
    sure = o2 - po2 >= swing
    return Glass(o1, o2, po2, p1, p2, pp2, bigger and sure, bigger and not sure, swing)


# ------------------------------------------------------------- pressure on the ball-handler

def help_steals(tov_events: pd.DataFrame, matchups: pd.DataFrame, season: str, team: str,
                team_id: int) -> pd.DataFrame:
    """Per player: turnovers, steals, and steals by a defender other than the one(s) credited with guarding him.

    The matchup data credits each turnover to the defender guarding the player
    at the time; a steal by anyone else (a trap, a double team, a help defender
    jumping a pass) is counted as a ``help`` steal. Per game, a defender's steals
    count as "his own man" up to the turnovers he's credited with.
    """
    mm = matchups[(matchups["season"] == season) & (matchups["off_team"] == team)]
    t = tov_events[(tov_events["season"] == season) & (tov_events["team_id"] == team_id)
                   & tov_events["person_id"].notna() & tov_events["game_id"].isin(set(mm["game_id"]))]
    credited = mm.groupby(["game_id", "off_player_id", "def_player_id"])["tov"].sum()
    rows = []
    for (gid, pid), grp in t.groupby(["game_id", "person_id"]):
        steals = grp.loc[grp["live_ball"], "stealer_id"].dropna().astype(int).value_counts()
        own = sum(min(n, credited.get((gid, int(pid), d), 0)) for d, n in steals.items())
        rows.append({"player_id": int(pid), "tov": len(grp), "steals": int(steals.sum()), "own": int(own)})
    out = pd.DataFrame(rows, columns=["player_id", "tov", "steals", "own"]).groupby("player_id").sum()
    out["help"] = out["steals"] - out["own"]
    return out


@dataclass
class Pressure:
    games: int
    tov100_long: float
    tov100_short: float
    tov_long: int
    tov_short: int
    long_poss_share: float
    prior_tov100_long: float
    prior_tov100_short: float
    mates_tov100_long: float
    mates_tov100_short: float
    tov: int
    steals: int
    help: int
    prior_help_share: float
    mates_help_share: float
    h2_types: dict[str, int]
    forcers: pd.DataFrame  # defenders credited with his turnovers
    length_problem: bool
    trapped: bool

    @property
    def help_share(self) -> float:
        return self.help / self.tov if self.tov else float("nan")

    @property
    def size_ratio(self) -> float:
        """Turnovers per 100 against bigger defenders, as a multiple of the rate against shorter ones."""
        return self.tov100_long / self.tov100_short if self.tov100_short else float("nan")

    @property
    def prior_size_ratio(self) -> float:
        return self.prior_tov100_long / self.prior_tov100_short if self.prior_tov100_short else float("nan")

    @property
    def size_gap_last_season(self) -> bool:
        """Was defender height already a problem last season (by this season's rule)?"""
        return self.prior_size_ratio >= LENGTH_RATIO


def pressure(matchups: pd.DataFrame, tov_events: pd.DataFrame, bio: pd.DataFrame, season: str, prior: str,
             team: str, team_id: int, focus_id: int) -> Pressure | None:
    m = matchups[matchups["off_team"] == team].copy()
    if m[m["season"] == season].empty:
        return None
    b = _bio_by_id(bio)
    m["long"] = m["def_player_id"].map(b["height_in"]) >= LONG_IN
    me = m["off_player_id"] == focus_id

    def rate(z: pd.DataFrame, long: bool) -> tuple[float, int, float]:
        z = z[z["long"] == long]
        return 100 * z["tov"].sum() / max(z["partial_poss"].sum(), 1e-9), int(z["tov"].sum()), z["partial_poss"].sum()

    now, before = m["season"] == season, m["season"] == prior
    (l_now, tl, pl), (s_now, ts, ps) = rate(m[now & me], True), rate(m[now & me], False)
    pl_rate, ps_rate = rate(m[before & me], True)[0], rate(m[before & me], False)[0]
    ml, msr = rate(m[now & ~me], True)[0], rate(m[now & ~me], False)[0]

    hs = help_steals(tov_events, matchups, season, team, team_id)
    hp = help_steals(tov_events, matchups, prior, team, team_id)
    mine = hs.loc[focus_id] if focus_id in hs.index else pd.Series({"tov": 0, "steals": 0, "help": 0})
    mates = hs.drop(index=focus_id, errors="ignore")
    prior_share = (hp.loc[focus_id, "help"] / hp.loc[focus_id, "tov"]) if focus_id in hp.index else float("nan")
    mates_share = mates["help"].sum() / max(mates["tov"].sum(), 1)

    t = tov_events[(tov_events["season"] == season) & (tov_events["person_id"] == focus_id)
                   & tov_events["period"].isin([3, 4])]
    forcers = (m[now & me].groupby(["def_player", "def_team", "def_player_id"])[["tov", "partial_poss"]].sum()
               .reset_index())
    forcers["height_in"] = forcers["def_player_id"].map(b["height_in"])
    forcers = forcers[forcers["tov"] > 0].sort_values(["tov", "partial_poss"], ascending=[False, True])
    share = int(mine["help"]) / int(mine["tov"]) if int(mine["tov"]) else 0.0
    # turnovers per 100 possessions are counts: their standard error is 100 x sqrt(count) / possessions
    gap_swing = SWING_Z * ((100 * tl ** 0.5 / max(pl, 1e-9)) ** 2 + (100 * ts ** 0.5 / max(ps, 1e-9)) ** 2) ** 0.5
    return Pressure(
        int(m.loc[now & me, "game_id"].nunique()), l_now, s_now, tl, ts, pl / max(pl + ps, 1e-9),
        pl_rate, ps_rate, ml, msr, int(mine["tov"]), int(mine["steals"]), int(mine["help"]),
        float(prior_share), float(mates_share), t["category"].value_counts().to_dict(),
        forcers.reset_index(drop=True),
        l_now >= LENGTH_RATIO * s_now and tl >= LENGTH_MIN_TOV and l_now - s_now >= gap_swing,
        share >= mates_share + TRAP_MARGIN,
    )


# ------------------------------------------------------------- chemistry

@dataclass
class Chemistry:
    continuity: float  # share of this season's minutes played by players who were on the team last season
    returning: list[str]
    new: list[str]
    pairs: pd.DataFrame  # a, b, min, net, prior_min, new_pair (second halves this season)


def chemistry(player_box: pd.DataFrame, lineups: pd.DataFrame, season: str, prior: str, team: str,
              min_pair_minutes: float = 25) -> Chemistry:
    """How much this group has played together, and how its two-man combinations do after halftime."""
    import itertools

    now = _team_box(player_box, season, team)
    now = now[(now["split"] == "FULL") & (now["minutes"] > 0)]
    before_ids = set(_team_box(player_box, prior, team).query("minutes > 0")["player_id"])
    mins = now.groupby(["player_id", "player_name"])["minutes"].sum().reset_index()
    mins["was_here"] = mins["player_id"].isin(before_ids)
    names = player_box.drop_duplicates("player_id").set_index("player_id")["player_name"]

    def pair_minutes(df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for gid, mn, pts, opp, poss in df[["group_id", "min", "pts", "opp_pts", "poss"]].itertuples(index=False):
            ids = sorted(int(x) for x in gid.strip("-").split("-") if x)
            rows += [(a, c, mn, pts, opp, poss) for a, c in itertools.combinations(ids, 2)]
        return pd.DataFrame(rows, columns=["a_id", "b_id", "min", "pts", "opp_pts", "poss"]).groupby(
            ["a_id", "b_id"]).sum()

    cur = pair_minutes(lineups[(lineups["season"] == season) & (lineups["split"] == "H2")])
    old = pair_minutes(lineups[(lineups["season"] == prior) & (lineups["split"] == "REG")])
    cur["net"] = 100 * (cur["pts"] - cur["opp_pts"]) / cur["poss"].where(cur["poss"] > 0)
    cur["pm"] = cur["pts"] - cur["opp_pts"]
    cur["prior_min"] = old["min"].reindex(cur.index).fillna(0)
    cur = cur[cur["min"] >= min_pair_minutes].reset_index()
    cur["a"] = cur["a_id"].map(names)
    cur["b"] = cur["b_id"].map(names)
    cur["new_pair"] = cur["prior_min"] == 0
    return Chemistry(
        float(mins.loc[mins["was_here"], "minutes"].sum() / mins["minutes"].sum()),
        list(mins.loc[mins["was_here"]].sort_values("minutes", ascending=False)["player_name"]),
        list(mins.loc[~mins["was_here"]].sort_values("minutes", ascending=False)["player_name"]),
        cur.sort_values("net").reset_index(drop=True),
    )


# ------------------------------------------------------------- the summary

def _names(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _ft_in(inches: float) -> str:
    return f"{int(inches) // 12}'{int(inches) % 12}\""


def summary_lines(sf: StartingFive | None, bl: BallLoad | None, cands: list[Candidate], sd: ShootingDrop,
                  focus: str, rot: pd.DataFrame | None = None, defense: Defense | None = None,
                  gl: Glass | None = None, pr: Pressure | None = None) -> list[str]:
    """Plain-English recommendations (HTML), each one tied to the number behind it."""
    out = []
    last = short(focus)
    if sf is not None and sf.h2_min > 0:
        if sf.not_the_problem:
            level = "even" if abs(sf.h2_net) < 0.5 else f"{sf.h2_net:+.1f} per 100 possessions"
            out.append(f"<b>Starters: clearly better than the other lineups.</b> They're {level} in their "
                       f"{sf.h2_min:.0f} second-half minutes together; the other {sf.rest_h2_min:.0f} second-half "
                       f"minutes are {sf.rest_h2_net:+.1f}.")
        elif sf.call == "rethink":
            out.append(f"<b>Starters: clearly worse than the other lineups.</b> They're {sf.h2_net:+.1f} per 100 after "
                       f"halftime in {sf.h2_min:.0f} minutes, vs {sf.rest_h2_net:+.1f} for everyone else, a gap "
                       f"beyond the normal swing (±{sf.swing:.0f}).")
        else:
            out.append(f"<b>Starting five: too early to tell.</b> They're {sf.h2_net:+.1f} per 100 after "
                       f"halftime in only {sf.h2_min:.0f} minutes together, vs {sf.rest_h2_net:+.1f} for everyone "
                       f"else; on that few minutes the gap is inside the normal swing (±{sf.swing:.0f}).")
    if bl is not None:
        if bl.should_handle_less:
            alt = bl.safest[bl.safest["play_share"] >= 0.10].head(2)
            alt_txt = (f" {_names([f'{r.player_name} ({r.tov_pct:.0%})' for r in alt.itertuples()])} "
                       f"{'is the safest other ball-handler' if len(alt) == 1 else 'are the safest other ball-handlers'} "
                       "with real volume."
                       if len(alt) else "")
            out.append(f"<b>{last}'s turnovers are up beyond the normal swing.</b> "
                       f"{bl.tov_pct_h2:.0%} of his second-half plays end in a turnover, against {bl.prior_tov_pct_h2:.0%} "
                       f"last season.{alt_txt}")
        elif bl.close_call:
            out.append(f"<b>{last}'s turnovers: a close call.</b> {bl.tov_pct_h2:.0%} of his second-half plays end "
                       f"in a turnover against {bl.prior_tov_pct_h2:.0%} last season, "
                       f"{times(bl.ratio, LOAD_RATIO).replace('x (', 'x as often (')}.")
        else:
            out.append(f"<b>{last}'s turnovers: about his usual.</b> His second-half turnover rate ({bl.tov_pct_h2:.0%}) "
                       f"is close to last season's ({bl.prior_tov_pct_h2:.0%}).")
    if pr is not None and (pr.length_problem or pr.trapped):
        how = []
        if pr.length_problem:
            how.append(f"when a bigger defender ({_ft_in(LONG_IN)} or taller) guards him, he turns it over "
                       f"{pr.size_ratio:.1f}x as often as against shorter ones (last season "
                       f"{pr.prior_tov100_long:.1f} vs {pr.prior_tov100_short:.1f} per 100, "
                       f"{'a gap then too' if pr.size_gap_last_season else 'no gap'})")
        if pr.trapped:
            how.append(f"{pr.help_share:.0%} of his turnovers are steals by a second defender, more than his "
                       f"teammates ({pr.mates_help_share:.0%}), which fits traps and double teams")
        else:
            how.append(f"only {pr.help_share:.0%} are steals by a second defender (teammates "
                       f"{pr.mates_help_share:.0%}), so it's mostly the man guarding him, not traps")
        out.append(f"<b>What's causing {last}'s turnovers:</b> {'; '.join(how)}.")
    if rot is not None and len(rot):
        bad = rot[rot["struggling"]]
        good = rot[rot["earned"]]
        if len(bad):
            out.append(f"<b>{WORSE_ON} after halftime:</b> {_names([f'{r.player_name} ({r.h2_on_off:+.0f} per 100 on vs off, in {r.h2_min_on:.0f} min)' for r in bad.itertuples()])}.")
        if len(good):
            bits = [f"{r.player_name} ({'rookie, ' if r.rookie else ''}{r.mpg:.0f} min a game; the team is "
                    f"{r.h2_on_off:.0f} points per 100 better with him on after halftime)" for r in good.itertuples()]
            out.append(f"<b>{BETTER_ON} after halftime:</b> {_names(bits)}. Small samples.")
    if defense is not None and rot is not None and len(defense.table):
        closers = set(rot.loc[rot["q4_rank"] <= 3, "player_id"])
        for r in defense.table[defense.table["gives_up_size"]].itertuples():
            role = " and plays the most fourth-quarter minutes" if r.player_id in closers else ""
            box = f", {r.def_box_outs:.0f} defensive box-outs in {r.hustle_min:.0f} minutes" if pd.notna(
                r.def_box_outs) else ""
            out.append(f"<b>{r.player_name} gives up size{' as a rookie' if r.rookie else ''}{role}.</b> At "
                       f"{r.own_wt:.0f} lb he guards players who average {r.opp_wt:.0f} lb; opponents shoot "
                       f"{r.fg_pct:.0%} against him (team {defense.team_fg:.0%}){box}.")
    if gl is not None and gl.too_early:
        out.append(f"<b>Too early to say the rebounding got worse:</b> opponents rebound {gl.opp_oreb_h2:.0%} of their "
                   f"misses after halftime against {gl.prior_opp_oreb_h2:.0%} last season, inside the normal swing "
                   f"(±{100 * gl.swing:.0f} points).")
    if gl is not None and gl.worse:
        out.append(f"<b>Opponents rebound more after halftime:</b> they get back {gl.opp_oreb_h2:.0%} of their misses after "
                   f"halftime (before it {gl.opp_oreb_h1:.0%}, last season {gl.prior_opp_oreb_h2:.0%}), worth "
                   f"{gl.opp_2nd_h2:.1f} second-chance points a game.")
    shooters = fix_shooters(cands, sd)
    if not shooters and any("threes" in c.helps for c in cands) and sd.team_h2 >= sd.league_h2:
        out.append(f"<b>Shooting isn't the problem right now.</b> This team shoots {sd.team_h2:.1%} after halftime "
                   f"against a league average of {sd.league_h2:.1%}, so returning shooters aren't the fix today.")
    if shooters:
        bits = [f"{c.name} ({c.fg3_pct:.0%} from three after halftime, {c.sample.split(',')[0]}"
                + (f", {c.mpg:.0f} min a game" if c.mpg == c.mpg else "") + ")" for c in shooters]
        out.append(f"<b>Returning shooters beat the team from three.</b> {_names(bits)}, beyond the normal swing of "
                   f"the Clippers' {sd.team_fg3_h2:.0%} from three now. This team shoots "
                   f"{sd.team_h2:.1%} after halftime against a league average of {sd.league_h2:.1%}.")
    now = rot.set_index("player_name") if rot is not None and len(rot) else None
    back = [c for c in shooters if c.this_season_minutes > 0]
    if back:
        detail = ""
        if now is not None and all(c.name in now.index for c in back):
            detail = " (now " + ", ".join(f"{now.loc[c.name, 'h2_mpg']:.0f} second-half minutes a game in "
                                          f"{now.loc[c.name, 'gp']:.0f} games" for c in back) + ")"
        out.append(f"<b>{_names([c.name for c in back])} {'is' if len(back) == 1 else 'are'} already back</b>{detail}.")
    # rebounders only when the rebounding problem is confirmed, and only those who beat the best rebounder now
    best_now = (float(rot.loc[rot["h2_mpg"] * rot["gp"] >= 40, "h2_reb36"].max()) if rot is not None and len(rot)
                else float("inf"))
    glass = [c for c in cands if "rebounding" in c.helps and c.reb36 > best_now] if gl is not None and gl.worse else []
    if glass:
        def tag(c: Candidate) -> str:
            bits = [f"{c.reb36:.1f} rebounds per 36"]
            if now is not None and c.name in now.index:
                if bool(now.loc[c.name, "rookie"]):
                    bits.append("rookie")
                bits.append(f"{now.loc[c.name, 'mpg']:.0f} min a game now")
            if c.small_sample:
                bits.append("small sample")
            return f"{c.name} ({', '.join(bits)})"
        out.append(f"<b>Returning rebounders above the best now ({best_now:.1f} per 36):</b> "
                   f"{_names([tag(c) for c in glass])}.")
    return out


# ------------------------------------------------------------- the answer cards

@dataclass
class Verdict:
    """One answer tile: a short headline, one big number, a small picture of it, one line of context.

    ``viz`` (optional) describes the picture; see ``courtside.viz.graphics.mini``:
    ``("dots", k, n)``, ``("pair", before, after, label_before, label_after)``, ``("share", p, mark)``,
    ``("rank", r, n)`` or ``("diverge", (value, ...), (label, ...))``.
    """
    title: str
    big: str
    small: str
    tone: str  # "good", "bad", "warn" or "info"
    anchor: str  # section to jump to
    viz: tuple | None = None
    image: str | None = None  # a photo or logo shown on the tile


def _last(name: str) -> str:
    return short(name)


def W_names(names: list[str]) -> str:  # noqa: N802
    return _names([_last(x) for x in names])


def fix_shooters(cands: list[Candidate], sd: ShootingDrop) -> list[Candidate]:
    """Returning shooters worth calling a fix: only when the team's second-half shooting is below the league's,
    and only those whose three-point rate beats the team's current one by more than the normal swing."""
    if not sd.team_h2 < sd.league_h2:
        return []
    return [c for c in cands if "threes" in c.helps and not c.small_sample
            and c.fg3_pct - sd.team_fg3_h2 >= SWING_Z * rate_se(c.fg3_pct, c.fg3a)]


def rank(cards: list[Verdict]) -> list[Verdict]:
    """Decided calls first (in their order), then what's too early or a close call."""
    return [c for c in cards if c.tone != "info"] + [c for c in cards if c.tone == "info"]


def verdicts(sf: StartingFive | None, bl: BallLoad | None, cands: list[Candidate], sd: ShootingDrop, focus: str,
             rot: pd.DataFrame | None = None, defense: Defense | None = None, gl: Glass | None = None,
             pr: Pressure | None = None, n_games: int = 1) -> list[Verdict]:
    """The same rules as ``summary_lines``, as cards: few words, one number each."""
    out: list[Verdict] = []
    last = _last(focus)
    n = max(n_games, 1)
    if sf is not None and sf.h2_min > 0:
        # the number the rule uses (per 100 possessions), with the minutes it rests on
        title = {"keep": "Starters clearly better than other lineups",
                 "rethink": "Starters clearly worse than other lineups"}.get(
            sf.call, "Starting five: too early to tell")
        out.append(Verdict(
            title, f"{sf.h2_net:+.0f} vs {sf.rest_h2_net:+.0f}",
            f"Per 100 possessions after halftime: the starters together ({sf.h2_min:.0f} min, {sf.games_together} "
            f"starts) vs every other lineup ({sf.rest_h2_min:.0f} min)."
            + ("" if sf.call != "too early" else f" Inside the normal swing (±{sf.swing:.0f})."),
            {"keep": "good", "rethink": "bad"}.get(sf.call, "info"), "more",
            ("diverge", (sf.h2_net, sf.rest_h2_net), ("starters", "others"))))
    if bl is not None:
        out.append(Verdict(
            f"{last}'s turnovers: up beyond the swing" if bl.should_handle_less else
            f"{last}'s turnovers: a close call" if bl.close_call else f"{last}'s turnovers: about his usual",
            f"{bl.tov_pct_h2:.0%}", f"of {last}'s plays after halftime end in a turnover. Last season it was "
            f"{bl.prior_tov_pct_h2:.0%}, so {times(bl.ratio, LOAD_RATIO)}.",
            "bad" if bl.should_handle_less else "info" if bl.close_call else "good", "garland",
            ("pair", bl.prior_tov_pct_h2, bl.tov_pct_h2, "last year", "now")))
    if pr is not None:
        if pr.trapped:
            out.append(Verdict(f"Second defenders steal {last}'s turnovers", f"{pr.help_share:.0%}",
                               f"of {last}'s turnovers are stolen by a second defender, not the one guarding him "
                               f"(teammates: {pr.mates_help_share:.0%})",
                               "bad", "garland", ("share", pr.help_share, pr.mates_help_share)))
        elif pr.length_problem:
            out.append(Verdict(f"{last} struggles against bigger defenders", f"{pr.size_ratio:.1f}x",
                               f"as many turnovers when the player guarding {last} is {_ft_in(LONG_IN)} or taller. "
                               + ("It was a problem last season too. " if pr.size_gap_last_season else
                                  "Last season the defender's height made no difference. ")
                               + "Few look like double teams.",
                               "warn", "garland", ("pair", pr.tov100_short, pr.tov100_long, "shorter",
                                                   f"{_ft_in(LONG_IN)}+")))
    shooters = fix_shooters(cands, sd)
    if shooters:
        best = max(shooters, key=lambda c: c.fg3_pct)
        others = [c for c in shooters if c is not best]
        out.append(Verdict("Returning shooters beat the team from three", f"{best.fg3_pct:.0%}",
                           f"{_last(best.name)}'s three-point shooting after halftime ({best.sample.split(',')[0]}, "
                           f"{best.fg3a:.0f} threes)"
                           + (f"; {_names([f'{_last(c.name)} {c.fg3_pct:.0%}' for c in others])}" if others else "")
                           + f". The Clippers shoot {sd.team_fg3_h2:.0%} now.", "good", "returning",
                           ("pair", sd.team_fg3_h2, max(c.fg3_pct for c in shooters), "LAC now",
                            _last(max(shooters, key=lambda c: c.fg3_pct).name)[:10])))
    if gl is not None and gl.too_early:
        out.append(Verdict("Rebounding: too early to tell", f"{gl.opp_oreb_h2:.0%}",
                           f"of their own misses the other team rebounds after halftime, against "
                           f"{gl.prior_opp_oreb_h2:.0%} last season: inside the normal swing (±{100 * gl.swing:.0f}).",
                           "info", "defense", ("pair", gl.prior_opp_oreb_h2, gl.opp_oreb_h2, "last year", "now")))
    if gl is not None and gl.worse:
        out.append(Verdict("Opponents rebound more after halftime", f"{gl.opp_oreb_h2:.0%}",
                           f"of their own missed shots the other team rebounds after halftime. Last season it was "
                           f"{gl.prior_opp_oreb_h2:.0%}.",
                           "bad", "defense", ("pair", gl.prior_opp_oreb_h2, gl.opp_oreb_h2, "last year", "now")))
    if defense is not None and rot is not None and len(defense.table):
        q4 = rot.set_index("player_id")["q4_mpg"]
        small = defense.table[defense.table["gives_up_size"]].copy()
        if len(small):
            r = small.assign(q4=small["player_id"].map(q4).fillna(0)).sort_values("q4", ascending=False).iloc[0]
            who = _last(r['player_name'])
            # a warning only when it costs: opponents shooting clearly better on him, not just a size gap
            out.append(Verdict(f"{who} gives up size", f"{r['own_wt']:.0f} vs {r['opp_wt']:.0f} lb",
                               f"{who}'s weight vs the average weight of the players {who} guards. They shoot "
                               f"{r['fg_pct']:.0%} against {who} (team {defense.team_fg:.0%}).",
                               "warn" if r["attacked"] else "info", "defense",
                               ("pair", r["own_wt"], r["opp_wt"], who[:10], "guards")))
    if rot is not None and len(rot):
        more = rot[rot["earned"]]
        less = rot[rot["struggling"]]
        if len(more):
            m = more.sort_values("h2_on_off", ascending=False)
            out.append(Verdict("Team clearly better with " + " & ".join(_last(x) for x in more["player_name"]) + " on",
                               f"{m['h2_on_off'].iloc[0]:+.0f}",
                               f"More points per 100 trips with {_last(m['player_name'].iloc[0])} on after halftime "
                               "than off" + "".join(f"; {_last(x)} {v:+.0f}" for x, v in
                                                     zip(m["player_name"].iloc[1:], m["h2_on_off"].iloc[1:]))
                               + ". Small samples.",
                               "good", "minutes", ("diverge", tuple(more["h2_on_off"]),
                                                   tuple(_last(x)[:10] for x in more["player_name"]))))
        if len(less):  # the same on/off number that decides the flag
            l_ = less.sort_values("h2_on_off")
            out.append(Verdict("Team clearly worse with " + W_names(list(l_["player_name"])) + " on",
                               f"{l_['h2_on_off'].iloc[0]:+.0f}",
                               f"Points per 100 trips with {_last(l_['player_name'].iloc[0])} on after halftime than "
                               "off" + "".join(f"; {_last(x)} {v:+.0f}" for x, v in
                                               zip(l_["player_name"].iloc[1:], l_["h2_on_off"].iloc[1:])) + ".",
                               "bad", "minutes", ("diverge", tuple(l_["h2_on_off"]),
                                                  tuple(_last(x)[:10] for x in l_["player_name"]))))
    return out
