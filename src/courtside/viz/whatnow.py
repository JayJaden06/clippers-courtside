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
BETTER_ON, WORSE_ON, INSIDE = ("Team better with him on, beyond the swing", "Team worse with him on, beyond the swing",
                              "Inside the normal swing")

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
    team_fga_h2: float = float("nan")

    @property
    def gap_swing(self) -> float:
        """How far the team's second-half eFG can sit from the league's by chance on this many shots."""
        return SWING_Z * rate_se(self.team_h2, self.team_fga_h2)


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
                        float(team_tot.loc["H2", "fg3m"] / team_tot.loc["H2", "fg3a"]),
                        float(team_tot.loc["H2", "fga"]))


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
    fg_swing = SWING_Z * (t["fg_pct"].clip(0.01, 0.99) * (1 - t["fg_pct"].clip(0.01, 0.99))
                          / t["fga"].clip(lower=1)) ** 0.5
    t["attacked"] = ((t["fg_pct"] - team_fg >= fg_swing.clip(lower=ATTACKED_FG)) & (t["fga"] >= ATTACKED_MIN_FGA))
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
        share - mates_share >= max(TRAP_MARGIN, SWING_Z * rate_se(share, int(mine["tov"]))),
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


BEYOND, TOO_EARLY, CLOSE, NO_SIGN, NO_GAP = "Beyond the swing", "Too early", "Close call", "No sign", "No gap"
CHANCE_RATE = 0.0455  # the share of tests the two-standard-error rule flags by chance alone


def _m(v: float, d: int = 0) -> str:
    return f"{v:+.{d}f}".replace("-", "\u2212")


@dataclass
class Call:
    """One call, built once: the tile (if it has one), the watch-table row and the text-version sentence."""
    watch: str
    today: str
    flips: str
    status: str
    sentence: str
    verdict: Verdict | None = None
    better: bool | None = None  # which way a decided call points (None: no direction)


def tested_note(rot: pd.DataFrame) -> str:
    """When many players are tested at once, say how many flags chance alone would produce."""
    n = int((rot["h2_min_on"] >= EARNED_MIN).sum())
    if n < 5:
        return ""
    return f"{n} players tested at this bar, so about {n * CHANCE_RATE:.1f} such flags could be chance."


def calls(sf: StartingFive | None, bl: BallLoad | None, cands: list[Candidate], sd: ShootingDrop, focus: str,
          rot: pd.DataFrame | None = None, defense: Defense | None = None, gl: Glass | None = None,
          pr: Pressure | None = None, n_games: int = 1, k1: dict | None = None,
          k3: dict | None = None) -> list[Call]:
    """Every call on the page, in tile order, each with its tile, watch row and sentence."""
    out: list[Call] = []
    last = _last(focus)
    if sf is not None and sf.h2_min > 0:
        bar = max(STARTERS_MARGIN, sf.swing)
        word = {"keep": "better", "rethink": "worse"}.get(sf.call)
        title = f"Starters {word} than other lineups" if word else "Starting five: too early to tell"
        state = f"Beyond the normal swing (±{bar:.0f})." if word else f"Inside the normal swing (±{bar:.0f})."
        out.append(Call(
            "Starters vs other lineups (per 100)",
            f"{_m(sf.h2_net)} vs {_m(sf.rest_h2_net)}: gap {_m(sf.h2_net - sf.rest_h2_net)} in {sf.h2_min:.0f} min",
            f"the gap goes back inside ±{bar:.0f}" if word else f"the gap grows beyond ±{bar:.0f}",
            BEYOND if word else TOO_EARLY,
            f"<b>{title}.</b> They're {_m(sf.h2_net, 1)} per 100 after halftime in {sf.h2_min:.0f} minutes together, "
            f"vs {_m(sf.rest_h2_net, 1)} for every other lineup ({sf.rest_h2_min:.0f} minutes). {state}",
            Verdict(title, f"{_m(sf.h2_net)} vs {_m(sf.rest_h2_net)}",
                    f"Per 100 possessions after halftime: the starters together ({sf.h2_min:.0f} min, "
                    f"{sf.games_together} starts) vs every other lineup ({sf.rest_h2_min:.0f} min). {state}",
                    {"keep": "good", "rethink": "bad"}.get(sf.call, "info"), "more",
                    ("diverge", (sf.h2_net, sf.rest_h2_net), ("starters", "others"),
                     (bool(word), False))),  # only the starters' bar can carry a verdict color
            word == "better" if word else None))
    if bl is not None:
        status = BEYOND if bl.should_handle_less else CLOSE if bl.close_call else NO_SIGN
        title = (f"{last}'s turnovers: up beyond the swing" if bl.should_handle_less else
                 f"{last}'s turnovers: a close call" if bl.close_call else f"{last}'s turnovers: about his usual")
        out.append(Call(
            f"{last}'s second-half turnover rate",
            f"{bl.tov_pct_h2:.0%} ({times(bl.ratio, LOAD_RATIO).split(' (')[0]} last season's {bl.prior_tov_pct_h2:.0%})",
            (f"it falls back under {LOAD_RATIO:g}x or inside ±{100 * bl.swing:.0f} points" if bl.should_handle_less
             else f"it reaches {LOAD_RATIO:g}x and beyond ±{100 * bl.swing:.0f} points"), status,
            f"<b>{title}.</b> {bl.tov_pct_h2:.0%} of his second-half plays end in a turnover, against "
            f"{bl.prior_tov_pct_h2:.0%} last season: {times(bl.ratio, LOAD_RATIO)}.",
            Verdict(title, f"{bl.tov_pct_h2:.0%}", f"of {last}'s plays after halftime end in a turnover. Last season "
                    f"it was {bl.prior_tov_pct_h2:.0%}: {times(bl.ratio, LOAD_RATIO)}.",
                    "bad" if bl.should_handle_less else "info" if bl.close_call else "good", "garland",
                    ("pair", bl.prior_tov_pct_h2, bl.tov_pct_h2, "last year", "now")),
            False if bl.should_handle_less else None))
    if pr is not None:
        status = BEYOND if pr.length_problem else TOO_EARLY if pr.size_ratio >= LENGTH_RATIO else NO_SIGN
        tile = None
        if pr.length_problem:
            tile = Verdict(f"{last}: more turnovers against bigger defenders", f"{pr.size_ratio:.1f}x",
                           f"as many turnovers when the player guarding {last} is {_ft_in(LONG_IN)} or taller. "
                           + ("It was that way last season too." if pr.size_gap_last_season else
                              "Last season the defender's height made no difference."),
                           "warn", "garland", ("pair", pr.tov100_short, pr.tov100_long, "shorter",
                                               f"{_ft_in(LONG_IN)}+"))
        out.append(Call(
            f"{last} vs bigger defenders", f"{pr.size_ratio:.1f}x on {pr.tov_long} turnovers",
            (f"it drops under {LENGTH_RATIO:g}x or inside the normal swing" if pr.length_problem
             else f"it's {LENGTH_RATIO:g}x and beyond the normal swing"), status,
            f"<b>{last} vs bigger defenders: {status.lower()}.</b> He turns it over {pr.size_ratio:.1f}x as often "
            f"when a defender {_ft_in(LONG_IN)} or taller guards him ({pr.tov_long} turnovers). "
            f"{pr.help_share:.0%} of his turnovers are steals by a second defender (teammates "
            f"{pr.mates_help_share:.0%}), " + ("more than chance would give." if pr.trapped else
                                               "so few look like double teams."), tile,
            False if pr.length_problem else None))
        if pr.trapped:
            out.append(Call(
                f"Second-defender steals on {last}", f"{pr.help_share:.0%} (teammates {pr.mates_help_share:.0%})",
                "the gap goes back inside the normal swing", BEYOND,
                f"<b>Second defenders steal {last}'s turnovers.</b> {pr.help_share:.0%} of them, against "
                f"{pr.mates_help_share:.0%} for his teammates.",
                Verdict(f"Second defenders steal {last}'s turnovers", f"{pr.help_share:.0%}",
                        f"of {last}'s turnovers are stolen by a second defender, not the one guarding him "
                        f"(teammates: {pr.mates_help_share:.0%}).", "bad", "garland",
                        ("share", pr.help_share, pr.mates_help_share)), False))
    shooters = fix_shooters(cands, sd)
    if shooters:
        best = max(shooters, key=lambda c: c.fg3_pct)
        others = [c for c in shooters if c is not best]
        bits = [f"{c.name} ({c.fg3_pct:.0%} on {c.fg3a:.0f} threes after halftime, {c.sample.split(',')[0]})"
                for c in shooters]
        out.append(Call(
            "Returning shooters vs the team from three", f"{best.fg3_pct:.0%} vs {sd.team_fg3_h2:.0%}",
            "the gap goes back inside the shooter's swing", BEYOND,
            f"<b>Returning shooters beat the team from three.</b> {_names(bits)}, beyond the normal swing of the "
            f"Clippers' {sd.team_fg3_h2:.0%} now.",
            Verdict("Returning shooters beat the team from three", f"{best.fg3_pct:.0%}",
                    f"{_last(best.name)}'s three-point shooting after halftime ({best.sample.split(',')[0]}, "
                    f"{best.fg3a:.0f} threes)"
                    + (f"; {_names([f'{_last(c.name)} {c.fg3_pct:.0%}' for c in others])}" if others else "")
                    + f". The Clippers shoot {sd.team_fg3_h2:.0%} now.", "good", "returning",
                    ("pair", sd.team_fg3_h2, best.fg3_pct, "LAC now", _last(best.name)[:10])), True))
    if gl is not None:
        status = BEYOND if gl.worse else TOO_EARLY if gl.too_early else NO_SIGN
        flip = gl.prior_opp_oreb_h2 + max(GLASS_WORSE, gl.swing)
        tile = None
        if gl.worse or gl.too_early:
            tile = Verdict("Opponents rebound more after halftime" if gl.worse else "Rebounding: too early to tell",
                           f"{gl.opp_oreb_h2:.0%}", f"of their own misses the other team rebounds after halftime, "
                           f"against {gl.prior_opp_oreb_h2:.0%} last season"
                           + (f": inside the normal swing (±{100 * gl.swing:.0f})." if gl.too_early else "."),
                           "bad" if gl.worse else "info", "defense",
                           ("pair", gl.prior_opp_oreb_h2, gl.opp_oreb_h2, "last year", "now"))
        best_now = (float(rot.loc[rot["h2_mpg"] * rot["gp"] >= 40, "h2_reb36"].max()) if rot is not None and len(rot)
                    else float("inf"))
        helpers = [c for c in cands if "rebounding" in c.helps and c.reb36 > best_now] if gl.worse else []
        out.append(Call(
            "Misses opponents rebound after halftime",
            f"{gl.opp_oreb_h2:.1%} (last season {gl.prior_opp_oreb_h2:.1%})",
            f"it falls back under {flip:.1%}" if gl.worse else f"it passes {flip:.1%}", status,
            f"<b>Rebounding after halftime: {status.lower()}.</b> Opponents get back {gl.opp_oreb_h2:.0%} of their "
            f"misses, against {gl.prior_opp_oreb_h2:.0%} last season; it counts as worse past {flip:.1%}."
            + (f" Returning rebounders above the best now ({best_now:.1f} per 36): "
               f"{_names([f'{c.name} ({c.reb36:.1f})' for c in helpers])}." if helpers else ""), tile,
            False if gl.worse else None))
    if defense is not None and rot is not None and len(defense.table):
        q4 = rot.set_index("player_id")["q4_mpg"]
        q4r = rot.set_index("player_id")["q4_rank"]
        small = defense.table[defense.table["gives_up_size"]].copy()
        if len(small):
            r = small.assign(q4=small["player_id"].map(q4).fillna(0)).sort_values("q4", ascending=False).iloc[0]
            who, rank_ = _last(r["player_name"]), int(q4r.get(r["player_id"], 99))
            role = (" and plays the most fourth-quarter minutes" if rank_ == 1 else
                    " and is one of the three who play the most fourth-quarter minutes" if rank_ <= 3 else "")
            status = BEYOND if r["attacked"] else NO_SIGN
            out.append(Call(
                f"Opponents shooting on {who}", f"{r['fg_pct']:.0%} (team {defense.team_fg:.0%})",
                ("the gap goes back inside the swing" if r["attacked"] else
                 f"opponents shoot {ATTACKED_FG:.0%}+ better on him than on the team, beyond the swing"), status,
                f"<b>{r['player_name']} gives up size{' as a rookie' if r['rookie'] else ''}{role}.</b> At "
                f"{r['own_wt']:.0f} lb he guards players who average {r['opp_wt']:.0f} lb; opponents shoot "
                f"{r['fg_pct']:.0%} against him (team {defense.team_fg:.0%}), "
                + ("beyond the normal swing." if r["attacked"] else "inside the normal swing."),
                Verdict(f"{who} gives up size" if r["attacked"] else
                        f"{who}: gives up {r['opp_wt'] - r['own_wt']:.0f} lb, no sign it costs points",
                        f"{r['own_wt']:.0f} vs {r['opp_wt']:.0f} lb",
                        f"{who}'s weight vs the average weight of the players {who} guards. They shoot "
                        f"{r['fg_pct']:.0%} against {who} (team {defense.team_fg:.0%}).",
                        "warn" if r["attacked"] else "info", "defense",
                        ("pair", r["own_wt"], r["opp_wt"], who[:10], "guards")),
                False if r["attacked"] else None))
    if rot is not None and len(rot):
        note = tested_note(rot)
        for flag, word, tone in (("earned", "better", "good"), ("struggling", "worse", "bad")):
            g = rot[rot[flag]].sort_values("h2_on_off", ascending=word == "worse")
            if not len(g):
                continue
            names = _names([_last(x) for x in g["player_name"]])
            for r in g.itertuples():
                out.append(Call(
                    f"Team with {_last(r.player_name)} on vs off (per 100)", _m(r.h2_on_off),
                    f"it goes back inside ±{max(EARNED_ON_OFF, r.h2_swing):.0f}", BEYOND,
                    f"<b>Team {word} with {r.player_name} on after halftime.</b> {_m(r.h2_on_off)} per 100 with him on "
                    f"vs off, in {r.h2_min_on:.0f} second-half minutes ({r.h2_mpg:.0f} a game after halftime, "
                    f"{r.mpg:.0f} in all); beyond his normal swing (±{max(EARNED_ON_OFF, r.h2_swing):.0f}). {note}",
                    better=word == "better"))
            out[-len(g)].verdict = Verdict(
                f"Team {word} with {names} on", _m(g["h2_on_off"].iloc[0]),
                f"Points per 100 trips with {_last(g['player_name'].iloc[0])} on after halftime than off"
                + "".join(f"; {_last(x)} {_m(v)}" for x, v in zip(g["player_name"].iloc[1:], g["h2_on_off"].iloc[1:]))
                + f". Beyond the normal swing. {note}", tone, "minutes",
                ("diverge", tuple(g["h2_on_off"]), tuple(_last(x)[:10] for x in g["player_name"]),
                 tuple(True for _ in range(len(g)))))
    # calls with no tile: the shooting gap, the collapse itself, and the focus player's share of it
    gap = sd.team_h2 - sd.league_h2
    sw = sd.gap_swing
    status = NO_GAP if not (sw == sw) or abs(gap) < sw else BEYOND
    out.append(Call(
        "Second-half shooting vs the league", f"{sd.team_h2:.1%} vs {sd.league_h2:.1%}",
        (f"the gap grows beyond ±{100 * sw:.1f} points" if status == NO_GAP else
         f"the gap goes back inside ±{100 * sw:.1f} points") if sw == sw else "the gap beyond the normal swing", status,
        f"<b>Second-half shooting vs the league: {status.lower()}.</b> {sd.team_h2:.1%} against {sd.league_h2:.1%}"
        + (f", inside the normal swing (±{100 * sw:.1f} points)." if status == NO_GAP else ".")
        + f" Before halftime it was {sd.team_h1:.1%}.", better=(gap > 0) if status == BEYOND else None))
    if k1 is not None:
        mid, half = (k1["boot_lo"] + k1["boot_hi"]) / 2, (k1["boot_hi"] - k1["boot_lo"]) / (2 * 1.645) * SWING_Z
        lo, hi = mid - half, mid + half
        sure = lo > 0 or hi < 0
        out.append(Call(
            "The second-half change in net rating (per 100)", f"{_m(k1['net_change'], 1)} ({_m(lo, 1)} to {_m(hi, 1)})",
            "the range comes back to include zero" if sure else "the range stops including zero",
            BEYOND if sure else TOO_EARLY,
            f"<b>The second-half change: {'beyond the swing' if sure else 'too early'}.</b> Their net rating changes "
            f"by {_m(k1['net_change'], 1)} per 100 after halftime; the normal swing runs {_m(lo, 1)} to {_m(hi, 1)}, "
            + ("which excludes zero." if sure else "which includes zero, so it could still be chance."),
            better=(lo > 0) if sure else None))
    if k3 is not None:
        from courtside.analysis.hypotheses import DRIVES
        main = k3["share_of_swing"] >= DRIVES
        out.append(Call(
            f"{last}'s share of the second-half change", f"{k3['share_of_swing']:.0%}",
            f"it falls under {DRIVES:.0%}" if main else f"it reaches {DRIVES:.0%} of the change",
            BEYOND if main else NO_SIGN,
            f"<b>{last}'s extra turnovers are {k3['share_of_swing']:.0%} of the second-half change</b> "
            + ("(the main cause at this site's 40% bar)." if main else f"(under the {DRIVES:.0%} bar for a main cause)."),
            better=False if main else None))
    return out


def closing_line(cs: list[Call]) -> str:
    """The page's last line, from the calls: how many clear the swing, and whether the collapse itself does."""
    n = len(cs)
    k = sum(c.status == BEYOND for c in cs)
    collapse = next((c for c in cs if c.watch.startswith("The second-half change")), None)
    tail = ("" if collapse is None else " The second-half change itself " +
            ("is beyond the swing too." if collapse.status == BEYOND else "is not, yet."))
    return f"Of {n} calls, {k} {'is' if k == 1 else 'are'} beyond the normal swing today.{tail}"


def summary_lines(sf: StartingFive | None, bl: BallLoad | None, cands: list[Candidate], sd: ShootingDrop,
                  focus: str, rot: pd.DataFrame | None = None, defense: Defense | None = None,
                  gl: Glass | None = None, pr: Pressure | None = None) -> list[str]:
    """The text version: one sentence per call, from the same list the tiles and the watch table use."""
    return [c.sentence for c in calls(sf, bl, cands, sd, focus, rot, defense, gl, pr)]


def verdicts(sf: StartingFive | None, bl: BallLoad | None, cands: list[Candidate], sd: ShootingDrop, focus: str,
             rot: pd.DataFrame | None = None, defense: Defense | None = None, gl: Glass | None = None,
             pr: Pressure | None = None, n_games: int = 1) -> list[Verdict]:
    """The tiles: the calls that have one, in order."""
    return [c.verdict for c in calls(sf, bl, cands, sd, focus, rot, defense, gl, pr, n_games) if c.verdict]
