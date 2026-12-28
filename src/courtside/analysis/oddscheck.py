"""How good are the odds? Two ways of grading the win chances against results.

**Saved odds** (the honest record): each refresh writes the odds for every upcoming Clippers game to
``odds_log.csv``. A row keeps changing until the game tips off (new results, a new injury report), then stays
as the last odds published before it. Those are graded once the game is played.

**Rebuilt odds** (a season to grade now): for each game already played, the same model is run again using only
results from before that day. The league's possession-based ratings exist only as season totals, so the rebuild
uses each team's average score margin, the same idea per game instead of per 100 possessions, blended with last
season the same way. It has no injury report. So it is close to what the site would have said, not a copy.

Each is compared with the plainest guess there is: picking the Clippers to lose (or win) every game, whichever
the season's results favor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from courtside.analysis import availability as A
from courtside.analysis import preview as P

LOG_COLUMNS = ["game_id", "tipoff_utc", "opponent", "home", "chance", "margin", "injury_edge", "logged_at"]
BUCKETS = [(0.0, 0.35, "Under 35%"), (0.35, 0.5, "35-50%"), (0.5, 0.65, "50-65%"), (0.65, 1.01, "65% and up")]


def upcoming(schedule: pd.DataFrame, league_periods: pd.DataFrame, player_season: pd.DataFrame,
             injuries: pd.DataFrame, season: str, prev: str, team_id: int,
             shooting: float | None = None) -> tuple[pd.DataFrame, list, pd.DataFrame]:
    """The games left, the odds for each (with the injury report), and the team table they come from."""
    if schedule.empty or league_periods.empty:
        return pd.DataFrame(), [], pd.DataFrame()
    teams = P.blended(P.team_table(league_periods, season), P.team_table(league_periods, prev))
    up = schedule[((schedule["home_id"] == team_id) | (schedule["away_id"] == team_id))
                  & (schedule["status"] < 3)].sort_values("tipoff_utc").reset_index(drop=True)
    values = A.player_values(player_season, league_periods, season, prev)
    names = teams.set_index("team_id")["team_name"]
    previews = []
    for _, g in up.iterrows():
        opp_tid = int(g["away_id"] if int(g["home_id"]) == team_id else g["home_id"])
        day = g["tipoff_utc"].tz_convert("America/New_York").normalize().tz_localize(None)
        matchup = f"{g['away']}@{g['home']}"
        team_out = A.missing(injuries, values, day, matchup, names.get(team_id, ""))
        opp_out = A.missing(injuries, values, day, matchup, names.get(opp_tid, ""))
        pv = P.preview(g, teams, team_id, shooting, injury_edge=A.edge(team_out, opp_out))
        pv.injury_report, pv.team_out, pv.opp_out = A.has_report(injuries, day, matchup), team_out, opp_out
        previews.append(pv)
    return up, previews, teams


def update_log(log: pd.DataFrame, up: pd.DataFrame, previews: list, now: pd.Timestamp) -> pd.DataFrame:
    """The log with this refresh's odds for every game not yet played. A row changes only when its odds do
    (so the file, and the site's history, don't churn on quiet days); played games are never touched."""
    log = log.copy() if len(log) else pd.DataFrame(columns=LOG_COLUMNS)
    rows = {r["game_id"]: r for r in log.to_dict("records")}
    for (_, g), pv in zip(up.iterrows(), previews):
        gid = str(g["game_id"])
        new = {"game_id": gid, "tipoff_utc": g["tipoff_utc"], "opponent": pv.opponent, "home": bool(pv.home),
               "chance": round(float(pv.chance), 4), "margin": round(float(pv.margin), 2),
               "injury_edge": round(float(pv.injury_edge), 2), "logged_at": now}
        old = rows.get(gid)
        if old is None or abs(float(old["chance"]) - new["chance"]) >= 0.0005:
            rows[gid] = new
    out = pd.DataFrame(list(rows.values()), columns=LOG_COLUMNS)
    return out.sort_values("tipoff_utc").reset_index(drop=True)


def read_log(path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    log = pd.read_csv(path, dtype={"game_id": str})
    for c in ("tipoff_utc", "logged_at"):
        log[c] = pd.to_datetime(log[c], utc=True)
    return log


def saved(log: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Saved odds for games that have been played, with the result: game_id, date, opp, home, chance, won."""
    if log.empty:
        return pd.DataFrame(columns=["game_id", "date", "opp", "home", "chance", "won"])
    g = games.assign(game_id=games["game_id"].astype(str)).set_index("game_id")
    done = log[log["game_id"].astype(str).isin(g.index)]
    return pd.DataFrame({"game_id": done["game_id"].astype(str), "date": pd.to_datetime(
        g.loc[done["game_id"].astype(str), "game_date"].to_numpy()), "opp": done["opponent"], "home": done["home"],
        "chance": done["chance"].astype(float),
        "won": (g.loc[done["game_id"].astype(str), "result"] == "W").to_numpy()}).reset_index(drop=True)


def rebuild(schedule: pd.DataFrame, league_periods: pd.DataFrame, season: str, prev: str,
            team_id: int) -> pd.DataFrame:
    """The odds for each played regular-season game, from results before it (see the module notes)."""
    s = schedule[(schedule["season"] == season) & schedule["game_id"].astype(str).str.startswith("002")
                 & (schedule["status"] == 3)].sort_values("tipoff_utc")
    if s.empty:
        return pd.DataFrame(columns=["game_id", "date", "opp", "home", "chance", "margin", "won"])
    has_prev = len(league_periods) and (league_periods["season"] == prev).any()
    last = P.team_table(league_periods, prev).set_index("team_id") if has_prev else None
    # last season's strength in points a game: net per 100 possessions at that team's pace
    prior = last["net"] * last["pace"] / 100 if last is not None else pd.Series(dtype=float)
    rows = []
    day = s["tipoff_utc"].dt.tz_convert("America/New_York").dt.date  # the NBA's game day
    long = pd.concat([pd.DataFrame({"team_id": s["home_id"], "day": day, "pm": s["home_score"] - s["away_score"]}),
                      pd.DataFrame({"team_id": s["away_id"], "day": day, "pm": s["away_score"] - s["home_score"]})])
    mine = s[(s["home_id"] == team_id) | (s["away_id"] == team_id)]
    for g in mine.itertuples():
        before = long[long["day"] < g.tipoff_utc.tz_convert("America/New_York").date()]  # earlier game days only

        def strength(tid: int) -> float:
            b = before[before["team_id"] == tid]["pm"]
            p = float(prior.get(tid, 0.0))
            return (b.sum() + P.PRIOR_GAMES * p) / (len(b) + P.PRIOR_GAMES)

        home = int(g.home_id) == team_id
        opp = int(g.away_id if home else g.home_id)
        edge = 0.0 if bool(getattr(g, "neutral", False)) else (P.HOME_POINTS if home else -P.HOME_POINTS)
        margin = strength(team_id) - strength(opp) + edge
        won = (g.home_score > g.away_score) == home
        rows.append({"game_id": str(g.game_id), "date": g.tipoff_utc.tz_convert("America/Los_Angeles").tz_localize(None).normalize(),
                     "opp": g.away if home else g.home, "home": home, "chance": P.win_chance(margin),
                     "margin": margin, "won": bool(won)})
    return pd.DataFrame(rows)


@dataclass
class Grade:
    games: int
    right: int  # the side the odds favored won (a 50-50 call counts as a miss)
    baseline_right: int  # always picking whichever result was more common this season
    baseline_side: str  # "lose" or "win"
    brier: float  # mean squared error of the chances; a coin flip scores 0.25
    calibration: pd.DataFrame  # bucket, games, predicted (average chance), actual (win share)


def grade(df: pd.DataFrame) -> Grade | None:
    if df.empty:
        return None
    chance, won = df["chance"].astype(float).to_numpy(), df["won"].astype(bool).to_numpy()
    right = int((((chance > 0.5) & won) | ((chance < 0.5) & ~won)).sum())
    wins = int(won.sum())
    side = "win" if wins * 2 > len(won) else "lose"
    rows = []
    for lo, hi, label in BUCKETS:
        m = (chance >= lo) & (chance < hi)
        if m.any():
            rows.append({"bucket": label, "games": int(m.sum()), "predicted": float(chance[m].mean()),
                         "actual": float(won[m].mean())})
    return Grade(len(won), right, max(wins, len(won) - wins), side, float(np.mean((chance - won) ** 2)),
                 pd.DataFrame(rows))
