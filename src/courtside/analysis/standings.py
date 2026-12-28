"""Conference standings and the Clippers' running record, worked out from the league schedule's final scores.

Only regular-season games count (game ids starting 002): preseason (001) and the NBA Cup final (006) don't, as
in the NBA's own standings. Ties are ordered by win percentage, then wins; the NBA's tiebreak rules (head to
head, division, conference record) are not applied, and the page says so.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from courtside.analysis.hypotheses import ordinal

# the Western Conference, by NBA team id (the rest of the league is the East)
WEST = {
    1610612742,  # Dallas Mavericks
    1610612743,  # Denver Nuggets
    1610612744,  # Golden State Warriors
    1610612745,  # Houston Rockets
    1610612746,  # LA Clippers
    1610612747,  # Los Angeles Lakers
    1610612763,  # Memphis Grizzlies
    1610612750,  # Minnesota Timberwolves
    1610612740,  # New Orleans Pelicans
    1610612760,  # Oklahoma City Thunder
    1610612756,  # Phoenix Suns
    1610612757,  # Portland Trail Blazers
    1610612758,  # Sacramento Kings
    1610612759,  # San Antonio Spurs
    1610612762,  # Utah Jazz
}
PLAYOFF_SPOTS = 6  # 1-6 go straight to the playoffs
PLAY_IN_LAST = 10  # 7-10 play in for the last two spots
FORM_GAMES = 10


def results(schedule: pd.DataFrame, season: str) -> pd.DataFrame:
    """One row per team per finished regular-season game: team_id, team, date, won, opp_id, opp, pts, opp_pts."""
    s = schedule[(schedule["season"] == season) & schedule["game_id"].astype(str).str.startswith("002")
                 & (schedule["status"] == 3)]
    if s.empty:
        return pd.DataFrame(columns=["team_id", "team", "date", "won", "opp_id", "opp", "pts", "opp_pts"])
    home = pd.DataFrame({"team_id": s["home_id"], "team": s["home"], "date": s["tipoff_utc"], "opp_id": s["away_id"],
                         "opp": s["away"], "pts": s["home_score"], "opp_pts": s["away_score"]})
    away = pd.DataFrame({"team_id": s["away_id"], "team": s["away"], "date": s["tipoff_utc"], "opp_id": s["home_id"],
                         "opp": s["home"], "pts": s["away_score"], "opp_pts": s["home_score"]})
    out = pd.concat([home, away], ignore_index=True)
    out["won"] = out["pts"] > out["opp_pts"]
    return out.sort_values(["team_id", "date"]).reset_index(drop=True)


def streak(won: pd.Series) -> str:
    """The current run, oldest to newest results: 'W3', 'L5' ('' with no games)."""
    if won.empty:
        return ""
    last, n = bool(won.iloc[-1]), 0
    for w in reversed(won.tolist()):
        if bool(w) != last:
            break
        n += 1
    return f"{'W' if last else 'L'}{n}"


def games_back(w: int, l: int, ref_w: int, ref_l: int) -> float:
    """Games behind a team at ref_w-ref_l (negative when ahead)."""
    return ((ref_w - w) + (l - ref_l)) / 2


def table(schedule: pd.DataFrame, season: str, west: bool = True) -> pd.DataFrame:
    """A conference's standings: rank, team_id, team, w, l, pct, gb, last10, streak, ordered best first."""
    r = results(schedule, season)
    conf = r[r["team_id"].isin(WEST) == west]
    teams = (schedule.loc[schedule["season"] == season, ["home_id", "home"]].set_axis(["team_id", "team"], axis=1)
             .drop_duplicates("team_id"))
    teams = teams[teams["team_id"].isin(WEST) == west]
    rows = []
    for tid, team in zip(teams["team_id"], teams["team"]):
        g = conf[conf["team_id"] == tid]
        w, l_ = int(g["won"].sum()), int((~g["won"]).sum())
        last = g.tail(FORM_GAMES)["won"]
        rows.append({"team_id": int(tid), "team": team, "w": w, "l": l_, "pct": w / (w + l_) if w + l_ else 0.0,
                     "last10": f"{int(last.sum())}-{int((~last).sum())}", "streak": streak(g["won"])})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t = t.sort_values(["pct", "w"], ascending=False).reset_index(drop=True)
    t.insert(0, "rank", range(1, len(t) + 1))
    t["gb"] = [games_back(w, l_, int(t["w"].iloc[0]), int(t["l"].iloc[0])) for w, l_ in zip(t["w"], t["l"])]
    return t


def place_line(t: pd.DataFrame, team_id: int, name: str = "The Clippers") -> str:
    """Where a team sits, in words, from the table: its place and the distance to the line it's chasing."""
    if t.empty or team_id not in set(t["team_id"]):
        return ""
    row = t[t["team_id"] == team_id].iloc[0]
    rank = int(row["rank"])

    def gap(to_rank: int) -> float:
        ref = t.iloc[min(to_rank, len(t)) - 1]
        return games_back(int(row["w"]), int(row["l"]), int(ref["w"]), int(ref["l"]))

    def games(v: float) -> str:
        v = abs(v)
        return f"{v:g} game{'' if v == 1 else 's'}"

    place = f"{name} are {ordinal(rank)} in the West at {int(row['w'])}-{int(row['l'])}"
    if rank <= PLAYOFF_SPOTS:
        return f"{place}, in a playoff spot."
    if rank <= PLAY_IN_LAST:
        back = gap(PLAYOFF_SPOTS)
        return (f"{place}, in the play-in"
                + (f", {games(back)} behind 6th (the last guaranteed playoff spot)." if back > 0 else "."))
    back = gap(PLAY_IN_LAST)
    return (f"{place}, {games(back)} behind 10th (the last play-in spot)." if back > 0
            else f"{place}, level with 10th (the last play-in spot) but behind on the order used here.")


SEASON_GAMES = 82


def remaining(schedule: pd.DataFrame, season: str, team_id: int) -> pd.DataFrame:
    """A team's regular-season games still to play, soonest first: date, opp_id, opp, home."""
    s = schedule[(schedule["season"] == season) & schedule["game_id"].astype(str).str.startswith("002")
                 & (schedule["status"] != 3) & ((schedule["home_id"] == team_id) | (schedule["away_id"] == team_id))]
    s = s.sort_values("tipoff_utc")
    home = s["home_id"] == team_id
    return pd.DataFrame({"date": s["tipoff_utc"], "opp_id": s["away_id"].where(home, s["home_id"]).astype(int),
                         "opp": s["away"].where(home, s["home"]), "home": home}).reset_index(drop=True)


def chase(t: pd.DataFrame, team_id: int) -> int | None:
    """The place a team is chasing: 10th from outside the play-in, 6th from inside it, None in the top 6."""
    if team_id not in set(t["team_id"]):
        return None
    rank = int(t.loc[t["team_id"] == team_id, "rank"].iloc[0])
    return PLAY_IN_LAST if rank > PLAY_IN_LAST else PLAYOFF_SPOTS if rank > PLAYOFF_SPOTS else None


def pace_need(w: int, l: int, pct: float, games: int = SEASON_GAMES) -> tuple[int, int]:
    """Wins and losses still needed to finish at ``pct`` over the season (wins rounded up); the wins can be more
    than the games left, which means it's out of reach at that pace."""
    left = games - w - l
    need_w = max(0, -(-round(pct * games * 1000) // 1000) - w)  # ceil without float fuzz
    return need_w, max(0, left - need_w)


@dataclass
class Run:
    won: bool
    length: int
    start: pd.Timestamp
    end: pd.Timestamp
    first_game: int  # 1-based game numbers
    last_game: int


def record_path(games: pd.DataFrame, season: str) -> pd.DataFrame:
    """The team's season game by game: game number, date, opponent, result, score, and games over .500 after it."""
    g = games[games["season"] == season].sort_values("game_date").reset_index(drop=True)
    won = g["result"] == "W"
    return pd.DataFrame({"n": range(1, len(g) + 1), "date": pd.to_datetime(g["game_date"]),
                         "opp": g["opponent_abbreviation"], "home": g["is_home"].astype(bool), "won": won,
                         "pts": g["team_pts"], "opp_pts": g["opp_pts"],
                         "w": won.cumsum(), "l": (~won).cumsum(), "over": won.cumsum() - (~won).cumsum()})


def longest_runs(path: pd.DataFrame) -> dict[bool, Run | None]:
    """The longest winning run and the longest losing run (the latest one when two are as long)."""
    best: dict[bool, Run | None] = {True: None, False: None}
    i = 0
    rows = path.reset_index(drop=True)
    while i < len(rows):
        j = i
        while j + 1 < len(rows) and bool(rows["won"].iloc[j + 1]) == bool(rows["won"].iloc[i]):
            j += 1
        won = bool(rows["won"].iloc[i])
        run = Run(won, j - i + 1, rows["date"].iloc[i], rows["date"].iloc[j], int(rows["n"].iloc[i]),
                  int(rows["n"].iloc[j]))
        if best[won] is None or run.length >= best[won].length:
            best[won] = run
        i = j + 1
    return best
