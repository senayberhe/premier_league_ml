"""Estimate what an attacker from another big European league would produce in England.

The data is Understat's player-match record for five leagues since 2017-18, as archived by
xgtables.io. The measure is xG + xA per 90 minutes. It has no tackles or interceptions, so this
covers strikers, wingers and attacking midfielders only.

Two different things make a new signing's numbers fall, and they are estimated separately:
1. Regression to the mean: a player's best season is partly luck, wherever he plays next.
   Learned from the many players who stayed in their league.
2. The move itself: whatever extra drop is left for players who came to England.
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd

import match_analysis as ma
import performance_enrichment as pe
import recruitment as rc

URL = "https://www.xgtables.io/history/{league}/{season}/{name}.csv"
ENGLAND = "epl"
LEAGUES = {"epl": "Premier League", "la-liga": "La Liga", "serie-a": "Serie A",
           "bundesliga": "Bundesliga", "ligue-1": "Ligue 1"}
ROLES = {"FW": "Striker", "AMC": "Attacking mid", "FWL": "Winger", "FWR": "Winger",
         "AML": "Winger", "AMR": "Winger", "ML": "Winger", "MR": "Winger"}
# Clubs that rarely sell a player United would want. A judgement, like rc.BIG_SIX.
ELITE_ABROAD = ("Barcelona", "Real Madrid", "Bayern Munich", "Paris Saint Germain")

MIN_MINUTES = 450       # in both seasons, for a pair of seasons to be used
MOVE_PRIOR = 20         # a league's own effect is pulled to the average move as if by 20 players


def _read(league: str, season: int, name: str) -> pd.DataFrame:
    if league == ENGLAND:
        return pe._archive(season, name)
    return ma._read_cached(URL.format(league=league, season=season, name=name),
                           rc.CACHE / "leagues" / f"{league}_{season}_{name}.csv", False,
                           encoding="utf-8")


def load_appearances(seasons=pe.XG_SEASONS) -> pd.DataFrame:
    """Every player-match row in the five leagues. The first call downloads about 60 MB."""
    return pd.concat([_read(league, season, "appearances").assign(league=league)
                      for league in LEAGUES for season in seasons], ignore_index=True)


def last_clubs(season: int) -> pd.Series:
    """The club each player last appeared for in `season`, by (league, player_id)."""
    parts = []
    for league in LEAGUES:
        fixtures = _read(league, season, "fixtures")[["fixture_id", "date", "home", "away"]]
        rows = _read(league, season, "appearances").merge(fixtures, on="fixture_id",
                                                          validate="many_to_one")
        rows["club"] = np.where(rows.side == "h", rows.home, rows.away)
        parts.append(rows.assign(league=league))
    return (pd.concat(parts).sort_values("date").groupby(["league", "player_id"]).club.last())


def player_seasons(appearances: pd.DataFrame) -> pd.DataFrame:
    """One row per attacker, league and season: minutes, xG+xA per 90, and `form`, the number
    predictions start from.

    Form counts the season before (in the same league) at half weight and pulls small samples
    towards the average of the player's role in that league and season.
    """
    keys = ["league", "player_id", "season"]
    started = appearances[appearances.position != "Sub"]
    role = (started.groupby(keys + ["position"]).minutes.sum().sort_values().reset_index()
            .groupby(keys).position.last().map(ROLES))
    table = appearances.groupby(keys).agg(player=("player", "last"), minutes=("minutes", "sum"),
                                          xg=("xg", "sum"), xa=("xa", "sum"))
    table["output"] = table.xg + table.xa
    table["role"] = role
    table = table.reset_index()
    table["player"] = table.player.map(html.unescape)
    before = table[keys + ["minutes", "output"]].assign(season=table.season + 1)
    table = table.merge(before, on=keys, how="left", suffixes=("", "_before"))
    table = table[table.role.notna() & (table.minutes > 0)].reset_index(drop=True)
    table["rate"] = 90 * table.output / table.minutes
    w = rc.LAST_SEASON_WEIGHT
    minutes = table.minutes + w * table.minutes_before.fillna(0)
    output = table.output + w * table.output_before.fillna(0)
    group = table.groupby(["league", "season", "role"])
    average = 90 * group.output.transform("sum") / group.minutes.transform("sum")
    table["role_average"] = average
    table["form"] = ((90 * output + rc.PRIOR_MINUTES * average) / (minutes + rc.PRIOR_MINUTES))
    return table.drop(columns=["minutes_before", "output_before"])


def season_pairs(seasons: pd.DataFrame, min_minutes: float = MIN_MINUTES) -> pd.DataFrame:
    """Each attacker-season joined to the same player's next season, wherever he played it.
    A player with two leagues in the next season counts where he played most."""
    enough = seasons[seasons.minutes >= min_minutes]
    after = (enough.sort_values("minutes").drop_duplicates(["player_id", "season"], keep="last")
             .assign(season=lambda t: t.season - 1)
             [["player_id", "season", "league", "minutes", "rate"]])
    start = enough.sort_values("minutes").drop_duplicates(["player_id", "season"], keep="last")
    return start.merge(after, on=["player_id", "season"], suffixes=("", "_next"))


def fit_moves(pairs: pd.DataFrame) -> dict:
    """Learn next season's rate from form (players who stayed), then the extra change for
    players who moved to England from each league, pulled towards the average move."""
    stayed = pairs[pairs.league == pairs.league_next]
    slope, intercept = np.polyfit(stayed.form, stayed.rate_next, 1)
    moved = pairs[(pairs.league != ENGLAND) & (pairs.league_next == ENGLAND)]
    if moved.empty:
        raise ValueError("no moves to England to learn from")
    extra = moved.rate_next - (intercept + slope * moved.form)
    overall = extra.mean()
    by_league = extra.groupby(moved.league).agg(["sum", "size"]).reindex(
        [name for name in LEAGUES if name != ENGLAND], fill_value=0)
    effect = (by_league["sum"] + MOVE_PRIOR * overall) / (by_league["size"] + MOVE_PRIOR)
    return {"intercept": intercept, "slope": slope, "average_move": overall,
            "moves": by_league["size"].to_dict(), "effect": {**effect.to_dict(), ENGLAND: 0.0}}


def predict(model: dict, seasons: pd.DataFrame, league_effect: bool = True) -> pd.Series:
    """Expected xG+xA per 90 next season in the Premier League."""
    base = model["intercept"] + model["slope"] * seasons.form
    if league_effect:
        base = base + seasons.league.map(model["effect"])
    return base.clip(lower=0)


def backtest(pairs: pd.DataFrame, first: int = 2019) -> pd.DataFrame:
    """Predict every move to England using only seasons that had finished before it."""
    parts = []
    for season in range(first, int(pairs.season.max()) + 1):
        moves = pairs[(pairs.season == season) & (pairs.league != ENGLAND)
                      & (pairs.league_next == ENGLAND)]
        known = pairs[pairs.season < season]
        if moves.empty:
            continue
        model = fit_moves(known)
        parts.append(moves.assign(
            predicted=predict(model, moves), no_league_effect=predict(model, moves, False),
            average_mover=known.loc[(known.league != ENGLAND) & (known.league_next == ENGLAND),
                                    "rate_next"].mean()))
    return pd.concat(parts, ignore_index=True)


def backtest_summary(tested: pd.DataFrame) -> pd.DataFrame:
    """Average miss and ranking skill of each way of predicting a signing's first season."""
    methods = {"His numbers abroad, unchanged": tested.rate,
               "Same number for every signing": tested.average_mover,
               "Form only, no league effect": tested.no_league_effect,
               "Form and league effect": tested.predicted}
    return pd.DataFrame({name: {
        "average_miss": (guess - tested.rate_next).abs().mean(),
        "bias": (guess - tested.rate_next).mean(),
        "rank_correlation": (np.nan if guess.groupby(tested.season).nunique().max() == 1
                             else guess.corr(tested.rate_next, method="spearman"))}
        for name, guess in methods.items()}).T


def playing_time(seasons: pd.DataFrame, min_before: float = 900) -> pd.Series:
    """What happened to the minutes of regulars abroad who appeared in England the season after.
    Those with few minutes never reach fit_moves, so its predictions are for players who
    become useful squad members, not for every signing."""
    before = seasons[(seasons.league != ENGLAND) & (seasons.minutes >= min_before)]
    after = seasons[seasons.league == ENGLAND].assign(season=lambda t: t.season - 1)
    moves = before.merge(after[["player_id", "season", "minutes"]], on=["player_id", "season"],
                         suffixes=("", "_next"))
    return pd.Series({"moves": len(moves), "under_450": (moves.minutes_next < 450).mean(),
                      "over_1500": (moves.minutes_next >= 1500).mean()})


def add_profiles(players: pd.DataFrame, profiles: pd.DataFrame, values: pd.DataFrame,
                 injuries: pd.DataFrame, snapshot: str) -> pd.DataFrame:
    """Age, market value and recent injury days, looked up by Transfermarkt id (`tm_id`)."""
    date = pd.Timestamp(snapshot)
    out = players.copy()
    births = pd.to_datetime(profiles.set_index("player_id").date_of_birth, errors="coerce")
    out["age"] = (date - out.tm_id.map(births)).dt.days / 365.25
    known = values[pd.to_datetime(values.date_unix) <= date].sort_values("date_unix")
    out["value_eur_m"] = out.tm_id.map(known.groupby("player_id").value.last()) / 1e6
    out["days_injured_2y"] = rc.injury_days(out.tm_id, injuries, date)
    return out


def match_names(players: pd.DataFrame, profiles: pd.DataFrame, values: pd.DataFrame) -> pd.Series:
    """Transfermarkt id by name, because Understat has no birth dates. pe.resolve_players leaves
    out names it can't pin to one player."""
    return players.player.map(pe.player_key).map(pe.resolve_players(profiles, values)).astype("Int64")


def link_england(players: pd.DataFrame, last: pd.DataFrame, codes: pd.Series) -> pd.Series:
    """Fill missing tm_id for Premier League players through last season's FPL list, which has
    birth dates: same club, and every word of the Understat name in the FPL name. `codes` maps
    FPL codes to Transfermarkt ids (rc.match_profiles)."""
    known = last.assign(club=last.club.map(pe.club_name), words=[
        set(pe.player_key(f"{p.first_name} {p.second_name} {p.player}").split())
        for p in last.itertuples()])
    ids = players.tm_id.astype("Int64").copy()
    for p in players[players.tm_id.isna() & (players.league == ENGLAND)].itertuples():
        words = set(pe.player_key(p.player).split())
        same = known[(known.club == pe.club_name(p.club)) & known.words.map(words.issubset)]
        if words and len(same) == 1 and same.code.iloc[0] in codes.index:
            ids[p.Index] = codes[same.code.iloc[0]]
    return ids


def error_range(tested: pd.DataFrame, pairs: pd.DataFrame, model: dict,
                low: float = 0.1, high: float = 0.9) -> pd.DataFrame:
    """How far real seasons landed from the prediction, in the middle 80% of cases: from the
    backtest for players abroad, from players who stayed for the Premier League."""
    stayed = pairs[(pairs.league == ENGLAND) & (pairs.league_next == ENGLAND)]
    errors = {"abroad": tested.rate_next - tested.predicted,
              "england": stayed.rate_next - predict(model, stayed)}
    return pd.DataFrame({k: e.quantile([low, high]).to_numpy() for k, e in errors.items()},
                        index=["low", "high"]).T


def attacker_shortlist(players: pd.DataFrame, max_age: float = 27, max_value: float = 80,
                       min_minutes: float = 900, exclude=(*rc.BIG_SIX, *ELITE_ABROAD),
                       per_role: int = 6) -> pd.DataFrame:
    """The highest predicted attackers who pass realistic filters. `england_now` is a player's
    current Premier League club (missing if none): anyone who moved to England since last
    season is left out, and so is anyone who has left the league."""
    abroad = players.league != ENGLAND
    here = abroad & players.england_now.isna() | ~abroad & players.england_now.notna()
    ok = (here & (players.age <= max_age) & (players.value_eur_m <= max_value)
          & (players.minutes >= min_minutes) & ~players.club.isin(exclude)
          & ~players.england_now.isin([*exclude, rc.UNITED]))
    return (players[ok].sort_values("predicted", ascending=False).groupby("role").head(per_role)
            .sort_values(["role", "predicted"], ascending=[True, False]))
