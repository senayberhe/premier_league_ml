"""Rank Premier League players United could scout, position by position.

Player statistics come from the official Fantasy Premier League (FPL) feed: this season live,
2025-26 from the vaastav/Fantasy-Premier-League archive. 2025-26 is the first season with
tackles, clearances, blocks, interceptions and recoveries. Position, market value and injury
history come from the Transfermarkt files performance_enrichment already downloads.

The score says how a player's numbers compare with others in his position. It is a way to
decide whom to watch, not a measure of who the best player is.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import match_analysis as ma
import performance_enrichment as pe

CACHE = ma.CACHE_DIR / "recruitment"
LIVE_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
ARCHIVE_URL = ("https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/"
               "2025-26/{name}.csv")
UNITED = "Man Utd"  # FPL's spelling
BIG_SIX = ("Arsenal", "Chelsea", "Liverpool", "Man City", "Man Utd", "Spurs")

POSITIONS = {
    "Defender - Centre-Back": "Centre-back", "Defender - Sweeper": "Centre-back",
    "Defender - Left-Back": "Full-back", "Defender - Right-Back": "Full-back",
    "Midfield - Defensive Midfield": "Defensive mid",
    "Midfield - Central Midfield": "Central mid",
    "Midfield - Attacking Midfield": "Attacking mid", "Attack - Second Striker": "Attacking mid",
    "Midfield - Left Midfield": "Winger", "Midfield - Right Midfield": "Winger",
    "Attack - Left Winger": "Winger", "Attack - Right Winger": "Winger",
    "Attack - Centre-Forward": "Striker",
}

# What each position is judged on. The weights are football judgement, not fitted to data:
# change them to describe the kind of player you want. Each row adds up to 1.
WEIGHTS = pd.DataFrame({
    #                 xg    xa    tackles  cbi   recoveries
    "Centre-back":   [0.05, 0.05, 0.30,    0.35, 0.25],
    "Full-back":     [0.05, 0.30, 0.30,    0.15, 0.20],
    "Defensive mid": [0.05, 0.10, 0.35,    0.20, 0.30],
    "Central mid":   [0.15, 0.30, 0.20,    0.10, 0.25],
    "Attacking mid": [0.40, 0.50, 0.00,    0.00, 0.10],
    "Winger":        [0.50, 0.40, 0.00,    0.00, 0.10],
    "Striker":       [0.80, 0.20, 0.00,    0.00, 0.00],
}, index=["xg", "xa", "tackles", "cbi", "recoveries"]).T

ATTACKING = ["xg", "xa"]                       # per 90 minutes
DEFENSIVE = ["tackles", "cbi", "recoveries"]   # share of the club's total while on the pitch
PRIOR_MINUTES = 900       # how strongly small samples are pulled to the position's average
LAST_SEASON_WEIGHT = 0.5  # a minute last season counts half as much as one this season

FPL_COLUMNS = {
    "code": "code", "first_name": "first_name", "second_name": "second_name",
    "web_name": "player", "birth_date": "birth_date", "team_join_date": "joined",
    "status": "status", "news": "news", "minutes": "minutes", "goals_scored": "goals",
    "assists": "assists", "expected_goals": "xg", "expected_assists": "xa",
    "tackles": "tackles", "clearances_blocks_interceptions": "cbi", "recoveries": "recoveries",
}


def tidy_fpl(players: pd.DataFrame, teams: dict[int, str]) -> pd.DataFrame:
    """The columns used here, with plain names and the club's name instead of its id."""
    missing = set(FPL_COLUMNS) | {"team"}
    missing -= set(players.columns)
    if missing:
        raise ValueError(f"FPL data is missing columns: {', '.join(sorted(missing))}")
    tidy = players[list(FPL_COLUMNS)].rename(columns=FPL_COLUMNS)
    tidy["club"] = players["team"].map(teams)
    if tidy.club.isna().any():
        raise ValueError("FPL data has players whose club is unknown")
    if tidy.code.duplicated().any():
        raise ValueError("FPL data lists a player twice")
    numbers = ["minutes", "goals", "assists", *ATTACKING, *DEFENSIVE]
    tidy[numbers] = tidy[numbers].astype(float)
    return tidy


def load_fpl(snapshot: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(last season, this season) per player. This season's feed only ever shows today, so it
    is saved under `snapshot`; an older date that was never saved cannot be rebuilt."""
    path = CACHE / f"fpl_{snapshot}.json"
    if not path.exists():
        today = f"{pd.Timestamp.today():%Y-%m-%d}"
        if snapshot != today:
            raise FileNotFoundError(f"No saved FPL data for {snapshot}. The feed only shows "
                                    f"today's totals: set SNAPSHOT to {today}.")
        raw = ma._download(LIVE_URL)
        json.loads(raw)["elements"]  # never save an error page
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    live = json.loads(path.read_text())
    current = tidy_fpl(pd.DataFrame(live["elements"]), {t["id"]: t["name"] for t in live["teams"]})
    archive = {name: ma._read_cached(ARCHIVE_URL.format(name=name),
                                     CACHE / f"fpl_2025-26_{name}.csv", False, encoding="utf-8")
               for name in ("players_raw", "teams")}
    last = tidy_fpl(archive["players_raw"], archive["teams"].set_index("id").name.to_dict())
    return last, current


def match_profiles(players: pd.DataFrame, profiles: pd.DataFrame) -> pd.Series:
    """Transfermarkt player_id per FPL code: same birth date and the most name words in common.
    A player with no shared word, or a tie, is left out rather than guessed."""
    profiles = profiles[profiles.date_of_birth.notna()]
    by_birth = dict(tuple(profiles[["date_of_birth", "player_id", "player_name"]]
                          .groupby("date_of_birth")))
    found = {}
    for p in players.itertuples():
        words = set(pe.player_key(f"{p.first_name} {p.second_name} {p.player}").split())
        same_day = by_birth.get(p.birth_date)
        if same_day is None:
            continue
        shared = same_day.player_name.map(lambda n: len(words & set(pe.player_key(n).split())))
        if shared.max() > 0 and (shared == shared.max()).sum() == 1:
            found[p.code] = same_day.player_id[shared.idxmax()]
    return pd.Series(found, name="player_id", dtype="Int64")


def injury_days(player_ids: pd.Series, injuries: pd.DataFrame, date: pd.Timestamp) -> pd.Series:
    """Reported days injured in the two years before `date`: 0 when a known player has no
    record, missing when the player is unknown."""
    start = pd.to_datetime(injuries.from_date, errors="coerce")
    recent = (injuries[(start > date - pd.Timedelta(days=730)) & (start <= date)]
              .sort_values("days_missed").drop_duplicates(["player_id", "from_date"], keep="last"))
    days = player_ids.map(recent.groupby("player_id").days_missed.sum()).astype(float)
    return days.where(player_ids.isna(), days.fillna(0))


def add_background(players: pd.DataFrame, profiles: pd.DataFrame, values: pd.DataFrame,
                   injuries: pd.DataFrame, snapshot: str) -> pd.DataFrame:
    """Add position, age, latest market value (EUR m) and days injured in the last two years."""
    date = pd.Timestamp(snapshot)
    out = players.copy()
    out["player_id"] = out.code.map(match_profiles(players, profiles))
    out["position"] = out.player_id.map(profiles.set_index("player_id").position).map(POSITIONS)
    out["age"] = (date - pd.to_datetime(out.birth_date)).dt.days / 365.25
    values = values[pd.to_datetime(values.date_unix) <= date].sort_values("date_unix")
    out["value_eur_m"] = out.player_id.map(values.groupby("player_id").value.last()) / 1e6
    out["days_injured_2y"] = injury_days(out.player_id, injuries, date)
    return out


def season_rates(season: pd.DataFrame) -> pd.DataFrame:
    """Attacking numbers per 90 minutes, defensive ones as a share of the club's total per 90.

    A club that is always under pressure gives its defenders more to do. Dividing by the club's
    own total removes most of that, so a busy defence doesn't look like a good defender.
    """
    out = season[["code", "minutes"]].copy()
    ninety = season.minutes.where(season.minutes > 0) / 90
    club = season.groupby("club")
    club_ninety = club.minutes.transform("sum") / (90 * 11)
    for stat in ATTACKING:
        out[stat] = season[stat] / ninety
    for stat in DEFENSIVE:
        out[stat] = (season[stat] / ninety) / (club[stat].transform("sum") / club_ninety)
    return out.set_index("code")


def combine_seasons(last: pd.DataFrame | None, current: pd.DataFrame,
                    position: pd.Series) -> pd.DataFrame:
    """One rate per player and statistic: both seasons weighted by minutes, then pulled towards
    the position's average, more strongly for players with few minutes."""
    parts = [(season_rates(current), 1.0)]
    if last is not None:
        parts.append((season_rates(last), LAST_SEASON_WEIGHT))
    index = position.dropna().index
    weight = sum(rates.minutes.reindex(index).fillna(0) * w for rates, w in parts)
    out = pd.DataFrame({"evidence_minutes": weight})
    for stat in ATTACKING + DEFENSIVE:
        total = sum((rates[stat] * rates.minutes).reindex(index).fillna(0) * w
                    for rates, w in parts)
        groups = position.loc[index]
        average = groups.map(total.groupby(groups).sum() / weight.groupby(groups).sum())
        out[stat] = (total + PRIOR_MINUTES * average) / (weight + PRIOR_MINUTES)
    return out


def score_players(rates: pd.DataFrame, position: pd.Series, weights: pd.DataFrame = WEIGHTS,
                  min_minutes: float = 450) -> pd.Series:
    """0-100: the share of players in the same position with a lower weighted score. Players
    below min_minutes of evidence get no score and aren't part of the comparison."""
    if not np.allclose(weights.sum(axis=1), 1) or (weights < 0).any().any():
        raise ValueError("each position's weights must be non-negative and add up to 1")
    known = rates[rates.evidence_minutes >= min_minutes]
    groups = position.reindex(known.index)
    stats = list(weights.columns)
    by = known[stats].groupby(groups)
    z = (known[stats] - by.transform("mean")) / by.transform("std")
    raw = (z.fillna(0) * weights.reindex(groups).to_numpy()).sum(axis=1)
    rank = raw.groupby(groups).rank()
    size = raw.groupby(groups).transform("size")
    return (100 * (rank - 1) / (size - 1).clip(lower=1)).reindex(rates.index)


def compare_club(players: pd.DataFrame, clubs, club: str = UNITED) -> pd.DataFrame:
    """Average score by position, weighted by this season's minutes: one club against others."""
    known = players.dropna(subset=["score", "position"])
    known = known[known.minutes > 0]
    def average(frame):
        g = frame.assign(total=frame.score * frame.minutes).groupby("position")
        return g.total.sum() / g.minutes.sum()
    out = pd.DataFrame({"united": average(known[known.club == club]),
                        "others": average(known[known.club.isin(clubs)])})
    out["gap"] = out.united - out.others
    return out.reindex(WEIGHTS.index).rename_axis("position")


def squad_needs(players: pd.DataFrame, clubs, club: str = UNITED, target_depth: int = 2,
                min_minutes: float = 450, count_injured: bool = True) -> pd.DataFrame:
    """Rank positions by a transparent squad-gap heuristic, highest priority first.

    Depth: up to 50 points for having fewer than `target_depth` players with `min_minutes` this
    season. An injured or doubtful player also counts, because he will be back; use
    count_injured=False to plan for the next few weeks instead.
    Quality: up to 50 points for trailing `clubs` on the minutes-weighted score. The position
    furthest behind gets all 50, so these points rank United's gaps against each other and don't
    say how large they are: read `quality_gap` for that.
    This is a planning aid, not a fitted forecast.
    """
    if target_depth < 1 or min_minutes < 0:
        raise ValueError("target_depth must be positive and min_minutes non-negative")
    counted = players.minutes >= min_minutes
    if count_injured:
        counted |= players.status.isin(["i", "d"])
    depth = (players[(players.club == club) & counted].groupby("position").size()
             .reindex(WEIGHTS.index, fill_value=0))
    average = compare_club(players, [name for name in clubs if name != club], club)
    # A missing score is not evidence of a quality deficit; depth still contributes.
    quality_gap = (-average.gap).clip(lower=0).fillna(0)
    result = pd.DataFrame({
        "united_players": depth,
        "target_depth": target_depth,
        "united_score": average.united,
        "peer_score": average.others,
        "quality_gap": quality_gap,
        "depth_priority": 50 * (target_depth - depth).clip(lower=0) / target_depth,
        "quality_priority": 50 * quality_gap / (quality_gap.max() or 1),
    })
    result["priority"] = result.depth_priority + result.quality_priority
    return result.sort_values("priority", ascending=False).rename_axis("position")


def shortlist(players: pd.DataFrame, max_age: float = 27, max_value: float = 80,
              min_minutes_now: float = 450, exclude=BIG_SIX, settled_before: str = "2026-06-01",
              min_score: float = 60, per_position: int = 5) -> pd.DataFrame:
    """The best-scoring players who pass realistic filters. Clubs in `exclude` rarely sell to
    United, and a player who joined after `settled_before` is unlikely to move again soon.
    A position can come back short or empty: min_score stops weak players filling the gap."""
    ok = ((players.score >= min_score) & (players.age <= max_age) & (players.value_eur_m <= max_value)
          & (players.minutes >= min_minutes_now) & ~players.club.isin([*exclude, UNITED])
          & ~(pd.to_datetime(players.joined) >= pd.Timestamp(settled_before))
          & (players.status != "u"))
    picks = players[ok].sort_values("score", ascending=False).groupby("position").head(per_position)
    order = {name: i for i, name in enumerate(WEIGHTS.index)}
    return picks.sort_values(["position", "score"], ascending=[True, False],
                             key=lambda s: s.map(order) if s.name == "position" else s)


def score_repeatability(last: pd.DataFrame, current: pd.DataFrame, position: pd.Series,
                        weights: pd.DataFrame = WEIGHTS, min_last: float = 900,
                        min_now: float = 600) -> pd.DataFrame:
    """Score players on last season only and on this season only, and rank-correlate the two.
    High means the score describes the player; near 0 means it is mostly noise."""
    scores = []
    for season, minimum in ((last, min_last), (current, min_now)):
        own = position[position.index.isin(season.code)]
        scores.append(score_players(combine_seasons(None, season, own), own, weights,
                                    min_minutes=minimum))
    both = pd.concat(scores, axis=1, keys=["then", "now"]).dropna()
    both["position"] = position.reindex(both.index)
    rows = [{"position": name, "players": len(g),
             "rank_correlation": g.then.corr(g.now, method="spearman")}
            for name, g in both.groupby("position")]
    return (pd.DataFrame(rows).set_index("position").reindex(WEIGHTS.index)
            .rename_axis("position"))


ATTACK_ROLES = ("FW", "FWL", "FWR", "AMC", "AML", "AMR", "ML", "MR")


def attacker_seasons(appearances: pd.DataFrame, min_minutes: float = 900) -> pd.DataFrame:
    """Per-90 goals+assists and xG+xA for every attacker-season in the Understat archive."""
    started = appearances[appearances.position != "Sub"]
    role = (started.groupby(["season", "player_id", "position"]).minutes.sum()
            .sort_values().reset_index().groupby(["season", "player_id"]).position.last())
    total = appearances.groupby(["season", "player_id"])[
        ["minutes", "goals", "assists", "xg", "xa"]].sum()
    total = total[(total.minutes >= min_minutes)
                  & role.reindex(total.index).isin(ATTACK_ROLES).to_numpy()]
    return pd.DataFrame({"actual": 90 * (total.goals + total.assists) / total.minutes,
                         "expected": 90 * (total.xg + total.xa) / total.minutes}).reset_index()


def attacker_backtest(seasons: pd.DataFrame) -> pd.DataFrame:
    """For each past season: how well did goals+assists, and xG+xA, rank attackers by the
    goals+assists they went on to produce the season after?"""
    after = seasons.assign(season=seasons.season - 1)[["season", "player_id", "actual"]]
    pairs = seasons.merge(after, on=["season", "player_id"], suffixes=("", "_next"))
    rows = [{"season": s, "players": len(g),
             "goals_assists": g.actual.corr(g.actual_next, method="spearman"),
             "xg_xa": g.expected.corr(g.actual_next, method="spearman")}
            for s, g in pairs.groupby("season")]
    return pd.DataFrame(rows).set_index("season")
