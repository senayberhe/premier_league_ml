"""Compare defenders and defensive midfielders across the five big European leagues.

Season totals come from three Kaggle datasets built on FBref (Opta) and SofaScore: full
defensive statistics for 2024-25 and 2025-26, and tackles won, interceptions and current clubs
for 2026-27. The numbers belong to those providers, so files stay in the ignored cache.

Every statistic is a ratio: what a player did over what an average team-mate would have done in
the same minutes (or, for aerial duels, over the duels he contested). That stops a defender from
looking good only because his club defends all day.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

import match_analysis as ma
import performance_enrichment as pe
import recruitment as rc
from league_moves import ELITE_ABROAD, LEAGUES

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"
SOURCES = {
    2024: ("hubertsidorowicz/football-players-stats-2024-2025", "players_data-2024_2025.csv"),
    2025: ("chuongtrinh/top-5-league-individual-stats-season-20252026",
           "PERFECT_scouting_data_2026.csv"),
    2026: ("hubertsidorowicz/football-players-stats-2026-2027", "players_data-2026_2027.csv"),
}
COUNTRIES = {"eng": "epl", "es": "la-liga", "esp": "la-liga", "it": "serie-a", "ita": "serie-a",
             "de": "bundesliga", "ger": "bundesliga", "fr": "ligue-1", "fra": "ligue-1"}
# One spelling per club across the three files; English clubs as in recruitment.py.
CLUBS = {"Betis": "Real Betis", "Eint Frankfurt": "Eintracht Frankfurt",
         "Frankfurt": "Eintracht Frankfurt", "St. Pauli": "St Pauli",
         "Paris S-G": "Paris Saint Germain", "Paris Saint-Germain": "Paris Saint Germain",
         "Paris SG": "Paris Saint Germain", "Manchester City": "Man City",
         "Manchester Utd": "Man Utd", "Newcastle Utd": "Newcastle",
         "Newcastle United": "Newcastle", "Nott'ham Forest": "Nott'm Forest",
         "Nottingham Forest": "Nott'm Forest", "Nottingham": "Nott'm Forest",
         "Tottenham": "Spurs", "Tottenham Hotspur": "Spurs", "Leeds United": "Leeds",
         "West Ham United": "West Ham"}
COUNTS = ["tackles", "interceptions", "clearances", "blocks", "recoveries", "dribbled_past",
          "aerials_won", "aerials_lost", "xa"]
COLUMNS = {
    2024: ["Tkl", "Int", "Clr", "Sh_stats_defense", "Recov", "Lost", "Won", "Lost_stats_misc",
           "xAG"],
    2025: ["tackles", "interceptions", "clearances", "outfielderBlocks", "ballRecovery",
           "dribbledPast", "aerialDuelsWon", "aerialLost", "expectedAssists"],
}

SHARES = ["tackles", "interceptions", "clearances", "blocks", "recoveries", "dribbled_past", "xa"]
STATS = [*SHARES, "aerial_win"]
# What each position is judged on: football judgement, limited to statistics that stayed with
# players who changed clubs (see repeatability), so no blocks, and no interceptions for
# centre-backs. Being dribbled past counts against a centre-back. It is left out elsewhere:
# full-backs and midfielders who tackle more are also dribbled past more, and the two cancel out.
WEIGHTS = pd.DataFrame({
    "Centre-back":   {"aerial_win": 0.30, "dribbled_past": 0.20, "recoveries": 0.20,
                      "tackles": 0.15, "clearances": 0.15},
    "Full-back":     {"xa": 0.35, "interceptions": 0.25, "recoveries": 0.20, "tackles": 0.20},
    "Defensive mid": {"tackles": 0.30, "recoveries": 0.30, "interceptions": 0.25,
                      "aerial_win": 0.15},
}).T.reindex(columns=STATS).fillna(0.0)
LOWER_IS_BETTER = ["dribbled_past"]


def _download(season: int, snapshot: str) -> pd.DataFrame:
    """One season's file, from the cache if saved. This season's file changes every week, so it
    is saved under `snapshot`, and an unsaved past date is an error rather than newer data."""
    slug, name = SOURCES[season]
    suffix = f"_{snapshot}" if season == ma.CURRENT_SEASON else ""
    path = rc.CACHE / "defenders" / f"players_{season}{suffix}.csv"
    if not path.exists():
        if suffix and snapshot != f"{pd.Timestamp.today():%Y-%m-%d}":
            raise FileNotFoundError(f"No saved {ma.season_label(season)} file for {snapshot}. "
                                    "Set SNAPSHOT to today's date to download the latest one.")
        with zipfile.ZipFile(io.BytesIO(ma._download(KAGGLE + slug))) as archive:
            data = archive.read(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return pd.read_csv(path)


def tidy(raw: pd.DataFrame, season: int) -> pd.DataFrame:
    """One row per player and club with this project's column names. Rows without defensive
    numbers (a few players with hardly any minutes) are dropped.

    The 2025-26 file repeats a player's whole-season SofaScore numbers on the row of every club
    he played for. Each row keeps only the part that matches its minutes, or a mid-season
    signing would be counted twice.
    """
    if season == 2025:
        names = ["player", "born_", "team", "league", "pos_", "Playing Time_Min"]
    else:
        names = ["Player", "Born", "Squad", "Comp", "Pos", "Min"]
    counts = COLUMNS.get(season, [])
    needed = [*names, *counts, *(["minutesPlayed"] if season == 2025 else [])]
    missing = set(needed) - set(raw.columns)
    if missing:
        raise ValueError(f"{season} file is missing columns: {', '.join(sorted(missing))}")
    out = raw[names + counts].copy()
    out.columns = ["player", "born", "club", "league", "listed", "minutes", *COUNTS[:len(counts)]]
    if season == 2025:
        covered = raw.minutesPlayed.where(raw.minutesPlayed > 0)
        out[COUNTS] = out[COUNTS].mul(out.minutes / covered, axis=0)
    out["season"] = season
    out["league"] = out.league.str.extract(r"^([A-Za-z]+)")[0].str.lower().map(COUNTRIES)
    if out.league.isna().any():
        raise ValueError(f"{season} file has an unknown league")
    out["club"] = out.club.replace(CLUBS)
    out["key"] = out.player.map(pe.player_key) + " " + out.born.astype("Int64").astype(str)
    out["listed"] = out.listed.fillna("")
    return out.dropna(subset=COUNTS[:len(counts)]).reset_index(drop=True)


def load(snapshot: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(full statistics for 2024-25 and 2025-26, this season's clubs and minutes)."""
    full = pd.concat([tidy(_download(s, snapshot), s) for s in (2024, 2025)], ignore_index=True)
    return full, tidy(_download(2026, snapshot), 2026)


def match_profiles(players: pd.DataFrame, profiles: pd.DataFrame, values: pd.DataFrame,
                   margin: float = 5.0) -> pd.Series:
    """Transfermarkt id per key: same birth year, and the same name or one name inside the
    other. Between several, the most valuable is used only if worth `margin` times the next."""
    peak = values.groupby("player_id").value.max()
    known = profiles[["player_id", "player_name"]].assign(
        peak=profiles.player_id.map(peak).fillna(0),
        year=pd.to_datetime(profiles.date_of_birth, errors="coerce").dt.year)
    known = known[known.peak >= 5e5]
    known["words"] = known.player_name.map(lambda n: frozenset(pe.player_key(n).split()))
    by_year = dict(tuple(known.groupby("year")))
    found = {}
    for p in players.drop_duplicates("key").itertuples():
        words, same_year = frozenset(pe.player_key(p.player).split()), by_year.get(p.born)
        if same_year is None or not words:
            continue
        hits = same_year[same_year.words == words]
        if hits.empty:
            hits = same_year[same_year.words.map(
                lambda w: (w < words or words < w) and len(w & words) >= min(2, len(words)))]
        hits = hits.sort_values("peak", ascending=False)
        if len(hits) == 1 or (len(hits) > 1 and hits.peak.iloc[0] >= margin * hits.peak.iloc[1]):
            found[p.key] = hits.player_id.iloc[0]
    return pd.Series(found, dtype="Int64")


def ratios(full: pd.DataFrame) -> pd.DataFrame:
    """Per player-season, each statistic's top and bottom of the ratio, added over his clubs."""
    club = full.groupby(["season", "league", "club"])
    share_of_minutes = 11 * full.minutes / club.minutes.transform("sum")
    parts = {"minutes": full.minutes}
    for stat in SHARES:
        parts[f"{stat}_top"] = full[stat]
        parts[f"{stat}_bottom"] = club[stat].transform("sum") / 11 * share_of_minutes
    parts["aerial_win_top"] = full.aerials_won
    parts["aerial_win_bottom"] = full.aerials_won + full.aerials_lost
    table = pd.DataFrame(parts)
    return table.groupby([full.key, full.season]).sum()


def rates(table: pd.DataFrame, position: pd.Series, seasons: dict[int, float],
          prior_minutes: float = rc.PRIOR_MINUTES) -> pd.DataFrame:
    """Combine seasons (season -> weight) and pull small samples to the position's average."""
    parts = [table.xs(s, level="season") * w for s, w in seasons.items()
             if s in table.index.get_level_values("season")]
    total = pd.concat(parts).groupby(level=0).sum()
    groups = position.reindex(total.index)
    total, groups = total[groups.notna() & (total.minutes > 0)], groups.dropna()
    groups = groups.reindex(total.index)
    sums = total.groupby(groups).sum()
    out = pd.DataFrame({"evidence_minutes": total.minutes})
    for stat in STATS:
        average = groups.map(sums[f"{stat}_top"] / sums[f"{stat}_bottom"])
        prior = groups.map(sums[f"{stat}_bottom"] / sums.minutes) * prior_minutes
        out[stat] = ((total[f"{stat}_top"] + prior * average)
                     / (total[f"{stat}_bottom"] + prior))
    return out


def score(values: pd.DataFrame, position: pd.Series, weights: pd.DataFrame = WEIGHTS,
          min_minutes: float = 900) -> pd.Series:
    """0-100: share of players in the position, across all five leagues, with a lower score."""
    values = values[position.reindex(values.index).isin(weights.index)].copy()
    values[LOWER_IS_BETTER] = -values[LOWER_IS_BETTER]
    return rc.score_players(values, position, weights, min_minutes)


def two_seasons(full: pd.DataFrame, position: pd.Series, weights: pd.DataFrame = WEIGHTS,
                min_minutes: float = 900) -> pd.DataFrame:
    """Players with enough minutes in both full seasons: each statistic and the score, measured
    separately in each, and whether the player changed club."""
    table = ratios(full)
    sides = []
    for season in (2024, 2025):
        values = rates(table, position, {season: 1.0})
        values["score"] = score(values, position, weights, min_minutes)
        rows = full[full.season == season].sort_values("minutes").drop_duplicates("key", keep="last")
        sides.append(values[values.evidence_minutes >= min_minutes]
                     .join(rows.set_index("key")[["player", "club", "league"]]))
    both = sides[0].join(sides[1], how="inner", lsuffix="_then", rsuffix="_now")
    both["position"] = position.reindex(both.index)
    both["changed_club"] = both.club_then != both.club_now
    return both[both.position.isin(weights.index)]


def repeatability(both: pd.DataFrame, columns=(*STATS, "score")) -> pd.DataFrame:
    """Rank correlation between seasons for players who changed club. A statistic that repeats
    only for players who stayed describes the team, not the player."""
    moved = both[both.changed_club]
    table = pd.DataFrame({name: {c: g[f"{c}_then"].corr(g[f"{c}_now"], method="spearman")
                                 for c in columns} for name, g in moved.groupby("position")})
    table.loc["players"] = moved.groupby("position").size()
    return table[list(WEIGHTS.index)]


def after_a_move(both: pd.DataFrame) -> dict:
    """What a score is worth at a new club: next score = intercept + slope * score, with the
    range that held 8 in 10 of the players who changed club."""
    moved = both[both.changed_club].dropna(subset=["score_then", "score_now"])
    slope, intercept = np.polyfit(moved.score_then, moved.score_now, 1)
    errors = moved.score_now - (intercept + slope * moved.score_then)
    return {"intercept": intercept, "slope": slope, "low": errors.quantile(0.1),
            "high": errors.quantile(0.9), "players": len(moved)}


def shortlist(players: pd.DataFrame, max_age: float = 27, max_value: float = 80,
              min_minutes_now: float = 450, exclude=(*rc.BIG_SIX, *ELITE_ABROAD),
              per_position: int = 6) -> pd.DataFrame:
    """The best scores that pass realistic filters. `club_now` is missing for a player no longer
    in the five leagues; one whose club changed since last season has only just moved."""
    ok = (players.score.notna() & (players.age <= max_age) & (players.value_eur_m <= max_value)
          & (players.minutes_now >= min_minutes_now) & (players.club_now == players.club)
          & ~players.club_now.isin([*exclude, rc.UNITED]))
    order = {name: i for i, name in enumerate(WEIGHTS.index)}
    return (players[ok].sort_values("score", ascending=False).groupby("position").head(per_position)
            .sort_values(["position", "score"], ascending=[True, False],
                         key=lambda s: s.map(order) if s.name == "position" else s))
