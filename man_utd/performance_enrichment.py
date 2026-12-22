"""Optional season-level enrichment metrics for the Manchester United review.

Inputs are provider exports normalized to the schemas documented in README.md.
This module does not assign a single universal meaning to xG or injury records.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import match_analysis as ma
from match_analysis import NAME_FIXES


def _require(frame: pd.DataFrame, columns: set[str], name: str) -> pd.DataFrame:
    """Check the columns exist and return a copy with club names in the match data's
    spelling, so a provider's "Manchester United" still matches "Man United"."""
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(sorted(missing))}")
    frame = frame.copy()
    frame["team"] = frame["team"].astype("string").str.strip().replace(NAME_FIXES)
    return frame


def _sum_reported(values: pd.Series) -> float:
    """Sum of reported values; missing (not zero) when nothing was reported."""
    return values.sum(min_count=1)


def summarize_xg(matches: pd.DataFrame) -> pd.DataFrame:
    """Summarize one team-match row per team per match; preserve model label."""
    matches = _require(matches, {"season", "team", "match_date", "xg_for", "xg_against",
                                 "source_model"}, "xG matches")
    if matches.duplicated(["season", "team", "match_date"]).any():
        raise ValueError("xG matches contain duplicate season/team/match_date rows")
    if matches[["xg_for", "xg_against"]].isna().any().any():
        raise ValueError("xG fields contain missing values")
    if (matches[["xg_for", "xg_against"]] < 0).any().any():
        raise ValueError("xG values cannot be negative")
    summary = (matches.groupby(["season", "team", "source_model"], as_index=False)
               .agg(matches=("xg_for", "size"), xg_for_pg=("xg_for", "mean"),
                    xg_against_pg=("xg_against", "mean")))
    summary["xg_diff_pg"] = summary.xg_for_pg - summary.xg_against_pg
    return summary


def summarize_transfers(transfers: pd.DataFrame) -> pd.DataFrame:
    """Sum reported fee amounts by club-season. A direction with no known fee stays
    missing rather than becoming 0, so "no data" never reads as "spent nothing"."""
    transfers = _require(transfers, {"season", "team", "direction", "fee_eur_m"}, "transfers")
    if not transfers["direction"].isin(["in", "out"]).all():
        raise ValueError("transfer direction must be 'in' or 'out'")
    if (transfers.fee_eur_m.dropna() < 0).any():
        raise ValueError("transfer fees cannot be negative")
    rows = []
    for (season, team), group in transfers.groupby(["season", "team"]):
        ins = _sum_reported(group.loc[group.direction == "in", "fee_eur_m"])
        outs = _sum_reported(group.loc[group.direction == "out", "fee_eur_m"])
        rows.append({"season": season, "team": team,
                     "transfer_in_count": int((group.direction == "in").sum()),
                     "transfer_out_count": int((group.direction == "out").sum()),
                     "known_in_fee_eur_m": float(ins), "known_out_fee_eur_m": float(outs),
                     # Net is only known when both directions have at least one known fee.
                     "known_net_fee_eur_m": float(ins - outs),
                     "fee_coverage": float(group.fee_eur_m.notna().mean())})
    return pd.DataFrame(rows)


def squad_continuity(appearances: pd.DataFrame) -> pd.DataFrame:
    """Minutes-share overlap between consecutive seasons (0=no overlap, 1=identical).

    `season` is the start year (2024 for 2024-25). Only truly consecutive seasons are
    compared: if a season is missing from the file, the seasons around the gap are not
    treated as adjacent.
    """
    appearances = _require(appearances, {"season", "team", "player", "minutes"}, "appearances")
    if (appearances.minutes < 0).any():
        raise ValueError("player minutes cannot be negative")
    totals = (appearances.groupby(["season", "team", "player"], as_index=False).minutes.sum())
    team_minutes = totals.groupby(["season", "team"]).minutes.transform("sum")
    totals["share"] = totals.minutes / team_minutes.replace(0, np.nan)
    seasons = sorted(totals.season.unique())
    rows = []
    for previous, current in zip(seasons, seasons[1:]):
        if current != previous + 1:
            continue
        old = totals.loc[totals.season == previous]
        new = totals.loc[totals.season == current]
        for team in sorted(set(old.team) & set(new.team)):
            a = old.loc[old.team == team].set_index("player").share
            b = new.loc[new.team == team].set_index("player").share
            overlap = pd.concat([a, b], axis=1).fillna(0).min(axis=1).sum()
            rows.append({"team": team, "from_season": previous, "to_season": current,
                         "minutes_share_overlap": float(overlap)})
    return pd.DataFrame(rows)


def summarize_availability(injuries: pd.DataFrame) -> pd.DataFrame:
    """Aggregate explicitly reported missed days/matches; never infer unreported absences.
    A total stays missing (not 0) when no record in the group reports it."""
    injuries = _require(injuries, {"season", "team", "player", "days_missed", "matches_missed",
                                   "source"}, "injury records")
    if (injuries[["days_missed", "matches_missed"]].dropna() < 0).any().any():
        raise ValueError("missed days and matches cannot be negative")
    return (injuries.groupby(["season", "team", "source"], as_index=False)
            .agg(players_with_records=("player", "nunique"),
                 reported_days_missed=("days_missed", _sum_reported),
                 reported_matches_missed=("matches_missed", _sum_reported),
                 injury_records=("player", "size")))


# --- Building the inputs from public sources -------------------------------------------
#
# Two of the four inputs can be built from free public files. Both are downloaded once into
# the ignored cache, converted to the schemas above, and checked against the match data
# before anything is written. Neither belongs to this project, so the results stay in the
# ignored data/enrichment/ folder.
#
# - xG and player minutes: Understat's figures for completed seasons from 2017-18, as
#   archived by xgtables.io (credit Understat when publishing).
# - Transfers: Transfermarkt fees collected by github.com/ewenme/transfers, which stops
#   after 2022-23. Loans are left out; "free transfer" counts as a known fee of 0.
#
# Injuries have no free source with consistent coverage, so injuries.csv is never built.

ENRICHMENT_DIR = ma.ROOT / "data" / "enrichment"
RAW_DIR = ma.CACHE_DIR / "enrichment"
XG_ARCHIVE_URL = "https://www.xgtables.io/history/epl/{season}/{name}.csv"
XG_SEASONS = range(2017, ma.CURRENT_SEASON)  # the archive starts in 2017-18
XG_SOURCE = "Understat (xgtables.io archive)"
TRANSFERS_URL = ("https://raw.githubusercontent.com/ewenme/transfers/master/data/"
                 "premier-league.csv")

# Provider spellings -> the match data's spelling. Anything not listed only loses a trailing
# " FC" / " AFC"; check_clubs then fails loudly if a name still doesn't match.
PROVIDER_NAMES = {
    "Manchester City": "Man City", "Manchester United": "Man United",
    "Newcastle United": "Newcastle", "Nottingham Forest": "Nott'm Forest",
    "West Bromwich Albion": "West Brom", "Wolverhampton Wanderers": "Wolves",
    "Tottenham Hotspur": "Tottenham", "Brighton & Hove Albion": "Brighton",
    "Queens Park Rangers": "QPR", "West Ham United": "West Ham", "Leeds United": "Leeds",
    "Leicester City": "Leicester", "Norwich City": "Norwich", "Hull City": "Hull",
    "Stoke City": "Stoke", "Swansea City": "Swansea", "Cardiff City": "Cardiff",
    "Birmingham City": "Birmingham", "Blackburn Rovers": "Blackburn",
    "Bolton Wanderers": "Bolton", "Bradford City": "Bradford", "Charlton Athletic": "Charlton",
    "Coventry City": "Coventry", "Derby County": "Derby", "Huddersfield Town": "Huddersfield",
    "Ipswich Town": "Ipswich", "Wigan Athletic": "Wigan", "Luton Town": "Luton",
    "AFC Bournemouth": "Bournemouth", "Sunderland AFC": "Sunderland",
}


def club_name(name: str) -> str:
    """A provider's club name in the match data's spelling."""
    name = str(name).strip()
    if name in PROVIDER_NAMES:
        return PROVIDER_NAMES[name]
    for suffix in (" AFC", " FC"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return NAME_FIXES.get(name, name)


def check_clubs(frame: pd.DataFrame, matches: pd.DataFrame, name: str) -> None:
    """Every club in `frame` must have played in the league that season."""
    played = (pd.concat([matches[["season", "home"]].rename(columns={"home": "team"}),
                         matches[["season", "away"]].rename(columns={"away": "team"})])
              .drop_duplicates())
    pairs = frame[["season", "team"]].drop_duplicates()
    unknown = pairs.merge(played, how="left", indicator=True).query("_merge == 'left_only'")
    if not unknown.empty:
        examples = ", ".join(f"{t} ({ma.season_label(s)})" for s, t in
                             unknown[["season", "team"]].head(5).itertuples(index=False))
        raise ValueError(f"{name}: clubs not in that season's matches: {examples}")


def _archive(season: int, name: str, refresh: bool = False) -> pd.DataFrame:
    return ma._read_cached(XG_ARCHIVE_URL.format(season=season, name=name),
                           RAW_DIR / f"xgtables_{season}_{name}.csv", refresh, encoding="utf-8")


def xg_from_fixtures(fixtures: pd.DataFrame) -> pd.DataFrame:
    """Two rows per match (one per club) in the xg_team_matches.csv schema. Uses the xG
    Understat published, falling back to the archive's own sum of shot xG."""
    home_xg = fixtures.home_published_xg.fillna(fixtures.home_xg)
    away_xg = fixtures.away_published_xg.fillna(fixtures.away_xg)
    sides = [(fixtures.home, home_xg, away_xg), (fixtures.away, away_xg, home_xg)]
    rows = pd.concat([pd.DataFrame({"season": fixtures.season, "team": team.map(club_name),
                                    "match_date": fixtures.date, "xg_for": xg_for,
                                    "xg_against": xg_against, "source_model": XG_SOURCE})
                      for team, xg_for, xg_against in sides], ignore_index=True)
    return rows.sort_values(["season", "match_date", "team"]).reset_index(drop=True)


def minutes_from_appearances(appearances: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """League minutes per player per club-season, in the player_appearances.csv schema.
    The player column carries Understat's id so two players with one name stay apart."""
    teams = fixtures[["fixture_id", "home", "away"]]
    rows = appearances.merge(teams, on="fixture_id", how="left", validate="many_to_one")
    if rows.home.isna().any():
        raise ValueError("Some appearances refer to fixtures that are not in the fixtures file")
    rows["team"] = np.where(rows.side == "h", rows.home, rows.away)
    rows["team"] = rows.team.map(club_name)
    rows["player"] = rows.player + " #" + rows.player_id.astype(str)
    return (rows.groupby(["season", "team", "player"], as_index=False).minutes.sum()
            .sort_values(["season", "team", "minutes"], ascending=[True, True, False]))


def check_xg_against_matches(xg: pd.DataFrame, matches: pd.DataFrame) -> None:
    """Each archived season must have 380 matches, every one of which (same season and
    clubs) is in the match data."""
    check_clubs(xg, matches, "xG")
    per_season = xg.groupby("season").size()
    if not per_season.eq(760).all():
        raise ValueError(f"xG seasons without 380 matches: {per_season[per_season != 760].to_dict()}")


def transfers_from_ewenme(raw: pd.DataFrame) -> pd.DataFrame:
    """Permanent transfers in the transfers.csv schema. Loans, loan fees and returns from
    loan are dropped; "-" and "?" are unknown fees; "free transfer" is a known fee of 0."""
    fee_text = raw.fee.astype(str).str.lower()
    permanent = raw.loc[~fee_text.str.contains("loan")].copy()
    return pd.DataFrame({"season": permanent.year.astype(int),
                         "team": permanent.club_name.map(club_name),
                         "direction": permanent.transfer_movement,
                         "fee_eur_m": permanent.fee_cleaned,
                         "player": permanent.player_name,
                         "window": permanent.transfer_period}).reset_index(drop=True)


def build_inputs(out_dir: Path = ENRICHMENT_DIR, matches: pd.DataFrame | None = None,
                 refresh: bool = False) -> dict[str, str]:
    """Build every input that has a public source and is missing from `out_dir`.

    Returns a short status per file. A source that can't be reached is reported, not
    raised, so the notebook still runs offline; a source whose data fails the checks
    raises, because a wrong file is worse than a missing one.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if matches is None:
        matches = ma.load_matches(refresh_current=False)
    status = {}

    xg_path, minutes_path = out_dir / "xg_team_matches.csv", out_dir / "player_appearances.csv"
    if refresh or not (xg_path.exists() and minutes_path.exists()):
        try:
            fixtures = {s: _archive(s, "fixtures", refresh) for s in XG_SEASONS}
            appearances = {s: _archive(s, "appearances", refresh) for s in XG_SEASONS}
        except RuntimeError as error:
            status["xg_team_matches.csv"] = status["player_appearances.csv"] = \
                f"could not download the xG archive ({error})"
        else:
            xg = pd.concat([xg_from_fixtures(f) for f in fixtures.values()], ignore_index=True)
            check_xg_against_matches(xg, matches)
            minutes = pd.concat([minutes_from_appearances(appearances[s], fixtures[s])
                                 for s in XG_SEASONS], ignore_index=True)
            check_clubs(minutes, matches, "player minutes")
            xg.to_csv(xg_path, index=False)
            minutes.to_csv(minutes_path, index=False)
            label = f"{ma.season_label(XG_SEASONS[0])} to {ma.season_label(XG_SEASONS[-1])}"
            status["xg_team_matches.csv"] = f"built: {len(xg):,} club-matches, {label}"
            status["player_appearances.csv"] = f"built: {len(minutes):,} player-seasons, {label}"
    transfers_path = out_dir / "transfers.csv"
    if refresh or not transfers_path.exists():
        try:
            raw = ma._read_cached(TRANSFERS_URL, RAW_DIR / "ewenme_premier_league.csv", refresh,
                                  encoding="utf-8")
        except RuntimeError as error:
            status["transfers.csv"] = f"could not download the transfer file ({error})"
        else:
            transfers = transfers_from_ewenme(raw)
            transfers = transfers[transfers.season >= ma.FIRST_SEASON]
            check_clubs(transfers, matches, "transfers")
            transfers.to_csv(transfers_path, index=False)
            status["transfers.csv"] = (f"built: {len(transfers):,} permanent transfers, "
                                       f"{ma.season_label(transfers.season.min())} to "
                                       f"{ma.season_label(transfers.season.max())}")
    if not (out_dir / "injuries.csv").exists():
        status["injuries.csv"] = ("not built: no free source with consistent coverage; "
                                  "add a provider export to use it")
    for filename in ("xg_team_matches.csv", "player_appearances.csv", "transfers.csv",
                     "injuries.csv"):
        if filename not in status:
            status[filename] = "present (existing file kept)"
    return dict(sorted(status.items()))


if __name__ == "__main__":
    for filename, message in build_inputs().items():
        print(f"{filename}: {message}")
