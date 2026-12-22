"""Optional season-level enrichment metrics for the Manchester United review.

Inputs are provider exports normalized to the schemas documented in README.md.
This module does not assign a single universal meaning to xG or injury records.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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
