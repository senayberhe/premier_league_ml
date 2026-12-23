"""Helpers for the Man Utd end-of-season forecast notebook.

The forecast itself comes from league_forecast/premier_league_predictor.py, which simulates
the rest of the season for all 20 clubs. These functions turn its simulated tables into
answers about one club: how often it stays up, what it needs, and how its remaining games
look. They take plain tables and arrays, so they can be tested without downloading anything.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SAFE_POSITION = 17  # 18th, 19th and 20th are relegated
TOP_HALF = 10
EUROPE = 7          # a top-seven finish usually earns a European place; it varies by season


def points_after_games(tm: pd.DataFrame, seasons: pd.DataFrame, games: int) -> pd.DataFrame:
    """Every completed club-season's points after its first `games` league matches, next to
    where it finished. tm is ma.team_matches output and seasons is ma.season_table(tm), both
    for completed seasons only."""
    ordered = tm.sort_values(["season", "team", "date"])
    game = ordered.groupby(["season", "team"]).cumcount() + 1
    early = (ordered[game <= games].groupby(["season", "team"]).points.sum()
             .rename("points_after").reset_index())
    final = seasons[["season", "team", "points", "position"]].rename(
        columns={"points": "final_points", "position": "final_position"})
    return early.merge(final, on=["season", "team"], validate="one_to_one")


def chances_by(club: pd.DataFrame, by: str) -> pd.DataFrame:
    """For each value of `by` (such as final points or remaining wins) in one club's simulated
    seasons, how many seasons ended that way and how often the club stayed up, finished in
    the top half or reached a usual European place. `club` is SimulatedTables.team(name)."""
    position = club["position"]
    flags = pd.DataFrame({by: club[by], "simulations": 1,
                          "stay_up": position <= SAFE_POSITION,
                          "top_half": position <= TOP_HALF,
                          "europe": position <= EUROPE})
    return flags.groupby(by).agg(simulations=("simulations", "sum"), stay_up=("stay_up", "mean"),
                                 top_half=("top_half", "mean"), europe=("europe", "mean"))


def position_points(points: np.ndarray, finish_position: np.ndarray, position: int) -> np.ndarray:
    """Points of whichever club finished in `position`, in each simulated season.
    With position=17 this is the survival line: the points the last safe club ended with."""
    at_position = finish_position == position
    if not (at_position.sum(axis=1) == 1).all():
        raise ValueError("Every simulated season must have exactly one club in each position.")
    return points[at_position]


def team_fixtures(future: pd.DataFrame, lh: np.ndarray, la: np.ndarray, probs: np.ndarray,
                  team: str) -> pd.DataFrame:
    """One club's remaining fixtures from its own point of view: expected goals for and
    against, and win/draw/loss probabilities. probs is (home, draw, away) per fixture."""
    lh, la, probs = np.asarray(lh), np.asarray(la), np.asarray(probs)
    home = (future["home"] == team).to_numpy()
    mine = home | (future["away"] == team).to_numpy()
    if not mine.any():
        raise ValueError(f"{team} has no remaining fixtures.")
    h = home[mine]
    p = probs[mine]
    out = pd.DataFrame({
        "date": future["date"].to_numpy()[mine],
        "opponent": np.where(h, future["away"].to_numpy()[mine], future["home"].to_numpy()[mine]),
        "venue": np.where(h, "home", "away"),
        "xg_for": np.where(h, lh[mine], la[mine]),
        "xg_against": np.where(h, la[mine], lh[mine]),
        "p_win": np.where(h, p[:, 0], p[:, 2]),
        "p_draw": p[:, 1],
        "p_loss": np.where(h, p[:, 2], p[:, 0]),
    })
    out["expected_points"] = 3 * out.p_win + out.p_draw
    return out.reset_index(drop=True)


def scale_team_rates(future: pd.DataFrame, lh: np.ndarray, la: np.ndarray, team: str,
                     goals_for: float | None = None, goals_against: float | None = None):
    """A what-if: rescale one club's expected goals in its remaining fixtures so they average
    goals_for scored and goals_against conceded per game. Opponents' fixtures with other clubs
    are unchanged. Returns (new lh, new la, {"for": factor, "against": factor})."""
    lh, la = np.asarray(lh, dtype=float).copy(), np.asarray(la, dtype=float).copy()
    home = (future["home"] == team).to_numpy()
    away = (future["away"] == team).to_numpy()
    if not (home | away).any():
        raise ValueError(f"{team} has no remaining fixtures.")
    scored = np.concatenate([lh[home], la[away]])
    conceded = np.concatenate([la[home], lh[away]])
    factors = {"for": 1.0, "against": 1.0}
    if goals_for is not None:
        if goals_for <= 0:
            raise ValueError("goals_for must be positive.")
        factors["for"] = goals_for / scored.mean()
        lh[home] *= factors["for"]
        la[away] *= factors["for"]
    if goals_against is not None:
        if goals_against <= 0:
            raise ValueError("goals_against must be positive.")
        factors["against"] = goals_against / conceded.mean()
        la[home] *= factors["against"]
        lh[away] *= factors["against"]
    return lh, la, factors
