"""Suggest which United players to keep, listen to offers for, or move on.

The rules are written out in `verdicts` so they can be argued with. They use two performance
scores (recruitment.py and, for defenders, defenders.py), age, injuries and how recently the
player arrived. They know nothing about wages, leadership, tactics or what a club would pay.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MOVE_ON, LISTEN, UNCLEAR = "Move on", "Listen to offers", "Unclear"
KEEP, NEW, NO_DATA = "Keep", "Too new to judge", "Not enough data"
SELL = (MOVE_ON, LISTEN)


def verdicts(squad: pd.DataFrame, arrived_after: str, low_score: float = 40,
             disagree: float = 40, old: float = 30) -> pd.Series:
    """One verdict per player from `score`, `defender_score` (missing for attackers), `age`,
    `joined` and `minutes`. The first rule that fits decides:

    1. not played this season, or no score: Not enough data
    2. arrived after `arrived_after`: Too new to judge
    3. the two scores are `disagree` or more points apart: Unclear
    4. average score under `low_score`: Move on if `old` or older, otherwise Listen to offers
    5. everyone else: Keep
    """
    scores = squad[["score", "defender_score"]].astype(float)
    average = scores.mean(axis=1)
    apart = (scores.score - scores.defender_score).abs()
    low = average < low_score
    rules = [(squad.minutes == 0) | average.isna(),
             pd.to_datetime(squad.joined) > pd.Timestamp(arrived_after),
             apart >= disagree, low & (squad.age >= old), low]
    return pd.Series(np.select([r.to_numpy(bool) for r in rules],
                               [NO_DATA, NEW, UNCLEAR, MOVE_ON, LISTEN], KEEP), index=squad.index)


def shake(weights: pd.DataFrame, rng: np.random.Generator, by: float = 0.5) -> pd.DataFrame:
    """The same weights, each randomly changed by up to `by` and rescaled to add up to 1."""
    moved = weights * rng.uniform(1 - by, 1 + by, weights.shape)
    return moved.div(moved.sum(axis=1), axis=0)


def next_scores(both: pd.DataFrame, score: float, moving: bool) -> np.ndarray:
    """Plausible scores next season for a player on `score` now: the trend among players who
    did (or didn't) change club, plus each of their misses. `both` is defenders.two_seasons."""
    group = both[both.changed_club == moving].dropna(subset=["score_then", "score_now"])
    slope, intercept = np.polyfit(group.score_then, group.score_now, 1)
    misses = group.score_now - (intercept + slope * group.score_then)
    return np.clip(intercept + slope * score + misses.to_numpy(), 0, 100)


def chance_better(new: np.ndarray, current: np.ndarray) -> float:
    """Chance that a random outcome from `new` beats one from `current`; ties count half."""
    new, current = np.asarray(new)[:, None], np.asarray(current)[None, :]
    return float((new > current).mean() + (new == current).mean() / 2)
