"""Offline checks for the keep-or-sell rules, on small made-up data."""
import numpy as np
import pandas as pd

import squad_review as sr


def verdict(**changes):
    player = {"score": 60.0, "defender_score": np.nan, "age": 25.0, "minutes": 900.0,
              "joined": "2023-07-01", **changes}
    return sr.verdicts(pd.DataFrame([player]), "2026-06-01").iloc[0]


def test_each_rule():
    assert verdict() == sr.KEEP
    assert verdict(score=20) == sr.LISTEN
    assert verdict(score=20, age=31) == sr.MOVE_ON
    assert verdict(score=20, defender_score=90) == sr.UNCLEAR
    assert verdict(score=20, joined="2026-07-14") == sr.NEW
    assert verdict(score=np.nan) == sr.NO_DATA


def test_a_player_who_has_not_played_is_never_sold():
    # He may be injured: an old score says nothing about this season.
    assert verdict(score=5, age=33, minutes=0) == sr.NO_DATA


def test_low_score_limit_is_exclusive():
    assert verdict(score=40) == sr.KEEP and verdict(score=39.9) == sr.LISTEN


def test_shaken_weights_stay_valid():
    weights = pd.DataFrame({"a": [0.5, 1.0], "b": [0.5, 0.0]}, index=["x", "y"])
    shaken = sr.shake(weights, np.random.default_rng(0))
    assert np.allclose(shaken.sum(axis=1), 1) and shaken.loc["y", "b"] == 0
    assert weights.loc["x", "a"] == 0.5


def test_chance_better():
    assert sr.chance_better([5, 6], [1, 2]) == 1
    assert sr.chance_better([1, 2], [1, 2]) == 0.5


def test_next_scores_uses_the_right_group():
    both = pd.DataFrame({"score_then": [0, 50, 100] * 2, "score_now": [0, 50, 100, 100, 50, 0],
                         "changed_club": [False] * 3 + [True] * 3})
    assert np.allclose(sr.next_scores(both, 90, moving=False), 90)
    assert np.allclose(sr.next_scores(both, 90, moving=True), 10)
