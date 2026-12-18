"""Offline checks for goal probabilities, point accounting and source-independent logic."""
import numpy as np
import pandas as pd
from premier_league_predictor import (
    LiveRatings, current_standings, result_probabilities, simulate_league,
    build_features, fit_goal_models, predict_goals,
)


def test_probabilities():
    p = result_probabilities(np.array([1.6, 2.4]), np.array([1.2, 0.7]))
    assert p.shape == (2, 3)
    assert np.allclose(p.sum(axis=1), 1)
    assert np.all((p >= 0) & (p <= 1))
    assert p[1, 0] > p[0, 0]


def test_standings_scoring():
    data = pd.DataFrame([{"home": "A", "away": "B", "hg": 2, "ag": 1},
                         {"home": "B", "away": "A", "hg": 0, "ag": 0}])
    table = current_standings(data, ["A", "B"])
    assert table.loc["A", "points"] == 4
    assert table.loc["B", "points"] == 1
    assert table.loc["A", "gf"] == 2
    assert table.loc["A", "ga"] == 1


def test_simulation_no_remaining_matches():
    teams = ["A", "B"]
    standings = pd.DataFrame({"points": [12, 10], "gf": [10, 9],
                              "ga": [4, 4], "played": [5, 5]}, index=teams)
    summary = simulate_league(teams, standings,
                              pd.DataFrame(columns=["home", "away"]),
                              np.array([]), np.array([]), n_sims=100, seed=7)
    assert summary.iloc[0]["team"] == "A"
    assert summary.iloc[0]["title_probability"] == 1.0


def test_no_same_day_results_in_features():
    rows = pd.DataFrame([
        {"season": 2024, "date": pd.Timestamp("2024-08-17"),
         "home": "A", "away": "B", "hg": 6, "ag": 0},
        {"season": 2024, "date": pd.Timestamp("2024-08-17"),
         "home": "A", "away": "C", "hg": 1, "ag": 0},
    ])
    features, _ = build_features(rows)
    # Both matches have identical A form before 2024-08-17 (no lookahead).
    assert features.loc[0, "home_form_gf"] == features.loc[1, "home_form_gf"]


def test_ml_training_on_synthetic_games():
    ratings = LiveRatings()
    data = []
    rng = np.random.default_rng(12)
    for _ in range(220):
        x = ratings.features("A", "B")
        data.append({**x, "hg": int(rng.poisson(2.0)), "ag": int(rng.poisson(1.0))})
    from premier_league_predictor import FEATURES
    frame = pd.DataFrame(data)
    models = fit_goal_models(frame)
    lh, la = predict_goals(models, frame.head(2))
    assert np.all(lh > 0)
    assert np.all(la > 0)
    assert np.mean(lh) > np.mean(la)


def test_complete_schedule_and_cutoff_no_future_result_leakage():
    from synthetic_demo import make_data
    from premier_league_predictor import prepare_schedule
    history, played, fixtures = make_data()
    observed = pd.concat([history, played], ignore_index=True)
    teams, completed, remaining = prepare_schedule(
        observed, fixtures, played.date.max(), current_season=2026)
    assert len(teams) == 20
    assert len(completed) == 100
    assert len(remaining) == 280
    assert set(map(tuple, remaining[["home", "away"]].to_numpy())).isdisjoint(
        set(map(tuple, completed[["home", "away"]].to_numpy())))


def test_simulation_probabilities_sum_to_one_with_remaining_matches():
    from synthetic_demo import make_data
    from premier_league_predictor import prepare_schedule
    historical, current, fixtures = make_data()
    all_results = pd.concat([historical, current], ignore_index=True)
    teams, completed, remaining = prepare_schedule(
        all_results, fixtures, current.date.max(), current_season=2026)
    standings = current_standings(completed, teams)
    n = len(remaining)
    title = simulate_league(teams, standings, remaining,
                            np.full(n, 1.5), np.full(n, 1.1),
                            n_sims=100, seed=12)
    assert len(title) == 20
    assert np.isclose(title.title_probability.sum(), 1.0)
    assert (title.expected_final_points >= title.current_points).all()


def test_default_as_of_is_yesterday():
    from datetime import date
    from premier_league_predictor import default_as_of
    assert default_as_of(date(2026, 12, 18)) == "2026-12-17"
    # Crosses month and year boundaries correctly.
    assert default_as_of(date(2027, 1, 1)) == "2026-12-31"


def test_cli_uses_yesterday_when_as_of_is_left_out():
    from premier_league_predictor import build_parser, default_as_of
    assert build_parser().parse_args([]).as_of == default_as_of()
    assert build_parser().parse_args(["--as-of", "2026-10-01"]).as_of == "2026-10-01"
