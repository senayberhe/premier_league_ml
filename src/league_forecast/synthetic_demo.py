"""Fully offline 20-team demonstration. These are fictional clubs and generated scores.

Run from the project folder: python src/league_forecast/synthetic_demo.py
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from premier_league_predictor import (
    FEATURES, build_features, current_standings, fit_goal_models,
    predict_goals, prepare_schedule, result_probabilities, simulate_league,
    validation_report,
)


def round_robin(teams: list[str], start_year: int) -> pd.DataFrame:
    """Valid double round-robin: 38 gameweeks, 10 fixtures/week, 380 matches."""
    assert len(teams) == 20
    circle = teams.copy()
    first_half = []
    for week in range(19):
        games = []
        for k in range(10):
            a, b = circle[k], circle[-1 - k]
            games.append((a, b) if (week + k) % 2 == 0 else (b, a))
        first_half.append(games)
        circle = [circle[0], circle[-1], *circle[1:-1]]
    second_half = [[(b, a) for a, b in games] for games in first_half]
    start = pd.Timestamp(f"{start_year}-08-15")
    return pd.DataFrame(
        [{"season": start_year, "date": start + timedelta(weeks=week),
          "home": home, "away": away}
         for week, games in enumerate(first_half + second_half)
         for home, away in games]
    )


def make_data(seed: int = 21):
    """Return historic results, current played results, full current fixture schedule."""
    rng = np.random.default_rng(seed)
    clubs = [f"Club {i:02d}" for i in range(1, 21)]
    skills = dict(zip(clubs, np.linspace(0.48, -0.48, 20)))

    def score_fixtures(fixtures: pd.DataFrame, year: int):
        df = fixtures.copy()
        home_skill = np.array([skills[n] for n in df.home])
        away_skill = np.array([skills[n] for n in df.away])
        # Seasonal drift; fictional score generation, not a learned model.
        lh = np.exp(0.31 + 0.65 * (home_skill - away_skill) + 0.15)
        la = np.exp(0.20 + 0.65 * (away_skill - home_skill))
        df["hg"] = rng.poisson(lh)
        df["ag"] = rng.poisson(la)
        return df

    history = pd.concat(
        [score_fixtures(round_robin(clubs, year), year) for year in range(2022, 2026)],
        ignore_index=True,
    )
    schedule = round_robin(clubs, 2026)
    # Only first ten rounds are shown as completed; no future outcomes are used.
    played = score_fixtures(schedule.iloc[:100], 2026)
    return history, played, schedule


def demo(n_sims: int = 3000):
    history, played, fixtures = make_data()
    all_observed = pd.concat([history, played], ignore_index=True)
    features, state = build_features(all_observed)
    validation_report(features, test_season=2025)
    models = fit_goal_models(features)
    cutoff = played.date.max()  # end of last synthetic completed matchday
    teams, completed, future = prepare_schedule(all_observed, fixtures, cutoff, 2026)
    base_table = current_standings(completed, teams)
    X_future = pd.DataFrame([
        {"date": row.date, "home": row.home, "away": row.away,
         **state.features(row.home, row.away)}
        for row in future.itertuples(index=False)
    ])
    lh, la = predict_goals(models, X_future)
    title = simulate_league(teams, base_table, future, lh, la,
                            n_sims=n_sims, seed=123)
    print("\nFICTIONAL TITLE PROBABILITIES — NOT REAL EPL PREDICTIONS")
    show = title.head(10).copy()
    show["title_probability"] = (show["title_probability"] * 100).round(1)
    print(show[["team", "current_points", "title_probability",
                "expected_final_points"]].round(1).to_string(index=False))
    print(f"\n{len(completed)} games played, {len(future)} remaining; "
          f"total title probability = {title.title_probability.sum():.6f}")
    return title


if __name__ == "__main__":
    demo()
