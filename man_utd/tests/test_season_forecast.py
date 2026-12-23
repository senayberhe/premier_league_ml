"""Offline checks for the helpers behind the Man Utd end-of-season forecast."""
import numpy as np
import pandas as pd
import pytest

import season_forecast as sf


def team_rows(season, team, points):
    """A club's matches in order, one per day, worth the given points each."""
    dates = pd.date_range(f"{season}-08-01", periods=len(points))
    return pd.DataFrame({"season": season, "team": team, "date": dates, "points": points})


def test_points_after_games_counts_only_the_first_games():
    tm = pd.concat([team_rows(2020, "A", [3, 3, 0, 3]), team_rows(2020, "B", [0, 1, 3, 0]),
                    team_rows(2021, "A", [0, 0, 0, 0]), team_rows(2021, "B", [3, 3, 3, 3])])
    tm = tm.sample(frac=1, random_state=0)  # order must not matter
    seasons = pd.DataFrame({"season": [2020, 2020, 2021, 2021], "team": ["A", "B", "B", "A"],
                            "points": [9, 4, 12, 0], "position": [1, 2, 1, 2]})
    table = sf.points_after_games(tm, seasons, games=2).set_index(["season", "team"])
    assert table.loc[(2020, "A"), "points_after"] == 6
    assert table.loc[(2020, "B"), "points_after"] == 1
    assert table.loc[(2020, "A"), "final_points"] == 9
    assert table.loc[(2021, "B"), "final_position"] == 1
    assert table.loc[(2021, "A"), "final_position"] == 2


def test_chances_by_groups_simulated_seasons():
    club = pd.DataFrame({"points": [30, 30, 40, 40, 40, 50],
                         "position": [19, 17, 18, 15, 10, 7],
                         "remaining_wins": [5, 6, 8, 8, 9, 12]})
    table = sf.chances_by(club, "points")
    assert table.simulations.tolist() == [2, 3, 1]
    assert np.allclose(table.stay_up, [0.5, 2 / 3, 1])
    assert np.allclose(table.top_half, [0, 1 / 3, 1])
    assert np.allclose(table.europe, [0, 0, 1])


def test_position_points_takes_the_club_in_that_position_each_season():
    points = np.array([[40, 35, 30], [20, 45, 33]])
    position = np.array([[1, 2, 3], [3, 1, 2]])
    assert sf.position_points(points, position, 2).tolist() == [35, 33]
    with pytest.raises(ValueError, match="exactly one club"):
        sf.position_points(points, np.array([[1, 1, 3], [3, 1, 2]]), 1)


def fixtures():
    return pd.DataFrame({"date": pd.to_datetime(["2027-01-01", "2027-01-08", "2027-01-15"]),
                         "home": ["Man Utd", "Arsenal", "Leeds"],
                         "away": ["Leeds", "Man Utd", "Arsenal"]})


def test_team_fixtures_are_seen_from_the_club_side():
    lh, la = np.array([2.0, 1.5, 1.0]), np.array([1.0, 0.5, 1.2])
    probs = np.array([[0.6, 0.25, 0.15], [0.5, 0.3, 0.2], [0.3, 0.3, 0.4]])
    games = sf.team_fixtures(fixtures(), lh, la, probs, "Man Utd")
    assert games.opponent.tolist() == ["Leeds", "Arsenal"]
    assert games.venue.tolist() == ["home", "away"]
    assert games.xg_for.tolist() == [2.0, 0.5] and games.xg_against.tolist() == [1.0, 1.5]
    assert np.allclose(games.p_win, [0.6, 0.2]) and np.allclose(games.p_loss, [0.15, 0.5])
    assert np.allclose(games.expected_points, [3 * 0.6 + 0.25, 3 * 0.2 + 0.3])
    with pytest.raises(ValueError, match="no remaining fixtures"):
        sf.team_fixtures(fixtures(), lh, la, probs, "Wolves")


def test_scale_team_rates_changes_only_that_clubs_games():
    lh, la = np.array([2.0, 1.5, 1.0]), np.array([1.0, 0.5, 1.2])
    new_h, new_a, factors = sf.scale_team_rates(fixtures(), lh, la, "Man Utd",
                                                goals_for=2.5, goals_against=0.5)
    # United scored 2.0 (home) and 0.5 (away): average 1.25, so goals for double.
    assert np.isclose(factors["for"], 2.0)
    # United conceded 1.0 and 1.5: average 1.25, so goals against fall to 0.4 of that.
    assert np.isclose(factors["against"], 0.4)
    assert np.allclose(new_h, [4.0, 1.5 * 0.4, 1.0]) and np.allclose(new_a, [0.4, 1.0, 1.2])
    games = sf.team_fixtures(fixtures(), new_h, new_a, np.full((3, 3), 1 / 3), "Man Utd")
    assert np.isclose(games.xg_for.mean(), 2.5) and np.isclose(games.xg_against.mean(), 0.5)
    # The originals are left alone.
    assert lh.tolist() == [2.0, 1.5, 1.0]


def test_scale_team_rates_rejects_bad_targets():
    lh, la = np.ones(3), np.ones(3)
    with pytest.raises(ValueError, match="positive"):
        sf.scale_team_rates(fixtures(), lh, la, "Man Utd", goals_for=0)
    with pytest.raises(ValueError, match="no remaining fixtures"):
        sf.scale_team_rates(fixtures(), lh, la, "Wolves", goals_for=1)
