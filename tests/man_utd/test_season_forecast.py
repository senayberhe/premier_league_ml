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


def test_forecast_figures_in_findings_match_the_real_data():
    """The 2026-27 forecast numbers quoted in man_utd_findings.md, rebuilt from the data the
    season forecast notebook saved for 22 December 2026. A later download can't recreate that
    snapshot, so without it this always skips, even in the live-data CI job."""
    import sys
    from pathlib import Path
    import match_analysis as ma
    import performance_enrichment as pe
    sys.path.insert(0, str(ma.ROOT.parent / "src" / "league_forecast"))
    import premier_league_predictor as plp

    cache = ma.ROOT / "data" / "cache" / "forecast"
    paths = cache / "results_2026-12-22.csv", cache / "fixtures_2026-12-22.csv"
    if not all(path.exists() for path in paths):
        pytest.skip("the 22 December 2026 forecast snapshot is not saved here")
    results, fixtures = (pd.read_csv(path, parse_dates=["date"]) for path in paths)

    cutoff = pd.Timestamp("2026-12-22")
    teams, played, future = plp.prepare_schedule(results, fixtures, cutoff, 2026)
    observed = results.loc[(results.season < 2026) |
                           ((results.season == 2026) & (results.date <= cutoff))]
    history, ratings = plp.build_features(observed)
    ratings.start_season(2026)
    standings = plp.current_standings(played, teams, plp.deductions_as_of(2026, cutoff))
    forecast = plp.forecast_remaining(observed, history, ratings, 2026, teams, future,
                                      plp.ModelSettings(model="hierarchical"))
    summary = plp.simulate_remaining(teams, standings, future, forecast, ratings,
                                     n_sims=10_000, played=played)
    united = summary.set_index("team").loc["Man Utd"]
    tables = summary.attrs["tables"]
    club = tables.team("Man Utd")

    assert standings.loc["Man Utd", "points"] == 11 and standings.loc["Man Utd", "played"] == 16
    assert round(united.expected_final_points) == 40
    assert (united.p05_points, united.p95_points) == (30, 50)
    assert round(united.average_finish, 1) == 15.5
    assert tables.finish_distribution().loc["Man Utd"].idxmax() == 16
    assert round(100 * united.relegation_probability) == 21
    assert round(100 * united.top_half_probability) == 3
    relegation = summary.set_index("team").relegation_probability
    # Exactly 8th is a rare tail event (about 40 of 10,000 runs), so a tiny change in the
    # downloaded data reshuffles which runs land there. Check the quoted ranges, not exact counts.
    eighth = club[club.position == 8]
    assert 30 <= len(eighth) <= 60  # findings: "about 0.4%"
    assert 0.4 <= 100 * (club.position <= 8).mean() <= 0.9  # findings: "about 0.6%"
    assert 54 <= eighth.points.median() <= 56  # findings: "median of 55 points"
    low, high = eighth.points.quantile([0.1, 0.9])
    assert 52 <= low <= 54 and 56 <= high <= 58  # findings: "middle 80%: 53-57"
    above_united = relegation[relegation > united.relegation_probability]
    assert {t: round(100 * p) for t, p in above_united.items()} == {
        "Ipswich": 89, "Coventry": 75, "Crystal Palace": 52, "Sunderland": 30, "Fulham": 23}

    by_points = sf.chances_by(club, "points")
    by_points = by_points[by_points.simulations >= 30]
    assert by_points.index[by_points.stay_up >= 0.9].min() == 38
    by_wins = sf.chances_by(club, "remaining_wins")
    assert round(100 * by_wins.stay_up[8]) == 95 and round(100 * by_wins.stay_up[7]) == 80
    line = sf.position_points(tables.points, tables.finish_position, sf.SAFE_POSITION)
    assert np.median(line) == 37
    assert (np.percentile(line, 5), np.percentile(line, 95)) == (33, 41)

    # This season's goal rates (1.31 for, 2.19 against a match): 73% relegated.
    so_far = standings.loc["Man Utd"]
    lh, la, _ = sf.scale_team_rates(future, forecast.lh, forecast.la, "Man Utd",
                                    so_far.gf / so_far.played, so_far.ga / so_far.played)
    this_season = plp.simulate_league(teams, standings, future, lh, la, n_sims=10_000,
                                      played=played).set_index("team").loc["Man Utd"]
    assert round(100 * this_season.relegation_probability) == 73

    # Last season's xG (1.90 for, 1.32 against): about 1%.
    xg_path = ma.ROOT / "data" / "enrichment" / "xg_team_matches.csv"
    if xg_path.exists():
        xg = pe.summarize_xg(pd.read_csv(xg_path))
        last = xg[(xg.team == ma.UNITED) & (xg.season == 2025)].iloc[0]
        assert (round(last.xg_for_pg, 2), round(last.xg_against_pg, 2)) == (1.90, 1.32)
        lh, la, _ = sf.scale_team_rates(future, forecast.lh, forecast.la, "Man Utd",
                                        last.xg_for_pg, last.xg_against_pg)
        at_last_season = plp.simulate_league(teams, standings, future, lh, la, n_sims=10_000,
                                             played=played).set_index("team").loc["Man Utd"]
        assert round(100 * at_last_season.relegation_probability) == 1

    # History: clubs with 11 points or fewer after 16 matches since 2000-01.
    tm = ma.team_matches(ma.load_matches(current=None))
    early = sf.points_after_games(tm, ma.season_table(tm), games=16)
    alike = early[early.points_after <= 11]
    assert len(alike) == 37 and (alike.final_position > sf.SAFE_POSITION).sum() == 27
    assert alike.final_position.min() == 11


def test_findings_check_skips_without_the_snapshot_even_in_ci(monkeypatch, tmp_path):
    # Regression: the notebooks now save yesterday's data, so the live-data job never has the
    # 22 December files and used to fail here.
    import match_analysis as ma
    monkeypatch.setattr(ma, "ROOT", tmp_path)
    monkeypatch.setenv("REQUIRE_LIVE_DATA", "1")
    with pytest.raises(pytest.skip.Exception, match="snapshot"):
        test_forecast_figures_in_findings_match_the_real_data()
