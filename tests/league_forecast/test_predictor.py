"""Offline checks for goal probabilities, point accounting and source-independent logic."""
import numpy as np
import pandas as pd
import pytest
from premier_league_predictor import (
    LiveRatings, current_standings, result_probabilities, simulate_league,
    build_features, fit_goal_models, predict_goals,
)


@pytest.fixture(autouse=True)
def no_real_point_deductions(monkeypatch):
    """Synthetic seasons reuse real season numbers; keep the real deductions out of them."""
    import premier_league_predictor as plp
    monkeypatch.setattr(plp, "POINT_DEDUCTIONS", {})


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
    """The goal models must learn that a stronger club scores more and concedes less."""
    from synthetic_demo import make_data
    history, played, _ = make_data()
    features, ratings = build_features(pd.concat([history, played], ignore_index=True))
    models = fit_goal_models(features)
    strong, weak = "Club 01", "Club 20"  # best and worst clubs in the synthetic league
    matches = pd.DataFrame([ratings.features(strong, weak),   # strong club at home
                            ratings.features(weak, strong)])  # weak club at home
    lh, la = predict_goals(models, matches)
    assert np.all(lh > 0) and np.all(la > 0)
    assert lh[0] > lh[1]  # strong club scores more at home than weak club does
    assert la[1] > la[0]  # strong club scores more away than weak club does
    assert lh[0] > la[0]  # strong home club outscores weak visitor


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


def _synthetic_with_renamed_clubs(n_renamed):
    """Synthetic league where n clubs are spelled differently this season."""
    from synthetic_demo import make_data
    history, played, fixtures = make_data()
    renames = {f"Club {i:02d}": f"Renamed {i:02d}" for i in range(1, n_renamed + 1)}
    played = played.replace({"home": renames, "away": renames})
    fixtures = fixtures.replace({"home": renames, "away": renames})
    teams = sorted(set(fixtures.home) | set(fixtures.away))
    return pd.concat([history, played], ignore_index=True), teams


def test_team_history_quiet_for_normal_promotion():
    import warnings
    from premier_league_predictor import check_team_history
    results, teams = _synthetic_with_renamed_clubs(3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning would fail the test
        new_clubs = check_team_history(results, teams, current_season=2026)
    assert new_clubs == ["Renamed 01", "Renamed 02", "Renamed 03"]


def test_team_history_warns_about_likely_name_mismatch():
    import pytest
    from premier_league_predictor import check_team_history
    results, teams = _synthetic_with_renamed_clubs(4)
    with pytest.warns(UserWarning, match="TEAM_ALIASES"):
        new_clubs = check_team_history(results, teams, current_season=2026)
    assert len(new_clubs) == 4


def test_team_history_empty_when_all_clubs_known():
    from premier_league_predictor import check_team_history
    results, teams = _synthetic_with_renamed_clubs(0)
    assert check_team_history(results, teams, current_season=2026) == []


def test_run_end_to_end_with_mocked_download(monkeypatch, tmp_path, capsys):
    """Runs the real-data entry point with the download replaced by synthetic data."""
    import pytest
    import premier_league_predictor as plp
    from synthetic_demo import make_data
    history, played, fixtures = make_data()
    renames = {f"Club {i:02d}": f"Renamed {i:02d}" for i in range(1, 5)}
    played = played.replace({"home": renames, "away": renames})
    fixtures = fixtures.replace({"home": renames, "away": renames})
    results = pd.concat([history, played], ignore_index=True)
    monkeypatch.setattr(plp, "download_data", lambda first, current: (results, fixtures))

    output = tmp_path / "forecast.csv"
    with pytest.warns(UserWarning, match="TEAM_ALIASES"):
        summary = plp.run(str(played.date.max().date()), 200, 2022, 2026, str(output))

    printed = capsys.readouterr().out
    assert "no earlier seasons in the data" in printed
    assert "ROLLING BACKTEST — 3 seasons" in printed
    assert "ROLLING-ORIGIN BACKTEST — 3 seasons x 4 origins" in printed
    assert np.isclose(summary.title_probability.sum(), 1.0)
    assert output.exists()


def _synthetic_features():
    from synthetic_demo import make_data
    history, played, _ = make_data()
    features, _ = build_features(pd.concat([history, played], ignore_index=True))
    return features  # seasons 2022-2025 complete, 2026 partly played


def test_backtest_seasons_for_picks_latest_trainable_seasons():
    import pytest
    from premier_league_predictor import backtest_seasons_for
    rows = pd.DataFrame({"season": [2017, 2018, 2019, 2020, 2021, 2022, 2026]})
    assert backtest_seasons_for(rows, 2026, 3) == [2020, 2021, 2022]
    # Asking for more seasons than exist skips the first one, which has no training data.
    assert backtest_seasons_for(rows, 2026, 20) == [2018, 2019, 2020, 2021, 2022]
    with pytest.raises(ValueError):
        backtest_seasons_for(rows, 2026, 0)
    with pytest.raises(ValueError):
        backtest_seasons_for(pd.DataFrame({"season": [2025]}), 2026, 5)


def test_rolling_backtest_scores_every_season():
    from premier_league_predictor import rolling_backtest
    table = rolling_backtest(_synthetic_features(), [2023, 2024, 2025])
    assert list(table.index) == [2023, 2024, 2025]
    assert (table["matches"] == 380).all()
    assert table["accuracy"].between(0, 1).all()
    # Synthetic clubs differ in strength, so the model should beat the baseline on average.
    assert table["brier"].mean() < table["baseline_brier"].mean()
    assert table["brier_skill"].mean() > 0


def test_backtest_never_trains_on_test_season_or_later(monkeypatch):
    import premier_league_predictor as plp
    trained_up_to = []
    real_fit = plp.fit_goal_models

    def recording_fit(training, *args, **kwargs):
        trained_up_to.append(int(training.season.max()))
        return real_fit(training, *args, **kwargs)

    monkeypatch.setattr(plp, "fit_goal_models", recording_fit)
    plp.rolling_backtest(_synthetic_features(), [2023, 2024, 2025])
    assert trained_up_to == [2022, 2023, 2024]


def test_backtest_row_matches_single_season_evaluation():
    from premier_league_predictor import evaluate_season, rolling_backtest
    features = _synthetic_features()
    row = rolling_backtest(features, [2025]).loc[2025]
    single = evaluate_season(features, 2025)
    assert np.isclose(row["brier"], single["brier"])
    assert np.isclose(row["log_loss"], single["log_loss"])


def _synthetic_results():
    from synthetic_demo import make_data
    history, _, _ = make_data()
    return history  # four complete synthetic seasons, 2022-2025, 10 matches per weekly date


def test_origin_cutoff_counts_rounds_of_matches():
    import pytest
    from premier_league_predictor import origin_cutoff
    season = _synthetic_results().query("season == 2024")
    first = season.date.min()
    assert origin_cutoff(season, 0) == first - pd.Timedelta(days=1)
    cutoff = origin_cutoff(season, 10)
    assert (season.date <= cutoff).sum() == 100
    with pytest.raises(ValueError):
        origin_cutoff(season, 38)  # nothing left to forecast


def test_season_champion_uses_goal_difference_tiebreak():
    from premier_league_predictor import season_champion
    games = pd.DataFrame([
        {"home": "A", "away": "C", "hg": 1, "ag": 0},
        {"home": "B", "away": "C", "hg": 4, "ag": 0},  # A and B level on points; B better GD
    ])
    assert season_champion(games) == "B"


def test_origin_forecast_uses_only_results_known_at_cutoff(monkeypatch):
    import premier_league_predictor as plp
    results = _synthetic_results()
    trained_up_to = []
    real_fit = plp.fit_goal_models

    def recording_fit(training, *args, **kwargs):
        trained_up_to.append(training.date.max())
        return real_fit(training, *args, **kwargs)

    monkeypatch.setattr(plp, "fit_goal_models", recording_fit)
    matches, title = plp.forecast_from_origin(results, 2024, 20, n_sims=200)
    cutoff = title.cutoff.iloc[0]
    assert trained_up_to == [cutoff]  # trained on games through the cutoff, none after
    assert (matches.date > cutoff).all()
    assert len(matches) + title.played.iloc[0] == 380
    assert np.isclose(title.title_probability.sum(), 1.0)
    assert np.isclose(title.baseline_title_probability.sum(), 1.0)
    assert title.champion.sum() == 1


def test_preseason_origin_resets_form_before_forecasting(monkeypatch):
    """Bug guard: at matchweek 0 no game of the new season is known yet, so the ratings
    must still be moved into the new season (fresh form, regressed Elo)."""
    import premier_league_predictor as plp
    seen = []
    real_predict = plp.predict_goals

    def recording_predict(models, X):
        seen.append(X.copy())
        return real_predict(models, X)

    monkeypatch.setattr(plp, "predict_goals", recording_predict)
    plp.forecast_from_origin(_synthetic_results(), 2024, 0, n_sims=100)
    X = seen[-1]  # the last call predicts the remaining fixtures
    assert len(X) == 380
    assert np.allclose(X.home_form_ppg, 1.35)  # the no-games-yet form prior


def test_calibration_error_small_when_forecasts_are_honest():
    from premier_league_predictor import calibration_table, expected_calibration_error
    rng = np.random.default_rng(0)
    probs = rng.dirichlet([3, 2, 2], size=20000)
    honest = np.array([rng.choice(3, p=p) for p in probs])
    assert expected_calibration_error(probs, honest) < 0.01
    # Overconfident: the outcomes are random, whatever the forecast said.
    random_outcomes = rng.choice(3, size=len(probs))
    assert expected_calibration_error(probs, random_outcomes) > 0.05
    table = calibration_table(probs, honest)
    assert (table.groupby("outcome").matches.sum() == len(probs)).all()


def test_title_scores_brier_rank_and_log_floor():
    from premier_league_predictor import title_scores
    title = pd.DataFrame({
        "team": ["A", "B", "C"], "season": 2024, "matchweek": 10, "played": 100,
        "title_probability": [0.7, 0.3, 0.0],
        "baseline_title_probability": [0.0, 0.5, 0.5],
        "champion": [False, True, False],
    })
    row = title_scores(title, n_sims=1000).iloc[0]
    assert row.champion == "B"
    assert np.isclose(row.title_brier, 0.7**2 + 0.7**2 + 0)
    assert row.champion_rank == 2
    assert np.isclose(row.title_log_loss, -np.log(0.3))
    assert row.baseline_champion_rank == 1  # tied favourites both count as rank 1
    # A real champion with probability 0 gets a finite score from the half-simulation floor.
    title["champion"] = [False, False, True]
    assert np.isclose(title_scores(title, n_sims=1000).iloc[0].title_log_loss, -np.log(0.0005))


def test_rolling_origin_backtest_beats_baseline_preseason():
    from premier_league_predictor import match_scores, rolling_origin_backtest
    matches, titles = rolling_origin_backtest(_synthetic_results(), [2023, 2024, 2025],
                                              matchweeks=[0, 19], n_sims=300)
    assert len(titles) == 6
    assert set(matches.matchweek) == {0, 19}
    scores = match_scores(matches)
    assert (scores.brier < scores.baseline_brier).all()
    # Pre-season the baseline gives every club 1/20; real team strength must do better.
    preseason = titles.query("matchweek == 0")
    assert preseason.title_brier.mean() < preseason.baseline_title_brier.mean()


def test_cli_origin_matchweeks_can_be_switched_off():
    from premier_league_predictor import build_parser
    assert build_parser().parse_args([]).origin_matchweeks == [0, 10, 20, 30]
    assert build_parser().parse_args(["--origin-matchweeks"]).origin_matchweeks == []
    assert build_parser().parse_args(["--origin-matchweeks", "5", "25"]).origin_matchweeks == [5, 25]


def test_head_to_head_breaks_exact_tie_before_random():
    """A and B both finish on 6 points, GD +2, 4 scored; A won their meeting, so A is champion."""
    from premier_league_predictor import season_champion
    games = pd.DataFrame([
        {"home": "A", "away": "B", "hg": 2, "ag": 1},  # the head-to-head
        {"home": "A", "away": "C", "hg": 2, "ag": 1},
        {"home": "B", "away": "C", "hg": 2, "ag": 0},
        {"home": "C", "away": "B", "hg": 0, "ag": 1},
    ])
    with pytest.warns(UserWarning, match="head-to-head"):
        assert season_champion(games) == "A"


def test_head_to_head_away_goals_after_head_to_head_points():
    from premier_league_predictor import head_to_head
    results = {(0, 1): (1, 1), (1, 0): (2, 2)}  # level on h2h points; club 0 scored 2 away
    points, away = head_to_head([0, 1], lambda h, a: results.get((h, a)))
    assert points == {0: 2, 1: 2}
    assert away == {0: 2, 1: 1}


def test_simulation_uses_head_to_head_and_reports_change():
    """Two clubs, all games played, exactly level except the head-to-head result."""
    teams = ["A", "B"]
    played = pd.DataFrame([{"home": "A", "away": "B", "hg": 3, "ag": 1},
                           {"home": "B", "away": "A", "hg": 2, "ag": 0}])  # h2h pts 3-3
    standings = pd.DataFrame({"points": [3, 3], "gf": [3, 3], "ga": [3, 3],
                              "played": [2, 2]}, index=teams)
    none_left = pd.DataFrame(columns=["home", "away"])
    # Level on h2h points too; B scored 1 away vs A's 0, so B wins on h2h away goals.
    summary = simulate_league(teams, standings, none_left, np.array([]), np.array([]),
                              n_sims=400, seed=1, played=played)
    assert summary.iloc[0].team == "B" and summary.iloc[0].title_probability == 1.0
    # Without head-to-head the champion is a coin flip, so the rule changed about half.
    assert 0.3 < summary.attrs["tiebreak_changed_champion"] < 0.7
    coin = simulate_league(teams, standings, none_left, np.array([]), np.array([]),
                           n_sims=400, seed=1)
    assert 0.3 < coin.title_probability.iloc[0] < 0.7
    assert coin.attrs["tiebreak_changed_champion"] == 0.0


def test_point_deductions_are_dated(monkeypatch):
    import premier_league_predictor as plp
    monkeypatch.setattr(plp, "POINT_DEDUCTIONS", {2023: [
        ("2023-11-17", "Everton", 10), ("2024-02-26", "Everton", -4),
        ("2024-03-18", "Nott'm Forest", 4)]})
    assert plp.deductions_as_of(2023, pd.Timestamp("2023-11-16")) == {}
    assert plp.deductions_as_of(2023, pd.Timestamp("2023-12-01")) == {"Everton": 10}
    assert plp.deductions_as_of(2023) == {"Everton": 6, "Nott'm Forest": 4}
    assert plp.deductions_as_of(2019) == {}


def test_deduction_lowers_standings_and_can_change_champion():
    from premier_league_predictor import current_standings, season_champion
    games = pd.DataFrame([{"home": "A", "away": "B", "hg": 1, "ag": 0}])
    table = current_standings(games, ["A", "B"], {"A": 4})
    assert table.loc["A", "points"] == -1
    assert season_champion(games) == "A"
    assert season_champion(games, {"A": 4}) == "B"
    with pytest.raises(ValueError, match="not in this season"):
        current_standings(games, ["A", "B"], {"Typo FC": 3})


def test_real_deduction_table_names_match_real_club_spellings():
    """Names in POINT_DEDUCTIONS must match the cleaned football-data spellings."""
    import importlib
    import premier_league_predictor as plp
    real = importlib.reload(plp).POINT_DEDUCTIONS  # bypass the autouse fixture's empty table
    names = {team for events in real.values() for _, team, _ in events}
    assert names == {"Everton", "Nott'm Forest"}
    assert all(plp.clean_name(n) == n for n in names)


def test_dixon_coles_probabilities_match_brute_force_score_grid():
    from premier_league_predictor import score_matrix
    lh, la = np.array([0.8, 1.6, 2.9]), np.array([0.7, 1.1, 0.4])
    assert np.allclose(result_probabilities(lh, la, 0.0), result_probabilities(lh, la))
    p = result_probabilities(lh, la, rho=-0.15)
    for k in range(3):
        grid = score_matrix(lh[k], la[k], rho=-0.15)
        brute = [np.tril(grid, -1).sum(), np.trace(grid), np.triu(grid, 1).sum()]
        assert np.allclose(p[k], brute, atol=1e-6)
    # Negative rho means more draws than independent goals give.
    assert (p[:, 1] > result_probabilities(lh, la)[:, 1]).all()


def test_sampled_scores_follow_dixon_coles_grid():
    from premier_league_predictor import sample_scores, score_matrix
    rng = np.random.default_rng(3)
    hg, ag = sample_scores(1.2, 0.9, -0.2, 200_000, rng)
    grid = score_matrix(1.2, 0.9, -0.2)
    for i, j in [(0, 0), (1, 1), (1, 0), (0, 1), (2, 1)]:
        assert abs(np.mean((hg == i) & (ag == j)) - grid[i, j]) < 0.004


def test_fit_dixon_coles_rho_recovers_true_value():
    from premier_league_predictor import fit_dixon_coles_rho, sample_scores
    rng = np.random.default_rng(5)
    parts = []
    for lh, la in [(1.0, 0.8), (1.5, 1.1), (2.2, 0.7), (1.3, 1.4)]:
        hg, ag = sample_scores(lh, la, -0.12, 10_000, rng)
        parts.append(pd.DataFrame({"lh": lh, "la": la, "hg": hg, "ag": ag}))
    data = pd.concat(parts)
    rho = fit_dixon_coles_rho(data.lh, data.la, data.hg, data.ag)
    assert abs(rho - (-0.12)) < 0.03


def test_independent_synthetic_goals_give_rho_near_zero():
    from premier_league_predictor import fit_low_score_correction
    features = _synthetic_features()
    rho = fit_low_score_correction(fit_goal_models(features), features)
    assert abs(rho) < 0.06


def test_simulation_with_rho_is_valid():
    from synthetic_demo import make_data
    from premier_league_predictor import prepare_schedule
    historical, current, fixtures = make_data()
    teams, completed, remaining = prepare_schedule(
        pd.concat([historical, current], ignore_index=True), fixtures,
        current.date.max(), current_season=2026)
    n = len(remaining)
    title = simulate_league(teams, current_standings(completed, teams), remaining,
                            np.full(n, 1.5), np.full(n, 1.1), n_sims=200, seed=4,
                            played=completed, rho=-0.1)
    assert np.isclose(title.title_probability.sum(), 1.0)
    assert (title.expected_final_points >= title.current_points).all()


def test_cli_dixon_coles_off_by_default():
    from premier_league_predictor import build_parser
    assert build_parser().parse_args([]).dixon_coles is False
    assert build_parser().parse_args(["--dixon-coles"]).dixon_coles is True


def test_origin_forecast_with_dixon_coles_runs():
    import premier_league_predictor as plp
    matches, title = plp.forecast_from_origin(_synthetic_results(), 2024, 20, n_sims=200,
                                              settings=plp.ModelSettings(dixon_coles=True))
    probs = matches[["p_home", "p_draw", "p_away"]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1)
    assert np.isclose(title.title_probability.sum(), 1.0)


def test_preseason_as_of_forecast_resets_form(monkeypatch):
    """Bug guard: run() with --as-of before the season's first match must move the ratings
    into the new season (fresh form, regressed Elo), like the backtest does."""
    import premier_league_predictor as plp
    from synthetic_demo import make_data
    history, played, fixtures = make_data()
    monkeypatch.setattr(plp, "download_data",
                        lambda first, current: (pd.concat([history, played], ignore_index=True),
                                                fixtures))
    seen = []
    real_predict = plp.predict_goals

    def recording_predict(models, X):
        seen.append(X.copy())
        return real_predict(models, X)

    monkeypatch.setattr(plp, "predict_goals", recording_predict)
    before_season = str((fixtures.date.min() - pd.Timedelta(days=1)).date())
    plp.run(before_season, 100, 2022, 2026, None, backtest_seasons=1, origin_matchweeks=())
    X = seen[-1]
    assert len(X) == 380
    assert np.allclose(X.home_form_ppg, 1.35)


def test_simulated_ratings_match_live_ratings_day_by_day():
    """The vectorized ratings used by the path simulation must update exactly like LiveRatings."""
    import copy
    from premier_league_predictor import FEATURES, SimulatedRatings
    results = _synthetic_results()
    before = results.loc[(results.season < 2025) | (results.date < "2025-10-01")]
    after = results.loc[(results.season == 2025) & (results.date >= "2025-10-01")]
    _, live = build_features(before)
    teams = sorted(set(results.home) | set(results.away))
    idx = {t: i for i, t in enumerate(teams)}
    sim = SimulatedRatings(copy.deepcopy(live), teams, n_sims=3)
    for _, day in list(after.groupby("date"))[:12]:
        h = np.array([idx[t] for t in day.home])
        a = np.array([idx[t] for t in day.away])
        expected = np.array([[live.features(r.home, r.away)[f] for f in FEATURES]
                             for r in day.itertuples()])
        got = sim.features(h, a)
        for s in range(3):  # every simulation saw the same results, so all match
            assert np.allclose(got[s], expected)
        for r in day.itertuples():
            live.record(r.home, r.away, r.hg, r.ag)
        goals = lambda col: np.tile(day[col].to_numpy(), (3, 1))
        sim.record(h, a, goals("hg"), goals("ag"))


def test_poisson_rates_equal_predict_goals():
    from premier_league_predictor import FEATURES, poisson_rates
    features = _synthetic_features()
    models = fit_goal_models(features)
    lh, la = predict_goals(models, features)
    X = features[FEATURES].to_numpy()
    assert np.allclose(poisson_rates(models[0], X), lh)
    assert np.allclose(poisson_rates(models[1], X[None, :, :])[0], la)  # extra leading axis


def test_vectorized_dixon_coles_sampler_matches_grid():
    from premier_league_predictor import sample_score_pairs, score_matrix
    rng = np.random.default_rng(8)
    lh, la = np.full((400, 500), 1.1), np.full((400, 500), 0.9)
    hg, ag = sample_score_pairs(lh, la, -0.2, rng)
    assert hg.shape == lh.shape
    grid = score_matrix(1.1, 0.9, -0.2)
    for i, j in [(0, 0), (1, 1), (1, 0), (0, 1), (2, 0)]:
        assert abs(np.mean((hg == i) & (ag == j)) - grid[i, j]) < 0.004


def _path_inputs():
    from synthetic_demo import make_data
    from premier_league_predictor import prepare_schedule
    history, played, fixtures = make_data()
    observed = pd.concat([history, played], ignore_index=True)
    features, ratings = build_features(observed)
    teams, completed, remaining = prepare_schedule(observed, fixtures, played.date.max(), 2026)
    return teams, current_standings(completed, teams), remaining, fit_goal_models(features), \
        ratings, completed


def test_path_simulation_is_valid_and_reports_match_probabilities():
    from premier_league_predictor import simulate_league_path
    teams, standings, remaining, models, ratings, completed = _path_inputs()
    elo_before = dict(ratings.elo)
    title = simulate_league_path(teams, standings, remaining, models, ratings, n_sims=300,
                                 seed=2, played=completed, match_probabilities=True)
    assert np.isclose(title.title_probability.sum(), 1.0)
    assert (title.expected_final_points >= title.current_points).all()
    probs = title.attrs["match_probabilities"]
    assert probs.shape == (len(remaining), 3) and np.allclose(probs.sum(axis=1), 1)
    assert dict(ratings.elo) == elo_before  # the real ratings are left untouched
    # The first day's matches see only real results, so they match the fixed forecast.
    first_day = (remaining.date == remaining.date.min()).to_numpy()
    X = pd.DataFrame([ratings.features(r.home, r.away) for r in remaining.itertuples()])
    fixed = result_probabilities(*predict_goals(models, X))
    assert np.allclose(probs[first_day], fixed[first_day])
    assert not np.allclose(probs[~first_day], fixed[~first_day])  # later ones have moved


def test_path_simulation_spreads_outcomes_more_than_fixed_ratings():
    """Ratings that react to simulated results let streaks compound, so final points vary
    more than with frozen ratings (the point of path-dependent simulation)."""
    from premier_league_predictor import simulate_league_path
    teams, standings, remaining, models, ratings, completed = _path_inputs()
    X = pd.DataFrame([ratings.features(r.home, r.away) for r in remaining.itertuples()])
    lh, la = predict_goals(models, X)
    fixed = simulate_league(teams, standings, remaining, lh, la, n_sims=2000, seed=3)
    path = simulate_league_path(teams, standings, remaining, models, ratings, n_sims=2000, seed=3)
    spread = lambda t: (t.p95_points - t.p05_points).mean()
    assert spread(path) > spread(fixed)


def test_origin_forecast_with_path_simulation_uses_averaged_match_probabilities():
    import premier_league_predictor as plp
    results = _synthetic_results()
    fixed, _ = plp.forecast_from_origin(results, 2024, 10, n_sims=200, path_simulation=False)
    path, title = plp.forecast_from_origin(results, 2024, 10, n_sims=200)  # path is default
    cols = ["p_home", "p_draw", "p_away"]
    assert np.allclose(path[cols].sum(axis=1), 1)
    assert np.isclose(title.title_probability.sum(), 1.0)
    first_day = (path.date == path.date.min()).to_numpy()
    assert np.allclose(path.loc[first_day, cols], fixed.loc[first_day, cols])
    assert not np.allclose(path.loc[~first_day, cols], fixed.loc[~first_day, cols])


def test_cli_path_simulation_on_by_default():
    from premier_league_predictor import build_parser
    assert build_parser().parse_args([]).path_simulation is True
    assert build_parser().parse_args(["--fixed-ratings"]).path_simulation is False


def test_time_decay_weights_halve_every_half_life():
    from premier_league_predictor import time_decay_weights
    dates = pd.Series(pd.to_datetime(["2024-01-01", "2023-01-01", "2022-01-01"]))
    w = time_decay_weights(dates, 365)
    assert np.isclose(w[0], 1) and np.isclose(w[1], 0.5) and np.isclose(w[2], 0.5**(730 / 365))
    assert time_decay_weights(dates, None) is None


def test_fit_goal_models_applies_time_decay_weights():
    """Older seasons with many more goals should matter less with a short half-life."""
    features = _synthetic_features()
    old = features.season < 2025
    inflated = features.copy()
    inflated.loc[old, "hg"] += 3
    plain = fit_goal_models(inflated)
    decayed = fit_goal_models(inflated, half_life_days=60)
    recent = features.loc[~old]
    true_mean = recent.hg.mean()
    assert abs(predict_goals(decayed, recent)[0].mean() - true_mean) < \
        abs(predict_goals(plain, recent)[0].mean() - true_mean)


def test_predict_goals_uses_the_features_the_model_was_fitted_on():
    from premier_league_predictor import FEATURE_SETS, model_features
    features = _synthetic_features()
    models = fit_goal_models(features, FEATURE_SETS["all"])
    assert model_features(models) == list(FEATURE_SETS["all"])
    lh, la = predict_goals(models, features)
    assert len(lh) == len(features) and np.all(lh > 0)


def test_rest_days_count_from_last_match_and_reset_each_season():
    from premier_league_predictor import MAX_REST_DAYS, LiveRatings
    r = LiveRatings()
    r.start_season(2024)
    assert r.rest_days("A", pd.Timestamp("2024-08-10")) == MAX_REST_DAYS  # first match
    r.record("A", "B", 1, 0, pd.Timestamp("2024-08-10"))
    assert r.features("A", "C", pd.Timestamp("2024-08-14"))["home_rest_days"] == 4
    assert r.features("C", "B", pd.Timestamp("2024-08-14"))["away_rest_days"] == 4
    assert r.rest_days("A", pd.Timestamp("2024-09-30")) == MAX_REST_DAYS  # capped
    r.start_season(2025)
    assert r.rest_days("A", pd.Timestamp("2025-08-12")) == MAX_REST_DAYS


def test_fixture_rest_days_come_from_the_schedule():
    from premier_league_predictor import LiveRatings, fixture_rest_days
    r = LiveRatings()
    r.start_season(2024)
    r.record("A", "B", 1, 0, pd.Timestamp("2024-08-10"))
    future = pd.DataFrame({"date": pd.to_datetime(["2024-08-17", "2024-08-13"]),
                           "home": ["A", "C"], "away": ["C", "B"]})  # deliberately unsorted
    home_rest, away_rest = fixture_rest_days(future, r)
    # C plays on the 13th (fresh: 14) and again on the 17th (4 days); A rested since the 10th.
    assert list(home_rest) == [7, 14]
    assert list(away_rest) == [4, 3]


def test_shot_form_uses_shots_on_target_and_ignores_missing_values():
    from premier_league_predictor import SOT_PRIOR, TeamHistory
    h = TeamHistory()
    assert h.shot_stats() == (SOT_PRIOR, SOT_PRIOR)
    h.add(3, 2, 0, sot_for=8, sot_against=2)
    h.add(1, 1, 1, sot_for=np.nan, sot_against=np.nan)  # no shots data for this match
    assert np.isclose(h.shot_stats()[0], (8 + 4 * SOT_PRIOR) / 5)
    assert np.isclose(h.shot_stats()[1], (2 + 4 * SOT_PRIOR) / 5)


def test_build_features_shot_form_is_pre_match_only():
    rows = pd.DataFrame([
        {"season": 2024, "date": pd.Timestamp("2024-08-17"), "home": "A", "away": "B",
         "hg": 1, "ag": 0, "hst": 9, "ast": 1},
        {"season": 2024, "date": pd.Timestamp("2024-08-24"), "home": "A", "away": "C",
         "hg": 0, "ag": 0, "hst": 3, "ast": 3},
    ])
    from premier_league_predictor import SOT_PRIOR
    features, _ = build_features(rows)
    assert features.loc[0, "home_form_sot_for"] == SOT_PRIOR  # nothing known yet
    assert np.isclose(features.loc[1, "home_form_sot_for"], (9 + 4 * SOT_PRIOR) / 5)
    assert features.loc[1, "home_rest_days"] == 7


def test_simulated_ratings_extended_features_match_live_on_first_day():
    import copy
    from premier_league_predictor import FEATURE_SETS, SimulatedRatings
    results = _synthetic_results().copy()
    rng = np.random.default_rng(0)
    results["hst"], results["ast"] = rng.poisson(5, len(results)), rng.poisson(4, len(results))
    before = results.loc[(results.season < 2025) | (results.date < "2025-10-01")]
    day = results.loc[results.date == results.loc[results.date >= "2025-10-01", "date"].min()]
    _, live = build_features(before)
    teams = sorted(set(results.home))
    idx = {t: i for i, t in enumerate(teams)}
    names = list(FEATURE_SETS["all"])
    sim = SimulatedRatings(copy.deepcopy(live), teams, n_sims=2)
    date = day.date.iloc[0]
    expected = np.array([[live.features(r.home, r.away, date)[n] for n in names]
                         for r in day.itertuples()])
    rest_h = np.array([live.rest_days(t, date) for t in day.home])
    rest_a = np.array([live.rest_days(t, date) for t in day.away])
    got = sim.features(np.array([idx[t] for t in day.home]), np.array([idx[t] for t in day.away]),
                       names, rest_h, rest_a)
    assert np.allclose(got[0], expected) and np.allclose(got[1], expected)


def test_origin_forecast_with_all_features_and_decay_runs():
    import premier_league_predictor as plp
    settings = plp.ModelSettings(features=plp.FEATURE_SETS["all"], half_life_days=365)
    for path in (True, False):
        matches, title = plp.forecast_from_origin(_synthetic_results(), 2024, 10, n_sims=200,
                                                  settings=settings, path_simulation=path)
        assert np.allclose(matches[["p_home", "p_draw", "p_away"]].sum(axis=1), 1)
        assert np.isclose(title.title_probability.sum(), 1.0)


def test_cli_builds_model_settings():
    from premier_league_predictor import FEATURE_SETS, ModelSettings, build_parser, settings_from_args
    # The command line defaults to the hierarchical model, the best in the comparison.
    assert settings_from_args(build_parser().parse_args([])) == ModelSettings(model="hierarchical")
    assert settings_from_args(build_parser().parse_args(["--model", "glm"])) == ModelSettings()
    args = build_parser().parse_args(["--model", "glm", "--features", "shots",
                                      "--half-life-days", "730", "--dixon-coles"])
    assert settings_from_args(args) == ModelSettings(FEATURE_SETS["shots"], 730.0, True)


def test_warns_when_shots_model_has_no_current_shots():
    import warnings
    from premier_league_predictor import FEATURE_SETS, ModelSettings, check_shots_available
    played = pd.DataFrame({"hst": [np.nan, np.nan, 5.0], "ast": [np.nan, np.nan, 2.0]})
    with pytest.warns(UserWarning, match="--features base"):
        check_shots_available(played, ModelSettings(features=FEATURE_SETS["shots"]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_shots_available(played, ModelSettings())  # base model does not need shots


def test_download_reads_shots_and_tolerates_missing_columns(monkeypatch):
    import premier_league_predictor as plp
    hist_with = pd.DataFrame({"Date": ["17/08/2024"], "HomeTeam": ["Arsenal"],
                              "AwayTeam": ["Wolves"], "FTHG": [2], "FTAG": [0],
                              "HST": [7], "AST": [2]})
    hist_without = hist_with.drop(columns=["HST", "AST"]).assign(Date="17/08/2023")
    current = pd.DataFrame({"date": ["2025-08-16"], "home": ["Arsenal"], "away": ["Wolves"],
                            "ft_home": [1], "ft_away": [1]})  # no shots columns at all
    fixtures = pd.DataFrame({"date": ["2025-08-23"], "home": ["Wolves"], "away": ["Arsenal"]})

    def fake_read_csv(url, **kwargs):
        if "fixtures_" in url:
            return fixtures.copy()
        if "results_" in url:
            return current.copy()
        return (hist_without if "/2324/" in url else hist_with).copy()

    monkeypatch.setattr(plp.pd, "read_csv", fake_read_csv)
    results, _ = plp.download_data(2023, 2025)
    by_season = results.set_index("season")
    assert by_season.loc[2024, "hst"] == 7 and by_season.loc[2024, "ast"] == 2
    assert np.isnan(by_season.loc[2023, "hst"]) and np.isnan(by_season.loc[2025, "hst"])


def test_hierarchical_gradient_matches_numerical(monkeypatch):
    """L-BFGS relies on the hand-written gradient; check it against finite differences."""
    from scipy.optimize import approx_fprime
    import premier_league_predictor as plp
    captured = {}
    real_minimize = plp.minimize

    def spy(fun, x0, **kwargs):
        captured["fun"], captured["size"] = fun, x0.size
        return real_minimize(fun, x0, **kwargs)

    monkeypatch.setattr(plp, "minimize", spy)
    results = _synthetic_results()
    results = results.loc[~((results.season == 2023) &
                            results.home.isin(["Club 19", "Club 20"]))]  # creates "promotions"
    plp.fit_team_strengths(results, 2025, sorted(set(results.home)))
    x = np.random.default_rng(0).normal(0, 0.2, captured["size"])
    value, grad = captured["fun"](x)
    numerical = approx_fprime(x, lambda t: captured["fun"](t)[0], 1e-6)
    assert np.max(np.abs(numerical - grad)) < 1e-5 * np.max(np.abs(numerical))


def test_hierarchical_recovers_synthetic_strengths():
    from scipy.stats import spearmanr
    from premier_league_predictor import fit_team_strengths
    results = _synthetic_results()
    teams = sorted(set(results.home))
    st = fit_team_strengths(results, 2025, teams)
    true_skill = np.linspace(0.48, -0.48, 20)  # Club 01 strongest, as in synthetic_demo
    assert spearmanr([st.attack[t] for t in teams], true_skill).statistic > 0.8
    assert spearmanr([st.defence[t] for t in teams], true_skill).statistic > 0.8
    assert abs(st.home - 0.26) < 0.06  # synthetic home effect: 0.31 + 0.15 - 0.20


def test_promoted_clubs_borrow_strength_from_earlier_promoted_clubs():
    """If promoted clubs have always been weak, a new promoted club starts weak too."""
    from premier_league_predictor import fit_team_strengths
    rng = np.random.default_rng(1)
    rows = []
    for season in range(2020, 2025):
        regulars = [f"R{i}" for i in range(6)]
        promoted = [f"P{season}_{i}" for i in range(2)]  # new clubs every season
        for h in regulars + promoted:
            for a in regulars + promoted:
                if h != a:
                    weak_h, weak_a = h.startswith("P"), a.startswith("P")
                    rows.append({"season": season, "date": pd.Timestamp(f"{season}-09-01"),
                                 "home": h, "away": a,
                                 "hg": rng.poisson(1.5 * (0.5 if weak_h else 1) * (1.6 if weak_a else 1)),
                                 "ag": rng.poisson(1.1 * (0.5 if weak_a else 1) * (1.6 if weak_h else 1))})
    results = pd.DataFrame(rows)
    teams = [f"R{i}" for i in range(6)] + ["Newcomer"]
    st = fit_team_strengths(results, 2025, teams)  # pre-season: no 2025 matches yet
    assert st.promoted_attack < -0.2 and st.promoted_defence < -0.2
    assert st.attack["Newcomer"] < min(st.attack[f"R{i}"] for i in range(6))
    lh, la = st.predict(pd.DataFrame({"home": ["R0", "Newcomer"], "away": ["Newcomer", "R0"]}))
    assert lh[0] > lh[1] and la[1] > la[0]


def test_hierarchical_forecast_uses_only_results_known_at_cutoff(monkeypatch):
    import premier_league_predictor as plp
    seen = []
    real_fit = plp.fit_team_strengths

    def recording_fit(results, season, teams, prior=None):
        seen.append((results.date.max(), len(teams)))
        return real_fit(results, season, teams, prior)

    monkeypatch.setattr(plp, "fit_team_strengths", recording_fit)
    settings = plp.ModelSettings(model="hierarchical")
    matches, title = plp.forecast_from_origin(_synthetic_results(), 2024, 20, n_sims=200,
                                              settings=settings)  # path flag is ignored
    assert seen == [(title.cutoff.iloc[0], 20)]
    assert np.allclose(matches[["p_home", "p_draw", "p_away"]].sum(axis=1), 1)
    assert np.isclose(title.title_probability.sum(), 1.0)
    # Pre-season, with no match of the season known yet, it still forecasts every club.
    _, preseason = plp.forecast_from_origin(_synthetic_results(), 2024, 0, n_sims=200,
                                            settings=settings)
    assert len(preseason) == 20


def test_season_backtest_refuses_hierarchical_model():
    import premier_league_predictor as plp
    with pytest.raises(ValueError, match="rolling-origin"):
        plp.evaluate_season(_synthetic_features(), 2025,
                            plp.ModelSettings(model="hierarchical"))


def test_run_end_to_end_with_hierarchical_model(monkeypatch, capsys):
    import premier_league_predictor as plp
    from synthetic_demo import make_data
    history, played, fixtures = make_data()
    monkeypatch.setattr(plp, "download_data",
                        lambda first, current: (pd.concat([history, played], ignore_index=True),
                                                fixtures))
    summary = plp.run(str(played.date.max().date()), 200, 2022, 2026, None,
                      backtest_seasons=1, origin_matchweeks=(10,), backtest_simulations=100,
                      settings=plp.ModelSettings(model="hierarchical"))
    printed = capsys.readouterr().out
    assert "Season backtest skipped" in printed
    assert "ROLLING-ORIGIN BACKTEST" in printed
    assert np.isclose(summary.title_probability.sum(), 1.0)
    args = plp.build_parser().parse_args(["--model", "hierarchical"])
    assert plp.settings_from_args(args).model == "hierarchical"


@pytest.mark.parametrize("name", ["logistic", "xgboost", "catboost"])
def test_classifiers_learn_that_stronger_clubs_win_more(name):
    from premier_league_predictor import ModelSettings, classifier_probabilities, fit_classifier
    from synthetic_demo import make_data
    history, played, _ = make_data()
    features, ratings = build_features(pd.concat([history, played], ignore_index=True))
    settings = ModelSettings(model=name)
    classifier = fit_classifier(features, settings)
    matches = pd.DataFrame([ratings.features("Club 01", "Club 20"),
                            ratings.features("Club 20", "Club 01")])
    p = classifier_probabilities(classifier, matches, settings.features)
    assert p.shape == (2, 3) and np.allclose(p.sum(axis=1), 1)
    assert p[0, 0] > p[1, 0]  # strong club at home wins more often than weak club at home
    assert p[1, 2] > p[0, 2]  # and strong visitor wins more often than weak visitor


def test_outcome_simulation_follows_classifier_and_keeps_scorelines_consistent():
    from premier_league_predictor import simulate_league_outcomes
    import premier_league_predictor as plp
    teams = ["A", "B"]
    standings = pd.DataFrame({"points": [0, 0], "gf": [0, 0], "ga": [0, 0], "played": [0, 0]},
                             index=teams)
    future = pd.DataFrame({"date": pd.to_datetime(["2024-08-10", "2024-08-17"]),
                           "home": ["A", "B"], "away": ["B", "A"]})
    captured = {}
    real = plp.summarize_simulations

    def spy(teams, standings, future, hg, ag, rng, played=None):
        captured["hg"], captured["ag"] = hg, ag
        return real(teams, standings, future, hg, ag, rng, played)

    plp.summarize_simulations = spy
    try:
        probs = np.array([[1.0, 0.0, 0.0], [0.2, 0.3, 0.5]])
        title = simulate_league_outcomes(teams, standings, future, probs,
                                         np.array([1.4, 1.4]), np.array([1.1, 1.1]),
                                         n_sims=20000, seed=5)
    finally:
        plp.summarize_simulations = real
    hg, ag = captured["hg"], captured["ag"]
    assert (hg[0] > ag[0]).all()  # a certain home win is always a home win
    shares = [np.mean(hg[1] > ag[1]), np.mean(hg[1] == ag[1]), np.mean(hg[1] < ag[1])]
    assert np.allclose(shares, probs[1], atol=0.01)
    assert np.isclose(title.title_probability.sum(), 1.0)


def test_classifier_origin_forecast_trains_only_on_known_results(monkeypatch):
    import premier_league_predictor as plp
    seen = []
    real_fit = plp.fit_classifier

    def recording_fit(training, settings, params=None):
        seen.append(training.date.max())
        return real_fit(training, settings, params)

    monkeypatch.setattr(plp, "fit_classifier", recording_fit)
    matches, title = plp.forecast_from_origin(_synthetic_results(), 2024, 20, n_sims=200,
                                              settings=plp.ModelSettings(model="logistic"))
    assert seen == [title.cutoff.iloc[0]]
    assert np.allclose(matches[["p_home", "p_draw", "p_away"]].sum(axis=1), 1)
    assert np.isclose(title.title_probability.sum(), 1.0)


def test_season_backtest_works_for_classifiers():
    import premier_league_predictor as plp
    score = plp.evaluate_season(_synthetic_features(), 2025, plp.ModelSettings(model="logistic"))
    assert score["matches"] == 380 and score["log_loss"] < score["baseline_log_loss"]


def test_compare_models_scores_every_candidate_on_the_same_backtest():
    import premier_league_predictor as plp
    candidates = {"glm": (plp.ModelSettings(), False),
                  "logistic": (plp.ModelSettings(model="logistic"), False)}
    table = plp.compare_models(_synthetic_results(), [2024, 2025], matchweeks=[10],
                               n_sims=100, candidates=candidates)
    assert list(table.index) == ["baseline (average goals)", "glm", "logistic"]
    assert (table.loc[["glm", "logistic"], "match_log_loss"] <
            table.loc["baseline (average goals)", "match_log_loss"]).all()
    assert table["favourite_won"].between(0, 1).all()
    assert set(plp.model_candidates()) == {"glm, fixed ratings", "glm, path simulation",
                                           "hierarchical", "logistic", "xgboost", "catboost"}


def test_cli_model_choices_and_compare_flag():
    from premier_league_predictor import build_parser, settings_from_args
    args = build_parser().parse_args(["--model", "xgboost", "--compare-models"])
    assert settings_from_args(args).model == "xgboost" and args.compare_models
    assert build_parser().parse_args([]).compare_models is False


def _small_simulation(n_sims=3000):
    from synthetic_demo import make_data
    from premier_league_predictor import prepare_schedule
    history, current_played, current_fixtures = make_data()
    observed = pd.concat([history, current_played], ignore_index=True)
    teams, completed, remaining = prepare_schedule(
        observed, current_fixtures, current_played.date.max(), current_season=2026)
    _, ratings = build_features(observed)
    home_model, away_model = fit_goal_models(build_features(history)[0])
    from premier_league_predictor import fixture_features
    lh, la = predict_goals((home_model, away_model), fixture_features(remaining, ratings))
    standings = current_standings(completed, teams)
    return simulate_league(teams, standings, remaining, lh, la, n_sims=n_sims, seed=1,
                           played=completed), standings, remaining


def test_finish_probabilities_add_up_across_clubs():
    summary, _, _ = _small_simulation()
    # Every simulated season has exactly 4 top-four clubs, 10 top-half and 3 relegated.
    assert np.isclose(summary.top_four_probability.sum(), 4)
    assert np.isclose(summary.top_half_probability.sum(), 10)
    assert np.isclose(summary.relegation_probability.sum(), 3)
    assert summary.relegation_probability.between(0, 1).all()


def test_simulated_tables_match_the_summary():
    summary, standings, remaining = _small_simulation()
    tables = summary.attrs["tables"]
    distribution = tables.finish_distribution()
    assert np.allclose(distribution.sum(axis=1), 1) and np.allclose(distribution.sum(axis=0), 1)
    for row in summary.itertuples():
        club = tables.team(row.team)
        assert np.isclose(club.points.mean(), row.expected_final_points)
        assert np.isclose((club.position > 17).mean(), row.relegation_probability)
        # Wins in the remaining fixtures are worth 3 points each, and never more than
        # the club has games left.
        games_left = ((remaining.home == row.team) | (remaining.away == row.team)).sum()
        gained = club.points - standings.loc[row.team, "points"]
        assert (gained >= 3 * club.remaining_wins).all()
        assert (club.remaining_wins <= games_left).all()


def test_summaries_with_simulated_tables_can_still_be_merged():
    # Regression: pandas 3 compares attrs with == when merging, which failed on the
    # numpy arrays inside the simulated tables.
    first, _, _ = _small_simulation(n_sims=200)
    second, _, _ = _small_simulation(n_sims=200)
    merged = first[["team", "title_probability"]].merge(
        second[["team", "title_probability"]], on="team")
    assert len(merged) == 20


def test_final_table_ranks_points_then_goal_difference():
    from premier_league_predictor import final_table
    results = pd.DataFrame([
        {"home": "A", "away": "B", "hg": 1, "ag": 0}, {"home": "B", "away": "A", "hg": 1, "ag": 0},
        {"home": "A", "away": "C", "hg": 3, "ag": 0}, {"home": "C", "away": "A", "hg": 0, "ag": 0},
        {"home": "B", "away": "C", "hg": 1, "ag": 0}, {"home": "C", "away": "B", "hg": 0, "ag": 0},
    ])
    table = final_table(results)
    # A and B both have 7 points; A's goal difference (+3) beats B's (+1).
    assert table.team.tolist() == ["A", "B", "C"]
    assert table.points.tolist() == [7, 7, 2] and table.position.tolist() == [1, 2, 3]
    assert final_table(results, {"A": 1}).team.tolist() == ["B", "A", "C"]


def test_club_backtest_has_every_club_with_its_real_finish():
    import premier_league_predictor as plp
    results = _synthetic_results()
    clubs = plp.club_forecast_backtest(results, [2024, 2025], matchweeks=[10, 20], n_sims=300,
                                       path_simulation=False)
    assert len(clubs) == 2 * 2 * 20
    for (season, _), group in clubs.groupby(["season", "matchweek"]):
        final = plp.final_table(results[results.season == season]).set_index("team")
        assert sorted(group.final_position) == list(range(1, 21))
        assert group.set_index("team").final_points.sort_index().equals(final.points.sort_index())
        assert np.isclose(group.relegation_probability.sum(), 3)
        assert group.loc[group.champion, "final_position"].tolist() == [1]
    scores = plp.finish_scores(clubs)
    assert list(scores.index) == [10, 20] and (scores.club_seasons == 40).all()
    # Knowing the teams should place clubs better than knowing only the table.
    assert (scores.finish_error < scores.baseline_finish_error).all()


def test_finish_scores_on_a_hand_made_forecast():
    from premier_league_predictor import finish_scores
    clubs = pd.DataFrame({
        "matchweek": 10, "final_position": [1, 2, 3, 4], "final_points": [80, 70, 30, 20],
        "average_finish": [1.0, 3.0, 3.0, 4.0], "expected_final_points": [80, 60, 30, 25],
        "p05_points": [70, 65, 20, 21], "p95_points": [90, 75, 40, 30],
        "relegation_probability": [0.0, 0.0, 0.5, 1.0], "top_four_probability": 1.0,
    })
    for column in ["average_finish", "expected_final_points", "p05_points", "p95_points",
                   "relegation_probability", "top_four_probability"]:
        clubs[f"baseline_{column}"] = clubs[column]
    row = finish_scores(clubs).loc[10]
    assert np.isclose(row.finish_error, 1 / 4)            # one club one place out
    assert np.isclose(row.points_error, (10 + 5) / 4)
    assert np.isclose(row.interval_coverage, 3 / 4)       # 20 points is below 21
    # With 4 clubs, "relegated" is the bottom three: positions 2-4.
    assert np.isclose(row.relegation_brier, (0 + 1 + 0.25 + 0) / 4)
    assert np.isclose(row.top_four_brier, 0)


def test_binary_calibration_bins_forecasts_and_counts_outcomes():
    from premier_league_predictor import binary_calibration
    table = binary_calibration([0.0, 0.02, 0.5, 0.55, 1.0], [0, 0, 1, 0, 1])
    assert table.bin.tolist() == ["0.00-0.05", "0.40-0.60", "0.95-1.00"]
    assert table.forecasts.tolist() == [2, 2, 1]
    assert np.allclose(table.observed, [0, 0.5, 1])


def test_simulate_remaining_picks_the_simulation_for_the_model():
    import premier_league_predictor as plp
    teams, standings, remaining, models, ratings, completed = _path_inputs()
    X = pd.DataFrame([ratings.features(r.home, r.away) for r in remaining.itertuples()])
    lh, la = predict_goals(models, X)
    probs = result_probabilities(lh, la)
    kw = dict(n_sims=300, seed=5, played=completed)
    cases = [
        (plp.RemainingForecast(lh, la, 0.0, models), True,
         plp.simulate_league_path(teams, standings, remaining, models, ratings, **kw)),
        (plp.RemainingForecast(lh, la, 0.0, models), False,
         plp.simulate_league(teams, standings, remaining, lh, la, **kw)),
        (plp.RemainingForecast(lh, la, 0.0, None, probs), True,
         plp.simulate_league_outcomes(teams, standings, remaining, probs, lh, la, **kw)),
    ]
    for forecast, path, expected in cases:
        got = plp.simulate_remaining(teams, standings, remaining, forecast, ratings,
                                     path_simulation=path, **kw)
        assert np.allclose(got.expected_final_points, expected.expected_final_points)


def test_downloads_retry_a_dropped_connection(monkeypatch):
    # Regression: football-data.co.uk sometimes closes the connection mid-download, which
    # used to stop the whole forecast on the first try.
    import http.client
    import premier_league_predictor as plp
    calls, waits = [], []

    def flaky_read_csv(url, **kwargs):
        calls.append(kwargs["storage_options"]["User-Agent"])
        if len(calls) < 3:
            raise http.client.RemoteDisconnected("Remote end closed connection")
        return pd.DataFrame({"a": [1]})

    monkeypatch.setattr(plp.pd, "read_csv", flaky_read_csv)
    monkeypatch.setattr(plp.time, "sleep", waits.append)
    assert plp.read_csv_url("https://example.com/E0.csv").a.tolist() == [1]
    assert calls == [plp.USER_AGENT] * 3 and "urllib" not in plp.USER_AGENT.lower()
    assert waits == [5, 10]  # a little longer each time


def test_downloads_give_up_after_three_tries_and_at_once_on_404(monkeypatch):
    import urllib.error
    import premier_league_predictor as plp
    monkeypatch.setattr(plp.time, "sleep", lambda seconds: None)
    calls = []

    def always_down(url, **kwargs):
        calls.append(url)
        raise ConnectionResetError("reset")

    monkeypatch.setattr(plp.pd, "read_csv", always_down)
    with pytest.raises(ConnectionResetError):
        plp.read_csv_url("https://example.com/E0.csv")
    assert len(calls) == 3

    calls.clear()

    def missing(url, **kwargs):
        calls.append(url)
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(plp.pd, "read_csv", missing)
    with pytest.raises(RuntimeError, match="historical season 2030"):
        plp.download_data(2030, 2031)
    assert len(calls) == 1
