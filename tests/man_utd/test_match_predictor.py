from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import match_predictor as mp
import premier_league_predictor as plp

HIERARCHICAL = plp.ModelSettings(model="hierarchical")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE = PROJECT_ROOT / "man_utd" / "data" / "cache"


def league(seasons=(2020, 2021), clubs=("A", "B", "C", "D"), seed=0):
    """A small double round-robin league per season with random scores."""
    rng = np.random.default_rng(seed)
    rows = []
    for season in seasons:
        day = pd.Timestamp(f"{season}-08-01")
        pairs = [(h, a) for h in clubs for a in clubs if h != a]
        for k, (h, a) in enumerate(pairs):
            rows.append({"season": season, "date": day + pd.Timedelta(days=7 * (k // 2)),
                         "home": h, "away": a, "hg": int(rng.poisson(1.5)),
                         "ag": int(rng.poisson(1.1))})
    return pd.DataFrame(rows)


def test_predict_match_probabilities_and_scores_agree():
    strengths = plp.fit_team_strengths(league(), 2021, ["A", "B", "C", "D"])
    pred = mp.predict_match(strengths, "A", "B")
    assert pred.probabilities.sum() == pytest.approx(1)
    assert pred.grid.sum() == pytest.approx(1)
    # Adding up the score grid gives the same home/draw/away chances.
    home = np.tril(pred.grid, -1).sum()
    draw = np.trace(pred.grid)
    assert (home, draw) == pytest.approx(tuple(pred.probabilities[:2]), abs=1e-6)
    top = pred.top_scores(5)
    assert len(top) == 5 and top.probability.is_monotonic_decreasing
    assert top.probability.iloc[0] == pytest.approx(pred.grid.max())


def test_walk_forward_never_uses_the_game_or_later_results():
    results = league()
    before = mp.walk_forward(results, [2021], HIERARCHICAL)
    # Change the last game of the season: no earlier prediction may move, and neither may
    # the prediction for that game itself (its own result must be unknown at the time).
    changed = results.copy()
    last = changed.index[changed.season == 2021][-1]
    changed.loc[last, ["hg", "ag"]] = [9, 0]
    after = mp.walk_forward(changed, [2021], HIERARCHICAL)
    cols = ["xg_home", "xg_away", *mp.PROB_COLUMNS]
    pd.testing.assert_frame_equal(before[cols], after[cols])
    assert len(before) == (results.season == 2021).sum()
    assert np.allclose(before[mp.PROB_COLUMNS].sum(axis=1), 1)


def test_walk_forward_updates_after_each_matchday():
    results = league()
    preds = mp.walk_forward(results, [2021], HIERARCHICAL)
    # Ratings change between matchdays as results come in.
    first, last = preds.date.min(), preds.date.max()
    a_first = preds.loc[(preds.date == first) & (preds.home == "A"), "home_attack"]
    a_last = preds.loc[preds.home == "A"].sort_values("date").home_attack.iloc[-1]
    assert not np.isclose(a_first.iloc[0], a_last)


def test_team_view_turns_home_and_away_into_one_side():
    preds = mp.walk_forward(league(), [2021], HIERARCHICAL)
    view = mp.team_view(preds, "A")
    assert len(view) == 6 and set(view.venue) == {"home", "away"}
    away = view[view.venue == "away"].iloc[0]
    row = preds[(preds.away == "A") & (preds.date == away.date)].iloc[0]
    assert away.p_win == row.p_away and away.goals_for == row.ag
    assert np.allclose(view[["p_win", "p_draw", "p_loss"]].sum(axis=1), 1)
    assert set(view.points) <= {0, 1, 3}
    with pytest.raises(ValueError):
        mp.team_view(preds, "Nobody")


def test_add_bookmaker_matches_names_and_removes_the_margin():
    preds = pd.DataFrame({"season": [2024, 2024], "date": pd.to_datetime(["2024-08-17"] * 2),
                          "home": ["Man Utd", "Spurs"], "away": ["Fulham", "Leicester"],
                          "outcome": [0, 1], "p_home": [.5, .5], "p_draw": [.3, .3],
                          "p_away": [.2, .2]})
    odds = pd.DataFrame({"season": [2024], "date": pd.to_datetime(["2024-08-17"]),
                         "home": ["Man United"], "away": ["Fulham"],
                         "odds_h": [1.8], "odds_d": [3.6], "odds_a": [4.5]})
    out = mp.add_bookmaker(preds, odds)
    inverse = np.array([1 / 1.8, 1 / 3.6, 1 / 4.5])
    assert out.loc[0, mp.BOOKMAKER_COLUMNS].to_numpy(float) == pytest.approx(inverse / inverse.sum())
    assert out.loc[1, mp.BOOKMAKER_COLUMNS].isna().all()   # no odds for that game
    with pytest.raises(ValueError):
        mp.add_bookmaker(preds, pd.concat([odds, odds]))


def test_probability_scores_by_hand():
    probs = np.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]])
    scores = mp.probability_scores(probs, np.array([0, 1]))
    assert scores["log_loss"] == pytest.approx(-(np.log(0.5) + np.log(0.3)) / 2)
    assert scores["brier"] == pytest.approx(((0.25 + 0.09 + 0.04) + (0.04 + 0.49 + 0.25)) / 2)
    assert scores["accuracy"] == 0.5


def test_value_bets_pays_odds_minus_one_or_loses_the_stake():
    scored = pd.DataFrame({"season": [2024, 2024], "date": pd.to_datetime(["2024-08-17"] * 2),
                           "home": ["A", "C"], "away": ["B", "D"], "outcome": [0, 2],
                           "p_home": [0.6, 0.3], "p_draw": [0.2, 0.3], "p_away": [0.2, 0.4],
                           "odds_h": [2.0, 3.0], "odds_d": [4.0, 3.2], "odds_a": [4.0, 2.0]})
    bets = mp.value_bets(scored)
    # Game 1: home 0.6 x 2.0 = 1.2 (won, +1). Game 2: none of 0.9, 0.96, 0.8 clears 1.
    assert list(bets.bet_on) == ["home"] and bets.profit.sum() == pytest.approx(1.0)
    assert mp.value_bets(scored, min_edge=0.25).empty


def test_with_result_adds_one_game_and_refuses_duplicates():
    results = league(seasons=(2021,))
    more = mp.with_result(results, 2022, "2022-08-01", "A", "B", 2, 1)
    assert len(more) == len(results) + 1 and more.iloc[-1].hg == 2
    with pytest.raises(ValueError):
        mp.with_result(more, 2022, "2022-08-01", "A", "B", 0, 0)


def test_match_figures_in_findings_match_the_real_data():
    """The next-game and season-so-far numbers quoted in the findings and the notebook, rebuilt
    from the saved 22 December download. (The 11-season bookmaker comparison takes about a
    minute, so only its latest season is rebuilt here.) A later download can't recreate that
    snapshot, so without it this always skips, even in the live-data CI job."""
    saved = [CACHE / "forecast" / f"{kind}_2026-12-22.csv" for kind in ("results", "fixtures")]
    if not all(path.exists() for path in saved):
        pytest.skip("the 22 December 2026 forecast snapshot is not saved here")
    import match_analysis as ma
    results, fixtures = (pd.read_csv(path, parse_dates=["date"]) for path in saved)
    teams, played, future = plp.prepare_schedule(results, fixtures, pd.Timestamp("2026-12-22"), 2026)

    strengths, rho = mp.fit_strengths(results, 2026, teams, HIERARCHICAL)
    pred = mp.predict_match(strengths, "Man Utd", "Nott'm Forest", rho)
    assert tuple(np.round(100 * pred.probabilities)) == (46, 25, 30)
    assert list(pred.top_scores(2).score) == ["1-1", "1-0"]

    preds = mp.walk_forward(results, [2025, 2026], HIERARCHICAL, teams={2026: teams})
    season = mp.team_view(preds[preds.season == 2026], "Man Utd")
    assert len(season) == 16 and season.points.sum() == 11
    assert round(season.expected_points.sum(), 1) == 22.5
    assert (season.p_win > season.p_loss).sum() == 9
    assert round(np.exp(-season.defence.iloc[0]), 2) == 0.85
    assert round(np.exp(-season.defence.iloc[-1]), 2) == 1.00

    scored = mp.add_bookmaker(preds[preds.season == 2025], ma.load_matches(2025, current=None))
    united = scored[(scored.home == "Man Utd") | (scored.away == "Man Utd")]
    row = mp.compare_with_bookmaker(united).iloc[0]
    assert (round(row.model_log_loss, 3), round(row.bookmaker_log_loss, 3)) == (1.128, 1.080)


def test_findings_check_skips_without_the_snapshot_even_in_ci(monkeypatch, tmp_path):
    # Regression: the notebooks now save yesterday's data, so the live-data job never has the
    # 22 December files and used to fail here.
    monkeypatch.setitem(globals(), "CACHE", tmp_path)
    monkeypatch.setenv("REQUIRE_LIVE_DATA", "1")
    with pytest.raises(pytest.skip.Exception, match="snapshot"):
        test_match_figures_in_findings_match_the_real_data()
