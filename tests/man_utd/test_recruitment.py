"""Offline checks for the player recruitment scores, on small made-up squads."""

import numpy as np
import pandas as pd
import pytest

import recruitment as rc


def season(rows):
    """FPL-style season rows: (code, club, minutes, xg, xa, tackles, cbi, recoveries)."""
    return pd.DataFrame(rows, columns=["code", "club", "minutes", "xg", "xa", "tackles", "cbi",
                                       "recoveries"])


def test_weights_cover_every_position_and_add_up_to_one():
    assert set(rc.WEIGHTS.index) == set(rc.POSITIONS.values())
    assert np.allclose(rc.WEIGHTS.sum(axis=1), 1)


def test_defensive_rates_do_not_reward_a_busier_defence():
    # B's players make twice as many tackles because the whole club defends twice as much.
    rates = rc.season_rates(season([(1, "A", 900, 1, 0, 10, 5, 5), (2, "A", 900, 0, 0, 30, 5, 5),
                                    (3, "B", 900, 1, 0, 20, 10, 10), (4, "B", 900, 0, 0, 60, 10, 10)]))
    assert rates.tackles[1] == pytest.approx(rates.tackles[3])
    assert rates.tackles[2] == pytest.approx(3 * rates.tackles[1])
    assert rates.xg[1] == pytest.approx(0.1)


def test_small_samples_are_pulled_to_the_position_average():
    rows = [(1, "A", 90, 1.0, 0, 1, 1, 1), (2, "A", 3000, 10, 0, 30, 30, 30),
            (3, "B", 3000, 10, 0, 30, 30, 30), (4, "B", 0, 0, 0, 0, 0, 0)]
    position = pd.Series("Striker", index=[1, 2, 3, 4])
    combined = rc.combine_seasons(None, season(rows), position)
    # One great 90-minute cameo (1.0 xG per 90) ends up near the regulars' 0.3.
    assert 0.3 < combined.xg[1] < 0.42
    # No minutes at all gives the average, not a crash or a missing value.
    assert combined.evidence_minutes[4] == 0 and np.isfinite(combined.xg[4])


def test_last_season_counts_half_as_much():
    last, now = season([(1, "A", 1000, 0, 0, 1, 1, 1)]), season([(1, "A", 1000, 0, 0, 1, 1, 1)])
    combined = rc.combine_seasons(last, now, pd.Series({1: "Striker"}))
    assert combined.evidence_minutes[1] == 1500


def test_scores_compare_players_only_within_their_position():
    rates = pd.DataFrame({"evidence_minutes": [900, 900, 900, 900, 100],
                          "xg": [0.6, 0.2, 0.05, 0.01, 9], "xa": [0.1] * 5, "tackles": [0.1] * 5,
                          "cbi": [0.1] * 5, "recoveries": [0.1] * 5}, index=[1, 2, 3, 4, 5])
    position = pd.Series(["Striker", "Striker", "Centre-back", "Centre-back", "Striker"],
                         index=[1, 2, 3, 4, 5])
    scores = rc.score_players(rates, position)
    assert scores[[1, 2, 3, 4]].tolist() == [100, 0, 100, 0]
    assert np.isnan(scores[5])  # too few minutes to judge
    with pytest.raises(ValueError, match="add up to 1"):
        rc.score_players(rates, position, rc.WEIGHTS * 2)


def candidates(**changes):
    base = {"player": "ok", "position": "Striker", "club": "Everton", "age": 23.0,
            "value_eur_m": 30.0, "minutes": 1000.0, "score": 80.0, "joined": "2024-07-01",
            "status": "a"}
    return {**base, **changes}


def test_shortlist_applies_every_filter():
    players = pd.DataFrame([candidates(), candidates(player="old", age=30.0),
                            candidates(player="dear", value_eur_m=120.0),
                            candidates(player="unknown price", value_eur_m=np.nan),
                            candidates(player="rival", club="Arsenal"),
                            candidates(player="ours", club="Man Utd"),
                            candidates(player="just moved", joined="2026-07-20"),
                            candidates(player="left", status="u"),
                            candidates(player="rarely plays", minutes=100.0),
                            candidates(player="weak", score=20.0)])
    assert rc.shortlist(players).player.tolist() == ["ok"]
    # United's own players never appear, even when no club is excluded.
    assert set(rc.shortlist(players, exclude=()).player) == {"ok", "rival"}


def test_profiles_need_the_same_birth_date_and_a_shared_name():
    players = pd.DataFrame({
        "code": [1, 2, 3], "first_name": ["Jurriën", "Sam", "Ana"],
        "second_name": ["Timber", "Smith", "Lopez"], "player": ["J.Timber", "Smith", "Lopez"],
        "birth_date": ["2001-06-17", "2000-01-01", "1999-09-09"]})
    profiles = pd.DataFrame({
        "player_id": [10, 11, 12, 13, 14],
        "player_name": ["Jurriën Timber (10)", "Quinten Timber (11)", "Al Smith (12)",
                        "Bo Smith (13)", "Ana Lopez (14)"],
        "date_of_birth": ["2001-06-17", "2001-06-17", "2000-01-01", "2000-01-01", "1990-01-01"]})
    # Twins are told apart by first name; a tie (Smith) and a wrong birth date are left out.
    assert rc.match_profiles(players, profiles).to_dict() == {1: 10}


def test_background_ignores_what_was_not_known_yet():
    players = pd.DataFrame({"code": [1], "first_name": ["Ana"], "second_name": ["Lopez"],
                            "player": ["Lopez"], "birth_date": ["2000-01-01"]})
    profiles = pd.DataFrame({"player_id": [5], "player_name": ["Ana Lopez (5)"],
                             "date_of_birth": ["2000-01-01"],
                             "position": ["Attack - Centre-Forward"]})
    values = pd.DataFrame({"player_id": [5, 5, 5], "value": [1e6, 9e6, 50e6],
                           "date_unix": ["2024-01-01", "2025-06-01", "2027-06-01"]})
    injuries = pd.DataFrame({"player_id": [5, 5, 5, 5], "days_missed": [10, 30, 99, 99],
                             "from_date": ["2025-03-01", "2025-03-01", "2020-01-01", "2027-01-01"]})
    row = rc.add_background(players, profiles, values, injuries, "2026-12-28").iloc[0]
    assert (row.position, row.value_eur_m, row.days_injured_2y) == ("Striker", 9.0, 30.0)
    assert row.age == pytest.approx(26.99, abs=0.01)


def test_compare_club_weights_players_by_minutes():
    players = pd.DataFrame({"club": ["Man Utd", "Man Utd", "Arsenal"], "position": "Striker",
                            "score": [100.0, 0.0, 50.0], "minutes": [900.0, 300.0, 900.0]})
    table = rc.compare_club(players, ["Arsenal"])
    row = table.loc["Striker"]
    assert (row.united, row.others, row.gap) == (75, 50, 25)
    # Regression: the index lost its name, so charts using a "position" column crashed.
    assert "position" in table.reset_index().columns


def needs_squad():
    """United: a fit striker, an injured one and one who hardly plays; one weak winger."""
    rows = [("Man Utd", "Striker", 60, 900, "a"), ("Man Utd", "Striker", np.nan, 0, "i"),
            ("Man Utd", "Striker", 50, 100, "a"), ("Man Utd", "Winger", 30, 900, "a"),
            ("Arsenal", "Striker", 70, 900, "a"), ("Arsenal", "Winger", 70, 900, "a")]
    return pd.DataFrame(rows, columns=["club", "position", "score", "minutes", "status"])


def test_squad_needs_counts_injured_players_as_part_of_the_squad():
    table = rc.squad_needs(needs_squad(), ["Arsenal"])
    assert table.united_players["Striker"] == 2 and table.depth_priority["Striker"] == 0
    now = rc.squad_needs(needs_squad(), ["Arsenal"], count_injured=False)
    assert now.united_players["Striker"] == 1 and now.depth_priority["Striker"] == 25


def test_squad_needs_quality_matters_as_much_as_depth():
    # Regression: gaps were divided by 100, so real ones (under 20) hardly moved the ranking.
    table = rc.squad_needs(needs_squad(), ["Arsenal", "Man Utd"])   # United are not their own peer
    assert table.quality_gap["Winger"] == 40 and table.quality_priority["Winger"] == 50
    assert 0 < table.quality_priority["Striker"] < 50
    assert table.index[0] == "Winger" and table.priority["Winger"] == 75


def test_squad_needs_without_any_gap_or_scores():
    players = needs_squad().assign(score=50.0)
    assert (rc.squad_needs(players, ["Arsenal"]).quality_priority == 0).all()
    empty = rc.squad_needs(needs_squad().assign(score=np.nan), ["Arsenal"])
    assert (empty.quality_priority == 0).all() and empty.depth_priority["Centre-back"] == 50


def test_squad_needs_rejects_impossible_settings():
    with pytest.raises(ValueError, match="target_depth"):
        rc.squad_needs(needs_squad(), ["Arsenal"], target_depth=0)


def test_attacker_backtest_only_uses_the_following_season():
    seasons = pd.DataFrame([{"season": s, "player_id": p, "actual": a, "expected": e}
                            for s, p, a, e in [(2020, 1, .1, .3), (2020, 2, .2, .2), (2020, 3, .3, .1),
                                               (2021, 1, .9, .3), (2021, 2, .5, .2), (2021, 3, .1, .1),
                                               (2023, 1, .1, .1), (2023, 2, .2, .2)]])
    result = rc.attacker_backtest(seasons)
    assert result.index.tolist() == [2020]  # 2021 has no 2022 to check against
    assert result.goals_assists[2020] == pytest.approx(-1) and result.xg_xa[2020] == pytest.approx(1)


def test_an_unsaved_past_snapshot_is_an_error_not_todays_data(monkeypatch, tmp_path):
    monkeypatch.setattr(rc, "CACHE", tmp_path)
    monkeypatch.setattr(rc.ma, "_download", lambda url: pytest.fail("must not download"))
    with pytest.raises(FileNotFoundError, match="only shows"):
        rc.load_fpl("2020-01-01")


def test_an_error_page_is_never_saved(monkeypatch, tmp_path):
    monkeypatch.setattr(rc, "CACHE", tmp_path)
    monkeypatch.setattr(rc.ma, "_download", lambda url: b'{"detail": "updating"}')
    with pytest.raises(KeyError):
        rc.load_fpl(f"{pd.Timestamp.today():%Y-%m-%d}")
    assert not list(tmp_path.iterdir())


def test_missing_columns_are_reported():
    with pytest.raises(ValueError, match="missing columns: .*tackles"):
        rc.tidy_fpl(pd.DataFrame({c: [1] for c in rc.FPL_COLUMNS if c != "tackles"} | {"team": [1]}),
                    {1: "A"})
