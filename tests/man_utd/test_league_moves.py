"""Offline checks for predicting how attackers from other leagues would do in England."""
import numpy as np
import pandas as pd
import pytest

import league_moves as lm


def pair(player, season, league, league_next, form, rate_next, rate=None):
    return {"player_id": player, "season": season, "league": league, "league_next": league_next,
            "form": form, "rate": form if rate is None else rate, "rate_next": rate_next}


def history(drop=0.1, movers=40, seasons=range(2017, 2022)):
    """Players who stay repeat their form exactly; Bundesliga players who move lose `drop`."""
    rows = []
    for season in seasons:
        for i, form in enumerate(np.linspace(0.2, 0.9, 30)):
            rows.append(pair(i, season, "epl", "epl", form, form))
        for i, form in enumerate(np.linspace(0.4, 0.8, movers)):
            rows.append(pair(100 + i, season, "bundesliga", "epl", form, form - drop))
    return pd.DataFrame(rows)


def test_the_move_effect_is_separate_from_ordinary_form():
    model = lm.fit_moves(history(drop=0.1))
    assert model["slope"] == pytest.approx(1) and model["intercept"] == pytest.approx(0)
    assert model["effect"]["bundesliga"] == pytest.approx(-0.1)
    assert model["effect"]["epl"] == 0
    # No move from Italy was seen, so it gets the average move rather than no effect at all.
    assert model["moves"]["serie-a"] == 0
    assert model["effect"]["serie-a"] == pytest.approx(-0.1)


def test_a_league_with_few_moves_is_pulled_to_the_average():
    pairs = pd.concat([history(drop=0.1), pd.DataFrame([
        pair(999, 2020, "ligue-1", "epl", 0.5, 1.0)])], ignore_index=True)
    effect = lm.fit_moves(pairs)["effect"]
    assert effect["bundesliga"] < effect["ligue-1"] < 0  # one +0.5 success isn't a rule


def test_backtest_never_uses_the_season_it_predicts():
    # The drop only starts in 2021. A model that peeked would predict it; an honest one can't.
    pairs = pd.concat([history(drop=0.0, seasons=range(2017, 2021)),
                       history(drop=0.3, seasons=[2021])], ignore_index=True)
    tested = lm.backtest(pairs, first=2020)
    last = tested[tested.season == 2021]
    assert (last.predicted - last.rate_next).mean() == pytest.approx(0.3)


def appearance(player, season, minutes, xg, position="FW", league="epl", fixture=1):
    return {"league": league, "season": season, "fixture_id": fixture, "player_id": player,
            "player": f"P{player}", "position": position, "minutes": minutes, "xg": xg, "xa": 0.0}


def test_form_steadies_small_samples_and_keeps_attackers_only():
    rows = pd.DataFrame([appearance(1, 2020, 90, 2.0), appearance(2, 2020, 3000, 10.0),
                         appearance(3, 2020, 3000, 0.0, position="DC"),
                         appearance(4, 2020, 90, 1.0, position="Sub")])
    seasons = lm.player_seasons(rows).set_index("player_id")
    assert seasons.index.tolist() == [1, 2]  # no defender, and nobody who only came on as a sub
    assert seasons.rate[1] == pytest.approx(2.0) and seasons.form[1] < 0.6


def test_season_pairs_follow_the_player_not_the_league():
    rows = pd.DataFrame([appearance(1, 2020, 1000, 5, league="serie-a"),
                         appearance(1, 2021, 1000, 4), appearance(2, 2020, 1000, 5),
                         appearance(2, 2022, 1000, 5), appearance(3, 2020, 1000, 5),
                         appearance(3, 2021, 100, 1)])
    pairs = lm.season_pairs(lm.player_seasons(rows))
    # Player 2 missed a season and player 3 barely played, so neither gives a pair.
    assert pairs[["player_id", "league", "league_next"]].values.tolist() == [[1, "serie-a", "epl"]]


def candidate(**changes):
    base = {"player": "ok", "role": "Striker", "league": "serie-a", "club": "Torino", "age": 23.0,
            "value_eur_m": 30.0, "minutes": 2000.0, "predicted": 0.5, "england_now": None}
    return {**base, **changes}


def test_shortlist_leaves_out_unavailable_players():
    players = pd.DataFrame([
        candidate(), candidate(player="english", league="epl", club="Everton", england_now="Everton"),
        candidate(player="already moved", england_now="Newcastle"),
        candidate(player="left england", league="epl", club="Everton"),
        candidate(player="giant", club="Real Madrid"), candidate(player="old", age=31.0),
        candidate(player="unknown", age=np.nan), candidate(player="dear", value_eur_m=150.0),
        candidate(player="ours", league="epl", club="Everton", england_now="Man Utd")])
    assert set(lm.attacker_shortlist(players).player) == {"ok", "english"}


def test_link_england_needs_the_same_club_and_a_single_match():
    players = pd.DataFrame({"player": ["Thiago", "Thiago", "Silva"], "league": ["epl", "serie-a", "epl"],
                            "club": ["Brentford", "Brentford", "Fulham"], "tm_id": [np.nan] * 3})
    last = pd.DataFrame({"code": [1, 2, 3, 4], "first_name": ["Igor Thiago", "Thiago", "A", "B"],
                         "second_name": ["Rodrigues", "Silva", "Silva", "Silva"],
                         "player": ["Thiago", "T.Silva", "Silva", "Silva"],
                         "club": ["Brentford", "Chelsea", "Fulham", "Fulham"]})
    ids = lm.link_england(players, last, pd.Series({1: 11, 2: 22, 3: 33, 4: 44}))
    assert ids[0] == 11 and ids[1:].isna().all()


def test_profiles_are_looked_up_by_id_and_unknown_players_stay_unknown():
    players = pd.DataFrame({"player": ["A", "B"], "tm_id": pd.array([7, None], dtype="Int64")})
    profiles = pd.DataFrame({"player_id": [7], "date_of_birth": ["2000-12-28"]})
    values = pd.DataFrame({"player_id": [7, 7], "value": [5e6, 90e6],
                           "date_unix": ["2025-01-01", "2027-01-01"]})
    injuries = pd.DataFrame({"player_id": [7], "from_date": ["2026-01-01"], "days_missed": [12.0]})
    out = lm.add_profiles(players, profiles, values, injuries, "2026-12-28")
    assert out.age[0] == pytest.approx(26, abs=0.01)
    assert (out.value_eur_m[0], out.days_injured_2y[0]) == (5.0, 12.0)
    assert out.loc[1, ["age", "value_eur_m", "days_injured_2y"]].isna().all()
