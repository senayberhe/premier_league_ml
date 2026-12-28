"""Single-match predictions for the Man Utd match predictor notebook.

The model is the hierarchical attack/defence model from league_forecast/: each club has an
attack and a defence strength, refitted from every result known before the game. These
functions turn its expected goals into a full prediction for one game, repeat the
prediction game by game through a season (refitting before every matchday, so each
prediction only uses results known at the time), and compare those predictions with
bookmaker odds. They take plain tables, so they can be tested without downloading anything.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import match_analysis as ma
import premier_league_predictor as plp

OUTCOMES = plp.OUTCOMES  # ("home", "draw", "away")
PROB_COLUMNS = [f"p_{name}" for name in OUTCOMES]
BOOKMAKER_COLUMNS = [f"book_{name}" for name in OUTCOMES]


@dataclass(frozen=True)
class MatchPrediction:
    """One game: expected goals, home/draw/away chances and the chance of every score."""
    home: str
    away: str
    home_goals: float   # expected goals
    away_goals: float
    probabilities: np.ndarray  # home win, draw, away win
    grid: np.ndarray           # grid[i, j] = chance the score is i-j (home first)

    def top_scores(self, n: int = 5) -> pd.DataFrame:
        """The n most likely scorelines, most likely first."""
        order = np.argsort(self.grid.ravel(), kind="stable")[::-1][:n]
        home_goals, away_goals = np.divmod(order, self.grid.shape[1])
        return pd.DataFrame({"score": [f"{h}-{a}" for h, a in zip(home_goals, away_goals)],
                             "probability": self.grid.ravel()[order]})


def predict_match(strengths: plp.TeamStrengths, home: str, away: str,
                  rho: float = 0.0) -> MatchPrediction:
    """Predict one game from fitted strengths. rho is the Dixon-Coles low-score correction
    (0 for the default hierarchical model)."""
    lh, la = strengths.predict(pd.DataFrame({"home": [home], "away": [away]}))
    lh, la = float(lh[0]), float(la[0])
    return MatchPrediction(home, away, lh, la, plp.result_probabilities(lh, la, rho)[0],
                           plp.score_matrix(lh, la, rho))


def fit_strengths(observed: pd.DataFrame, season: int, teams: list[str],
                  settings: plp.ModelSettings) -> tuple[plp.TeamStrengths, float]:
    """Fit the strengths (and rho, if the settings use Dixon-Coles) on the observed results,
    exactly as the season forecast does."""
    strengths = plp.fit_team_strengths(observed, season, teams)
    rho = 0.0
    if settings.dixon_coles:
        lh, la = strengths.predict(observed)
        rho = plp.fit_dixon_coles_rho(lh, la, observed.hg.to_numpy(), observed.ag.to_numpy())
    return strengths, rho


def walk_forward(results: pd.DataFrame, seasons: list[int], settings: plp.ModelSettings,
                 teams: dict[int, list[str]] | None = None) -> pd.DataFrame:
    """Predict every game of the given seasons the way it would have been predicted live.

    Before each matchday the strengths are refitted on every result from before that day,
    so a prediction never sees its own result or any later one. teams gives each season's
    clubs; by default they are taken from that season's results, which is right for a
    finished season. Returns one row per game with expected goals, home/draw/away chances
    and the strengths each club had going into it (log scale, 0 = average).
    """
    rows = []
    for season in seasons:
        games = results.loc[results.season == season].sort_values(["date", "home", "away"])
        clubs = (teams or {}).get(season) or sorted(set(games.home) | set(games.away))
        earlier = results.loc[results.season < season]
        for date, day in games.groupby("date", sort=True):
            observed = pd.concat([earlier, games.loc[games.date < date]])
            strengths, rho = fit_strengths(observed, season, clubs, settings)
            lh, la = strengths.predict(day)
            probs = plp.result_probabilities(lh, la, rho)
            out = day[["season", "date", "home", "away", "hg", "ag"]].copy()
            out["xg_home"], out["xg_away"] = lh, la
            out[PROB_COLUMNS] = probs
            for side in ("home", "away"):
                out[f"{side}_attack"] = [strengths.attack.get(t, strengths.promoted_attack)
                                         for t in day[side]]
                out[f"{side}_defence"] = [strengths.defence.get(t, strengths.promoted_defence)
                                          for t in day[side]]
            rows.append(out)
    if not rows:
        raise ValueError(f"No games found for seasons {seasons}.")
    predictions = pd.concat(rows, ignore_index=True)
    predictions["outcome"] = plp.target_labels(predictions)
    return predictions


def team_view(predictions: pd.DataFrame, team: str) -> pd.DataFrame:
    """One club's games from its own side: chance of a win, draw and loss before kickoff,
    its strengths going in, and what happened."""
    mine = predictions.loc[(predictions.home == team) | (predictions.away == team)]
    if mine.empty:
        raise ValueError(f"{team} has no games in the predictions.")
    h = (mine.home == team).to_numpy()
    out = pd.DataFrame({
        "season": mine.season.to_numpy(), "date": mine.date.to_numpy(),
        "opponent": np.where(h, mine.away, mine.home), "venue": np.where(h, "home", "away"),
        "goals_for": np.where(h, mine.hg, mine.ag), "goals_against": np.where(h, mine.ag, mine.hg),
        "xg_for": np.where(h, mine.xg_home, mine.xg_away),
        "xg_against": np.where(h, mine.xg_away, mine.xg_home),
        "p_win": np.where(h, mine.p_home, mine.p_away), "p_draw": mine.p_draw.to_numpy(),
        "p_loss": np.where(h, mine.p_away, mine.p_home),
        "attack": np.where(h, mine.home_attack, mine.away_attack),
        "defence": np.where(h, mine.home_defence, mine.away_defence),
    })
    out["result"] = np.select([out.goals_for > out.goals_against,
                               out.goals_for == out.goals_against], ["W", "D"], "L")
    out["expected_points"] = 3 * out.p_win + out.p_draw
    out["points"] = out.result.map({"W": 3, "D": 1, "L": 0})
    return out.reset_index(drop=True)


def add_bookmaker(predictions: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Join bookmaker odds (odds_h, odds_d, odds_a, from match_analysis.load_matches) onto
    the predictions, with the bookmaker's margin removed (book_home, book_draw, book_away).

    Club names are put into the forecast's spelling first. Games without odds get NaN.
    """
    odds = matches[["season", "date", "home", "away", "odds_h", "odds_d", "odds_a"]].copy()
    for side in ("home", "away"):
        odds[side] = odds[side].map(plp.clean_name)
    keys = ["season", "date", "home", "away"]
    if odds.duplicated(keys).any():
        raise ValueError("The odds have more than one row for the same game.")
    out = predictions.merge(odds, on=keys, how="left", validate="one_to_one")
    out[BOOKMAKER_COLUMNS] = ma.implied_probabilities(out.odds_h, out.odds_d, out.odds_a)
    return out


def probability_scores(probs: np.ndarray, outcome: np.ndarray) -> dict:
    """How good a set of home/draw/away forecasts was. Lower log loss and Brier are better;
    accuracy is how often the most likely result happened."""
    probs, outcome = np.asarray(probs, dtype=float), np.asarray(outcome, dtype=int)
    actual = np.eye(3)[outcome]
    chance_of_what_happened = np.clip(probs[np.arange(len(outcome)), outcome], 1e-15, 1)
    return {"games": len(outcome),
            "log_loss": float(-np.mean(np.log(chance_of_what_happened))),
            "brier": float(np.mean(np.sum((probs - actual) ** 2, axis=1))),
            "accuracy": float(np.mean(probs.argmax(axis=1) == outcome))}


def compare_with_bookmaker(scored: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Model and bookmaker scores side by side, on the games that have odds."""
    have = scored.dropna(subset=BOOKMAKER_COLUMNS)
    groups = [("all", have)] if by is None else list(have.groupby(by))
    rows = []
    for key, group in groups:
        model = probability_scores(group[PROB_COLUMNS], group.outcome)
        book = probability_scores(group[BOOKMAKER_COLUMNS], group.outcome)
        rows.append({by or "games": key, "games": model["games"],
                     **{f"model_{k}": v for k, v in model.items() if k != "games"},
                     **{f"bookmaker_{k}": v for k, v in book.items() if k != "games"}})
    return pd.DataFrame(rows).set_index(by or "games")


def value_bets(scored: pd.DataFrame, min_edge: float = 0.0) -> pd.DataFrame:
    """Back every result the model rates more likely than the odds imply, one unit each.

    A bet is placed when model chance x decimal odds > 1 + min_edge. A winning bet returns
    odds - 1 units, a losing one -1. This is a test of whether the model knows something
    the bookmaker doesn't: if it doesn't, the bookmaker's margin makes the total negative.
    """
    have = scored.dropna(subset=["odds_h", "odds_d", "odds_a"])
    odds = have[["odds_h", "odds_d", "odds_a"]].to_numpy(float)
    probs = have[PROB_COLUMNS].to_numpy(float)
    rows, picks = np.nonzero(probs * odds > 1 + min_edge)
    won = have.outcome.to_numpy()[rows] == picks
    out = have.iloc[rows][["season", "date", "home", "away"]].reset_index(drop=True)
    out["bet_on"] = np.array(OUTCOMES)[picks]
    out["odds"] = odds[rows, picks]
    out["model_probability"] = probs[rows, picks]
    out["won"] = won
    out["profit"] = np.where(won, out.odds - 1, -1.0)
    return out


def with_result(results: pd.DataFrame, season: int, date, home: str, away: str,
                home_goals: int, away_goals: int) -> pd.DataFrame:
    """The results with one more game added: used to ask how the next prediction would
    change after a given result, before that game is played."""
    if ((results.date == pd.Timestamp(date)) & (results.home == home)
            & (results.away == away)).any():
        raise ValueError(f"{home} v {away} on {date} is already in the results.")
    game = pd.DataFrame({"season": [season], "date": [pd.Timestamp(date)], "home": [home],
                         "away": [away], "hg": [int(home_goals)], "ag": [int(away_goals)]})
    return pd.concat([results, game], ignore_index=True)
