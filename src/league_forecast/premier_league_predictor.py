"""Premier League title forecasting: historical match -> Poisson goals -> season simulation.

Run with internet access:
    python src/league_forecast/premier_league_predictor.py --as-of 2026-11-18 --simulations 10000

Data: football-data.co.uk (historical) and open-matchday (current results/fixtures).
Educational model, not a betting recommendation. Date is an end-of-day cutoff.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from typing import NamedTuple
from datetime import date, timedelta
from pathlib import Path
import time
import urllib.error
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson, skellam
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_HISTORY = "https://www.football-data.co.uk/mmz4281"
BASE_CURRENT = "https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data/ENG_1_premier-league"
FEATURES = [
    "elo_difference", "home_elo", "away_elo",
    "home_form_ppg", "away_form_ppg",
    "home_form_gf", "home_form_ga", "away_form_gf", "away_form_ga",
]
# Extra pre-match features (extension 4). Shots on target stand in for xG, which the free
# sources do not provide; rest days measure schedule congestion from league fixtures only.
REST_FEATURES = ["home_rest_days", "away_rest_days"]
SHOT_FEATURES = ["home_form_sot_for", "home_form_sot_against",
                 "away_form_sot_for", "away_form_sot_against"]
MAX_REST_DAYS = 14  # longer breaks (or a club's first match of a season) count as 14
SOT_PRIOR = 4.2     # league-average shots on target per club per match
TEAM_ALIASES = {
    "Man United": "Man Utd", "Manchester United": "Man Utd",
    "Manchester City": "Man City", "Tottenham": "Spurs",
    "Tottenham Hotspur": "Spurs", "Nott'm Forest": "Nott'm Forest",
    "Nottingham Forest": "Nott'm Forest", "Nottm Forest": "Nott'm Forest",
    "Coventry City": "Coventry", "Hull City": "Hull", "Ipswich Town": "Ipswich",
    "Brighton & Hove Albion": "Brighton", "Newcastle United": "Newcastle",
    "West Ham United": "West Ham", "Wolverhampton Wanderers": "Wolves",
    "Leeds United": "Leeds", "Leicester City": "Leicester",
    "Norwich City": "Norwich", "Sheffield United": "Sheffield United",
    "West Bromwich Albion": "West Brom", "Cardiff City": "Cardiff",
}


def clean_name(name: str) -> str:
    text = str(name).strip()
    return TEAM_ALIASES.get(text, text)


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


# A plain, generic name: some hosts throttle Python's default "Python-urllib" user agent.
USER_AGENT = "premier-league-analysis/1.0"
DOWNLOAD_ATTEMPTS = 3
RETRY_WAIT_SECONDS = 5


def read_csv_url(url: str, **kwargs) -> pd.DataFrame:
    """pd.read_csv for a URL, tried up to DOWNLOAD_ATTEMPTS times. Data sites sometimes drop
    a connection; waiting a little and trying again usually works. A missing file (HTTP 404)
    fails at once, because trying again can't fix it."""
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            return pd.read_csv(url, storage_options={"User-Agent": USER_AGENT}, **kwargs)
        except Exception as exc:
            missing = isinstance(exc, urllib.error.HTTPError) and exc.code == 404
            if missing or attempt == DOWNLOAD_ATTEMPTS:
                raise
            time.sleep(RETRY_WAIT_SECONDS * attempt)


def download_data(first_season: int, current_season: int):
    """Download match data (internet needed). Times are not used to avoid guesswork."""
    historical = []
    for yr in range(first_season, current_season):
        url = f"{BASE_HISTORY}/{season_code(yr)}/E0.csv"
        try:
            raw = read_csv_url(url, low_memory=False)
        except Exception as exc:
            raise RuntimeError(f"Could not download historical season {yr}: {url}") from exc
        required = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}
        if not required.issubset(raw.columns):
            raise ValueError(f"Missing fields in {url}: {required - set(raw.columns)}")
        data = raw[["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].copy()
        data.columns = ["date", "home", "away", "hg", "ag"]
        # Shots on target are optional: missing values just leave the shot form at its prior.
        for ours, theirs in (("hst", "HST"), ("ast", "AST")):
            data[ours] = pd.to_numeric(raw[theirs], errors="coerce") if theirs in raw else np.nan
        data["date"] = pd.to_datetime(data["date"], format="mixed", dayfirst=True, errors="coerce")
        data["season"] = yr
        historical.append(data)

    current_url = f"{BASE_CURRENT}/results_{season_code(current_season)}.csv"
    fixture_url = f"{BASE_CURRENT}/fixtures_{season_code(current_season)}.csv"
    try:
        played = read_csv_url(current_url)
        fixtures = read_csv_url(fixture_url)
    except Exception as exc:
        raise RuntimeError(f"Could not download current data: {current_url}, {fixture_url}") from exc
    required_current = {"date", "home", "away", "ft_home", "ft_away"}
    required_fixture = {"date", "home", "away"}
    if not required_current.issubset(played.columns):
        raise ValueError(f"Missing current-result fields: {required_current - set(played.columns)}")
    if not required_fixture.issubset(fixtures.columns):
        raise ValueError(f"Missing fixture fields: {required_fixture - set(fixtures.columns)}")

    current = played[["date", "home", "away", "ft_home", "ft_away"]].copy()
    current.columns = ["date", "home", "away", "hg", "ag"]
    for ours, theirs in (("hst", "home_target"), ("ast", "away_target")):
        current[ours] = pd.to_numeric(played[theirs], errors="coerce") if theirs in played else np.nan
    current["date"] = pd.to_datetime(current["date"], errors="coerce")
    current["season"] = current_season
    fixtures = fixtures[["date", "home", "away"]].copy()
    fixtures["date"] = pd.to_datetime(fixtures["date"], errors="coerce")

    all_results = pd.concat([*historical, current], ignore_index=True)
    for name in ("home", "away"):
        all_results[name] = all_results[name].map(clean_name)
        fixtures[name] = fixtures[name].map(clean_name)
    all_results["hg"] = pd.to_numeric(all_results["hg"], errors="coerce")
    all_results["ag"] = pd.to_numeric(all_results["ag"], errors="coerce")
    all_results = all_results.dropna(subset=["date", "home", "away", "hg", "ag"])
    all_results[["hg", "ag"]] = all_results[["hg", "ag"]].astype(int)
    all_results = all_results.sort_values(["season", "date", "home", "away"]).reset_index(drop=True)
    fixtures = fixtures.dropna(subset=["date", "home", "away"])
    return all_results, fixtures


@dataclass
class TeamHistory:
    points: list[float] = field(default_factory=list)
    goals_for: list[float] = field(default_factory=list)
    goals_against: list[float] = field(default_factory=list)
    shots_for: list[float] = field(default_factory=list)      # shots on target
    shots_against: list[float] = field(default_factory=list)

    def add(self, pts: int, scored: int, conceded: int, sot_for=None, sot_against=None):
        self.points.append(float(pts))
        self.goals_for.append(float(scored))
        self.goals_against.append(float(conceded))
        self.points = self.points[-5:]
        self.goals_for = self.goals_for[-5:]
        self.goals_against = self.goals_against[-5:]
        if sot_for is not None and sot_against is not None and \
                pd.notna(sot_for) and pd.notna(sot_against):
            self.shots_for = (self.shots_for + [float(sot_for)])[-5:]
            self.shots_against = (self.shots_against + [float(sot_against)])[-5:]

    @staticmethod
    def shrunken_mean(x: list[float], prior: float, weight: int = 4) -> float:
        # Prior prevents overreacting after only one or two games.
        return (sum(x) + prior * weight) / (len(x) + weight)

    def stats(self) -> tuple[float, float, float]:
        return (
            self.shrunken_mean(self.points, 1.35),
            self.shrunken_mean(self.goals_for, 1.40),
            self.shrunken_mean(self.goals_against, 1.40),
        )

    def shot_stats(self) -> tuple[float, float]:
        return (self.shrunken_mean(self.shots_for, SOT_PRIOR),
                self.shrunken_mean(self.shots_against, SOT_PRIOR))


class LiveRatings:
    """Elo + last-five-match form; features are computed BEFORE a match is played."""

    def __init__(self):
        self.elo = defaultdict(lambda: 1500.0)
        self.form = defaultdict(TeamHistory)
        self.last_played: dict[str, pd.Timestamp] = {}
        self.season: int | None = None

    def start_season(self, season: int):
        if self.season is not None and season != self.season:
            for team in list(self.elo):
                # Regress to the league mean to account for changing squads.
                self.elo[team] = 1500 + 0.75 * (self.elo[team] - 1500)
            self.form = defaultdict(TeamHistory)
            self.last_played = {}
        self.season = season

    def rest_days(self, team: str, date) -> float:
        """Days since the club's last league match this season, capped at MAX_REST_DAYS."""
        last = self.last_played.get(team)
        if date is None or last is None:
            return float(MAX_REST_DAYS)
        return float(min((pd.Timestamp(date) - last).days, MAX_REST_DAYS))

    def features(self, home: str, away: str, date=None) -> dict[str, float]:
        """All pre-match features. Without the match date, rest days count as fully rested."""
        hppg, hgf, hga = self.form[home].stats()
        appg, agf, aga = self.form[away].stats()
        hsf, hsa = self.form[home].shot_stats()
        asf, asa = self.form[away].shot_stats()
        helo, aelo = self.elo[home], self.elo[away]
        return {
            "elo_difference": (helo - aelo) / 400,
            "home_elo": (helo - 1500) / 400,
            "away_elo": (aelo - 1500) / 400,
            "home_form_ppg": hppg,
            "away_form_ppg": appg,
            "home_form_gf": hgf,
            "home_form_ga": hga,
            "away_form_gf": agf,
            "away_form_ga": aga,
            "home_rest_days": self.rest_days(home, date),
            "away_rest_days": self.rest_days(away, date),
            "home_form_sot_for": hsf,
            "home_form_sot_against": hsa,
            "away_form_sot_for": asf,
            "away_form_sot_against": asa,
        }

    def record(self, home: str, away: str, hg: int, ag: int, date=None,
               home_sot=None, away_sot=None):
        win_value = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        expectation = 1.0 / (1.0 + 10 ** ((self.elo[away] - self.elo[home] - 65) / 400))
        delta = 24 * (win_value - expectation)
        self.elo[home] += delta
        self.elo[away] -= delta
        hpts = 3 if hg > ag else (1 if hg == ag else 0)
        apts = 3 if ag > hg else (1 if hg == ag else 0)
        self.form[home].add(hpts, hg, ag, home_sot, away_sot)
        self.form[away].add(apts, ag, hg, away_sot, home_sot)
        if date is not None:
            self.last_played[home] = self.last_played[away] = pd.Timestamp(date)


def build_features(results: pd.DataFrame):
    """Process dates in order. All same-day fixtures see only earlier-day information."""
    state = LiveRatings()
    rows = []
    ordered = results.sort_values(["season", "date", "home", "away"])
    for (season, date), game_day in ordered.groupby(["season", "date"], sort=True):
        state.start_season(int(season))
        for row in game_day.itertuples(index=False):
            x = state.features(row.home, row.away, date)
            rows.append({"season": int(season), "date": date,
                         "home": row.home, "away": row.away,
                         "hg": int(row.hg), "ag": int(row.ag), **x})
        # Only after all pre-match features for this date have been saved.
        for row in game_day.itertuples(index=False):
            state.record(row.home, row.away, int(row.hg), int(row.ag), date,
                         getattr(row, "hst", None), getattr(row, "ast", None))
    return pd.DataFrame(rows), state


def model_pair(alpha=0.2):
    return (
        make_pipeline(StandardScaler(), PoissonRegressor(alpha=alpha, max_iter=400)),
        make_pipeline(StandardScaler(), PoissonRegressor(alpha=alpha, max_iter=400)),
    )


def time_decay_weights(dates: pd.Series, half_life_days: float | None) -> np.ndarray | None:
    """Weight 0.5 ** (age / half-life), age counted back from the newest training match."""
    if half_life_days is None:
        return None
    age = (dates.max() - dates).dt.days.to_numpy()
    return 0.5 ** (age / half_life_days)


def fit_goal_models(training: pd.DataFrame, features=FEATURES,
                    half_life_days: float | None = None):
    """Fit the home- and away-goal Poisson models on the given feature columns.

    half_life_days down-weights older matches: a match that many days older than the
    newest training match counts half as much. None weights every match equally.
    """
    if len(training) < 200:
        raise ValueError("At least 200 historical matches recommended for training.")
    features = list(features)
    weights = time_decay_weights(training["date"], half_life_days)
    h_model, a_model = model_pair()
    h_model.fit(training[features], training["hg"], poissonregressor__sample_weight=weights)
    a_model.fit(training[features], training["ag"], poissonregressor__sample_weight=weights)
    return h_model, a_model


def model_features(models) -> list[str]:
    """The feature columns the goal models were fitted on, in order."""
    return list(models[0].feature_names_in_)


def predict_goals(models, X: pd.DataFrame):
    # PoissonRegressor produces strictly positive means.
    features = model_features(models)
    h = np.clip(models[0].predict(X[features]), 0.05, MAX_EXPECTED_GOALS)
    a = np.clip(models[1].predict(X[features]), 0.05, MAX_EXPECTED_GOALS)
    return h, a


def result_probabilities(lh, la, rho: float = 0.0):
    """Exact 1X2 outcome probabilities given Poisson goal counts.

    rho is the Dixon-Coles low-score correction (0 means independent goals). It only
    reweights the 0-0, 0-1, 1-0 and 1-1 scorelines, which shifts exactly
    2*rho*lh*la*exp(-lh-la) of probability between draw and home/away (half each).
    """
    lh, la = np.asarray(lh, dtype=float), np.asarray(la, dtype=float)
    p_home = 1.0 - skellam.cdf(0, lh, la)
    p_draw = skellam.pmf(0, lh, la)
    p_away = skellam.cdf(-1, lh, la)
    if rho:
        shift = rho * lh * la * np.exp(-lh - la)
        p_home, p_draw, p_away = p_home + shift, p_draw - 2 * shift, p_away + shift
    p = np.column_stack([p_home, p_draw, p_away])
    return p / p.sum(axis=1, keepdims=True)


# Expected goals are clipped to MAX_EXPECTED_GOALS, so these rho bounds keep every
# adjusted low-score probability non-negative for any prediction.
MAX_EXPECTED_GOALS = 5.5
RHO_BOUNDS = (-1 / MAX_EXPECTED_GOALS + 1e-6, 1 / MAX_EXPECTED_GOALS**2 - 1e-6)
MAX_SIMULATED_GOALS = 15  # truncation of the score grid when sampling with rho


def low_score_factor(hg, ag, lh, la, rho):
    """Dixon-Coles tau: how much rho scales the chance of each scoreline (1 above 1-1)."""
    hg, ag = np.asarray(hg), np.asarray(ag)
    return np.select(
        [(hg == 0) & (ag == 0), (hg == 0) & (ag == 1), (hg == 1) & (ag == 0), (hg == 1) & (ag == 1)],
        [1 - lh * la * rho, 1 + lh * rho, 1 + la * rho, np.full(np.shape(lh), 1 - rho)],
        default=1.0)


def fit_dixon_coles_rho(lh, la, hg, ag) -> float:
    """Maximum-likelihood rho given each match's expected goals.

    Only the low-score factor depends on rho, so the Poisson part of the likelihood is
    left out. A negative rho means more 0-0 and 1-1 results than independence predicts.
    """
    lh, la = np.asarray(lh, dtype=float), np.asarray(la, dtype=float)

    def negative_log_likelihood(rho):
        return -np.sum(np.log(low_score_factor(hg, ag, lh, la, rho)))

    return float(minimize_scalar(negative_log_likelihood, bounds=RHO_BOUNDS,
                                 method="bounded").x)


def fit_low_score_correction(models, training: pd.DataFrame) -> float:
    """Fit rho on the same matches the goal models were trained on."""
    lh, la = predict_goals(models, training)
    return fit_dixon_coles_rho(lh, la, training["hg"].to_numpy(), training["ag"].to_numpy())


def score_matrix(lh: float, la: float, rho: float = 0.0) -> np.ndarray:
    """P(home goals = i, away goals = j) for i, j up to MAX_SIMULATED_GOALS, summing to 1."""
    goals = np.arange(MAX_SIMULATED_GOALS + 1)
    grid = np.outer(poisson.pmf(goals, lh), poisson.pmf(goals, la))
    grid[:2, :2] *= low_score_factor(*np.meshgrid([0, 1], [0, 1], indexing="ij"), lh, la, rho)
    return grid / grid.sum()


def sample_scores(lh: float, la: float, rho: float, size: int, rng):
    """Draw `size` scorelines from the Dixon-Coles distribution of one match."""
    cumulative = np.cumsum(score_matrix(lh, la, rho).ravel())
    cells = np.minimum(np.searchsorted(cumulative, rng.uniform(size=size), side="right"),
                       cumulative.size - 1)
    return np.divmod(cells, MAX_SIMULATED_GOALS + 1)


def target_labels(data: pd.DataFrame):
    return np.where(data["hg"] > data["ag"], 0,
                    np.where(data["hg"] == data["ag"], 1, 2))


def season_label(start_year: int) -> str:
    return f"{start_year}/{(start_year + 1) % 100:02d}"


# Prior for the hierarchical attack/defence model (extension 3), chosen by remaining-match
# log loss on the validation seasons 2016/17-2020/21 (the result was flat near these values).
# carryover: how much of last season's strength a club keeps; season_sd: typical change from
# one season to the next; promoted_sd: how much promoted clubs differ from the average
# promoted club; first_sd: spread of strengths in the first season of data.
HIERARCHICAL_PRIOR = {"carryover": 1.0, "season_sd": 0.1, "promoted_sd": 0.25, "first_sd": 0.3}


@dataclass
class TeamStrengths:
    """Fitted attack/defence strengths for one season (log scale, 0 = average)."""
    season: int
    base: float
    home: float
    attack: dict[str, float]
    defence: dict[str, float]
    promoted_attack: float
    promoted_defence: float

    def predict(self, matches: pd.DataFrame):
        """Expected home and away goals; a club with no fitted strength counts as promoted."""
        att = lambda t: self.attack.get(t, self.promoted_attack)
        dfn = lambda t: self.defence.get(t, self.promoted_defence)
        eh = [self.base + self.home + att(h) - dfn(a) for h, a in zip(matches.home, matches.away)]
        ea = [self.base + att(a) - dfn(h) for h, a in zip(matches.home, matches.away)]
        return (np.clip(np.exp(eh), 0.05, MAX_EXPECTED_GOALS),
                np.clip(np.exp(ea), 0.05, MAX_EXPECTED_GOALS))


def _strength_prior_links(team_seasons: list[tuple[str, int]], first_season: int):
    """Split team-seasons into those continuing from last season (with the index of last
    season's entry), promoted ones, and those in the first season of data."""
    position = {ts: i for i, ts in enumerate(team_seasons)}
    continuing, previous, promoted, first = [], [], [], []
    for i, (team, season) in enumerate(team_seasons):
        if season == first_season:
            first.append(i)
        elif (team, season - 1) in position:
            continuing.append(i)
            previous.append(position[(team, season - 1)])
        else:
            promoted.append(i)
    return (np.array(continuing, dtype=int), np.array(previous, dtype=int),
            np.array(promoted, dtype=int), np.array(first, dtype=int))


def fit_team_strengths(results: pd.DataFrame, season: int, teams: list[str],
                       prior: dict | None = None) -> TeamStrengths:
    """Maximum a posteriori fit of per-season attack/defence strengths with partial pooling.

    results: every match known at the cutoff (earlier seasons and this season so far).
    teams: this season's clubs, which may have no matches yet (a pre-season forecast).
    Each club-season's strength is drawn around carryover * its strength last season, or,
    for a promoted club, around a promoted-club average that is fitted from all promoted
    clubs: they borrow strength from each other. The fit uses L-BFGS with exact gradients.
    """
    prior = {**HIERARCHICAL_PRIOR, **(prior or {})}
    gamma, season_sd = prior["carryover"], prior["season_sd"]
    promoted_sd, first_sd = prior["promoted_sd"], prior["first_sd"]
    data = results.loc[results.season <= season]
    first_season = int(data.season.min()) if len(data) else season
    team_seasons = sorted({(t, int(s)) for s, h, a in zip(data.season, data.home, data.away)
                           for t in (h, a)} | {(t, season) for t in teams},
                          key=lambda ts: (ts[1], ts[0]))
    index = {ts: i for i, ts in enumerate(team_seasons)}
    n = len(team_seasons)
    hi = np.array([index[(h, int(s))] for h, s in zip(data.home, data.season)], dtype=int)
    ai = np.array([index[(a, int(s))] for a, s in zip(data.away, data.season)], dtype=int)
    hg, ag = data.hg.to_numpy(float), data.ag.to_numpy(float)
    cont, prev, prom, first = _strength_prior_links(team_seasons, first_season)

    def objective(theta):
        base, home, prom_att, prom_def = theta[:4]
        att, dfn = theta[4:4 + n], theta[4 + n:]
        eh, ea = base + home + att[hi] - dfn[ai], base + att[ai] - dfn[hi]
        lh, la = np.exp(eh), np.exp(ea)
        value = np.sum(lh - hg * eh) + np.sum(la - ag * ea)  # Poisson, constants dropped
        rh, ra = lh - hg, la - ag
        grad = np.zeros_like(theta)
        grad[0], grad[1] = rh.sum() + ra.sum(), rh.sum()
        g_att = np.bincount(hi, rh, n) + np.bincount(ai, ra, n)
        g_def = -np.bincount(ai, rh, n) - np.bincount(hi, ra, n)
        for k, (vec, g, prom_mean) in enumerate(((att, g_att, prom_att), (dfn, g_def, prom_def))):
            step = vec[cont] - gamma * vec[prev]
            value += np.sum(step**2) / (2 * season_sd**2)
            g[cont] += step / season_sd**2
            np.add.at(g, prev, -gamma * step / season_sd**2)
            gap = vec[prom] - prom_mean
            value += np.sum(gap**2) / (2 * promoted_sd**2)
            g[prom] += gap / promoted_sd**2
            grad[2 + k] = -gap.sum() / promoted_sd**2 + prom_mean  # plus a N(0, 1) prior
            value += prom_mean**2 / 2 + np.sum(vec[first]**2) / (2 * first_sd**2)
            g[first] += vec[first] / first_sd**2
        grad[4:4 + n], grad[4 + n:] = g_att, g_def
        return value, grad

    start = np.zeros(4 + 2 * n)
    if len(data):
        start[0] = np.log(max((hg.mean() + ag.mean()) / 2, 0.1))
    fit = minimize(objective, start, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    theta = fit.x
    att, dfn = theta[4:4 + n], theta[4 + n:]
    return TeamStrengths(
        season=season, base=float(theta[0]), home=float(theta[1]),
        attack={t: float(att[index[(t, season)]]) for t in teams},
        defence={t: float(dfn[index[(t, season)]]) for t in teams},
        promoted_attack=float(theta[2]), promoted_defence=float(theta[3]))


@dataclass(frozen=True)
class ModelSettings:
    """Choices about the goal model, kept together so every backtest and forecast uses the
    same ones. The defaults are the original model."""
    features: tuple[str, ...] = tuple(FEATURES)
    half_life_days: float | None = None
    dixon_coles: bool = False
    # "glm": Poisson regression on Elo and form; "hierarchical": attack/defence strengths;
    # or one of CLASSIFIERS, which predict home/draw/away directly from the same features.
    model: str = "glm"


FEATURE_SETS = {
    "base": tuple(FEATURES),
    "rest": tuple(FEATURES + REST_FEATURES),
    "shots": tuple(FEATURES + SHOT_FEATURES),
    "all": tuple(FEATURES + REST_FEATURES + SHOT_FEATURES),
}


# Outcome classifiers (extension 5). Hyperparameters were chosen by remaining-match log loss
# on the validation seasons 2016/17-2020/21; the simplest settings tried did best.
CLASSIFIERS = ("logistic", "xgboost", "catboost")
CLASSIFIER_PARAMS = {
    "logistic": {"alpha": 10.0},  # = C 0.1; scikit-learn 1.10 renamed C to alpha = 1/C
    "xgboost": {"max_depth": 2, "n_estimators": 150, "learning_rate": 0.03},
    "catboost": {"depth": 3, "iterations": 300, "learning_rate": 0.03},
}


def make_classifier(name: str, params: dict | None = None):
    """A fresh, unfitted home/draw/away classifier. xgboost and catboost are imported only
    when used, so the Poisson models don't need them."""
    params = {**CLASSIFIER_PARAMS[name], **(params or {})}
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **params))
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(objective="multi:softprob", subsample=0.8, min_child_weight=5,
                             random_state=0, n_jobs=4, **params)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(loss_function="MultiClass", random_seed=0, verbose=0,
                                  thread_count=4, allow_writing_files=False, **params)
    raise ValueError(f"Unknown classifier: {name}")


def fit_classifier(training: pd.DataFrame, settings: "ModelSettings", params: dict | None = None):
    classifier = make_classifier(settings.model, params)
    classifier.fit(training[list(settings.features)].to_numpy(), target_labels(training))
    return classifier


def classifier_probabilities(classifier, X: pd.DataFrame, features) -> np.ndarray:
    """Home/draw/away probabilities, columns in that order."""
    probs = classifier.predict_proba(X[list(features)].to_numpy())
    return probs[:, np.argsort(classifier.classes_)]


def fit_model(training: pd.DataFrame, settings: ModelSettings):
    """Fit the goal models and, if asked, the Dixon-Coles rho. Returns (models, rho)."""
    models = fit_goal_models(training, settings.features, settings.half_life_days)
    rho = fit_low_score_correction(models, training) if settings.dixon_coles else 0.0
    return models, rho


class RemainingForecast(NamedTuple):
    """Predictions for the remaining fixtures from one fitted model.

    lh, la: expected goals. probs: home/draw/away probabilities from a classifier, or None
    when they follow from lh, la and rho. models: the Poisson goal models when the model can
    use path-dependent simulation (only "glm"), else None.
    """
    lh: np.ndarray
    la: np.ndarray
    rho: float
    models: tuple | None
    probs: np.ndarray | None = None


def forecast_remaining(observed: pd.DataFrame, history: pd.DataFrame, ratings: "LiveRatings",
                       season: int, teams: list[str], future: pd.DataFrame,
                       settings: ModelSettings) -> RemainingForecast:
    """Fit the chosen model on everything known at the cutoff and predict the remaining
    fixtures. Classifiers also fit the Poisson goal models, which supply the scorelines."""
    if settings.model == "hierarchical":
        strengths = fit_team_strengths(observed, season, teams)
        rho = 0.0
        if settings.dixon_coles:
            train_h, train_a = strengths.predict(observed)
            rho = fit_dixon_coles_rho(train_h, train_a, observed.hg.to_numpy(),
                                      observed.ag.to_numpy())
        return RemainingForecast(*strengths.predict(future), rho, None)
    if settings.model != "glm" and settings.model not in CLASSIFIERS:
        raise ValueError(f"Unknown model: {settings.model}")
    models, rho = fit_model(history, settings)
    if future.empty:
        return RemainingForecast(np.array([]), np.array([]), rho, models)
    X = fixture_features(future, ratings)
    lh, la = predict_goals(models, X)
    if settings.model == "glm":
        return RemainingForecast(lh, la, rho, models)
    probs = classifier_probabilities(fit_classifier(history, settings), X, settings.features)
    return RemainingForecast(lh, la, rho, None, probs)


def fixture_rest_days(future: pd.DataFrame, ratings: "LiveRatings"):
    """Rest days before each remaining fixture, from each club's last real match and the
    fixture list (which is published in advance, so no results are needed)."""
    last = dict(ratings.last_played)
    home_rest, away_rest = np.empty(len(future)), np.empty(len(future))
    for k in np.argsort(future["date"].to_numpy(), kind="stable"):
        row = future.iloc[k]
        for club, out in ((row.home, home_rest), (row.away, away_rest)):
            previous = last.get(club)
            out[k] = MAX_REST_DAYS if previous is None else min(
                (row.date - previous).days, MAX_REST_DAYS)
        last[row.home] = last[row.away] = row.date
    return home_rest, away_rest


def fixture_features(future: pd.DataFrame, ratings: "LiveRatings") -> pd.DataFrame:
    """Pre-match features for the remaining fixtures with ratings frozen at the cutoff,
    except rest days, which come from the fixture list."""
    X = pd.DataFrame([ratings.features(row.home, row.away)
                      for row in future.itertuples(index=False)], index=future.index)
    if len(future):
        X["home_rest_days"], X["away_rest_days"] = fixture_rest_days(future, ratings)
    return X


def evaluate_season(rows: pd.DataFrame, test_season: int,
                    settings: ModelSettings = ModelSettings()) -> dict:
    """Train on all seasons before test_season, then score predictions for test_season.

    The baseline predicts every match with the training data's average home and away
    goals, i.e. it knows about home advantage but nothing about the teams.
    """
    if settings.model == "hierarchical":
        raise ValueError("The season backtest updates Elo and form live, so it does not work "
                         "for the hierarchical model; use the rolling-origin backtest instead.")
    train = rows.loc[rows.season < test_season]
    test = rows.loc[rows.season == test_season]
    if len(test) == 0:
        raise ValueError(f"No test games in season {test_season}.")
    models, rho = fit_model(train, settings)
    lh, la = predict_goals(models, test)
    if settings.model in CLASSIFIERS:
        p = classifier_probabilities(fit_classifier(train, settings), test, settings.features)
    else:
        p = result_probabilities(lh, la, rho)
    y = target_labels(test)
    actual_one_hot = np.eye(3)[y]
    baseline_h = np.full(len(test), train.hg.mean())
    baseline_a = np.full(len(test), train.ag.mean())
    baseline_prob = result_probabilities(baseline_h, baseline_a)
    return {
        "season": test_season,
        "matches": len(test),
        "rho": rho,
        "accuracy": accuracy_score(y, np.argmax(p, axis=1)),
        "log_loss": log_loss(y, p, labels=[0, 1, 2]),
        "baseline_log_loss": log_loss(y, baseline_prob, labels=[0, 1, 2]),
        "brier": float(np.mean(np.sum((p - actual_one_hot) ** 2, axis=1))),
        "baseline_brier": float(np.mean(np.sum((baseline_prob - actual_one_hot) ** 2, axis=1))),
        "home_goals_mae": mean_absolute_error(test.hg, lh),
        "away_goals_mae": mean_absolute_error(test.ag, la),
    }


def validation_report(rows: pd.DataFrame, test_season: int):
    score = evaluate_season(rows, test_season)
    print(f"\nOUT-OF-SAMPLE EVALUATION — season {season_label(test_season)}")
    print(f"Matches tested: {score['matches']}")
    print(f"Match-outcome accuracy: {score['accuracy']:.3f}")
    print(f"Multiclass log loss:   {score['log_loss']:.3f}")
    print(f"Multiclass Brier:      {score['brier']:.3f}")
    print(f"Naive Brier baseline:  {score['baseline_brier']:.3f} (lower is better)")
    print(f"Home goals MAE:        {score['home_goals_mae']:.3f}")
    print(f"Away goals MAE:        {score['away_goals_mae']:.3f}")
    print("Note: One season is an illustration; use multi-season rolling backtests for rigor.")


def backtest_seasons_for(rows: pd.DataFrame, before_season: int, n_seasons: int) -> list[int]:
    """The last n_seasons seasons before before_season that have earlier seasons to train on."""
    if n_seasons < 1:
        raise ValueError("Backtest needs at least one season.")
    available = sorted(int(s) for s in rows.season.unique() if s < before_season)
    testable = available[1:]  # the first season has nothing earlier to train on
    if not testable:
        raise ValueError("Backtest needs at least two seasons of data.")
    return testable[-n_seasons:]


def rolling_backtest(rows: pd.DataFrame, test_seasons: list[int],
                     settings: ModelSettings = ModelSettings()) -> pd.DataFrame:
    """Evaluate each test season with a model trained only on the seasons before it."""
    table = pd.DataFrame([evaluate_season(rows, s, settings)
                          for s in test_seasons]).set_index("season")
    # Share of the baseline's error the model removes: above 0 means better than baseline.
    table["brier_skill"] = 1 - table["brier"] / table["baseline_brier"]
    return table


def backtest_report(rows: pd.DataFrame, test_seasons: list[int],
                    settings: ModelSettings = ModelSettings()) -> pd.DataFrame:
    table = rolling_backtest(rows, test_seasons, settings)
    show = table[["matches", "accuracy", "log_loss", "baseline_log_loss",
                  "brier", "baseline_brier", "brier_skill"]].copy()
    show.index = [season_label(s) for s in show.index]
    show.loc["Average"] = show.mean()
    show["matches"] = show["matches"].astype(int)
    print(f"\nROLLING BACKTEST — {len(table)} seasons, each trained only on earlier seasons")
    print(show.round(3).to_string())
    beat = int((table["brier"] < table["baseline_brier"]).sum())
    print(f"Model beat the naive baseline (lower Brier) in {beat} of {len(table)} seasons.")
    return table


DEFAULT_ORIGIN_MATCHWEEKS = (0, 10, 20, 30)
MATCHES_PER_ROUND = 10
OUTCOMES = ("home", "draw", "away")


def origin_cutoff(season_results: pd.DataFrame, matchweek: int) -> pd.Timestamp:
    """End-of-day cutoff after about `matchweek` rounds of one season.

    The data has no matchweek column, so matchweek m means the day on which the season's
    (10*m)-th match was played; every match on or before that day counts as played.
    Matchweek 0 is the day before the season's first match.
    """
    dates = season_results["date"].sort_values().reset_index(drop=True)
    n_played = matchweek * MATCHES_PER_ROUND
    if matchweek < 0 or n_played >= len(dates):
        raise ValueError(f"Matchweek {matchweek} leaves no matches to forecast "
                         f"in a season of {len(dates)} matches.")
    if matchweek == 0:
        return dates.iloc[0].normalize() - pd.Timedelta(days=1)
    return dates.iloc[n_played - 1].normalize()


def final_table(season_results: pd.DataFrame,
                deductions: dict[str, int] | None = None) -> pd.DataFrame:
    """Final table of a completed season under Rule C.17, after any points deductions:
    one row per club, best first, with its points and final position."""
    teams = sorted(set(season_results.home) | set(season_results.away))
    table = current_standings(season_results, teams, deductions)
    idx = {team: i for i, team in enumerate(teams)}
    results = {(idx[r.home], idx[r.away]): (int(r.hg), int(r.ag))
               for r in season_results.itertuples(index=False)}
    points, gf = table["points"].to_numpy()[None, :], table["gf"].to_numpy()[None, :]
    gd = gf - table["ga"].to_numpy()[None, :]
    order, _ = rank_tables(points, gd, gf, np.zeros(points.shape),
                           lambda s, h, a: results.get((h, a)))
    best_first = order[0, ::-1]
    return pd.DataFrame({"team": [teams[k] for k in best_first],
                         "points": points[0, best_first], "gd": gd[0, best_first],
                         "gf": gf[0, best_first],
                         "position": np.arange(1, len(teams) + 1)})


def season_champion(season_results: pd.DataFrame,
                    deductions: dict[str, int] | None = None) -> str:
    """Champion of a completed season under Rule C.17, after any points deductions."""
    table = final_table(season_results, deductions)
    first, second = table.iloc[0], table.iloc[1]
    if (first.points, first.gd, first.gf) == (second.points, second.gd, second.gf):
        warnings.warn(f"{first.team} and {second.team} are level on points, GD and GF; "
                      "the title is decided by head-to-head (or a play-off if still level).")
    return first.team


# What forecast_from_origin keeps for every club, from both the model and the baseline.
CLUB_FORECAST_COLUMNS = ["title_probability", "expected_final_points", "p05_points",
                         "p95_points", "average_finish", "top_four_probability",
                         "top_half_probability", "relegation_probability"]


def forecast_from_origin(results: pd.DataFrame, season: int, matchweek: int,
                         n_sims: int = 2000, seed: int = 0,
                         settings: ModelSettings = ModelSettings(),
                         path_simulation: bool = True):
    """Forecast the rest of a past season using only results known at the matchweek cutoff.

    This repeats what run() does live: ratings and goal models use results up to the
    cutoff, ratings stay fixed for the remaining fixtures, and the season is finished by
    simulation. With path_simulation, ratings instead update after every simulated match,
    and each remaining match's forecast is its probabilities averaged over the simulated
    seasons. The baseline gives every remaining match the training data's average home
    and away goals and starts from the same real table, so it knows the table at the
    cutoff but nothing else about the teams.

    Returns (matches, title): one row per remaining match and one row per club. Each club
    row has the model's and the baseline's forecast (CLUB_FORECAST_COLUMNS) and the club's
    real final points and position.
    """
    season_games = results.loc[results.season == season].sort_values(["date", "home", "away"])
    teams = sorted(set(season_games.home) | set(season_games.away))
    if len(season_games) != 380 or len(teams) != 20:
        raise ValueError(f"Season {season} is not a complete 20-club, 380-match season "
                         f"({len(teams)} clubs, {len(season_games)} matches).")
    cutoff = origin_cutoff(season_games, matchweek)
    observed = results.loc[(results.season < season) |
                           ((results.season == season) & (results.date <= cutoff))]
    played = season_games.loc[season_games.date <= cutoff]
    future = season_games.loc[season_games.date > cutoff].reset_index(drop=True)

    history, ratings = build_features(observed)
    # Before the first match, observed data ends last season: still regress Elo and reset form.
    ratings.start_season(season)
    lh, la, rho, models, outcome_probs = forecast_remaining(
        observed, history, ratings, season, teams, future, settings)
    base_h = np.full(len(future), history.hg.mean())
    base_a = np.full(len(future), history.ag.mean())

    # Only deductions announced by the cutoff; the real final table uses them all.
    standings = current_standings(played, teams, deductions_as_of(season, cutoff))
    # The same seed for both runs, so differences come from the forecasts, not the dice.
    if path_simulation and models is not None:
        model_sim = simulate_league_path(teams, standings, future, models, ratings,
                                         n_sims=n_sims, seed=seed, played=played, rho=rho,
                                         match_probabilities=True)
        model_p = model_sim.attrs["match_probabilities"]
    elif outcome_probs is not None:
        model_sim = simulate_league_outcomes(teams, standings, future, outcome_probs, lh, la,
                                             n_sims=n_sims, seed=seed, played=played, rho=rho)
        model_p = outcome_probs
    else:
        model_sim = simulate_league(teams, standings, future, lh, la, n_sims=n_sims,
                                    seed=seed, played=played, rho=rho)
        model_p = result_probabilities(lh, la, rho)
    base_sim = simulate_league(teams, standings, future, base_h, base_a, n_sims=n_sims,
                               seed=seed, played=played)

    matches = future[["season", "date", "home", "away", "hg", "ag"]].copy()
    matches["matchweek"] = matchweek
    matches["outcome"] = target_labels(future)
    base_p = result_probabilities(base_h, base_a)
    for k, name in enumerate(OUTCOMES):
        matches[f"p_{name}"] = model_p[:, k]
        matches[f"baseline_p_{name}"] = base_p[:, k]

    title = model_sim[["team", *CLUB_FORECAST_COLUMNS]].merge(
        base_sim[["team", *CLUB_FORECAST_COLUMNS]].rename(
            columns={c: f"baseline_{c}" for c in CLUB_FORECAST_COLUMNS}), on="team")
    final = final_table(season_games, deductions_as_of(season)).set_index("team")
    title["final_points"] = title["team"].map(final["points"])
    title["final_position"] = title["team"].map(final["position"])
    title["season"] = season
    title["matchweek"] = matchweek
    title["cutoff"] = cutoff
    title["played"] = len(played)
    title["champion"] = title["team"] == season_champion(season_games, deductions_as_of(season))
    title["tiebreak_changed_champion"] = model_sim.attrs["tiebreak_changed_champion"]
    return matches, title


def calibration_table(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Reliability table: per outcome and probability bin, the average forecast vs. how often
    that outcome really happened. A well-calibrated model has forecast close to observed."""
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for k, name in enumerate(OUTCOMES):
        p = probs[:, k]
        happened = outcomes == k
        bins = np.digitize(p, edges[1:-1])  # 0 .. n_bins-1; a forecast of exactly 1 goes in the top bin
        for b in range(n_bins):
            in_bin = bins == b
            if in_bin.any():
                rows.append({"outcome": name, "bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}",
                             "matches": int(in_bin.sum()),
                             "forecast": float(p[in_bin].mean()),
                             "observed": float(happened[in_bin].mean())})
    return pd.DataFrame(rows)


def expected_calibration_error(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> float:
    """Match-weighted average gap between forecast and observed frequency, averaged over
    home/draw/away. 0 is perfect; 0.02 means forecasts are off by about 2 points on average."""
    table = calibration_table(probs, outcomes, n_bins)
    weighted_gap = (table["forecast"] - table["observed"]).abs() * table["matches"]
    return float((weighted_gap.groupby(table["outcome"]).sum() / len(outcomes)).mean())


def match_scores(matches: pd.DataFrame) -> pd.DataFrame:
    """Brier, log loss and calibration error of the remaining-match forecasts, per origin."""
    model_cols = [f"p_{name}" for name in OUTCOMES]
    base_cols = [f"baseline_p_{name}" for name in OUTCOMES]
    rows = []
    for matchweek, group in matches.groupby("matchweek"):
        y = group["outcome"].to_numpy()
        actual = np.eye(3)[y]
        p, b = group[model_cols].to_numpy(), group[base_cols].to_numpy()
        rows.append({
            "matchweek": matchweek, "matches": len(group),
            "brier": float(np.mean(np.sum((p - actual) ** 2, axis=1))),
            "baseline_brier": float(np.mean(np.sum((b - actual) ** 2, axis=1))),
            "log_loss": log_loss(y, p, labels=[0, 1, 2]),
            "baseline_log_loss": log_loss(y, b, labels=[0, 1, 2]),
            "calibration_error": expected_calibration_error(p, y),
            "baseline_calibration_error": expected_calibration_error(b, y),
        })
    return pd.DataFrame(rows).set_index("matchweek")


def title_scores(title: pd.DataFrame, n_sims: int) -> pd.DataFrame:
    """Score each title forecast (one season, one origin) against the real champion.

    title_brier: sum over clubs of (probability - 1 if champion else 0)^2; 0 is perfect, 2 is
    the worst. title_log_loss: -log(probability given to the real champion), with a floor of
    half a simulation so a champion that never won a simulated season gives a finite score.
    champion_rank: 1 means the real champion was the favourite.
    """
    floor = 0.5 / n_sims
    rows = []
    for (season, matchweek), group in title.groupby(["season", "matchweek"]):
        is_champ = group["champion"].to_numpy()
        row = {"season": season, "matchweek": matchweek, "played": int(group["played"].iloc[0]),
               "champion": group.loc[group["champion"], "team"].iloc[0]}
        if "tiebreak_changed_champion" in group:
            row["tiebreak_changed_champion"] = float(group["tiebreak_changed_champion"].iloc[0])
        for prefix, column in (("", "title_probability"),
                               ("baseline_", "baseline_title_probability")):
            p = group[column].to_numpy()
            p_champ = float(p[is_champ][0])
            row[f"{prefix}title_brier"] = float(np.sum((p - is_champ) ** 2))
            row[f"{prefix}champion_probability"] = p_champ
            row[f"{prefix}title_log_loss"] = float(-np.log(max(p_champ, floor)))
            row[f"{prefix}champion_rank"] = int((p > p_champ).sum() + 1)
        rows.append(row)
    return pd.DataFrame(rows)


def rolling_origin_backtest(results: pd.DataFrame, test_seasons: list[int],
                            matchweeks=DEFAULT_ORIGIN_MATCHWEEKS,
                            n_sims: int = 2000, seed: int = 0,
                            settings: ModelSettings = ModelSettings(),
                            path_simulation: bool = True):
    """Forecast each test season from several matchweeks, each time using only what was known.

    Returns (matches, titles): every remaining-match forecast, and one scored title
    forecast per (season, matchweek).
    """
    if not matchweeks:
        raise ValueError("Rolling-origin backtest needs at least one matchweek.")
    match_parts, title_parts = [], []
    for season in test_seasons:
        for matchweek in matchweeks:
            matches, title = forecast_from_origin(results, season, matchweek, n_sims, seed,
                                                  settings, path_simulation)
            match_parts.append(matches)
            title_parts.append(title)
    matches = pd.concat(match_parts, ignore_index=True)
    titles = title_scores(pd.concat(title_parts, ignore_index=True), n_sims)
    return matches, titles


def club_forecast_backtest(results: pd.DataFrame, test_seasons: list[int],
                           matchweeks=DEFAULT_ORIGIN_MATCHWEEKS, n_sims: int = 2000,
                           seed: int = 0, settings: ModelSettings = ModelSettings(),
                           path_simulation: bool = True) -> pd.DataFrame:
    """Every club's forecast finish from each origin, next to where it really finished.

    The same forecasts as rolling_origin_backtest, kept one row per (season, matchweek,
    club) instead of being reduced to a title score, so any club's forecast can be checked.
    """
    if not matchweeks:
        raise ValueError("The club backtest needs at least one matchweek.")
    parts = [forecast_from_origin(results, season, matchweek, n_sims, seed, settings,
                                  path_simulation)[1]
             for season in test_seasons for matchweek in matchweeks]
    return pd.concat(parts, ignore_index=True)


def finish_scores(clubs: pd.DataFrame) -> pd.DataFrame:
    """Score club finish forecasts (from club_forecast_backtest) per origin matchweek.

    finish_error: average |forecast average finish - real position|, in places.
    points_error: average |forecast expected points - real points|.
    interval_coverage: share of clubs whose real points fell inside the forecast's 5th-95th
    percentile range; about 0.90 means the ranges are as wide as they should be.
    relegation_brier, top_four_brier: Brier score of those yes/no forecasts (0 is perfect).
    Every score also comes for the baseline, which knows the table but not the teams.
    """
    rows = []
    for matchweek, group in clubs.groupby("matchweek"):
        n = group["final_position"].max()
        relegated = (group["final_position"] > n - RELEGATED).astype(float)
        top_four = (group["final_position"] <= TOP_FOUR).astype(float)
        row = {"matchweek": matchweek, "club_seasons": len(group)}
        for prefix in ("", "baseline_"):
            row[f"{prefix}finish_error"] = float(
                (group[f"{prefix}average_finish"] - group["final_position"]).abs().mean())
            row[f"{prefix}points_error"] = float(
                (group[f"{prefix}expected_final_points"] - group["final_points"]).abs().mean())
            row[f"{prefix}interval_coverage"] = float(
                group["final_points"].between(group[f"{prefix}p05_points"],
                                              group[f"{prefix}p95_points"]).mean())
            row[f"{prefix}relegation_brier"] = float(
                ((group[f"{prefix}relegation_probability"] - relegated) ** 2).mean())
            row[f"{prefix}top_four_brier"] = float(
                ((group[f"{prefix}top_four_probability"] - top_four) ** 2).mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("matchweek")


def binary_calibration(probs, happened, edges=(0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1)):
    """Reliability table for one yes/no event, such as relegation: per probability bin,
    the average forecast vs. how often the event really happened. The bins are narrow near
    0 and 1, where most forecasts of a rare event fall."""
    probs, happened = np.asarray(probs, dtype=float), np.asarray(happened, dtype=float)
    bins = np.clip(np.digitize(probs, edges[1:-1], right=True), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        in_bin = bins == b
        if in_bin.any():
            rows.append({"bin": f"{edges[b]:.2f}-{edges[b + 1]:.2f}",
                         "forecasts": int(in_bin.sum()),
                         "forecast": float(probs[in_bin].mean()),
                         "observed": float(happened[in_bin].mean())})
    return pd.DataFrame(rows)


def rolling_origin_report(results: pd.DataFrame, test_seasons: list[int],
                          matchweeks=DEFAULT_ORIGIN_MATCHWEEKS, n_sims: int = 2000,
                          settings: ModelSettings = ModelSettings(),
                          path_simulation: bool = True):
    matches, titles = rolling_origin_backtest(results, test_seasons, matchweeks, n_sims,
                                              settings=settings,
                                              path_simulation=path_simulation)
    print(f"\nROLLING-ORIGIN BACKTEST — {len(test_seasons)} seasons x {len(matchweeks)} "
          f"origins (matchweeks {', '.join(map(str, matchweeks))}), {n_sims} simulations each")
    print("Each forecast uses only results up to its origin, like a live forecast would.")

    print("\nRemaining-match forecasts, by origin matchweek (all seasons pooled)")
    print(match_scores(matches).round(3).to_string())

    model_p = matches[[f"p_{name}" for name in OUTCOMES]].to_numpy()
    calibration = calibration_table(model_p, matches["outcome"].to_numpy())
    print("\nMatch calibration, all origins pooled (forecast vs. how often it happened)")
    print(calibration.round(3).to_string(index=False))

    summary = titles.groupby("matchweek").agg(
        seasons=("season", "size"),
        title_brier=("title_brier", "mean"),
        baseline_title_brier=("baseline_title_brier", "mean"),
        p_champion=("champion_probability", "mean"),
        baseline_p_champion=("baseline_champion_probability", "mean"),
        title_log_loss=("title_log_loss", "mean"),
        baseline_title_log_loss=("baseline_title_log_loss", "mean"),
        favourite_won=("champion_rank", lambda r: float((r == 1).mean())),
        baseline_favourite_won=("baseline_champion_rank", lambda r: float((r == 1).mean())),
    )
    print("\nTitle forecasts, by origin matchweek (averaged over seasons; lower Brier/log loss "
          "is better)")
    print(summary.round(3).to_string())

    detail = titles.pivot(index="season", columns="matchweek", values="champion_probability")
    detail.index = [f"{season_label(s)} ({c})" for s, c in
                    titles.groupby("season")["champion"].first().items()]
    detail.columns = [f"MW{m}" for m in detail.columns]
    print("\nProbability the model gave the real champion, by season and origin")
    print(detail.round(3).to_string())
    print(f"Head-to-head tiebreakers changed the simulated champion in "
          f"{titles['tiebreak_changed_champion'].mean():.3%} of simulated seasons.")
    return matches, titles


# Points removed by the league, as (date announced, club, points removed) per season.
# A reduction on appeal is a negative entry. Dated, so a backtest from an earlier cutoff
# only knows about deductions that had been announced by then.
POINT_DEDUCTIONS = {
    2023: [
        ("2023-11-17", "Everton", 10),       # PSR breach, 2021/22
        ("2024-02-26", "Everton", -4),       # cut to 6 on appeal
        ("2024-03-18", "Nott'm Forest", 4),  # PSR breach, 2022/23
        ("2024-04-08", "Everton", 2),        # second PSR breach, 2022/23
    ],
}


def deductions_as_of(season: int, cutoff=None) -> dict[str, int]:
    """Points each club had been docked in a season by the cutoff (all of them if None)."""
    totals: dict[str, int] = defaultdict(int)
    for announced, team, points in POINT_DEDUCTIONS.get(season, []):
        if cutoff is None or pd.Timestamp(announced) <= cutoff:
            totals[team] += points
    return {team: points for team, points in totals.items() if points}


def model_candidates() -> dict:
    """Every model the comparison runs: name -> (settings, path_simulation)."""
    return {
        "glm, fixed ratings": (ModelSettings(), False),
        "glm, path simulation": (ModelSettings(), True),
        "hierarchical": (ModelSettings(model="hierarchical"), False),
        **{name: (ModelSettings(model=name), False) for name in CLASSIFIERS},
    }


def _comparison_row(name: str, matches: pd.DataFrame, titles: pd.DataFrame, prefix: str) -> dict:
    cols = [f"{prefix}p_{outcome}" for outcome in OUTCOMES]
    p, y = matches[cols].to_numpy(), matches["outcome"].to_numpy()
    title = lambda column: titles[f"{'baseline_' if prefix else ''}{column}"]
    return {
        "model": name,
        "match_log_loss": log_loss(y, p, labels=[0, 1, 2]),
        "match_brier": float(np.mean(np.sum((p - np.eye(3)[y]) ** 2, axis=1))),
        "calibration_error": expected_calibration_error(p, y),
        "title_brier": float(title("title_brier").mean()),
        "title_log_loss": float(title("title_log_loss").mean()),
        "p_champion": float(title("champion_probability").mean()),
        "favourite_won": float((title("champion_rank") == 1).mean()),
    }


def compare_models(results: pd.DataFrame, test_seasons: list[int],
                   matchweeks=DEFAULT_ORIGIN_MATCHWEEKS, n_sims: int = 2000, seed: int = 0,
                   candidates: dict | None = None) -> pd.DataFrame:
    """Run every candidate through the same rolling-origin backtest: one row per model,
    with match and title scores pooled over all seasons and origins."""
    rows = []
    for name, (settings, path) in (candidates or model_candidates()).items():
        matches, titles = rolling_origin_backtest(results, test_seasons, matchweeks, n_sims,
                                                  seed, settings, path)
        if not rows:  # the naive baseline is the same in every run
            rows.append(_comparison_row("baseline (average goals)", matches, titles, "baseline_"))
        rows.append(_comparison_row(name, matches, titles, ""))
    return pd.DataFrame(rows).set_index("model")


def compare_models_report(results: pd.DataFrame, test_seasons: list[int],
                          matchweeks=DEFAULT_ORIGIN_MATCHWEEKS, n_sims: int = 2000):
    table = compare_models(results, test_seasons, matchweeks, n_sims)
    print(f"\nMODEL COMPARISON — rolling-origin backtest, {len(test_seasons)} seasons x "
          f"{len(matchweeks)} origins, {n_sims} simulations each (lower is better, except "
          "p_champion and favourite_won)")
    print(table.round(3).to_string())
    return table


def current_standings(current: pd.DataFrame, teams: list[str],
                      deductions: dict[str, int] | None = None):
    stats = {t: {"points": 0, "gf": 0, "ga": 0, "played": 0} for t in teams}
    for team, points in (deductions or {}).items():
        if team not in stats:
            raise ValueError(f"Points deduction for a club not in this season: {team}")
        stats[team]["points"] -= points
    for row in current.itertuples(index=False):
        h, a, hg, ag = row.home, row.away, int(row.hg), int(row.ag)
        if h not in stats or a not in stats:
            raise ValueError(f"Played team not in current fixture schedule: {h}, {a}")
        stats[h]["points"] += 3 if hg > ag else (1 if hg == ag else 0)
        stats[a]["points"] += 3 if ag > hg else (1 if hg == ag else 0)
        stats[h]["gf"] += hg
        stats[h]["ga"] += ag
        stats[a]["gf"] += ag
        stats[a]["ga"] += hg
        stats[h]["played"] += 1
        stats[a]["played"] += 1
    return pd.DataFrame.from_dict(stats, orient="index").loc[teams]


def prepare_schedule(results: pd.DataFrame, fixtures: pd.DataFrame,
                     cutoff: pd.Timestamp, current_season: int):
    played_all = results.loc[results.season == current_season].copy()
    # The union permits historical as-of forecasts with the currently available files.
    schedule = pd.concat([
        played_all[["date", "home", "away"]], fixtures[["date", "home", "away"]]
    ], ignore_index=True).sort_values("date")
    schedule = schedule.drop_duplicates(["home", "away"], keep="first")
    if len(schedule) != 380:
        raise ValueError(f"Expected 380 matches in the current schedule, found {len(schedule)}. "
                         "Check missing fixtures, duplicate clubs, or source updates.")
    all_teams = sorted(set(schedule.home) | set(schedule.away))
    if len(all_teams) != 20:
        raise ValueError(f"Expected 20 teams, found {len(all_teams)}: {all_teams}")
    counts = pd.concat([schedule.home, schedule.away]).value_counts()
    if not counts.eq(38).all():
        raise ValueError("Season schedule is inconsistent: not all teams have 38 fixtures.")
    if any(schedule.home == schedule.away):
        raise ValueError("Invalid schedule: a team cannot play itself.")
    expected_pairs = {(h, a) for h in all_teams for a in all_teams if h != a}
    actual_pairs = set(zip(schedule.home, schedule.away))
    if actual_pairs != expected_pairs:
        raise ValueError("Invalid double round-robin: every ordered home/away team pair "
                         "must appear exactly once.")
    played = played_all.loc[played_all.date <= cutoff]
    future = schedule.loc[schedule.date > cutoff].copy()
    # A fixture may be listed on a past date despite not having a result yet.
    missing_results = schedule.loc[
        (schedule.date <= cutoff) &
        (~pd.MultiIndex.from_frame(schedule[["home", "away"]]).isin(
            pd.MultiIndex.from_frame(played[["home", "away"]])))]
    if not missing_results.empty:
        warnings.warn(f"{len(missing_results)} fixtures dated before/as-of cutoff lack results; "
                      "they are kept as unplayed fixtures.")
        future = pd.concat([future, missing_results], ignore_index=True)
    future = future.drop_duplicates(["home", "away"]).sort_values("date").reset_index(drop=True)
    if len(played) + len(future) != 380:
        raise ValueError("Played plus future fixtures do not sum to 380: verify sources.")
    return all_teams, played, future


# Three clubs are promoted into the Premier League each season.
MAX_NEW_CLUBS = 3


def check_team_history(results: pd.DataFrame, teams: list[str], current_season: int) -> list[str]:
    """Return current clubs that never appear in earlier seasons of the data.

    Such clubs start at an average Elo. More than MAX_NEW_CLUBS of them usually means a
    club is spelled differently in the two data sources, so it loses its history.
    """
    past = results.loc[results.season < current_season]
    known = set(past.home) | set(past.away)
    new_clubs = sorted(team for team in teams if team not in known)
    if len(new_clubs) > MAX_NEW_CLUBS:
        warnings.warn(f"{len(new_clubs)} current clubs have no history in the data: {new_clubs}. "
                      f"Only {MAX_NEW_CLUBS} clubs are promoted each season, so some names "
                      "are probably spelled differently in the two sources. "
                      "Add the missing spellings to TEAM_ALIASES.")
    return new_clubs


def head_to_head(group: list[int], goals) -> tuple[dict[int, int], dict[int, int]]:
    """Mini-league among tied clubs: points and away goals each earned in matches between them.

    goals(home, away) returns that match's (home goals, away goals), or None if not played.
    """
    points = {t: 0 for t in group}
    away_goals = {t: 0 for t in group}
    for home in group:
        for away in group:
            result = goals(home, away) if home != away else None
            if result is None:
                continue
            hg, ag = result
            points[home] += 3 if hg > ag else (1 if hg == ag else 0)
            points[away] += 3 if ag > hg else (1 if hg == ag else 0)
            away_goals[away] += ag
    return points, away_goals


def rank_tables(points: np.ndarray, gd: np.ndarray, gf: np.ndarray, random_key: np.ndarray,
                goals=None):
    """Order clubs in each table (row) from last to first, by Premier League Rule C.17.

    Points, goal difference, goals scored; then, only among clubs still level on all three,
    head-to-head points and head-to-head away goals; then random, standing in for a play-off.
    goals(table_row, home, away) gives a match result for the head-to-head step; without it,
    that step is skipped. Returns (order, simple_order); simple_order skips head-to-head.
    """
    simple_order = np.lexsort((random_key, gf, gd, points), axis=1)
    if goals is None:
        return simple_order, simple_order
    h2h_points = np.zeros_like(points)
    h2h_away = np.zeros_like(points)
    rows = np.arange(len(points))[:, None]
    p, d, f = (x[rows, simple_order] for x in (points, gd, gf))
    level = (p[:, 1:] == p[:, :-1]) & (d[:, 1:] == d[:, :-1]) & (f[:, 1:] == f[:, :-1])
    # Exact ties are rare, so this Python loop only visits the few tables that have one.
    for s in np.flatnonzero(level.any(axis=1)):
        groups = defaultdict(list)
        for t in range(points.shape[1]):
            groups[(points[s, t], gd[s, t], gf[s, t])].append(t)
        for group in groups.values():
            if len(group) > 1:
                pts, away = head_to_head(group, lambda h, a: goals(s, h, a))
                for t in group:
                    h2h_points[s, t], h2h_away[s, t] = pts[t], away[t]
    order = np.lexsort((random_key, h2h_away, h2h_points, gf, gd, points), axis=1)
    return order, simple_order


def simulate_league(teams: list[str], standings: pd.DataFrame, future: pd.DataFrame,
                    lambdas_h: np.ndarray, lambdas_a: np.ndarray,
                    n_sims: int = 10000, seed: int = 42, played: pd.DataFrame | None = None,
                    rho: float = 0.0):
    """Vectorize independent scoreline draws across many simulated seasons.

    Pass the season's played matches as `played` to apply the head-to-head tiebreakers;
    without them only points, goal difference and goals scored are used. The share of
    simulated seasons whose champion the head-to-head step changed is stored in
    output.attrs["tiebreak_changed_champion"].
    With rho != 0, scorelines come from the Dixon-Coles distribution instead of two
    independent Poisson draws.
    """
    if n_sims <= 0:
        raise ValueError("n_sims must be positive")
    rng = np.random.default_rng(seed)
    future_hg = np.empty((len(future), n_sims), dtype=np.int16)
    future_ag = np.empty((len(future), n_sims), dtype=np.int16)
    for k in range(len(future)):
        if rho:
            future_hg[k], future_ag[k] = sample_scores(lambdas_h[k], lambdas_a[k], rho, n_sims, rng)
        else:
            future_hg[k] = rng.poisson(lambdas_h[k], size=n_sims)
            future_ag[k] = rng.poisson(lambdas_a[k], size=n_sims)
    return summarize_simulations(teams, standings, future, future_hg, future_ag, rng, played)


def poisson_rates(model, X: np.ndarray) -> np.ndarray:
    """Expected goals from a StandardScaler + PoissonRegressor pipeline, for an array of any
    shape whose last axis is FEATURES. Same result and clipping as predict_goals, but works
    on (simulations, fixtures, features) arrays without building DataFrames."""
    scaler, regressor = model[0], model[-1]
    z = (X - scaler.mean_) / scaler.scale_
    return np.clip(np.exp(regressor.intercept_ + z @ regressor.coef_), 0.05, MAX_EXPECTED_GOALS)


def sample_score_pairs(lh: np.ndarray, la: np.ndarray, rho: float, rng):
    """One scoreline per element of the lh/la arrays (any shape).

    With rho, independent Poisson draws are accepted with probability tau / max(tau), which
    is exact Dixon-Coles sampling (rejection sampling); rejected draws are redrawn.
    """
    hg, ag = rng.poisson(lh), rng.poisson(la)
    if not rho:
        return hg, ag
    shape = lh.shape
    lh, la, hg, ag = lh.ravel(), la.ravel(), hg.ravel(), ag.ravel()
    bound = np.maximum.reduce([1 - lh * la * rho, 1 + lh * rho, 1 + la * rho,
                               np.full(lh.shape, 1 - rho), np.ones(lh.shape)])
    todo = np.arange(lh.size)
    while todo.size:
        tau = low_score_factor(hg[todo], ag[todo], lh[todo], la[todo], rho)
        rejected = todo[rng.uniform(size=todo.size) * bound[todo] > tau]
        hg[rejected], ag[rejected] = rng.poisson(lh[rejected]), rng.poisson(la[rejected])
        todo = rejected
    return hg.reshape(shape), ag.reshape(shape)


class SimulatedRatings:
    """LiveRatings for many simulated seasons at once.

    Elo is an array of shape (simulations, clubs). Form keeps each club's last five matches
    in a ring buffer; how many matches are in it is the same in every simulation, because
    every simulated season plays the same fixtures. Mirrors LiveRatings exactly.
    """

    def __init__(self, ratings: LiveRatings, teams: list[str], n_sims: int):
        n_teams = len(teams)
        # Simulated matches have no shots, so shot form stays at its value at the cutoff.
        shots = [ratings.form.get(t, TeamHistory()).shot_stats() for t in teams]
        self.sot_for = np.array([f for f, _ in shots])
        self.sot_against = np.array([a for _, a in shots])
        self.elo = np.tile([ratings.elo.get(t, 1500.0) for t in teams], (n_sims, 1))
        self.recent = np.zeros((3, n_sims, n_teams, 5))  # points, goals for, goals against
        self.count = np.zeros(n_teams, dtype=int)
        self.next_slot = np.zeros(n_teams, dtype=int)
        for i, team in enumerate(teams):
            history = ratings.form.get(team, TeamHistory())
            for k, values in enumerate((history.points, history.goals_for,
                                        history.goals_against)):
                self.recent[k, :, i, :len(values)] = values
            self.count[i] = len(history.points)
            self.next_slot[i] = len(history.points) % 5

    def _form(self, idx: np.ndarray) -> np.ndarray:
        # TeamHistory.stats: shrunken mean with priors 1.35 points, 1.40 goals, weight 4.
        priors = np.array([1.35, 1.40, 1.40])[:, None, None]
        return (self.recent[:, :, idx, :].sum(axis=-1) + 4 * priors) / (self.count[idx] + 4)

    def features(self, home: np.ndarray, away: np.ndarray, names=FEATURES,
                 home_rest=None, away_rest=None) -> np.ndarray:
        """Pre-match features, shape (simulations, fixtures, len(names)).

        Rest days come from the fixture list (fully rested if not given), the same in every
        simulation; everything else comes from the simulated ratings.
        """
        helo, aelo = self.elo[:, home], self.elo[:, away]
        (hppg, hgf, hga), (appg, agf, aga) = self._form(home), self._form(away)
        same_everywhere = lambda values: np.broadcast_to(values, helo.shape)
        rested = np.full(len(home), float(MAX_REST_DAYS))
        columns = {
            "elo_difference": (helo - aelo) / 400, "home_elo": (helo - 1500) / 400,
            "away_elo": (aelo - 1500) / 400, "home_form_ppg": hppg, "away_form_ppg": appg,
            "home_form_gf": hgf, "home_form_ga": hga, "away_form_gf": agf, "away_form_ga": aga,
            "home_rest_days": same_everywhere(rested if home_rest is None else home_rest),
            "away_rest_days": same_everywhere(rested if away_rest is None else away_rest),
            "home_form_sot_for": same_everywhere(self.sot_for[home]),
            "home_form_sot_against": same_everywhere(self.sot_against[home]),
            "away_form_sot_for": same_everywhere(self.sot_for[away]),
            "away_form_sot_against": same_everywhere(self.sot_against[away]),
        }
        return np.stack([columns[name] for name in names], axis=-1)

    def record(self, home: np.ndarray, away: np.ndarray, hg: np.ndarray, ag: np.ndarray):
        """Apply one day's results, shape (simulations, fixtures). Clubs must be distinct."""
        win_value = np.where(hg > ag, 1.0, np.where(hg == ag, 0.5, 0.0))
        expectation = 1.0 / (1.0 + 10 ** ((self.elo[:, away] - self.elo[:, home] - 65) / 400))
        delta = 24 * (win_value - expectation)
        self.elo[:, home] += delta
        self.elo[:, away] -= delta
        draw = hg == ag
        for clubs, pts, scored, conceded in ((home, 3 * (hg > ag) + draw, hg, ag),
                                             (away, 3 * (ag > hg) + draw, ag, hg)):
            slot = self.next_slot[clubs]
            for k, values in enumerate((pts, scored, conceded)):
                self.recent[k, :, clubs, slot] = values.T
            self.count[clubs] = np.minimum(self.count[clubs] + 1, 5)
            self.next_slot[clubs] = (slot + 1) % 5


def simulate_league_path(teams: list[str], standings: pd.DataFrame, future: pd.DataFrame,
                         models, ratings: LiveRatings, n_sims: int = 10000, seed: int = 42,
                         played: pd.DataFrame | None = None, rho: float = 0.0,
                         match_probabilities: bool = False) -> pd.DataFrame:
    """Like simulate_league, but every simulated season updates Elo and form after each
    simulated match, so later predictions react to earlier simulated results.

    Fixtures are played in date order, and matches on the same date use the ratings from
    before that date, as build_features does for real results. With match_probabilities,
    each fixture's home/draw/away probabilities averaged over the simulated seasons are
    stored in output.attrs["match_probabilities"] (one row per row of future).
    """
    if n_sims <= 0:
        raise ValueError("n_sims must be positive")
    rng = np.random.default_rng(seed)
    future = future.reset_index(drop=True)
    team_to_idx = {name: i for i, name in enumerate(teams)}
    home = np.array([team_to_idx[t] for t in future["home"]], dtype=int)
    away = np.array([team_to_idx[t] for t in future["away"]], dtype=int)
    state = SimulatedRatings(ratings, teams, n_sims)
    names = model_features(models)
    home_rest, away_rest = fixture_rest_days(future, ratings)
    future_hg = np.empty((len(future), n_sims), dtype=np.int16)
    future_ag = np.empty((len(future), n_sims), dtype=np.int16)
    probs = np.empty((len(future), 3)) if match_probabilities else None

    for day, fixtures in future.groupby("date", sort=True):
        k = fixtures.index.to_numpy()
        h, a = home[k], away[k]
        if len(set(h) | set(a)) < 2 * len(k):
            raise ValueError(f"A club has two fixtures on {day}; cannot order them.")
        X = state.features(h, a, names, home_rest[k], away_rest[k])
        lh, la = poisson_rates(models[0], X), poisson_rates(models[1], X)
        hg, ag = sample_score_pairs(lh, la, rho, rng)
        if probs is not None:
            probs[k] = result_probabilities(lh.ravel(), la.ravel(), rho).reshape(
                n_sims, len(k), 3).mean(axis=0)
        state.record(h, a, hg, ag)
        future_hg[k], future_ag[k] = hg.T, ag.T

    output = summarize_simulations(teams, standings, future, future_hg, future_ag, rng, played)
    if probs is not None:
        output.attrs["match_probabilities"] = probs
    return output


def simulate_league_outcomes(teams: list[str], standings: pd.DataFrame, future: pd.DataFrame,
                             outcome_probs: np.ndarray, lambdas_h: np.ndarray,
                             lambdas_a: np.ndarray, n_sims: int = 10000, seed: int = 42,
                             played: pd.DataFrame | None = None, rho: float = 0.0):
    """Simulate with a classifier: draw each match's result (home/draw/away) from
    outcome_probs, then a scoreline with that result from the Poisson score grid, so goal
    difference and goals scored stay realistic for the tiebreakers."""
    if n_sims <= 0:
        raise ValueError("n_sims must be positive")
    rng = np.random.default_rng(seed)
    size = MAX_SIMULATED_GOALS + 1
    home_goals, away_goals = np.divmod(np.arange(size * size), size)
    regions = [np.flatnonzero(home_goals > away_goals), np.flatnonzero(home_goals == away_goals),
               np.flatnonzero(home_goals < away_goals)]
    future_hg = np.empty((len(future), n_sims), dtype=np.int16)
    future_ag = np.empty((len(future), n_sims), dtype=np.int16)
    for k in range(len(future)):
        grid = score_matrix(lambdas_h[k], lambdas_a[k], rho).ravel()
        cumulative = np.cumsum(outcome_probs[k]) / np.sum(outcome_probs[k])
        outcome = np.minimum(np.searchsorted(cumulative, rng.uniform(size=n_sims),
                                             side="right"), 2)
        cells = np.empty(n_sims, dtype=int)
        for c, region in enumerate(regions):
            chosen = outcome == c
            within = np.cumsum(grid[region]) / grid[region].sum()
            picks = np.searchsorted(within, rng.uniform(size=chosen.sum()), side="right")
            cells[chosen] = region[np.minimum(picks, region.size - 1)]
        future_hg[k], future_ag[k] = home_goals[cells], away_goals[cells]
    return summarize_simulations(teams, standings, future, future_hg, future_ag, rng, played)


TOP_FOUR = 4
TOP_HALF = 10
RELEGATED = 3  # the bottom three go down


# eq=False: compare by identity. pandas 3 compares attrs with == when it merges tables,
# and == on numpy arrays raises instead of giving True or False.
@dataclass(frozen=True, eq=False)
class SimulatedTables:
    """Every simulated final table, for questions the summary can't answer (such as "how
    often does a club with 40 points stay up?"). Arrays are (simulation, club), with clubs
    in the order of `teams`."""
    teams: list[str]
    points: np.ndarray
    finish_position: np.ndarray  # 1 = champion
    remaining_wins: np.ndarray   # wins in the simulated (not yet played) fixtures

    def team(self, name: str) -> pd.DataFrame:
        """One club's final points, finish and remaining wins in each simulated season."""
        k = self.teams.index(name)
        return pd.DataFrame({"points": self.points[:, k],
                             "position": self.finish_position[:, k],
                             "remaining_wins": self.remaining_wins[:, k]})

    def finish_distribution(self) -> pd.DataFrame:
        """Share of simulated seasons each club finishes in each position (clubs x 1..n)."""
        n = len(self.teams)
        counts = np.stack([np.bincount(self.finish_position[:, k], minlength=n + 1)[1:]
                           for k in range(n)])
        return pd.DataFrame(counts / len(self.points), index=self.teams,
                            columns=pd.RangeIndex(1, n + 1, name="position"))


def summarize_simulations(teams: list[str], standings: pd.DataFrame, future: pd.DataFrame,
                          future_hg: np.ndarray, future_ag: np.ndarray, rng,
                          played: pd.DataFrame | None = None) -> pd.DataFrame:
    """Turn simulated scorelines (one row per future fixture, one column per simulated
    season) into final tables, and summarize title chances, points and finishes. Every
    simulated table is kept in output.attrs["tables"] (a SimulatedTables)."""
    n_sims = future_hg.shape[1]
    team_to_idx = {name: i for i, name in enumerate(teams)}
    home = np.array([team_to_idx[t] for t in future["home"]], dtype=int)
    away = np.array([team_to_idx[t] for t in future["away"]], dtype=int)
    # Transposed (club, simulation) so np.add.at can add each fixture's row to its clubs.
    points = np.tile(standings["points"].to_numpy(dtype=np.int32)[:, None], (1, n_sims))
    gf = np.tile(standings["gf"].to_numpy(dtype=np.int32)[:, None], (1, n_sims))
    ga = np.tile(standings["ga"].to_numpy(dtype=np.int32)[:, None], (1, n_sims))
    draw = future_hg == future_ag
    np.add.at(points, home, 3 * (future_hg > future_ag) + draw)
    np.add.at(points, away, 3 * (future_ag > future_hg) + draw)
    np.add.at(gf, home, future_hg)
    np.add.at(ga, home, future_ag)
    np.add.at(gf, away, future_ag)
    np.add.at(ga, away, future_hg)
    wins = np.zeros((len(teams), n_sims), dtype=np.int16)
    np.add.at(wins, home, future_hg > future_ag)
    np.add.at(wins, away, future_ag > future_hg)
    points, gf, ga, wins = points.T, gf.T, ga.T, wins.T

    gd = gf - ga
    goals = None
    if played is not None:
        known = {(team_to_idx[r.home], team_to_idx[r.away]): (int(r.hg), int(r.ag))
                 for r in played.itertuples(index=False)}
        to_play = {(h, a): k for k, (h, a) in enumerate(zip(home, away))}

        def goals(s, h, a):
            if (h, a) in known:
                return known[(h, a)]
            k = to_play.get((h, a))
            return None if k is None else (future_hg[k, s], future_ag[k, s])

    random_last_key = rng.uniform(size=points.shape)
    order, simple_order = rank_tables(points, gd, gf, random_last_key, goals)
    champion_idx = order[:, -1]
    changed = float(np.mean(champion_idx != simple_order[:, -1]))
    title_probability = np.bincount(champion_idx, minlength=len(teams)) / n_sims
    finish_position = np.empty_like(order)
    row_idx = np.arange(n_sims)[:, None]
    finish_position[row_idx, order] = np.arange(len(teams), 0, -1)[None, :]
    output = pd.DataFrame({
        "team": teams,
        "title_probability": title_probability,
        "expected_final_points": points.mean(axis=0),
        "p05_points": np.percentile(points, 5, axis=0),
        "p95_points": np.percentile(points, 95, axis=0),
        "average_finish": finish_position.mean(axis=0),
        "top_four_probability": (finish_position <= TOP_FOUR).mean(axis=0),
        "top_half_probability": (finish_position <= TOP_HALF).mean(axis=0),
        "relegation_probability": (finish_position > len(teams) - RELEGATED).mean(axis=0),
        "current_points": standings.loc[teams, "points"].to_numpy(),
        "played": standings.loc[teams, "played"].to_numpy(),
    }).sort_values(["title_probability", "expected_final_points"], ascending=False)
    output = output.reset_index(drop=True)
    output.attrs["tiebreak_changed_champion"] = changed
    output.attrs["tables"] = SimulatedTables(list(teams), points, finish_position, wins)
    return output


def simulate_remaining(teams: list[str], standings: pd.DataFrame, future: pd.DataFrame,
                       forecast: RemainingForecast, ratings: "LiveRatings", n_sims: int = 10000,
                       seed: int = 42, played: pd.DataFrame | None = None,
                       path_simulation: bool = True) -> pd.DataFrame:
    """Simulate the rest of the season the way the fitted model calls for: with ratings that
    update after every simulated match (glm with path_simulation), from a classifier's
    home/draw/away probabilities, or from fixed expected goals (everything else)."""
    # With no fixtures left (a completed season) the simulation just reports the champion.
    if path_simulation and forecast.models is not None and len(future):
        return simulate_league_path(teams, standings, future, forecast.models, ratings,
                                    n_sims=n_sims, seed=seed, played=played, rho=forecast.rho)
    if forecast.probs is not None:
        return simulate_league_outcomes(teams, standings, future, forecast.probs, forecast.lh,
                                        forecast.la, n_sims=n_sims, seed=seed, played=played,
                                        rho=forecast.rho)
    return simulate_league(teams, standings, future, forecast.lh, forecast.la, n_sims=n_sims,
                           seed=seed, played=played, rho=forecast.rho)


def check_shots_available(current_played: pd.DataFrame, settings: ModelSettings) -> None:
    """Warn if a shots model would see no shots for this season: its shot form would then
    sit at the prior for every club, which the model never saw for a whole season."""
    if not set(SHOT_FEATURES) & set(settings.features) or current_played.empty:
        return
    missing = current_played["hst"].isna().mean() if "hst" in current_played else 1.0
    if missing > 0.2:
        warnings.warn(f"Shots on target are missing for {missing:.0%} of this season's results, "
                      "so the shot-form features are unreliable. Use --features base.")


def run(as_of: str, simulations: int, first_season: int, current_season: int,
        output_path: str | None, backtest_seasons: int = 5,
        origin_matchweeks=DEFAULT_ORIGIN_MATCHWEEKS, backtest_simulations: int = 2000,
        settings: ModelSettings = ModelSettings(), path_simulation: bool = True,
        compare: bool = False):
    cutoff = pd.Timestamp(as_of).normalize()
    results, fixtures = download_data(first_season, current_season)
    teams, current_played, future = prepare_schedule(results, fixtures, cutoff, current_season)
    new_clubs = check_team_history(results, teams, current_season)
    if new_clubs:
        print(f"Clubs with no earlier seasons in the data (start at average Elo): "
              f"{', '.join(new_clubs)}")
    observed = results.loc[(results.season < current_season) |
                           ((results.season == current_season) & (results.date <= cutoff))]
    history, ratings = build_features(observed)
    # Before the season's first match, observed data ends last season: still regress Elo
    # and reset form, as a season that has started would have.
    ratings.start_season(current_season)
    test_seasons = backtest_seasons_for(history, current_season, backtest_seasons)
    if settings.model != "hierarchical":
        backtest_report(history, test_seasons, settings)
    else:
        print(f"\nSeason backtest skipped: it needs Elo and form, which the "
              f"{settings.model} model does not use. See the rolling-origin backtest.")
    if origin_matchweeks:
        completed_seasons = results.loc[results.season < current_season]
        rolling_origin_report(completed_seasons, test_seasons, origin_matchweeks,
                              backtest_simulations, settings, path_simulation)
    if compare:
        compare_models_report(results.loc[results.season < current_season], test_seasons,
                              origin_matchweeks or DEFAULT_ORIGIN_MATCHWEEKS,
                              backtest_simulations)
    check_shots_available(current_played, settings)
    lh, la, rho, models, outcome_probs = forecast_remaining(
        observed, history, ratings, current_season, teams, future, settings)
    if settings.dixon_coles:
        print(f"\nDixon-Coles low-score correction: rho = {rho:.3f} "
              "(negative means more 0-0 and 1-1 than independent goals predict)")
    deductions = deductions_as_of(current_season, cutoff)
    if deductions:
        print(f"Points deductions applied: {deductions}")
    standings = current_standings(current_played, teams, deductions)
    summary = simulate_remaining(teams, standings, future,
                                 RemainingForecast(lh, la, rho, models, outcome_probs), ratings,
                                 n_sims=simulations, played=current_played,
                                 path_simulation=path_simulation)
    print(f"\nCHAMPIONSHIP PROJECTIONS AS OF {cutoff.date()}")
    print(f"Completed matches: {len(current_played)}, remaining fixtures: {len(future)}")
    show = summary.copy()
    show["title_probability"] = (100 * show.title_probability).round(2)
    print(show[["team", "played", "current_points", "expected_final_points",
                "title_probability", "average_finish"]].round(2).to_string(index=False))
    if len(future):
        probs = result_probabilities(lh, la, rho) if outcome_probs is None else outcome_probs
        print("\nNEXT FIVE UNPLAYED MATCHES (expected goals and outcome probabilities)")
        for i, row in enumerate(future.head(5).itertuples(index=False)):
            print(f"{str(row.date.date())} {row.home} vs {row.away}: "
                  f"xGoals {lh[i]:.2f}-{la[i]:.2f}; "
                  f"H {probs[i,0]:.1%}, D {probs[i,1]:.1%}, A {probs[i,2]:.1%}")
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(output_path, index=False)
        print(f"\nSaved CSV to: {output_path}")
    return summary


def default_as_of(today: date | None = None) -> str:
    """Yesterday's date: the last day whose results should all be final."""
    today = today or date.today()
    return (today - timedelta(days=1)).isoformat()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", default=default_as_of(),
                        help="End-of-day YYYY-MM-DD cutoff (default: yesterday, %(default)s)")
    parser.add_argument("--simulations", type=int, default=10000)
    parser.add_argument("--first-season", type=int, default=2017,
                        help="First historical season by starting year")
    parser.add_argument("--current-season", type=int, default=2026,
                        help="Current season by starting year (2026 means 2026/27)")
    parser.add_argument("--output", default="champion_probabilities.csv")
    parser.add_argument("--backtest-seasons", type=int, default=5,
                        help="How many past seasons to backtest the model on (default: 5)")
    parser.add_argument("--origin-matchweeks", type=int, nargs="*",
                        default=list(DEFAULT_ORIGIN_MATCHWEEKS),
                        help="Matchweeks to forecast each backtest season from (default: "
                             "%(default)s). Give the flag with no numbers to skip it.")
    parser.add_argument("--backtest-simulations", type=int, default=2000,
                        help="Simulated seasons per backtest forecast (default: %(default)s)")
    parser.add_argument("--dixon-coles", action="store_true",
                        help="Add the Dixon-Coles low-score correction (off by default: it did "
                             "not improve the backtest on 2021/22-2025/26)")
    parser.add_argument("--features", choices=sorted(FEATURE_SETS), default="base",
                        help="Pre-match features: base (Elo and goal form), rest (+ rest days), "
                             "shots (+ shots-on-target form), all (default: %(default)s)")
    parser.add_argument("--model", choices=["glm", "hierarchical", *CLASSIFIERS],
                        default="hierarchical",
                        help="hierarchical (default): per-season attack/defence strengths with "
                             "partial pooling, best in the model comparison; glm: Poisson "
                             "regression on Elo and form; logistic, xgboost, catboost: "
                             "classifiers that predict home/draw/away from the glm features")
    parser.add_argument("--half-life-days", type=float, default=None,
                        help="Down-weight older training matches: one this many days older "
                             "counts half (default: all matches weigh the same)")
    parser.add_argument("--compare-models", action="store_true",
                        help="Also run every model through the rolling-origin backtest and "
                             "print one comparison table (takes a few minutes)")
    parser.add_argument("--fixed-ratings", dest="path_simulation", action="store_false",
                        help="Keep today's Elo and form for the whole rest of the season "
                             "instead of updating them after every simulated match")
    return parser


def main():
    args = build_parser().parse_args()
    run(args.as_of, args.simulations, args.first_season, args.current_season, args.output,
        args.backtest_seasons, args.origin_matchweeks, args.backtest_simulations,
        settings_from_args(args), args.path_simulation, args.compare_models)


def settings_from_args(args) -> ModelSettings:
    return ModelSettings(features=FEATURE_SETS[args.features],
                         half_life_days=args.half_life_days, dixon_coles=args.dixon_coles,
                         model=args.model)


if __name__ == "__main__":
    main()
