"""Explore Manchester United's Premier League season record since 1992-93."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "man_utd_premier_league_seasons.csv"
OUTPUT = ROOT / "man_utd_trends.png"

# Ferguson's last season was 2012-13 (starting year 2012).
FERGUSON_LAST_SEASON = 2012
FERGUSON_ERA = "Ferguson (through 2012-13)"
AFTER_ERA = "After Ferguson"
REQUIRED_COLUMNS = ["season", "finish", "played", "wins", "draws", "losses",
                    "goals_for", "goals_against", "points"]


def validate_seasons(seasons: pd.DataFrame) -> None:
    """Stop with a clear error if the season table is incomplete or doesn't add up."""
    missing = [col for col in REQUIRED_COLUMNS if col not in seasons.columns]
    if missing:
        raise ValueError(f"Season data is missing columns: {missing}")
    if seasons[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Season data has empty values.")
    if seasons["season"].duplicated().any():
        raise ValueError("Season data has duplicate seasons.")
    bad_games = seasons.loc[
        seasons["wins"] + seasons["draws"] + seasons["losses"] != seasons["played"], "season"]
    if not bad_games.empty:
        raise ValueError(f"Wins + draws + losses != played in: {bad_games.tolist()}")
    bad_points = seasons.loc[
        3 * seasons["wins"] + seasons["draws"] != seasons["points"], "season"]
    if not bad_points.empty:
        raise ValueError(f"3 x wins + draws != points in: {bad_points.tolist()}")
    if not seasons["finish"].between(1, 22).all():
        raise ValueError("League finish must be between 1 and 22.")


def load_seasons(path: Path = DATA) -> pd.DataFrame:
    seasons = pd.read_csv(path)
    validate_seasons(seasons)
    seasons["season_start"] = seasons["season"].str[:4].astype(int)
    seasons = seasons.sort_values("season_start").reset_index(drop=True)
    seasons["points_per_game"] = seasons["points"] / seasons["played"]
    seasons["points_per_38"] = 38 * seasons["points_per_game"]
    seasons["gf_per_game"] = seasons["goals_for"] / seasons["played"]
    seasons["ga_per_game"] = seasons["goals_against"] / seasons["played"]
    seasons["era"] = seasons["season_start"].map(
        lambda year: FERGUSON_ERA if year <= FERGUSON_LAST_SEASON else AFTER_ERA
    )
    return seasons


def era_summary(seasons: pd.DataFrame) -> pd.DataFrame:
    summary = seasons.groupby("era").agg(
        seasons=("season", "count"),
        points=("points", "sum"),
        matches=("played", "sum"),
        titles=("finish", lambda x: int((x == 1).sum())),
        top_four=("finish", lambda x: int((x <= 4).sum())),
        mean_finish=("finish", "mean"),
        goals_for=("goals_for", "sum"),
        goals_against=("goals_against", "sum"),
    )
    summary["points_per_game"] = summary["points"] / summary["matches"]
    summary["points_per_38"] = 38 * summary["points_per_game"]
    summary["gf_per_game"] = summary["goals_for"] / summary["matches"]
    summary["ga_per_game"] = summary["goals_against"] / summary["matches"]
    summary["top_four_rate"] = summary["top_four"] / summary["seasons"]
    # Chronological order (Ferguson first) instead of alphabetical.
    return summary.reindex([era for era in (FERGUSON_ERA, AFTER_ERA) if era in summary.index])


def plot_trends(seasons: pd.DataFrame, output: Path = OUTPUT) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, constrained_layout=True)
    x = seasons["season_start"]

    axes[0].plot(x, seasons["points_per_38"], marker="o", color="#c8102e")
    axes[0].set_ylabel("Points per 38 games")
    axes[0].set_ylim(35, 100)

    axes[1].plot(x, seasons["gf_per_game"], marker="o", label="Goals scored", color="#167d43")
    axes[1].plot(x, seasons["ga_per_game"], marker="o", label="Goals conceded", color="#4b66a6")
    axes[1].set_ylabel("Goals per match")
    axes[1].legend(frameon=False, ncol=2)

    axes[2].plot(x, seasons["finish"], marker="o", color="#222")
    axes[2].invert_yaxis()
    axes[2].set_ylabel("League finish")
    axes[2].set_yticks([1, 5, 10, 15, 20])
    axes[2].set_xticks(x[::2], seasons["season"].iloc[::2], rotation=45, ha="right")

    for ax in axes:
        ax.axvline(FERGUSON_LAST_SEASON + 1, color="#555", linestyle="--", linewidth=1)
        ax.grid(alpha=0.25)

    first, last = seasons["season"].iloc[0], seasons["season"].iloc[-1]
    fig.suptitle(f"Manchester United in the Premier League, {first} to {last}\n"
                 "Dashed line marks the first season after Ferguson")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    seasons = load_seasons()
    summary = era_summary(seasons)
    display = summary[["seasons", "titles", "top_four", "mean_finish",
                       "points_per_game", "points_per_38", "gf_per_game", "ga_per_game"]]
    print("ERA COMPARISON")
    print(display.round(3).to_string())
    print("\nSEASON RECORD")
    print(seasons[["season", "finish", "points", "points_per_38", "goals_for",
                   "goals_against"]].round(2).to_string(index=False))
    plot_trends(seasons)
    print(f"\nSaved chart: {OUTPUT}")


if __name__ == "__main__":
    main()
