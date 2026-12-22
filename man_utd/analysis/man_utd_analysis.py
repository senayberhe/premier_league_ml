"""Explore Manchester United's Premier League season record since 1992-93."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # the man_utd folder
DATA = ROOT / "data" / "man_utd_premier_league_seasons.csv"
OUTPUT = ROOT / "images" / "man_utd_trends.png"

# Ferguson's last season was 2012-13 (starting year 2012).
FERGUSON_LAST_SEASON = 2012
FERGUSON_ERA = "Ferguson (through 2012-13)"
AFTER_ERA = "After Ferguson"
REQUIRED_COLUMNS = ["season", "finish", "played", "wins", "draws", "losses",
                    "goals_for", "goals_against", "points"]
COUNT_COLUMNS = REQUIRED_COLUMNS[1:]
# The Premier League had 22 clubs (42 games) up to 1994-95, then 20 clubs (38 games).
LAST_22_CLUB_SEASON = 1994
SEASON_PATTERN = r"\d{4}-\d{2}"  # e.g. 1999-00


def validate_seasons(seasons: pd.DataFrame) -> None:
    """Stop with a clear error if the season table is incomplete or doesn't add up."""
    missing = [col for col in REQUIRED_COLUMNS if col not in seasons.columns]
    if missing:
        raise ValueError(f"Season data is missing columns: {missing}")
    if seasons[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Season data has empty values.")
    not_whole = [col for col in COUNT_COLUMNS
                 if not pd.api.types.is_integer_dtype(seasons[col])]
    if not_whole:
        raise ValueError(f"These columns must hold whole numbers: {not_whole}")
    if (seasons[COUNT_COLUMNS] < 0).any().any():
        raise ValueError("Season data has negative numbers.")

    labels = seasons["season"].astype(str)
    bad_labels = labels[~labels.str.fullmatch(SEASON_PATTERN)]
    if not bad_labels.empty:
        raise ValueError(f"Season labels must look like 1999-00, got: {bad_labels.tolist()}")
    start = labels.str[:4].astype(int)
    end = labels.str[5:].astype(int)
    wrong_end = labels[end != (start + 1) % 100]
    if not wrong_end.empty:
        raise ValueError(f"Season label years don't follow on: {wrong_end.tolist()}")
    if labels.duplicated().any():
        raise ValueError("Season data has duplicate seasons.")
    gaps = start.sort_values().diff().dropna()
    if not gaps.eq(1).all():
        raise ValueError("Season data has missing seasons in between.")

    expected_played = start.map(lambda year: 42 if year <= LAST_22_CLUB_SEASON else 38)
    wrong_played = labels[seasons["played"] != expected_played]
    if not wrong_played.empty:
        raise ValueError(f"Games played doesn't match league size in: {wrong_played.tolist()}")
    bad_games = labels[
        seasons["wins"] + seasons["draws"] + seasons["losses"] != seasons["played"]]
    if not bad_games.empty:
        raise ValueError(f"Wins + draws + losses != played in: {bad_games.tolist()}")
    bad_points = labels[3 * seasons["wins"] + seasons["draws"] != seasons["points"]]
    if not bad_points.empty:
        raise ValueError(f"3 x wins + draws != points in: {bad_points.tolist()}")
    league_size = start.map(lambda year: 22 if year <= LAST_22_CLUB_SEASON else 20)
    bad_finish = labels[(seasons["finish"] < 1) | (seasons["finish"] > league_size)]
    if not bad_finish.empty:
        raise ValueError(f"League finish outside the table in: {bad_finish.tolist()}")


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
