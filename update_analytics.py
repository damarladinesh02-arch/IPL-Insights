
import pandas as pd
import numpy as np
import shutil
import argparse

from pathlib import Path
from datetime import datetime


# =====================================
# FILE PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent

DATASET = BASE_DIR / "ipl.csv"

DATA_DIR = BASE_DIR / "data"

BACKUP_DIR = BASE_DIR / "backups"


# =====================================
# LOAD AND PREPROCESS DATA
# =====================================

def load_data():

    print("\nLoading IPL dataset...")

    df = pd.read_csv(
        DATASET,
        low_memory=False
    )

    df['date'] = pd.to_datetime(df['date'])

    # Exclude super-over innings

    df = df[df['innings'].isin([1, 2])].copy()

    df['wicket_kind'] = df['wicket_kind'].fillna(
        'No Wicket'
    )

    df['player_out'] = df['player_out'].fillna(
        'No Dismissal'
    )

    df['extra_type'] = df['extra_type'].fillna(
        'No Extra'
    )

    df = df.sort_values(
        ['date', 'match_id', 'innings', 'ball_no'],
        kind='stable'
    )

    print("Delivery records:", len(df))
    print("Total matches:", df['match_id'].nunique())
    print("Latest date:", df['date'].max().date())

    return df


# =====================================
# SAFE DIVISION
# =====================================

def safe_divide(numerator, denominator):

    return numerator.div(
        denominator.replace(0, np.nan)
    )


# =====================================
# BATTING ANALYTICS
# =====================================

def generate_batting(df):

    print("\nGenerating batting analytics...")

    df = df.copy()

    not_boundary = (
        df['runs_not_boundary']
        .astype(str)
        .str.lower()
        .isin(['false', '0', '0.0'])
    )

    df['is_boundary'] = (
        df['runs_batter'].isin([4, 6]) &
        not_boundary
    ).astype(int)

    batting_stats = df.groupby(
        ['date', 'match_id', 'innings', 'batter'],
        as_index=False
    ).agg(
        runs=('runs_batter', 'sum'),
        balls=('batter_balls', 'max'),
        boundaries=('is_boundary', 'sum')
    )

    # Calculate dismissals

    dismissal_data = df[
        ~df['wicket_kind'].isin([
            'No Wicket',
            'retired hurt'
        ]) &
        (df['player_out'] != 'No Dismissal')
    ]

    dismissals = dismissal_data.groupby(
        ['date', 'match_id', 'innings', 'player_out']
    ).size().reset_index(name='dismissals')

    dismissals = dismissals.rename(
        columns={'player_out': 'batter'}
    )

    batting_stats = batting_stats.merge(
        dismissals,
        on=['date', 'match_id', 'innings', 'batter'],
        how='outer'
    )

    batting_columns = [
        'runs',
        'balls',
        'boundaries',
        'dismissals'
    ]

    batting_stats[batting_columns] = (
        batting_stats[batting_columns]
        .fillna(0)
        .astype(int)
    )

    # Aggregate daily performance

    daily = batting_stats.groupby(
        ['batter', 'date'],
        as_index=False
    )[batting_columns].sum()

    daily = daily.sort_values(
        ['batter', 'date']
    ).reset_index(drop=True)

    # Career and historical statistics

    for col in batting_columns:

        daily[f'career_{col}'] = (
            daily.groupby('batter')[col].cumsum()
        )

        daily[f'hist_{col}'] = (
            daily.groupby('batter')[f'career_{col}']
            .shift(1)
            .fillna(0)
        )

    daily['hist_batting_avg'] = safe_divide(
        daily['hist_runs'],
        daily['hist_dismissals']
    )

    daily['hist_strike_rate'] = safe_divide(
        daily['hist_runs'] * 100,
        daily['hist_balls']
    )

    daily['hist_boundary_pct'] = safe_divide(
        daily['hist_boundaries'] * 100,
        daily['hist_balls']
    )

    print("Daily batting shape:", daily.shape)
    print("Unique batsmen:", daily['batter'].nunique())

    return daily


# =====================================
# BOWLING ANALYTICS
# =====================================

def generate_bowling(df):

    print("\nGenerating bowling analytics...")

    df = df.copy()

    bowler_wicket_types = [
        'bowled',
        'caught',
        'caught and bowled',
        'lbw',
        'stumped',
        'hit wicket'
    ]

    df['is_bowler_wicket'] = (
        df['wicket_kind'].isin(
            bowler_wicket_types
        )
    ).astype(int)

    df['is_dot_ball'] = (
        (df['valid_ball'] == 1) &
        (df['runs_batter'] == 0) &
        (df['extra_type'] == 'No Extra')
    ).astype(int)

    bowling_stats = df.groupby(
        ['date', 'match_id', 'innings', 'bowler'],
        as_index=False
    ).agg(
        runs_conceded=('runs_bowler', 'sum'),
        balls_bowled=('valid_ball', 'sum'),
        wickets=('is_bowler_wicket', 'sum'),
        dot_balls=('is_dot_ball', 'sum')
    )

    bowling_columns = [
        'runs_conceded',
        'balls_bowled',
        'wickets',
        'dot_balls'
    ]

    daily = bowling_stats.groupby(
        ['bowler', 'date'],
        as_index=False
    )[bowling_columns].sum()

    daily = daily.sort_values(
        ['bowler', 'date']
    ).reset_index(drop=True)

    # Career and historical statistics

    for col in bowling_columns:

        daily[f'career_{col}'] = (
            daily.groupby('bowler')[col].cumsum()
        )

        daily[f'hist_{col}'] = (
            daily.groupby('bowler')[f'career_{col}']
            .shift(1)
            .fillna(0)
        )

    daily['hist_economy'] = safe_divide(
        daily['hist_runs_conceded'] * 6,
        daily['hist_balls_bowled']
    )

    daily['hist_bowling_avg'] = safe_divide(
        daily['hist_runs_conceded'],
        daily['hist_wickets']
    )

    daily['hist_bowling_sr'] = safe_divide(
        daily['hist_balls_bowled'],
        daily['hist_wickets']
    )

    daily['hist_dot_ball_pct'] = safe_divide(
        daily['hist_dot_balls'] * 100,
        daily['hist_balls_bowled']
    )

    print("Daily bowling shape:", daily.shape)
    print("Unique bowlers:", daily['bowler'].nunique())

    return daily


# =====================================
# RECENT BATTING FORM
# =====================================

def generate_recent_batting(daily):

    print("\nGenerating recent batting form...")

    columns = [
        'runs',
        'balls',
        'dismissals',
        'boundaries'
    ]

    recent = daily[
        ['batter', 'date'] + columns
    ].copy()

    for col in columns:

        recent[f'recent_{col}'] = (
            recent.groupby('batter')[col]
            .transform(
                lambda x: x.rolling(
                    5,
                    min_periods=1
                ).sum()
            )
        )

    recent['recent_avg'] = safe_divide(
        recent['recent_runs'],
        recent['recent_dismissals']
    )

    recent['recent_sr'] = safe_divide(
        recent['recent_runs'] * 100,
        recent['recent_balls']
    )

    recent['recent_boundary_pct'] = safe_divide(
        recent['recent_boundaries'] * 100,
        recent['recent_balls']
    )

    print("Recent batting shape:", recent.shape)

    return recent


# =====================================
# RECENT BOWLING FORM
# =====================================

def generate_recent_bowling(daily):

    print("\nGenerating recent bowling form...")

    columns = [
        'runs_conceded',
        'balls_bowled',
        'wickets',
        'dot_balls'
    ]

    recent = daily[
        ['bowler', 'date'] + columns
    ].copy()

    for col in columns:

        recent[f'recent_{col}'] = (
            recent.groupby('bowler')[col]
            .transform(
                lambda x: x.rolling(
                    5,
                    min_periods=1
                ).sum()
            )
        )

    recent['recent_economy'] = safe_divide(
        recent['recent_runs_conceded'] * 6,
        recent['recent_balls_bowled']
    )

    recent['recent_avg'] = safe_divide(
        recent['recent_runs_conceded'],
        recent['recent_wickets']
    )

    recent['recent_sr'] = safe_divide(
        recent['recent_balls_bowled'],
        recent['recent_wickets']
    )

    recent['recent_dot_ball_pct'] = safe_divide(
        recent['recent_dot_balls'] * 100,
        recent['recent_balls_bowled']
    )

    print("Recent bowling shape:", recent.shape)

    return recent


# =====================================
# COMPARE WITH EXISTING ANALYTICS
# =====================================

def compare_analytics(datasets):

    print("\nComparing with existing analytics...")

    all_match = True

    for filename, new_data in datasets.items():

        existing_file = DATA_DIR / filename

        if not existing_file.exists():

            print(filename, "- Existing file not found")

            all_match = False
            continue

        old_data = pd.read_csv(
            existing_file,
            parse_dates=['date']
        )

        # Check column compatibility

        if set(old_data.columns) != set(new_data.columns):

            print(filename, "- COLUMN MISMATCH")

            print(
                "Old only:",
                sorted(
                    set(old_data.columns) -
                    set(new_data.columns)
                )
            )

            print(
                "New only:",
                sorted(
                    set(new_data.columns) -
                    set(old_data.columns)
                )
            )

            all_match = False
            continue

        player_col = (
            'batter'
            if 'batter' in new_data.columns
            else 'bowler'
        )

        old_data = old_data.sort_values(
            [player_col, 'date']
        ).reset_index(drop=True)

        new_data = new_data[
            old_data.columns
        ].sort_values(
            [player_col, 'date']
        ).reset_index(drop=True)

        try:

            pd.testing.assert_frame_equal(
                old_data,
                new_data,
                check_dtype=False,
                check_exact=False,
                rtol=1e-7,
                atol=1e-8
            )

            print(filename, "- MATCHED")

        except AssertionError as error:

            print(filename, "- DIFFERENCES FOUND")
            print(str(error)[:600])

            all_match = False

    return all_match


# =====================================
# SAVE ANALYTICS WITH BACKUP
# =====================================

def save_analytics(datasets):

    DATA_DIR.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup_folder = (
        BACKUP_DIR /
        f"analytics_backup_{timestamp}"
    )

    backup_folder.mkdir(
        parents=True,
        exist_ok=False
    )

    # Back up existing analytics files

    for filename in datasets:

        existing = DATA_DIR / filename

        if existing.exists():

            shutil.copy2(
                existing,
                backup_folder / filename
            )

    print("\nAnalytics backup created.")

    # Prepare temporary CSV files

    for filename, data in datasets.items():

        temporary_file = (
            DATA_DIR / f"{filename}.tmp"
        )

        data.to_csv(
            temporary_file,
            index=False
        )

    # Replace existing analytics files

    try:

        for filename in datasets:

            temporary_file = (
                DATA_DIR / f"{filename}.tmp"
            )

            temporary_file.replace(
                DATA_DIR / filename
            )

            print("Updated:", filename)

    except Exception:

        # Restore previous analytics if saving fails

        for filename in datasets:

            backup_file = backup_folder / filename

            if backup_file.exists():

                shutil.copy2(
                    backup_file,
                    DATA_DIR / filename
                )

        raise

    print("\nAnalytics updated successfully.")


# =====================================
# MAIN FUNCTION
# =====================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Save regenerated analytics files"
    )

    args = parser.parse_args()

    print("=" * 50)
    print("IPL INSIGHTS - PLAYER ANALYTICS UPDATE")
    print("=" * 50)

    df = load_data()

    daily_batting = generate_batting(df)

    daily_bowling = generate_bowling(df)

    recent_batting = generate_recent_batting(
        daily_batting
    )

    recent_bowling = generate_recent_bowling(
        daily_bowling
    )

    datasets = {
        "daily_batting.csv": daily_batting,
        "daily_bowling.csv": daily_bowling,
        "recent_batting.csv": recent_batting,
        "recent_bowling.csv": recent_bowling
    }

    # Display summary

    print("\n" + "=" * 50)
    print("ANALYTICS SUMMARY")
    print("=" * 50)

    print("Total batting runs:",
          daily_batting['runs'].sum())

    print("Total dismissals:",
          daily_batting['dismissals'].sum())

    print("Total runs conceded:",
          daily_bowling['runs_conceded'].sum())

    print("Total legal balls:",
          daily_bowling['balls_bowled'].sum())

    print("Total bowler wickets:",
          daily_bowling['wickets'].sum())

    print("Total dot balls:",
          daily_bowling['dot_balls'].sum())

    matched = compare_analytics(datasets)

    if matched:

        print("\nAll existing analytics matched.")

    else:

        print("\nReview the reported differences.")

    if not args.apply:

        print("\nPreview completed.")
        print("Existing analytics files remain unchanged.")
        return

    confirmation = input(
        "\nSave regenerated analytics? (yes/no): "
    ).strip().lower()

    if confirmation != "yes":

        print("Update cancelled.")
        return

    save_analytics(datasets)


# =====================================
# RUN SCRIPT
# =====================================

if __name__ == "__main__":

    main()
