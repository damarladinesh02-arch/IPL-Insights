
import pandas as pd
import numpy as np
import joblib
import shutil
import argparse

from pathlib import Path
from datetime import datetime

from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    log_loss,
    brier_score_loss,
    roc_auc_score
)


# =====================================
# FILE PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent

DATASET = BASE_DIR / "ipl.csv"

MODEL_DIR = BASE_DIR / "models"

BACKUP_DIR = BASE_DIR / "backups"

MODEL_FILE = MODEL_DIR / "ipl_win_predictor.joblib"

FEATURE_FILE = MODEL_DIR / "selected_features.joblib"


# =====================================
# SELECTED MODEL FEATURES
# =====================================

categorical_features = [
    'batting_team',
    'bowling_team',
    'city'
]

numeric_features = [
    'runs_target',
    'runs_left',
    'balls_left',
    'wickets_left',
    'crr',
    'rrr',
    'runs_last_12',
    'runs_last_30',
    'wickets_last_12',
    'wickets_last_30',
    'rr_last_12',
    'rr_last_30',
    'rr_diff',
    'match_phase'
]

selected_features = (
    categorical_features + numeric_features
)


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

    print("Original records:", len(df))
    print("Original matches:", df['match_id'].nunique())

    # Standardize team names

    team_mapping = {
        'Royal Challengers Bangalore':
            'Royal Challengers Bengaluru',

        'Kings XI Punjab':
            'Punjab Kings',

        'Delhi Daredevils':
            'Delhi Capitals',

        'Rising Pune Supergiants':
            'Rising Pune Supergiant'
    }

    for column in [
        'batting_team',
        'bowling_team',
        'match_won_by'
    ]:

        df[column] = df[column].replace(
            team_mapping
        )

    # Retain standard innings

    df = df[
        df['innings'].isin([1, 2])
    ].copy()

    # Identify unsuitable matches

    excluded_matches = df.loc[
        df['method'].notna() |
        df['result_type'].notna() |
        df['match_won_by'].eq('Unknown') |
        df['match_won_by'].isna(),
        'match_id'
    ].unique()

    df = df[
        ~df['match_id'].isin(excluded_matches)
    ].copy()

    # Second innings only

    df = df[
        df['innings'] == 2
    ].copy()

    # Standard 20-over matches

    df = df[
        (df['overs'] == 20) &
        (df['balls_per_over'] == 6)
    ].copy()

    df = df.sort_values(
        ['date', 'match_id', 'ball_no'],
        kind='stable'
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No eligible matches available."
        )

    print("Excluded matches:", len(excluded_matches))
    print("Prediction records:", len(df))
    print("Prediction matches:", df['match_id'].nunique())

    return df


# =====================================
# BASIC MATCH FEATURES
# =====================================

def generate_basic_features(df):

    print("\nGenerating basic match features...")

    df = df.copy()

    grouped = df.groupby('match_id')

    # Match situation before current delivery

    df['pre_team_runs'] = (
        grouped['team_runs']
        .shift(1)
        .fillna(0)
    )

    df['pre_team_balls'] = (
        grouped['team_balls']
        .shift(1)
        .fillna(0)
    )

    df['pre_team_wicket'] = (
        grouped['team_wicket']
        .shift(1)
        .fillna(0)
    )

    df['runs_left'] = (
        df['runs_target'] -
        df['pre_team_runs']
    )

    df['balls_left'] = (
        120 - df['pre_team_balls']
    )

    df['wickets_left'] = (
        10 - df['pre_team_wicket']
    )

    # Current run rate

    df['crr'] = (
        df['pre_team_runs'] * 6 /
        df['pre_team_balls'].replace(0, np.nan)
    )

    # Required run rate

    df['rrr'] = (
        df['runs_left'] * 6 /
        df['balls_left'].replace(0, np.nan)
    )

    # Target variable

    df['result'] = (
        df['batting_team'] == df['match_won_by']
    ).astype(int)

    print("Basic features generated.")

    return df


# =====================================
# MOMENTUM FEATURES
# =====================================

def generate_momentum_features(df):

    print("\nGenerating match momentum features...")

    df = df.copy()

    # Identify legal-ball checkpoints

    checkpoints = df.loc[
        df['valid_ball'] == 1,
        [
            'match_id',
            'team_balls',
            'team_runs',
            'team_wicket'
        ]
    ].copy()

    # Add starting state for each match

    starting_points = pd.DataFrame({
        'match_id': df['match_id'].unique(),
        'team_balls': 0,
        'team_runs': 0,
        'team_wicket': 0
    })

    checkpoints = pd.concat(
        [starting_points, checkpoints],
        ignore_index=True
    )

    if checkpoints.duplicated(
        ['match_id', 'team_balls']
    ).any():

        raise ValueError(
            "Duplicate legal-ball checkpoints detected."
        )

    df['delivery_id'] = np.arange(len(df))

    # Calculate last 12 and 30 ball features

    for window in [12, 30]:

        checkpoint_col = f'checkpoint_{window}'

        runs_col = f'runs_at_{window}'

        wickets_col = f'wickets_at_{window}'

        df[checkpoint_col] = (
            df['pre_team_balls'] - window
        ).clip(lower=0)

        lookup = checkpoints.rename(columns={
            'team_balls': checkpoint_col,
            'team_runs': runs_col,
            'team_wicket': wickets_col
        })

        df = df.merge(
            lookup,
            on=['match_id', checkpoint_col],
            how='left',
            validate='many_to_one'
        )

        if df[[runs_col, wickets_col]].isna().any().any():

            raise ValueError(
                f"Missing checkpoints for {window} balls."
            )

        # Recent runs

        df[f'runs_last_{window}'] = (
            df['pre_team_runs'] -
            df[runs_col]
        )

        # Recent wickets

        df[f'wickets_last_{window}'] = (
            df['pre_team_wicket'] -
            df[wickets_col]
        )

        # Recent run rate

        recent_balls = (
            df['pre_team_balls']
            .clip(upper=window)
            .replace(0, np.nan)
        )

        df[f'rr_last_{window}'] = (
            df[f'runs_last_{window}'] * 6 /
            recent_balls
        )

        df = df.drop(columns=[
            checkpoint_col,
            runs_col,
            wickets_col
        ])

    # Required and current run-rate difference

    df['rr_diff'] = df['rrr'] - df['crr']

    # Match phase

    df['match_phase'] = np.select(
        [
            df['pre_team_balls'] < 36,
            df['pre_team_balls'] < 90
        ],
        [0, 1],
        default=2
    )

    df = df.sort_values(
        'delivery_id'
    ).reset_index(drop=True)

    print("Momentum features generated.")

    return df


# =====================================
# VALIDATE MODEL DATA
# =====================================

def validate_features(df):

    print("\nValidating model features...")

    if len(selected_features) != 17:

        raise ValueError(
            "Expected exactly 17 features."
        )

    if df['runs_target'].isna().any():

        raise ValueError(
            "Missing target scores detected."
        )

    if df['result'].isna().any():

        raise ValueError(
            "Missing result labels detected."
        )

    if np.isinf(
        df[numeric_features].to_numpy(dtype=float)
    ).any():

        raise ValueError(
            "Infinite feature values detected."
        )

    if (df['balls_left'] < 0).any():

        raise ValueError(
            "Invalid remaining balls."
        )

    if (df['wickets_left'] < 0).any():

        raise ValueError(
            "Invalid remaining wickets."
        )

    momentum_columns = [
        'runs_last_12',
        'runs_last_30',
        'wickets_last_12',
        'wickets_last_30'
    ]

    if (df[momentum_columns] < 0).any().any():

        raise ValueError(
            "Negative momentum values detected."
        )

    if (
        df['runs_last_12'] >
        df['runs_last_30']
    ).any():

        raise ValueError(
            "Invalid recent runs."
        )

    if (
        df['wickets_last_12'] >
        df['wickets_last_30']
    ).any():

        raise ValueError(
            "Invalid recent wickets."
        )

    print("Feature validation passed.")

    model_data = df[
        ['match_id', 'date', 'result'] +
        selected_features
    ].copy()

    print("Model data shape:", model_data.shape)

    return model_data


# =====================================
# CHRONOLOGICAL SPLIT
# =====================================

def split_data(model_data):

    print("\nCreating chronological split...")

    # Preserve our original evaluation split
    # until genuine new-season data is available.

    original_end_date = pd.Timestamp(
        "2025-06-03"
    )

    if model_data['date'].max() <= original_end_date:

        cutoff_date = pd.Timestamp(
            "2022-05-14"
        )

    else:

        unique_dates = sorted(
            model_data['date'].unique()
        )

        split_index = int(
            len(unique_dates) * 0.8
        )

        cutoff_date = pd.Timestamp(
            unique_dates[split_index]
        )

    train = model_data[
        model_data['date'] < cutoff_date
    ].copy()

    test = model_data[
        model_data['date'] >= cutoff_date
    ].copy()

    if train.empty or test.empty:

        raise ValueError(
            "Empty training or testing dataset."
        )

    overlapping_matches = (
        set(train['match_id']) &
        set(test['match_id'])
    )

    if overlapping_matches:

        raise ValueError(
            "Training and testing matches overlap."
        )

    if (
        train['date'].max() >=
        test['date'].min()
    ):

        raise ValueError(
            "Chronological validation failed."
        )

    print("Cutoff date:", cutoff_date.date())

    print("Training records:", len(train))

    print("Testing records:", len(test))

    print("Training matches:",
          train['match_id'].nunique())

    print("Testing matches:",
          test['match_id'].nunique())

    print("Overlapping matches: 0")

    return train, test


# =====================================
# BUILD MODEL PIPELINE
# =====================================

def build_model():

    print("\nBuilding Random Forest pipeline...")

    categorical_pipeline = Pipeline([
        (
            'imputer',
            SimpleImputer(
                strategy='most_frequent'
            )
        ),
        (
            'encoder',
            OneHotEncoder(
                handle_unknown='ignore'
            )
        )
    ])

    numeric_pipeline = Pipeline([
        (
            'imputer',
            SimpleImputer(
                strategy='median',
                add_indicator=True
            )
        ),
        (
            'scaler',
            StandardScaler()
        )
    ])

    preprocessor = ColumnTransformer([
        (
            'categorical',
            categorical_pipeline,
            categorical_features
        ),
        (
            'numeric',
            numeric_pipeline,
            numeric_features
        )
    ])

    random_forest = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', random_forest)
    ])

    return pipeline


# =====================================
# EVALUATE MODEL
# =====================================

def evaluate_model(model, data):

    X = data[selected_features]

    y = data['result']

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    return {
        'Accuracy': accuracy_score(
            y, predictions
        ),
        'Log Loss': log_loss(
            y, probabilities, labels=[0, 1]
        ),
        'Brier Score': brier_score_loss(
            y, probabilities
        ),
        'ROC-AUC': roc_auc_score(
            y, probabilities
        ) if y.nunique() == 2 else np.nan
    }


# =====================================
# DISPLAY EVALUATION RESULTS
# =====================================

def print_metrics(metrics):

    for name, value in metrics.items():

        if name == 'Accuracy':

            print(f"{name}: {value * 100:.2f}%")

        else:

            print(f"{name}: {value:.4f}")


# =====================================
# SAVE MODEL WITH BACKUP
# =====================================

def save_model(model):

    MODEL_DIR.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup_folder = (
        BACKUP_DIR /
        f"model_backup_{timestamp}"
    )

    backup_folder.mkdir(
        parents=True,
        exist_ok=False
    )

    # Back up existing model files

    for file in [MODEL_FILE, FEATURE_FILE]:

        if file.exists():

            shutil.copy2(
                file,
                backup_folder / file.name
            )

    print("\nModel backup created.")

    # Prepare temporary files

    temporary_model = (
        MODEL_DIR / "model.tmp"
    )

    temporary_features = (
        MODEL_DIR / "features.tmp"
    )

    joblib.dump(model, temporary_model)

    joblib.dump(
        selected_features,
        temporary_features
    )

    # Verify saved model can be loaded

    joblib.load(temporary_model)
    joblib.load(temporary_features)

    try:

        temporary_model.replace(MODEL_FILE)

        temporary_features.replace(FEATURE_FILE)

    except Exception:

        # Restore old files if replacement fails

        for file in [MODEL_FILE, FEATURE_FILE]:

            backup = backup_folder / file.name

            if backup.exists():

                shutil.copy2(backup, file)

        raise

    print("Model saved successfully.")

    print("Selected features saved successfully.")


# =====================================
# MAIN FUNCTION
# =====================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Approve and save the retrained model"
    )

    args = parser.parse_args()

    print("=" * 50)
    print("IPL INSIGHTS - MODEL RETRAINING")
    print("=" * 50)

    # Generate model dataset

    df = load_data()

    df = generate_basic_features(df)

    df = generate_momentum_features(df)

    model_data = validate_features(df)

    # Training and testing datasets

    train, test = split_data(model_data)

    X_train = train[selected_features]

    y_train = train['result']

    # Train candidate model

    model = build_model()

    print("\nTraining Random Forest...")

    model.fit(X_train, y_train)

    print("Training completed.")

    # Evaluate candidate

    metrics = evaluate_model(model, test)

    print("\nCANDIDATE MODEL RESULTS")

    print_metrics(metrics)

    # Compare models on genuinely new data only

    new_test = test[
        test['date'] >
        pd.Timestamp("2025-06-03")
    ].copy()

    if not new_test.empty and MODEL_FILE.exists():

        old_model = joblib.load(MODEL_FILE)

        print("\nNew-season test records:",
              len(new_test))

        print("New-season test matches:",
              new_test['match_id'].nunique())

        print("\nEXISTING MODEL ON NEW DATA")

        old_metrics = evaluate_model(
            old_model,
            new_test
        )

        print_metrics(old_metrics)

        print("\nCANDIDATE MODEL ON SAME NEW DATA")

        new_metrics = evaluate_model(
            model,
            new_test
        )

        print_metrics(new_metrics)

    else:

        print(
            "\nNo new-season holdout available "
            "for a fresh model comparison."
        )

    # Preview mode

    if not args.apply:

        print("\nPreview completed.")

        print(
            "Existing model files remain unchanged."
        )

        return

    # Request approval

    confirmation = input(
        "\nReplace existing model? (yes/no): "
    ).strip().lower()

    if confirmation != "yes":

        print("Model replacement cancelled.")

        return

    save_model(model)

    print("\nRetraining process completed.")


# =====================================
# RUN SCRIPT
# =====================================

if __name__ == "__main__":

    main()
