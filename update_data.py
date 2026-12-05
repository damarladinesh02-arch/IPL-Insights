
import pandas as pd
import shutil
from pathlib import Path
from datetime import datetime


# =====================================
# FILE PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent

ORIGINAL_FILE = BASE_DIR / "ipl.csv"

UPDATE_FILE = BASE_DIR / "updates/new_ipl_data.csv"

BACKUP_DIR = BASE_DIR / "backups"

BACKUP_DIR.mkdir(exist_ok=True)


# =====================================
# VALIDATE DATASET
# =====================================

def validate_dataset(data, required_columns):

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if data.empty:
        raise ValueError("Dataset is empty.")

    if data['match_id'].isna().any():
        raise ValueError("Missing match IDs detected.")

    if data['match_id'].astype(str).str.strip().eq("").any():
        raise ValueError("Empty match IDs detected.")

    dates = pd.to_datetime(
        data['date'],
        errors='coerce'
    )

    if dates.isna().any():
        raise ValueError("Invalid match dates detected.")

    return True


# =====================================
# UPDATE DATASET
# =====================================

def update_dataset():

    print("=" * 50)
    print("IPL INSIGHTS - DATASET UPDATE")
    print("=" * 50)

    # Check original dataset

    if not ORIGINAL_FILE.exists():
        print("Original ipl.csv file not found.")
        return

    # Check new dataset

    if not UPDATE_FILE.exists():

        print("No new dataset available.")

        print(
            "Place your new dataset inside "
            "updates/new_ipl_data.csv"
        )

        print("Existing dataset remains unchanged.")
        return

    # Load datasets

    print("\nLoading datasets...")

    original = pd.read_csv(
        ORIGINAL_FILE,
        low_memory=False,
        dtype={'match_id': str}
    )

    new_data = pd.read_csv(
        UPDATE_FILE,
        low_memory=False,
        dtype={'match_id': str}
    )

    # Remove unnecessary index columns

    original = original.loc[
        :, ~original.columns.str.startswith('Unnamed:')
    ].copy()

    new_data = new_data.loc[
        :, ~new_data.columns.str.startswith('Unnamed:')
    ].copy()

    # Validate datasets

    print("\nValidating dataset structure...")

    required_columns = original.columns.tolist()

    validate_dataset(original, required_columns)
    validate_dataset(new_data, required_columns)

    new_data = new_data[required_columns].copy()

    original['match_id'] = original['match_id'].str.strip()
    new_data['match_id'] = new_data['match_id'].str.strip()

    original['date'] = pd.to_datetime(original['date'])
    new_data['date'] = pd.to_datetime(new_data['date'])

    print("Dataset structure validation passed.")

    # Display original information

    original_matches = set(original['match_id'])

    incoming_matches = set(new_data['match_id'])

    print("\nOriginal Dataset")

    print("Records:", len(original))

    print("Matches:", len(original_matches))

    print("Latest date:", original['date'].max().date())

    print("\nIncoming Dataset")

    print("Records:", len(new_data))

    print("Matches:", len(incoming_matches))

    print("Latest date:", new_data['date'].max().date())

    # Identify new matches

    new_match_ids = incoming_matches - original_matches

    existing_match_ids = incoming_matches & original_matches

    print("\nNew matches:", len(new_match_ids))

    print("Existing matches skipped:", len(existing_match_ids))

    if not new_match_ids:

        print("\nNo new matches found.")

        print("Existing dataset remains unchanged.")

        return

    # Extract records belonging to new matches

    new_matches = new_data[
        new_data['match_id'].isin(new_match_ids)
    ].copy()

    print("\nNew delivery records:", len(new_matches))

    # Check for fully duplicated records

    if new_matches.duplicated().any():

        raise ValueError(
            "Duplicate delivery records detected "
            "in the incoming matches."
        )

    # Combine datasets

    updated_data = pd.concat(
        [original, new_matches],
        ignore_index=True
    )

    # Sort chronologically

    updated_data = updated_data.sort_values(
        ['date', 'match_id', 'innings', 'ball_no'],
        kind='stable'
    ).reset_index(drop=True)

    # Validate combined dataset

    expected_matches = (
        len(original_matches) + len(new_match_ids)
    )

    if updated_data['match_id'].nunique() != expected_matches:

        raise ValueError(
            "Match count validation failed."
        )

    if len(updated_data) != len(original) + len(new_matches):

        raise ValueError(
            "Delivery record count validation failed."
        )

    print("\nCombined dataset validation passed.")

    print("\nProposed Update")

    print("Total records:", len(updated_data))

    print(
        "Total matches:",
        updated_data['match_id'].nunique()
    )

    print(
        "Latest match date:",
        updated_data['date'].max().date()
    )

    # Ask before modifying the original file

    confirmation = input(
        "\nApply this update? (yes/no): "
    ).strip().lower()

    if confirmation != "yes":

        print("Update cancelled.")

        print("Existing dataset remains unchanged.")

        return

    # Create backup

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup_file = (
        BACKUP_DIR /
        f"ipl_backup_{timestamp}.csv"
    )

    shutil.copy2(
        ORIGINAL_FILE,
        backup_file
    )

    print("\nBackup created:", backup_file.name)

    # Write temporary file before replacing original

    temporary_file = BASE_DIR / "ipl_updated.tmp"

    updated_data.to_csv(
        temporary_file,
        index=False
    )

    temporary_file.replace(ORIGINAL_FILE)

    # Final summary

    print("\n" + "=" * 50)

    print("DATASET UPDATED SUCCESSFULLY")

    print("=" * 50)

    print("New matches added:", len(new_match_ids))

    print("New records added:", len(new_matches))

    print("Total records:", len(updated_data))

    print(
        "Total matches:",
        updated_data['match_id'].nunique()
    )

    print(
        "Latest match date:",
        updated_data['date'].max().date()
    )

    print(
        "\nNext step: regenerate player analytics "
        "and evaluate model retraining."
    )


# =====================================
# RUN SCRIPT
# =====================================

if __name__ == "__main__":

    try:

        update_dataset()

    except Exception as error:

        print("\nUpdate failed:", error)

        print(
            "Check the dataset and backup folder "
            "before trying again."
        )
