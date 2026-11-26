"""
Data Registration
-----------------
Registers the tourism dataset that lives inside the GitHub repository
(tourism_project/data/tourism.csv). The script:
  1. checks the file exists and is not empty,
  2. validates that every expected column is present,
  3. validates the target column is binary (0/1),
  4. prints a short summary (shape, dtypes, missing values, target balance).
If any check fails, the script exits with a non-zero code so the
GitHub Actions job (and every job after it) stops.
"""
import os
import sys

import pandas as pd

# Path is relative to the repository root (the workflow runs from the root)
DATA_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"

# Every column promised by the data dictionary
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]


def main() -> None:
    # ---- Check 1: file exists -------------------------------------------
    if not os.path.exists(DATA_PATH):
        sys.exit(f"[FAIL] Dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # ---- Check 2: file is not empty -------------------------------------
    if df.empty:
        sys.exit("[FAIL] Dataset is empty")

    # ---- Check 3: expected columns present ------------------------------
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"[FAIL] Missing expected columns: {missing}")
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]

    # ---- Check 4: target is binary --------------------------------------
    if not set(df[TARGET].unique()).issubset({0, 1}):
        sys.exit(f"[FAIL] Target {TARGET} is not binary 0/1")

    # ---- Summary ---------------------------------------------------------
    print("=" * 60)
    print("DATASET REGISTERED SUCCESSFULLY")
    print("=" * 60)
    print(f"Source          : {DATA_PATH}")
    print(f"Rows x Columns  : {df.shape[0]} x {df.shape[1]}")
    print(f"Expected columns: all {len(EXPECTED_COLUMNS)} present")
    print(f"Extra columns   : {extra if extra else 'None'}  (dropped in data prep)")
    print(f"Duplicate rows  : {df.duplicated().sum()}")
    print(f"Missing values  : {int(df.isna().sum().sum())}")
    print("\nTarget distribution (ProdTaken):")
    counts = df[TARGET].value_counts().sort_index()
    for k, v in counts.items():
        print(f"  {k}: {v:5d}  ({v / len(df):.1%})")
    print("\nColumn data types:")
    print(df.dtypes.to_string())
    print("\nNumeric summary:")
    print(df.describe().T[["mean", "std", "min", "max"]].round(2).to_string())


if __name__ == "__main__":
    main()
