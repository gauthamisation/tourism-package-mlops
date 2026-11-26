"""
Data Preparation
----------------
Loads the dataset straight from the repository data folder, cleans it,
removes columns that carry no predictive signal, and writes a stratified
80/20 train/test split as four CSV files in the working directory:
    Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv
The GitHub Actions workflow uploads these four files as the
'data-splits' artifact so the training job can download them.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"
TEST_SIZE = 0.2        # 80% train / 20% test
RANDOM_STATE = 42      # reproducible split

# Load the dataset from the repository data folder
df = pd.read_csv(DATA_PATH)
print(f"Loaded dataset: {df.shape}")

# ---- Remove unnecessary columns ----------------------------------------
# 'Unnamed: 0' is a leftover pandas index and 'CustomerID' is a unique
# identifier. Neither describes customer behaviour, so both are dropped
# (keeping them would let the model memorise IDs instead of patterns).
drop_cols = [c for c in ["Unnamed: 0", "CustomerID"] if c in df.columns]
df = df.drop(columns=drop_cols)
print(f"Dropped columns: {drop_cols}")

# ---- Data cleaning -----------------------------------------------------
# 1. Fix the 'Fe Male' typo in Gender so it merges with 'Female'
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})

# 2. Trim stray whitespace in all text columns
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

# 3. Remove exact duplicate rows (they would leak between train and test)
before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows")

# 4. Missing values: fill numerics with median, categoricals with mode
#    (the current file has none, but this keeps the pipeline robust to
#    future data drops)
num_cols = df.select_dtypes(include="number").columns.drop(TARGET)
cat_cols = df.select_dtypes(include="object").columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print(f"Cleaned dataset: {df.shape}")

# ---- Train / test split ------------------------------------------------
X = df.drop(columns=[TARGET])
y = df[TARGET]

# Stratify on the target so both splits keep the ~19% buyer ratio
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

# Save the splits locally; the workflow publishes them as an artifact
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print(f"Train: {Xtrain.shape}, buyer rate {ytrain.mean():.1%}")
print(f"Test : {Xtest.shape}, buyer rate {ytest.mean():.1%}")
print("Saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")
