import logging
import sys

from pathlib import Path

import pandas as pd

import yaml

#Paths


SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))        # src is put int import path so that utils can be imported

from utils.logger import get_logger 

# Read paths from config.yaml
with open(SRC / "config" / "config.yaml") as f:
    config = yaml.safe_load(f)["data_pipeline"]

RAW = SRC / config["raw_data"]
PROCESSED = SRC / config["processed_data"]

LOG_FILE = SRC / config["log_file"]


log = get_logger(__name__, LOG_FILE)


# Load raw data
def load_data(path=RAW):
    df = pd.read_csv(path)
    log.info(f"Data loaded from {path} with rows {df.shape[0]} and cols {df.shape[1]}")
    return df

# Remove duplicate rows
def remove_duplicates(df):
    before = len(df)
    df = df.drop_duplicates()
    log.info(f"Removed {before - len(df)} duplicate rows")
    return df

# Fill missing values
def handle_missing_values(df):
     # work on a copy so the caller's DataFrame is not changed
    df = df.copy()
    log.info(f"Missing Before: {df.isnull().sum()[df.isnull().sum() > 0].to_dict()}")

    # Age (~20% missing): median, because Age is skewed and median ignores extreme values
    df["Age"] = df["Age"].fillna(df["Age"].median())

    # Embarked (2 missing): the most common port
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    # Cabin (~77% missing): too sparse to fill, so keep only "had a cabin or not" (1/0)
    df["Has_Cabin"] = df["Cabin"].notnull().astype(int)

    df = df.drop(columns=["Cabin"])
    log.info(f"Missing After: {df.isnull().sum().sum()}")
    return df


def cap_outliers(df, cols=("Fare",)):
    """Clip extreme values to the IQR limits (only Fare by default).

    IQR is used instead of Z-score because the data is skewed.
    Age outliers are real values (older passengers), so they are kept.
    """
    df = df.copy()
    for col in cols:
        q1,q3 = df[col].quantile([0.25,0.75])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        # Count before clipping, so the log shows how many values were changed
        n = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        log.info(f"Capped {n} outliers to [{lower_bound}, {upper_bound}] in column {col}")
    return df

def save_data(df, path=PROCESSED):
    """Write the cleaned data to final.csv (creates the folder if needed)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log.info(f"Data saved to {path} with rows {df.shape[0]} and cols {df.shape[1]}")


def run_pipeline():
    log.info("__________________________________________")
    log.info("Starting data pipeline")
    
    df = load_data()
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = cap_outliers(df)
    save_data(df)

    log.info("Pipeline completed successfully")
    log.info("__________________________________________")
    return df


if __name__ == "__main__":
    run_pipeline()