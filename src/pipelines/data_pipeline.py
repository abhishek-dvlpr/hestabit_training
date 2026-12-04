import logging
from pathlib import Path

import pandas as pd

#Paths

SRC = Path(__file__).resolve().parents[1]
RAW = SRC / "data" / "raw" / "titanic.csv"
PROCESSED = SRC / "data" / "processed" / "final.csv"

LOG_FILE = SRC / "logs" / "data_pipeline.log"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(funcName)s:%(lineno)d] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger(__name__)


def load_data(path=RAW):
    df = pd.read_csv(path)
    log.info(f"Data loaded from {path} with rows {df.shape[0]} and cols {df.shape[1]}")
    return df


def remove_duplicates(df):
    before = len(df)
    df = df.drop_duplicates()
    log.info(f"Removed {before - len(df)} duplicate rows")
    return df

def handle_missing_values(df):
    df = df.copy()
    log.info(f"Missing Before: {df.isnull().sum()[df.isnull().sum() > 0].to_dict()}")

    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
    df["Has_Cabin"] = df["Cabin"].notnull().astype(int)
    df = df.drop(columns=["Cabin"])
    log.info(f"Missing After: {df.isnull().sum().sum()}")
    return df


def cap_outliers(df, cols=("Fare",)):
    df = df.copy()
    for col in cols:
        q1,q3 = df[col].quantile([0.25,0.75])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        n = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
        log.info(f"Capped {n} outliers to [{lower_bound}, {upper_bound}] in column {col}")
    return df

def save_data(df, path=PROCESSED):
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