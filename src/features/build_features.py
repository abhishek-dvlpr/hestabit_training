import logging
import numpy as np
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

import os
import joblib
from sklearn.preprocessing import OneHotEncoder

from sklearn.preprocessing import StandardScaler

SRC = Path(__file__).resolve().parents[1]
RAW = SRC / "data" / "raw" / "titanic.csv"
INPUT_PATH = SRC / "data" / "processed" / "final.csv"
LOG_FILE = SRC / "logs" / "feature_pipeline.log"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(funcName)s:%(lineno)d] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger(__name__)

TARGET = "Survived"

TITLE_MAP = {
    "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
}

# Encoding se pehle hatane wale columns (sirf ID / raw text)
DROP_COLS = ["PassengerId", "Name", "Ticket"]

# Text columns jinki values mein koi order nahi -> One-Hot
CATEGORICAL_COLS = ["Sex", "Embarked", "Title", "AgeGroup", "Sex_Pclass"]

ENCODER_PATH = "../models/encoder.pkl"

# Sirf asli number wale columns scale honge.
# 0/1 wale columns (Has_Cabin, IsAlone, IsChild, IsMother aur one-hot) scale nahi honge.
SCALE_COLS = [
    "Pclass", "Age", "SibSp", "Parch", "Fare", "Fare_log",
    "FarePerPerson", "FamilySize", "Age_x_Pclass", "NameLength",
]
SCALER_PATH = "../models/scaler.pkl"
OUT_DIR = "../data/processed/features"

def load_data(path):
    df = pd.read_csv(path)
    log.info(f"Loaded data from {path}: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def create_features(df):
    df = df.copy()
    n_cols_before = df.shape[1]

    # 1. Family size: khud + bhai-behen/pati-patni + maa-baap/bachche
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    log.info(f"FamilySize created: min {df['FamilySize'].min()}, max {df['FamilySize'].max()}")

    # 2. Akele safar kar raha tha ya nahi
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    log.info(f"FamilySize, IsAlone created: {df['IsAlone'].sum()} passengers travelling alone")

    # 3. Name se Title (Mr, Mrs, Miss...), rare titles ko "Rare" mein
    title = df["Name"].str.extract(r",\s*([^\.]+)\.")[0].str.strip()
    df["Title"] = title.map(TITLE_MAP).fillna("Rare")
    log.info(f"Title created: {df['Title'].value_counts().to_dict()}")

    # 4. Fare ka log, skew kam karne ke liye
    df["Fare_log"] = np.log1p(df["Fare"])
    log.info(f"Fare_log created: skew {df['Fare'].skew():.2f} -> {df['Fare_log'].skew():.2f}")

    # 5. Ek aadmi ka kiraya (family ek ticket share karti thi)
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]
    log.info(f"FarePerPerson created: min {df['FarePerPerson'].min()}, max {df['FarePerPerson'].max()}")

    # 6. Age groups
    df["AgeGroup"] = pd.cut(
        df["Age"], bins=[0, 12, 18, 60, 120],
        labels=["child", "teen", "adult", "senior"], right=False,
    ).astype(str)
    log.info(f"AgeGroup created: {df['AgeGroup'].value_counts().to_dict()}")

    # 7. Bachcha hai ya nahi
    df["IsChild"] = (df["Age"] < 16).astype(int)
    log.info(f"IsChild created: {df['IsChild'].sum()} children passengers")

    # 8. Sex + class ek saath, jaise "female_1", "male_3"
    df["Sex_Pclass"] = df["Sex"] + "_" + df["Pclass"].astype(str)
    log.info(f"Sex_Pclass created: {df['Sex_Pclass'].value_counts().to_dict()}")

    # 9. Age x class
    df["Age_x_Pclass"] = df["Age"] * df["Pclass"]
    log.info(f"Age_x_Pclass created: min {df['Age_x_Pclass'].min()}, max {df['Age_x_Pclass'].max()}")

    # 10. Naam ki length
    df["NameLength"] = df["Name"].str.len()
    log.info(f"NameLength created: min {df['NameLength'].min()}, max {df['NameLength'].max()}")

    df["IsMother"] = ((df["Sex"] == "female") & (df["Age"] > 18) & (df["Parch"] > 0) & (df["Title"] != "Miss")).astype(int)
    log.info(f"IsMother created: {df['IsMother'].sum()} mothers passengers")

    new_cols = df.columns[n_cols_before:].tolist()
    log.info(f"Created {len(new_cols)} new features: {new_cols}")
    log.info(f"Shape after feature creation: {df.shape}")

    # Safety check: naye features mein koi missing value to nahi aayi
    missing = df[new_cols].isna().sum()
    if missing.sum() > 0:
        log.warning(f"Missing values in new features: {missing[missing > 0].to_dict()}")

    return df



def split_data(df, target=TARGET, test_size=0.2, random_state=42):
    X = df.drop(columns=target)
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    log.info(f"Split done: train {X_train.shape}, test {X_test.shape}")
    log.info(f"Survival rate: train {y_train.mean():.1%}, test {y_test.mean():.1%}")
    return X_train, X_test, y_train, y_test


def encode_features(X_train, X_test):
    # 1. ID aur raw text columns hatao
    X_train = X_train.drop(columns=DROP_COLS)
    X_test = X_test.drop(columns=DROP_COLS)
    log.info(f"Dropped ID/text columns: {DROP_COLS}")

    # 2. Encoder sirf TRAIN par fit karo (data leakage se bachne ke liye)
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
    encoder.fit(X_train[CATEGORICAL_COLS])
    encoded_cols = encoder.get_feature_names_out(CATEGORICAL_COLS)
    log.info(f"Encoder fitted on train: {len(CATEGORICAL_COLS)} columns -> {len(encoded_cols)} one-hot columns")

    # 3. Wahi encoder train aur test dono par lagao
    def apply(X):
        encoded = pd.DataFrame(
            encoder.transform(X[CATEGORICAL_COLS]),
            columns=encoded_cols, index=X.index,
        ).astype(int)
        return pd.concat([X.drop(columns=CATEGORICAL_COLS), encoded], axis=1)

    X_train_enc = apply(X_train)
    X_test_enc = apply(X_test)
    log.info(f"After encoding: train {X_train_enc.shape}, test {X_test_enc.shape}")

    # 4. Encoder save karo (Day 5 ki API mein naye passenger ko isi se encode karenge)
    os.makedirs(os.path.dirname(ENCODER_PATH), exist_ok=True)
    joblib.dump(encoder, ENCODER_PATH)
    log.info(f"Encoder saved to {ENCODER_PATH}")

    return X_train_enc, X_test_enc




def scale_features(X_train, X_test):
    X_train = X_train.copy()
    X_test = X_test.copy()

    # 1. Scaler sirf TRAIN par fit karo
    scaler = StandardScaler()
    scaler.fit(X_train[SCALE_COLS])
    log.info(f"Scaler fitted on train for {len(SCALE_COLS)} numeric columns")

    # 2. Wahi scaler train aur test dono par lagao
    X_train[SCALE_COLS] = scaler.transform(X_train[SCALE_COLS])
    X_test[SCALE_COLS] = scaler.transform(X_test[SCALE_COLS])
    log.info(f"After scaling: train {X_train.shape}, test {X_test.shape}")

    # 3. Scaler save karo (Day 5 ki API ke liye)
    os.makedirs(os.path.dirname(SCALER_PATH), exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    log.info(f"Scaler saved to {SCALER_PATH}")

    return X_train, X_test


def save_data(X_train, X_test, y_train, y_test, suffix):
    os.makedirs(OUT_DIR, exist_ok=True)
    X_train.to_csv(f"{OUT_DIR}/X_train_{suffix}.csv", index=False)
    X_test.to_csv(f"{OUT_DIR}/X_test_{suffix}.csv", index=False)
    y_train.to_csv(f"{OUT_DIR}/y_train.csv", index=False)
    y_test.to_csv(f"{OUT_DIR}/y_test.csv", index=False)
    log.info(f"Saved X_train_{suffix}.csv and X_test_{suffix}.csv to {OUT_DIR}")



if __name__ == "__main__":
    log.info("Feature pipeline started")
    df = load_data(INPUT_PATH)
    df = create_features(df)
    X_train, X_test, y_train, y_test = split_data(df)

    X_train, X_test = encode_features(X_train, X_test)
    save_data(X_train, X_test, y_train, y_test, suffix="encoded")

    X_train, X_test = scale_features(X_train, X_test)
    save_data(X_train, X_test, y_train, y_test, suffix="scaled")

    log.info("Feature pipeline finished")