import json
import logging
import numpy as np
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif

import os
import joblib
from sklearn.preprocessing import OneHotEncoder

from sklearn.preprocessing import StandardScaler

SRC = Path(__file__).resolve().parents[1]
LOG_FILE = SRC / "logs" / "feature_selector_pipeline.log"

RANDOM_STATE = 42
MI_PLOT_PATH = "mutual_information.png"


def mutual_information(X_train, y_train):
    # Har feature ka score: ye Survived ke baare mein kitna batata hai
    # 0 = kuch nahi batata, jitna zyada utna useful
    scores = mutual_info_classif(X_train, y_train, random_state=RANDOM_STATE)
    mi = pd.Series(scores, index=X_train.columns).sort_values(ascending=False)

    log.info(f"Mutual information top 5: {mi.head(5).round(3).to_dict()}")
    log.info(f"Features with MI = 0: {mi[mi == 0].index.tolist()}")

    # Bar chart: sabse useful feature sabse upar
    fig, ax = plt.subplots(figsize=(8, 8))
    mi.sort_values().plot(kind="barh", ax=ax, color="#2f6fb0")
    ax.set_title("Mutual information with Survived")
    ax.set_xlabel("Score")
    fig.tight_layout()
    fig.savefig(MI_PLOT_PATH, dpi=110)
    plt.close(fig)
    log.info(f"MI plot saved to {MI_PLOT_PATH}")

    return mi


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(funcName)s:%(lineno)d] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger(__name__)

DATA_DIR = "../data/processed/features"
CORR_THRESHOLD = 0.9   # isse zyada = do features almost same

def load_data():
    X_train = pd.read_csv(f"{DATA_DIR}/X_train_scaled.csv")
    y_train = pd.read_csv(f"{DATA_DIR}/y_train.csv").squeeze("columns")
    log.info(f"Loaded X_train {X_train.shape}")
    return X_train, y_train

def drop_correlated(X_train, threshold=CORR_THRESHOLD):
    # 1. Har do features ke beech correlation (minus sign hata ke)
    corr = X_train.corr().abs()

    # 2. Sirf upar wala triangle lo, taaki har pair ek hi baar gine
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

    # 3. Jo pair threshold se upar hai, uska doosra feature hatao
    to_drop = []
    for col in upper.columns:
        for row in upper.index[upper[col] > threshold]:
            log.info(f"{row} & {col}: correlation {upper.loc[row, col]:.2f} -> dropping {col}")
            to_drop.append(col)

    to_drop = sorted(set(to_drop))
    top_pairs = upper.stack().sort_values(ascending=False).head(5)
    log.info(f"Top correlated pairs:\n{top_pairs.round(2).to_string()}")
    log.info(f"Dropped by correlation: {to_drop}")
    return to_drop

def rfe_selection(X_train, y_train):
    # डेटा को 5 हिस्सों में बाँटो (cross-validation के लिए)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # मॉडल हर बार सबसे कमज़ोर फ़ीचर हटाएगा,
    # और जिस गिनती पर accuracy सबसे ज़्यादा, वही फ़ीचर्स रखेगा
    rfecv = RFECV(
        estimator=LogisticRegression(max_iter=5000),
        step=1,
        cv=cv,
        scoring="accuracy",
    )
    rfecv.fit(X_train, y_train)

    # चुने गए फ़ीचर्स और हर फ़ीचर की रैंक (1 = चुना गया)
    selected = X_train.columns[rfecv.support_].tolist()
    ranking = pd.Series(rfecv.ranking_, index=X_train.columns).sort_values()

    log.info(f"RFE best number of features: {rfecv.n_features_}")
    log.info(f"RFE selected: {selected}")
    log.info(f"RFE ranking:\n{ranking.to_string()}")

    return selected

def compare_feature_sets(X_train, y_train, feature_sets):
    # Same model, same CV — sirf features badal ke dekho accuracy kya aati hai
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, cols in feature_sets.items():
        score = cross_val_score(
            LogisticRegression(max_iter=5000), X_train[cols], y_train, cv=cv
        ).mean()
        results[name] = round(score, 4)
        log.info(f"{name:<20} ({len(cols):>2} features): CV accuracy {score:.4f}")
    return results


if __name__ == "__main__":
    X_train, y_train = load_data()
    log.info(f"After correlation step: {X_train.shape}")
    dropped_corr = drop_correlated(X_train)
    X_reduced = X_train.drop(columns=dropped_corr)
    log.info(f"After correlation step: {X_reduced.shape}")

    log.info("Step 2: Mutual information")
    mi = mutual_information(X_reduced, y_train)
    log.info(f"All MI scores:\n{mi.round(3).to_string()}")

    log.info("Step 3: RFE")
    selected_features = rfe_selection(X_reduced, y_train)
    log.info(f"Selected features by RFE: {selected_features}")

    log.info("Step 4: Compare feature sets")
    k = len(selected_features)               # RFE ne jitne chune
    mi_top = mi.head(k).index.tolist() 
    compare_feature_sets(X_train, y_train, {
        "All features": X_train.columns.tolist(),
        "After correlation": X_reduced.columns.tolist(),
        "MI top": mi_top,
        "RFE selected": selected_features,
    })
    log.info("Feature selection pipeline completed")
    with open("selected_features.json", "w") as f:
        json.dump(selected_features, f, indent=2)
