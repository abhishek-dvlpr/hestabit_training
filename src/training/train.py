import json
import logging
from pathlib import Path

import joblib
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

SRC = Path(__file__).resolve().parents[1]
DATA_DIR = SRC / "data" / "processed" / "features"
FEATURES_PATH = SRC /"features"/"selected_features.json"
MODEL_PATH = SRC / "models" / "best_model.pkl"
EVAL_DIR = SRC / "evaluation"
LOG_FILE = SRC / "logs" / "training_pipeline.log"

for folder in [LOG_FILE.parent, MODEL_PATH.parent, EVAL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(funcName)s:%(lineno)d] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger(__name__)

RANDOM_STATE = 42
CV_FOLDS = 5
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def load_data():
    X_train = pd.read_csv(DATA_DIR / "X_train_scaled.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test_scaled.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")

    with open(FEATURES_PATH) as f:
        features = json.load(f)
    log.info(f"Using {len(features)} selected features: {features}")

    X_train, X_test = X_train[features], X_test[features]
    log.info(f"Loaded: train {X_train.shape}, test {X_test.shape}")
    return X_train, X_test, y_train, y_test


def get_models():
    return {
        "LogisticRegression": LogisticRegression(C=1.0, max_iter=5000),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=6, random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            eval_metric="logloss", random_state=RANDOM_STATE),
        "NeuralNetwork": MLPClassifier(
            hidden_layer_sizes=(32, 16), alpha=0.01,
            max_iter=2000, random_state=RANDOM_STATE),
    }


def cross_validate_models(models, X_train, y_train):
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, model in models.items():
        scores = cross_validate(model, X_train, y_train, cv=cv,
                                scoring=SCORING, return_train_score=True)
        results[name] = {m: round(float(scores[f"test_{m}"].mean()), 4) for m in SCORING}

        results[name]["train_f1"] = round(float(scores["train_f1"].mean()), 4)
        gap = results[name]["train_f1"] - results[name]["f1"]
        results[name]["f1_gap"] = round(gap, 4)

        log.info(f"{name}: {results[name]}")
        if gap > 0.05:
            log.warning(f"{name}: train F1 is {gap:.2f} higher than CV F1 -> overfitting")
    return results


def evaluate_on_test(model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    test_scores = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }
    return test_scores, pred


def save_outputs(best_model, best_name, results, y_test, pred):
    joblib.dump(best_model, MODEL_PATH)

    with open(EVAL_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["Died", "Survived"], cmap="Blues")
    plt.title(f"Confusion matrix: {best_name}")
    plt.savefig(EVAL_DIR / "confusion_matrix.png", bbox_inches="tight", dpi=110)
    plt.close()


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()

    models = get_models()
    results = cross_validate_models(models, X_train, y_train)

    best_name = max(results, key=lambda n: results[n]["f1"])

    best_model = models[best_name].fit(X_train, y_train)
    test_scores, pred = evaluate_on_test(best_model, X_test, y_test)

    log.info(f"Best model: {best_name} with CV F1 {results[best_name]['f1']:.4f}")

    results["best_model"] = best_name
    results["test"] = test_scores

    save_outputs(best_model, best_name, results, y_test, pred)