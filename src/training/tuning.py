import json
import logging
from pathlib import Path

import joblib
import optuna
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier

SRC = Path(__file__).resolve().parents[1]
DATA_DIR = SRC / "data" / "processed" / "features"
FEATURES_PATH = SRC/ "features" / "selected_features.json"
BASELINE_PATH = SRC / "evaluation" / "metrics.json"
RESULTS_PATH = SRC / "tuning" / "results.json"
MODEL_PATH = SRC / "models" / "tuned_model.pkl"
LOG_FILE = SRC / "logs" / "tuning_pipeline.log"

for folder in [LOG_FILE.parent, RESULTS_PATH.parent, MODEL_PATH.parent]:
    folder.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(funcName)s:%(lineno)d] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

RANDOM_STATE = 42
GAP_LIMIT = 0.05     # train F1 - CV F1 isse zyada = overfitting, aise model nahi chunenge
N_TRIALS = 30
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def load_data():
    X_train = pd.read_csv(DATA_DIR / "X_train_scaled.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test_scaled.csv")
    y_train = pd.read_csv(DATA_DIR / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")

    with open(FEATURES_PATH) as f:
        features = json.load(f)
    log.info(f"Loaded train {X_train[features].shape}, test {X_test[features].shape}")
    return X_train[features], X_test[features], y_train, y_test


def make_logistic(trial):
    return LogisticRegression(
        C=trial.suggest_float("C", 0.01, 10, log=True), max_iter=5000)


def make_random_forest(trial):
    return RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 500),
        max_depth=trial.suggest_int("max_depth", 2, 10),
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
        random_state=RANDOM_STATE, n_jobs=-1)


def make_xgboost(trial):
    return XGBClassifier(
        n_estimators=trial.suggest_int("n_estimators", 100, 500),
        max_depth=trial.suggest_int("max_depth", 2, 6),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 0.1, 10, log=True),
        eval_metric="logloss", random_state=RANDOM_STATE)


LAYER_OPTIONS = {"16": (16,), "32": (32,), "64": (64,), "32-16": (32, 16), "64-32": (64, 32)}


def make_neural_network(trial):
    layers = trial.suggest_categorical("hidden_layers", list(LAYER_OPTIONS))
    return MLPClassifier(
        hidden_layer_sizes=LAYER_OPTIONS[layers],
        alpha=trial.suggest_float("alpha", 1e-4, 1.0, log=True),
        learning_rate_init=trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        max_iter=2000, random_state=RANDOM_STATE)




MODEL_MAKERS = {
    "LogisticRegression": make_logistic,
    "RandomForest": make_random_forest,
    "XGBoost": make_xgboost,
    "NeuralNetwork": make_neural_network,
}

def cv_scores(model, X_train, y_train):
    s = cross_validate(model, X_train, y_train, cv=CV, scoring="f1", return_train_score=True)
    return float(s["test_score"].mean()), float(s["train_score"].mean())


def tune_model(name, maker, X_train, y_train):
    def objective(trial):
        model = maker(trial)
        cv_f1, _ = cv_scores(model, X_train, y_train)
        return cv_f1

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=N_TRIALS)

    best_model = maker(optuna.trial.FixedTrial(study.best_params))
    cv_f1, train_f1 = cv_scores(best_model, X_train, y_train)
    result = {
        "best_params": study.best_params,
        "cv_f1": round(cv_f1, 4),
        "train_f1": round(train_f1, 4),
        "f1_gap": round(train_f1 - cv_f1, 4),
    }
    log.info(f"{name}: {result}")
    return result, best_model

def pick_best_model(results):
    # Sirf wahi models jo overfit nahi kar rahe (gap <= GAP_LIMIT)
    safe = [n for n in results if results[n]["f1_gap"] <= GAP_LIMIT]
    rejected = [n for n in results if n not in safe]
    if rejected:
        log.info(f"Skipped for overfitting (gap > {GAP_LIMIT}): {rejected}")

    if safe:
        # Safe models mein se sabse zyada CV F1 wala
        return max(safe, key=lambda n: results[n]["cv_f1"])

    # Koi bhi safe nahi: sabse kam gap wala chuno
    log.warning("No model under the gap limit, picking the one with the smallest gap")
    return min(results, key=lambda n: results[n]["f1_gap"])



def compare_with_baseline(results):
    with open(BASELINE_PATH) as f:
        baseline = json.load(f)
    for name, r in results.items():
        if name in baseline:
            before = baseline[name]["f1"]
            r["baseline_cv_f1"] = before
            r["improvement"] = round(r["cv_f1"] - before, 4)
            log.info(f"{name}: CV F1 {before} -> {r['cv_f1']} ({r['improvement']:+.4f})")


def evaluate_on_test(model, X_test, y_test):
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }


if __name__ == "__main__":
    log.info("Tuning pipeline started")
    X_train, X_test, y_train, y_test = load_data()

    results, models = {}, {}
    for name, maker in MODEL_MAKERS.items():
        results[name], models[name] = tune_model(name, maker, X_train, y_train)

    compare_with_baseline(results)

    log.info(f"Step 3: Pick best tuned model (highest CV F1 with gap <= {GAP_LIMIT}), test once")
    best_name = pick_best_model(results)
    best_model = models[best_name].fit(X_train, y_train)
    test_scores = evaluate_on_test(best_model, X_test, y_test)
    log.info(f"Best tuned model: {best_name}, test scores: {test_scores}")

    output = {"models": results, "best_model": best_name, "test": test_scores}
    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)
    joblib.dump(best_model, MODEL_PATH)
    log.info("Tuning pipeline finished")