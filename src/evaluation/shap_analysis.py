import json
import logging
from pathlib import Path

import joblib
import pandas as pd
import shap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance


SRC = Path(__file__).resolve().parents[1]
DATA_DIR = SRC / "data" / "processed" / "features"
FEATURES_PATH = SRC/"features" / "selected_features.json"
MODEL_PATH = SRC / "models" / "tuned_model.pkl"
EVAL_DIR = SRC / "evaluation"
LOG_FILE = SRC / "logs" / "shap_pipeline.log"

for folder in [LOG_FILE.parent, EVAL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(funcName)s:%(lineno)d] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger(__name__)

RANDOM_STATE = 42

def load_data_and_model():
    X_train = pd.read_csv(DATA_DIR / "X_train_scaled.csv")
    X_test = pd.read_csv(DATA_DIR / "X_test_scaled.csv")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")
    with open(FEATURES_PATH) as f:
        features = json.load(f)

    model = joblib.load(MODEL_PATH)
    log.info(f"Loaded model: {type(model).__name__}, {len(features)} features")
    return X_train[features], X_test[features], y_test, model

def compute_shap(model, X_train, X_test):
    try:
        explainer = shap.Explainer(model, X_train)
    except Exception:
        background = shap.sample(X_train, 100, random_state=RANDOM_STATE)
        explainer = shap.Explainer(lambda x: model.predict_proba(x)[:, 1], background)

    sv = explainer(X_test)

    if len(sv.values.shape) == 3:
        sv = sv[:, :, 1]
    log.info(f"SHAP values computed for {sv.values.shape[0]} test passengers")
    return sv

def save_shap_plots(sv):
    shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.title("SHAP summary: what pushes survival up or down")
    plt.savefig(EVAL_DIR / "shap_summary.png", bbox_inches="tight", dpi=110)
    plt.close()

    shap.plots.bar(sv, max_display=15, show=False)
    plt.title("SHAP feature importance (mean |SHAP value|)")
    plt.savefig(EVAL_DIR / "shap_importance.png", bbox_inches="tight", dpi=110)
    plt.close()

    shap.plots.waterfall(sv[0], max_display=10, show=False)
    plt.savefig(EVAL_DIR / "shap_waterfall_passenger0.png", bbox_inches="tight", dpi=110)
    plt.close()
    log.info("Saved shap_summary.png, shap_importance.png, shap_waterfall_passenger0.png")


def shap_ranking(sv, features):
    importance = pd.Series(abs(sv.values).mean(axis=0), index=features)
    return importance.sort_values(ascending=False)


def permutation_ranking(model, X_test, y_test, features):
    result = permutation_importance(model, X_test, y_test, scoring="f1",
                                    n_repeats=20, random_state=RANDOM_STATE)
    importance = pd.Series(result.importances_mean, index=features).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    importance.head(15).sort_values().plot(kind="barh", ax=ax, color="#2f6fb0")
    ax.set_title("Permutation importance: F1 drop when a feature is shuffled")
    ax.set_xlabel("Drop in F1")
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "permutation_importance.png", dpi=110)
    plt.close(fig)
    log.info("Saved permutation_importance.png")
    return importance

if __name__ == "__main__":
    log.info("SHAP analysis started")
    X_train, X_test, y_test, model = load_data_and_model()
    features = X_test.columns.tolist()

    log.info("Step 1: SHAP values on the test set")
    sv = compute_shap(model, X_train, X_test)
    save_shap_plots(sv)

    log.info("Step 2: Feature rankings (SHAP and permutation)")
    shap_imp = shap_ranking(sv, features)
    perm_imp = permutation_ranking(model, X_test, y_test, features)
    log.info(f"Top 5 by SHAP: {shap_imp.head(5).round(4).to_dict()}")
    log.info(f"Top 5 by permutation: {perm_imp.head(5).round(4).to_dict()}")

    log.info("Step 3: Save rankings")
    summary = pd.DataFrame({
        "shap_mean_abs": shap_imp.round(4),
        "permutation_f1_drop": perm_imp.round(4),
    }).sort_values("shap_mean_abs", ascending=False)
    summary.to_csv(EVAL_DIR / "feature_importance.csv")
    log.info(f"Feature importance:\n{summary.to_string()}")
    log.info("SHAP analysis finished")