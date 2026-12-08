import json
import logging
from pathlib import Path

import joblib
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SRC = Path(__file__).resolve().parents[1]
DATA_DIR = SRC / "data" / "processed" / "features"
FEATURES_PATH = SRC/"features" / "selected_features.json"
MODEL_PATH = SRC / "models" / "tuned_model.pkl"
EVAL_DIR = SRC / "evaluation"
LOG_FILE = SRC / "logs" / "error_analysis.log"

for folder in [LOG_FILE.parent, EVAL_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(funcName)s:%(lineno)d] %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]
)
log = logging.getLogger(__name__)


def load_data_and_model():
    X_test_scaled = pd.read_csv(DATA_DIR / "X_test_scaled.csv")
    X_test_raw = pd.read_csv(DATA_DIR / "X_test_encoded.csv")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")

    with open(FEATURES_PATH) as f:
        features = json.load(f)
    model = joblib.load(MODEL_PATH)
    log.info(f"Loaded {type(model).__name__} and {len(y_test)} test passengers")
    return X_test_scaled[features], X_test_raw, y_test, model


def build_error_table(model, X_test, X_raw, y_test):
    df = pd.DataFrame({
        "Pclass": X_raw["Pclass"].astype(int).values,
        "Sex": X_raw["Sex_male"].map({1: "male", 0: "female"}).values,
        "actual": y_test.values,
        "predicted": model.predict(X_test),
    })

    df["error"] = (df["actual"] != df["predicted"]).astype(int)
    df["error_type"] = "correct"
    df.loc[(df["predicted"] == 1) & (df["actual"] == 0), "error_type"] = "false_positive"
    df.loc[(df["predicted"] == 0) & (df["actual"] == 1), "error_type"] = "false_negative"

    log.info(f"Overall error rate: {df['error'].mean():.1%} "
             f"({df['error'].sum()} wrong out of {len(df)})")
    log.info(f"Error types: {df['error_type'].value_counts().to_dict()}")
    return df


def group_summary(df):
    summary = df.groupby(["Pclass", "Sex"]).agg(
        passengers=("error", "size"),
        errors=("error", "sum"),
        error_rate=("error", "mean"),
        false_pos=("error_type", lambda s: (s == "false_positive").sum()),
        false_neg=("error_type", lambda s: (s == "false_negative").sum()),
        actual_survival=("actual", "mean"),
    ).round(3)
    log.info(f"Errors by group:\n{summary.to_string()}")
    return summary


def plot_heatmap(df):
    rate = df.pivot_table(index="Pclass", columns="Sex", values="error", aggfunc="mean")
    count = df.pivot_table(index="Pclass", columns="Sex", values="error", aggfunc="size")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(rate.values, cmap="Reds", vmin=0, vmax=max(0.5, rate.values.max()))
    ax.set_xticks(range(len(rate.columns)), labels=rate.columns)
    ax.set_yticks(range(len(rate.index)), labels=[f"Class {c}" for c in rate.index])

    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            value = rate.values[i, j]
            ax.text(j, i, f"{value:.0%}\n(n={int(count.values[i, j])})",
                    ha="center", va="center",
                    color="white" if value > 0.3 else "black", fontsize=11)

    ax.set_title("Error rate by class and sex (test set)")
    fig.colorbar(im, ax=ax, label="Share of passengers misclassified")
    fig.tight_layout()
    fig.savefig(EVAL_DIR / "error_heatmap.png", dpi=110)
    plt.close(fig)
    log.info("Saved error_heatmap.png")


if __name__ == "__main__":
    log.info("Error analysis started")
    X_test, X_raw, y_test, model = load_data_and_model()

    log.info("Step 1: Mark every test passenger right or wrong")
    df = build_error_table(model, X_test, X_raw, y_test)

    log.info("Step 2: Error rate per class x sex group")
    summary = group_summary(df)
    plot_heatmap(df)

    log.info("Step 3: Save results")
    summary.to_csv(EVAL_DIR / "error_by_group.csv")
    worst = summary["error_rate"].idxmax()
    log.info(f"Worst group: Class {worst[0]} {worst[1]} "
             f"({summary.loc[worst, 'error_rate']:.0%} wrong)")
    log.info("Error analysis finished")