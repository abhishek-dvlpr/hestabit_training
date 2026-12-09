"""Compare live inputs (prediction_logs.csv) with the training data.

Run from src/:
    python monitoring/drift_checker.py
    python monitoring/drift_checker.py --labels monitoring/labels.csv   # + accuracy decay
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
REFERENCE = SRC / "data" / "processed" / "final.csv"     # data the model learned from
LOGS = SRC / "prediction_logs.csv"
REPORT = SRC / "monitoring" / "drift_report.json"
MODELS_DIR = SRC / "models"

NUMERIC = ["Age", "Fare", "SibSp", "Parch"]
CATEGORICAL = ["Pclass", "Sex", "Embarked", "Has_Cabin"]
PSI_MODERATE, PSI_HIGH = 0.1, 0.25      # common rule of thumb
ACCURACY_DROP_LIMIT = 0.05              # 5 points below the test accuracy = alert
MIN_ROWS = 50                           # fewer rows than this = too little to judge


def psi(ref_share: np.ndarray, cur_share: np.ndarray) -> float:
    # Population Stability Index: 0 = same distribution, bigger = more different
    eps = 1e-4                                  # avoid log(0)
    ref_share = np.clip(ref_share, eps, None)
    cur_share = np.clip(cur_share, eps, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def numeric_psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    # Bins from the reference data's quantiles, so each bin holds ~10% of training rows
    edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf       # catch values outside the training range
    ref_share = np.histogram(ref.dropna(), edges)[0] / ref.notna().sum()
    cur_share = np.histogram(cur.dropna(), edges)[0] / cur.notna().sum()
    return psi(ref_share, cur_share)


def categorical_psi(ref: pd.Series, cur: pd.Series) -> float:
    categories = sorted(set(ref.astype(str)) | set(cur.astype(str)))
    ref_share = ref.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0)
    cur_share = cur.astype(str).value_counts(normalize=True).reindex(categories, fill_value=0)
    return psi(ref_share.values, cur_share.values)


def status(value: float) -> str:
    if value >= PSI_HIGH:
        return "DRIFT"
    if value >= PSI_MODERATE:
        return "WARNING"
    return "OK"


def check_data_drift(ref: pd.DataFrame, cur: pd.DataFrame) -> dict:
    results = {}
    for col in NUMERIC:
        value = numeric_psi(ref[col], cur[col])
        results[col] = {"psi": round(value, 4), "status": status(value),
                        "train_mean": round(ref[col].mean(), 2),
                        "live_mean": round(cur[col].mean(), 2)}
    for col in CATEGORICAL:
        value = categorical_psi(ref[col], cur[col])
        results[col] = {"psi": round(value, 4), "status": status(value)}
    return results


def check_prediction_drift(ref: pd.DataFrame, cur: pd.DataFrame) -> dict:
    # Agar model achanak bahut zyada/kam "survived" bolne lage, kuch badla hai
    train_rate = ref["Survived"].mean()
    live_rate = cur["prediction"].mean()
    return {"train_survival_rate": round(train_rate, 3),
            "live_predicted_survival_rate": round(live_rate, 3),
            "difference": round(live_rate - train_rate, 3)}


def check_accuracy_decay(cur: pd.DataFrame, labels_path: Path) -> dict:
    # Labels = asli jawab jo baad mein pata chale (request_id, actual)
    labels = pd.read_csv(labels_path)
    joined = cur.merge(labels, on="request_id", how="inner")
    if joined.empty:
        return {"error": "No logged request_id matched the labels file"}

    report = {}
    for version, group in joined.groupby("model_version"):
        with open(MODELS_DIR / version / "metadata.json") as f:
            baseline = json.load(f)["test_metrics"]["accuracy"]
        live = (group["prediction"] == group["actual"]).mean()
        report[version] = {"labelled_rows": len(group),
                           "baseline_accuracy": baseline,
                           "live_accuracy": round(live, 4),
                           "drop": round(baseline - live, 4),
                           "status": "DECAY" if baseline - live > ACCURACY_DROP_LIMIT else "OK"}
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, help="CSV with request_id,actual")
    args = parser.parse_args()

    ref = pd.read_csv(REFERENCE)
    cur = pd.read_csv(LOGS)
    if len(cur) < MIN_ROWS:
        print(f"Only {len(cur)} predictions logged; need at least {MIN_ROWS} to judge drift.")

    report = {
        "live_rows": len(cur),
        "data_drift": check_data_drift(ref, cur),
        "prediction_drift": check_prediction_drift(ref, cur),
    }
    if args.labels:
        report["accuracy_decay"] = check_accuracy_decay(cur, args.labels)

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nLive predictions: {len(cur)}")
    print(f"{'Feature':<10} {'PSI':>7}  Status")
    for col, r in report["data_drift"].items():
        print(f"{col:<10} {r['psi']:>7.3f}  {r['status']}")
    p = report["prediction_drift"]
    print(f"\nPredicted survival rate: {p['live_predicted_survival_rate']} "
          f"(training: {p['train_survival_rate']})")
    for version, r in report.get("accuracy_decay", {}).items():
        if isinstance(r, dict):
            print(f"Accuracy {version}: live {r['live_accuracy']} vs baseline "
                  f"{r['baseline_accuracy']} -> {r['status']}")
    print(f"\nReport saved to {REPORT}")


if __name__ == "__main__":
    main()