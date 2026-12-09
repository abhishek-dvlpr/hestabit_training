"""Send sample passengers to the running API, to fill prediction_logs.csv.

Run from src/ while the API is running:
    python monitoring/simulate_traffic.py --n 200
    python monitoring/simulate_traffic.py --n 200 --drift     # older, richer passengers
"""
import argparse
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
FIELDS = ["Pclass", "Name", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "Has_Cabin"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--drift", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    rows = pd.read_csv(SRC / "data" / "processed" / "final.csv").sample(args.n, random_state=0)
    if args.drift:
        # Jaan-boojh kar data badlo: zyada umar, zyada kiraya, zyada 1st class
        rows["Age"] = (rows["Age"] + 20).clip(upper=100)
        rows["Fare"] = (rows["Fare"] * 3).clip(upper=600)
        rows["Pclass"] = np.where(rng.random(len(rows)) < 0.6, 1, rows["Pclass"])

    labels = []
    with httpx.Client(timeout=10) as client:
        for _, row in rows.iterrows():
            payload = {k: (v.item() if hasattr(v, "item") else v) for k, v in row[FIELDS].items()}
            r = client.post(args.url, json=payload)
            r.raise_for_status()
            labels.append({"request_id": r.json()["request_id"], "actual": int(row["Survived"])})

    out = SRC / "monitoring" / "labels.csv"
    pd.DataFrame(labels).to_csv(out, mode="a", header=not out.exists(), index=False)
    print(f"Sent {len(rows)} requests. True outcomes saved to {out}")


if __name__ == "__main__":
    main()