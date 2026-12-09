"""Copy the current model + preprocessing files into models/<version>/ with metadata.

Run from src/:  python deployment/register_model.py v1
"""
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
MODELS_DIR = SRC / "models"
FEATURES_JSON = SRC / "data" / "processed" / "features" / "selected_features.json"
RESULTS_JSON = SRC / "tuning" / "results.json"


def register(version: str):
    target = MODELS_DIR / version
    if target.exists():
        sys.exit(f"{target} already exists. Pick a new version name, e.g. v2.")
    target.mkdir(parents=True)

    # Ek version = model + wahi encoder/scaler/features jinke saath wo train hua tha
    shutil.copy(MODELS_DIR / "tuned_model.pkl", target / "model.pkl")
    shutil.copy(MODELS_DIR / "encoder.pkl", target / "encoder.pkl")
    shutil.copy(MODELS_DIR / "scaler.pkl", target / "scaler.pkl")
    shutil.copy(FEATURES_JSON, target / "feature_list.json")

    with open(RESULTS_JSON) as f:
        results = json.load(f)
    metadata = {
        "version": version,
        "model_type": results["best_model"],
        "registered_at": datetime.now().isoformat(timespec="seconds"),
        "test_metrics": results["test"],
    }
    with open(target / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Registered {version} in {target}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python deployment/register_model.py v1")
    register(sys.argv[1])