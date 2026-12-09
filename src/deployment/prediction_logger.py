import csv
import threading
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ["timestamp", "request_id", "model_version", "Pclass", "Name", "Sex", "Age",
          "SibSp", "Parch", "Fare", "Embarked", "Has_Cabin",
          "prediction", "probability", "latency_ms"]


class PredictionLogger:
    """Har prediction ki ek line CSV mein: input, output, version, request id."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.lock = threading.Lock()          # do requests ek saath likhein to file na bigde
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with open(self.path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    def log(self, request_id, model_version, passenger, prediction, probability, latency_ms):
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "request_id": request_id,
            "model_version": model_version,
            **passenger,
            "prediction": prediction,
            "probability": probability,
            "latency_ms": round(latency_ms, 2),
        }
        with self.lock:
            with open(self.path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writerow(row)