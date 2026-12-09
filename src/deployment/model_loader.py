import json
from pathlib import Path

import joblib
import pandas as pd

# Day 2 ka feature code dobara use: training aur API mein ek hi recipe
from features.build_features import CATEGORICAL_COLS, SCALE_COLS, create_features

SRC = Path(__file__).resolve().parents[1]
MODELS_DIR = SRC / "models"


class ModelBundle:
    """Ek version ki saari files: model, encoder, scaler, feature list, metadata."""

    def __init__(self, version: str):
        folder = MODELS_DIR / version
        if not folder.exists():
            raise FileNotFoundError(
                f"Model version '{version}' not found in {MODELS_DIR}. "
                f"Run: python deployment/register_model.py {version}")
        self.version = version
        self.model = joblib.load(folder / "model.pkl")
        self.encoder = joblib.load(folder / "encoder.pkl")
        self.scaler = joblib.load(folder / "scaler.pkl")
        with open(folder / "feature_list.json") as f:
            self.features = json.load(f)
        with open(folder / "metadata.json") as f:
            self.metadata = json.load(f)

    def prepare(self, passenger: dict) -> pd.DataFrame:
        df = pd.DataFrame([passenger])                       # 1 passenger -> 1 row
        df = create_features(df)    
                                 # Day 2 features
        encoded = pd.DataFrame(                              # saved encoder: transform only
            self.encoder.transform(df[CATEGORICAL_COLS]),
            columns=self.encoder.get_feature_names_out(CATEGORICAL_COLS),
            index=df.index,
        ).astype(int)
        
        df = pd.concat([df.drop(columns=CATEGORICAL_COLS), encoded], axis=1)
        df[SCALE_COLS] = self.scaler.transform(df[SCALE_COLS])  # saved scaler: transform only
        
        return df[self.features]                             # selected columns, same order

    def predict(self, passenger: dict) -> tuple[int, float]:
        probability = float(self.model.predict_proba(self.prepare(passenger))[0, 1])
        return int(probability >= 0.5), round(probability, 4)