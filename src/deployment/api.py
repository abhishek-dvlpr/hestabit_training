import logging
import os
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request

from deployment.model_loader import ModelBundle
from deployment.prediction_logger import PredictionLogger
from deployment.schemas import Passenger, PredictionResponse

SRC = Path(__file__).resolve().parents[1]
load_dotenv(SRC / ".env")                       # .env se settings (agar file hai)

MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")
PREDICTION_LOG = Path(os.getenv("PREDICTION_LOG", SRC / "prediction_logs.csv"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

logging.basicConfig(level=LOG_LEVEL,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("titanic-api")

# Server start par ek baar: chuna hua version load karo
bundle = ModelBundle(MODEL_VERSION)
prediction_logger = PredictionLogger(PREDICTION_LOG)
log.info(f"Loaded model version {bundle.version} ({bundle.metadata['model_type']})")

app = FastAPI(title="Titanic Survival API", version="1.0.0",
              description="Predicts whether a Titanic passenger survived.")


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    # Har request ko ek unique ID: client bheje to wahi, warna nayi
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id   # client ko wapas bhi bhejo
    return response


@app.get("/health")
def health():
    return {"status": "ok", "model_version": bundle.version,
            "model_type": bundle.metadata["model_type"]}


@app.get("/model-info")
def model_info():
    return bundle.metadata


@app.post("/predict", response_model=PredictionResponse)
def predict(passenger: Passenger, request: Request):
    request_id = request.state.request_id
    start = time.perf_counter()
    data = passenger.model_dump()
    try:
        prediction, probability = bundle.predict(data)
    except Exception:
        log.exception(f"[{request_id}] prediction failed")
        raise HTTPException(status_code=500,
                            detail=f"Prediction failed (request_id={request_id})")
    latency_ms = (time.perf_counter() - start) * 1000

    prediction_logger.log(request_id, bundle.version, data, prediction, probability, latency_ms)
    log.info(f"[{request_id}] survived={prediction} p={probability} ({latency_ms:.1f} ms)")

    return PredictionResponse(request_id=request_id, model_version=bundle.version,
                              survived=prediction, survival_probability=probability)