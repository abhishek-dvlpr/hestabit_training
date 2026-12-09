# DEPLOYMENT-NOTES

## Model served

- Version v1: tuned Logistic Regression (Day 4), test accuracy 0.832, F1 0.766
- Files: src/models/v1/ (model, encoder, scaler, feature list, metadata)

## API

| Endpoint | Method | Purpose |
| --- | --- | --- |
| /health | GET | Server status and loaded model version |
| /model-info | GET | Metadata of the loaded version |
| /predict | POST | Survival prediction for one passenger |

Run: `cd src && uvicorn deployment.api:app --reload`, then open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## Production features

- **Input validation**: Pydantic schema (src/deployment/schemas.py); invalid input returns 422
- **Request ID**: every response carries request_id and an X-Request-ID header; a caller's own ID is reused
- **Prediction logging**: one row per prediction in prediction_logs.csv (time, request ID, version, inputs, output, latency)
- **Versioned model loading**: MODEL_VERSION in .env selects models/<version>/; new versions via deployment/register_model.py

## Monitoring

- drift_checker.py compares logged inputs with final.csv using PSI (OK < 0.1, WARNING 0.1-0.25, DRIFT >= 0.25)
- Also checks predicted survival rate and, when labels exist, accuracy against the version's test accuracy (alert if more than 5 points lower)
- Test run: normal traffic all OK; deliberately shifted traffic flagged Age and Fare as DRIFT, Pclass as WARNING

## Releasing a new model

1. Retrain and tune
2. python deployment/register_model.py v2
3. Set MODEL_VERSION=v2 in .env and restart; compare v1 vs v2 in the log

## Known limitations

- No authentication yet; add an API key before making it public