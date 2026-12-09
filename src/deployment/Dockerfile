# Build from the src/ folder:
#   docker build -f deployment/Dockerfile -t titanic-api .
FROM python:3.11-slim

WORKDIR /app

# Libraries first, so this slow step is cached when only code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only what the API needs
COPY features/ ./features/
COPY deployment/ ./deployment/
COPY models/ ./models/
RUN mkdir -p logs

ENV MODEL_VERSION=v1 \
    PREDICTION_LOG=/app/logs/prediction_logs.csv

EXPOSE 8000
CMD ["uvicorn", "deployment.api:app", "--host", "0.0.0.0", "--port", "8000"]