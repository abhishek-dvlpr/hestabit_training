# hestabit_training module









## Run the API (Day 5)

cd src
pip install -r requirements.txt
cp .env.example .env
python deployment/register_model.py v1     # once
uvicorn deployment.api:app --reload        # http://127.0.0.1:8000/docs

## Monitoring
python monitoring/drift_checker.py
streamlit run monitoring/dashboard.py       # optional

## Docker
docker build -f deployment/Dockerfile -t titanic-api .
docker run -p 8000:8000 titanic-api
