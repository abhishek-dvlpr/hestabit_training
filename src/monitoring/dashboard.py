"""Basic monitoring dashboard.  Run from src/:  streamlit run monitoring/dashboard.py"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

SRC = Path(__file__).resolve().parents[1]
LOGS = SRC / "prediction_logs.csv"
REPORT = SRC / "monitoring" / "drift_report.json"

st.title("Titanic API: monitoring")

if not LOGS.exists():
    st.warning("No predictions logged yet.")
    st.stop()

logs = pd.read_csv(LOGS, parse_dates=["timestamp"])

c1, c2, c3 = st.columns(3)
c1.metric("Predictions", len(logs))
c2.metric("Predicted survival rate", f"{logs['prediction'].mean():.0%}")
c3.metric("Median latency", f"{logs['latency_ms'].median():.1f} ms")

st.subheader("Predictions per hour")
st.line_chart(logs.set_index("timestamp").resample("h")["request_id"].count())

st.subheader("Survival probability distribution")
st.bar_chart(pd.cut(logs["probability"], bins=10).value_counts().sort_index()
             .rename(lambda b: f"{b.left:.1f}-{b.right:.1f}"))

st.subheader("Drift report")
if REPORT.exists():
    report = json.loads(REPORT.read_text())
    st.dataframe(pd.DataFrame(report["data_drift"]).T)
else:
    st.info("Run monitoring/drift_checker.py to create the drift report.")

st.subheader("Latest predictions")
st.dataframe(logs.tail(20).iloc[::-1])