import os
import sys
import time
import sqlite3
from pathlib import Path
from contextlib import asynccontextmanager
import pandas as pd
import mlflow.xgboost
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.append(str(Path(__file__).resolve().parent))
from features import extract_url_features

default_uri = Path("mlruns").resolve().as_uri()
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", default_uri)
mlflow.set_tracking_uri(TRACKING_URI)

DB_PATH = "data/predictions.db"
model = None

def init_db():
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS prediction_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            url TEXT,
            prediction INTEGER,
            probability REAL,
            latency_ms REAL,
            url_length INTEGER,
            hostname_length INTEGER,
            path_length INTEGER,
            dot_count INTEGER,
            hyphen_count INTEGER,
            at_count INTEGER,
            question_count INTEGER,
            equal_count INTEGER,
            slash_count INTEGER,
            digit_count INTEGER,
            digit_ratio REAL,
            has_ip INTEGER,
            has_https INTEGER,
            entropy REAL,
            suspicious_words INTEGER
        )
    ''')
    conn.commit()
    conn.close()

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    init_db()
    model = mlflow.xgboost.load_model("models:/phishing-url-detector@production")
    yield

app = FastAPI(title="Phishing URL Detector API", version="2.0", lifespan=lifespan)

class URLRequest(BaseModel):
    url: str

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
def predict(req: URLRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")

    start = time.perf_counter()
    feats = extract_url_features(req.url)
    df_feats = pd.DataFrame([feats])

    pred = int(model.predict(df_feats)[0])
    proba = float(model.predict_proba(df_feats)[0][1])
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    conn = sqlite3.connect(DB_PATH)
    cols = ", ".join(["url", "prediction", "probability", "latency_ms"] + list(feats.keys()))
    placeholders = ", ".join(["?"] * (4 + len(feats)))
    values = [req.url, pred, proba, latency_ms] + list(feats.values())
    conn.execute(f"INSERT INTO prediction_logs ({cols}) VALUES ({placeholders})", values)
    conn.commit()
    conn.close()

    return {
        "url": req.url,
        "is_phishing": bool(pred),
        "phishing_probability": round(proba, 4),
        "latency_ms": latency_ms,
    }
