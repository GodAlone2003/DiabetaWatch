"""
Minimal FastAPI backend for DiabetaWatch.

Serves the trained diabetes and hypertension risk models behind a single
/predict endpoint, and logs every prediction to a CSV file, matching the
"CSV data logging (FastAPI backend)" deliverable in the progress report.

Run:
    uvicorn src.api:app --reload
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from risk_utils import risk_result

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
LOG_PATH = ROOT / "data" / "predictions_log.csv"

app = FastAPI(title="DiabetaWatch ML Backend")

# The React dashboard talks to this API from the browser (Web Bluetooth
# gateway pattern described in the report), so CORS is wide open for the
# prototype. Lock this down to the deployed dashboard origin before
# shipping beyond localhost.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_model(name: str):
    model_path = MODEL_DIR / f"{name}_model.joblib"
    features_path = MODEL_DIR / f"{name}_features.json"
    if not model_path.exists() or not features_path.exists():
        raise RuntimeError(
            f"Missing trained model for '{name}'. Run "
            f"src/train_{name}.py (or train_hypertension.py) first."
        )
    model = joblib.load(model_path)
    with open(features_path) as f:
        features = json.load(f)
    return model, features


_diabetes_model, _diabetes_features = _load_model("diabetes")
_hypertension_model, _hypertension_features = _load_model("hypertension")


class DiabetesReading(BaseModel):
    pregnancies: float
    glucose: float
    blood_pressure: float
    skin_thickness: float
    insulin: float
    bmi: float
    diabetes_pedigree: float
    age: float


class HypertensionReading(BaseModel):
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float


def _log_prediction(condition: str, payload: dict, result: dict) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["timestamp", "condition", "input", "probability", "risk_level"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(),
            condition,
            json.dumps(payload),
            result["probability"],
            result["risk_level"],
        ])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict/{condition}")
def predict(condition: Literal["diabetes", "hypertension"], reading: dict):
    if condition == "diabetes":
        model, features = _diabetes_model, _diabetes_features
        validated = DiabetesReading(**reading).model_dump()
    else:
        model, features = _hypertension_model, _hypertension_features
        validated = HypertensionReading(**reading).model_dump()

    try:
        row = pd.DataFrame([[validated[f] for f in features]], columns=features)
    except KeyError as e:
        raise HTTPException(status_code=422, detail=f"Missing field: {e}")

    probability = model.predict_proba(row)[0, 1]
    result = risk_result(probability)
    _log_prediction(condition, validated, result)
    return result
