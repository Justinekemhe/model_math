#!/usr/bin/env python3
"""
Minimal FastAPI service to serve the trained model for inference.

Start the service:
    uvicorn serve:app --host 0.0.0.0 --port 8000

Send a prediction request (JSON):
    POST /predict
    {
        "instances": [
            {"gender": "F", "school_type": "public", "study_hours": 2.5}
        ]
    }

The service loads artifacts/model.joblib (a full preprocessing+model pipeline).
"""
import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

ARTIFACT_PATH = os.path.join("artifacts", "model.joblib")
if not os.path.exists(ARTIFACT_PATH):
    raise RuntimeError(f"Model artifact not found at {ARTIFACT_PATH}. Train your model first.")

pipeline = joblib.load(ARTIFACT_PATH)
app = FastAPI(title="Math Performance Predictor", version="1.0")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(payload: dict):
    if "instances" not in payload:
        raise HTTPException(status_code=400, detail="Payload must include 'instances' as a list of records")
    df = pd.DataFrame(payload["instances"])
    try:
        preds = pipeline.predict(df)
        # Include probabilities for classification if available
        proba = None
        try:
            proba = pipeline.predict_proba(df)
            if hasattr(proba, "tolist"):
                proba = proba.tolist()
        except Exception:
            pass
        return {"predictions": preds.tolist(), "probabilities": proba}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
