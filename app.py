"""app.py — IRIS inference API served via FastAPI."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI(title="IRIS Inference API", version="1.0")

# Load model at startup
MODEL_PATH = os.getenv("MODEL_PATH", "model/model.joblib")
try:
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}")
    print(f"Classes: {model.classes_}")
except Exception as e:
    print(f"WARNING: Could not load model: {e}")
    model = None

class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class PredictionResponse(BaseModel):
    predicted_species: str
    probabilities: dict

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict", response_model=PredictionResponse)
def predict(features: IrisFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    X = np.array([[features.sepal_length, features.sepal_width,
                   features.petal_length, features.petal_width]])
    prediction = model.predict(X)[0]
    proba      = model.predict_proba(X)[0]
    probs      = {cls: round(float(p), 4)
                  for cls, p in zip(model.classes_, proba)}
    return PredictionResponse(
        predicted_species=prediction,
        probabilities=probs
    )

@app.get("/")
def root():
    return {"message": "IRIS Inference API",
            "docs": "/docs",
            "predict": "/predict"}