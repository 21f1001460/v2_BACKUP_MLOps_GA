from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib, numpy as np, os

app = FastAPI(title="IRIS Inference API", version="1.0")
MODEL_PATH = os.getenv("MODEL_PATH", "model/model.joblib")
try:
    model = joblib.load(MODEL_PATH)
    print(f"Model loaded: {model.classes_}")
except Exception as e:
    print(f"WARNING: {e}")
    model = None

class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}

@app.post("/predict")
def predict(features: IrisFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        X    = np.array([[features.sepal_length, features.sepal_width,
                          features.petal_length, features.petal_width]])
        pred = model.predict(X)[0]
        try:
            proba = model.predict_proba(X)[0]
            probs = {cls: round(float(p), 4)
                     for cls, p in zip(model.classes_, proba)}
        except Exception:
            probs = {cls: 1.0 if cls == pred else 0.0
                     for cls in model.classes_}
        return {"predicted_species": pred, "probabilities": probs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def root():
    return {"message": "IRIS Inference API", "docs": "/docs"}
