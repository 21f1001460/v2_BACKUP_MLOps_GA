"""fetch_model.py — Fetches best model from MLflow registry for Docker build."""
import mlflow
import mlflow.sklearn
import joblib
import os

MLFLOW_URI  = os.getenv("MLFLOW_URI", f"sqlite:///mlflow.db")
MODEL_NAME  = "iris_decision_tree"
OUTPUT_PATH = "model/model.joblib"

mlflow.set_tracking_uri(MLFLOW_URI)
os.makedirs("model", exist_ok=True)

# Load best version (latest)
model_uri = f"models:/{MODEL_NAME}/latest"
print(f"Fetching model from: {model_uri}")
model = mlflow.sklearn.load_model(model_uri)
joblib.dump(model, OUTPUT_PATH)
print(f"Model saved to {OUTPUT_PATH} ✅")
print(f"Classes: {model.classes_}")