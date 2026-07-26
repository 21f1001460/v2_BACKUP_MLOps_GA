"""fetch_model.py — fetches best model from MLflow registry at Docker build time."""
import mlflow.sklearn, joblib, os

MLFLOW_URI = os.getenv("MLFLOW_URI", "sqlite:///mlflow.db")
MODEL_NAME = "iris_decision_tree"

mlflow.set_tracking_uri(MLFLOW_URI)
os.makedirs("model", exist_ok=True)

model_uri = f"models:/{MODEL_NAME}/latest"
print(f"Fetching: {model_uri}")
model = mlflow.sklearn.load_model(model_uri)
joblib.dump(model, "model/model.joblib")
print(f"Saved to model/model.joblib — classes: {model.classes_}")