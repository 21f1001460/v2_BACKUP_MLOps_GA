"""inference_mlflow.py — Week 5: inference via MLflow Model Registry."""
import os, argparse
import pandas as pd
import mlflow.sklearn

REPO_DIR   = os.path.dirname(os.path.abspath(__file__))
MLFLOW_URI = f"sqlite:///{os.path.join(REPO_DIR, "mlflow.db")}"
MODEL_NAME = "iris_decision_tree"
FEATURES   = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

def run(eval_path=None, model_version="latest"):
    mlflow.set_tracking_uri(MLFLOW_URI)
    model_uri = f"models:/{MODEL_NAME}/{model_version}"
    print(f"Loading: {model_uri}")
    model = mlflow.sklearn.load_model(model_uri)
    if eval_path:
        df    = pd.read_csv(eval_path)
        preds = model.predict(df[FEATURES])
        df["predicted_species"] = preds
        print(df[["predicted_species"] + FEATURES].to_string())
    else:
        print(f"Model loaded. Classes: {model.classes_}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--eval",    default=None)
    p.add_argument("--version", default="latest")
    args = p.parse_args()
    run(args.eval, args.version)