import pytest
import pandas as pd
import joblib
import os

REPO_ROOT  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV  = os.path.join(REPO_ROOT, "data", "train.csv")
EVAL_CSV   = os.path.join(REPO_ROOT, "data", "eval.csv")
MODEL_PATH = os.path.join(REPO_ROOT, "model", "model.joblib")

@pytest.fixture(scope="session")
def train_df():
    return pd.read_csv(TRAIN_CSV)

@pytest.fixture(scope="session")
def eval_df():
    return pd.read_csv(EVAL_CSV)

@pytest.fixture(scope="session")
def model():
    return joblib.load(MODEL_PATH)