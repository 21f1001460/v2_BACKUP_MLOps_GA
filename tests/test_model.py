"""test_model.py — Model evaluation tests for the IRIS pipeline."""
import pytest
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, classification_report
)

FEATURE_COLS  = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_COL    = "species"
VALID_SPECIES = {"setosa", "versicolor", "virginica"}

# Thresholds — retrained model scores 1.0; set at 0.85 for safe headroom
MIN_ACCURACY  = 0.85
MIN_PRECISION = 0.85
MIN_RECALL    = 0.85


class TestModelLoading:

    def test_model_loads(self, model):
        assert model is not None, "Model failed to load"

    def test_model_has_predict(self, model):
        assert hasattr(model, "predict"), "Model has no predict method"

    def test_model_has_three_classes(self, model):
        assert hasattr(model, "classes_"), "Model has no classes_ attribute"
        assert len(model.classes_) == 3, "Expected 3 classes, got " + str(len(model.classes_))


class TestModelPredictions:

    def test_prediction_count_matches_input(self, model, eval_df):
        preds = model.predict(eval_df[FEATURE_COLS])
        assert len(preds) == len(eval_df), "Prediction count does not match input rows"

    def test_predictions_are_valid_species(self, model, eval_df):
        preds   = model.predict(eval_df[FEATURE_COLS])
        invalid = set(preds) - VALID_SPECIES
        assert set(preds).issubset(VALID_SPECIES), "Unknown predictions: " + str(invalid)

    def test_model_not_degenerate(self, model, eval_df):
        preds = model.predict(eval_df[FEATURE_COLS])
        assert len(set(preds)) > 1, "Model predicts only one class for all inputs"


class TestModelMetrics:

    def test_accuracy_above_threshold(self, model, eval_df):
        preds = model.predict(eval_df[FEATURE_COLS])
        acc   = accuracy_score(eval_df[TARGET_COL], preds)
        assert acc >= MIN_ACCURACY, "Accuracy " + str(round(acc, 4)) + " below threshold " + str(MIN_ACCURACY)

    def test_precision_above_threshold(self, model, eval_df):
        preds = model.predict(eval_df[FEATURE_COLS])
        prec  = precision_score(eval_df[TARGET_COL], preds, average="weighted", zero_division=0)
        assert prec >= MIN_PRECISION, "Precision " + str(round(prec, 4)) + " below threshold " + str(MIN_PRECISION)

    def test_recall_above_threshold(self, model, eval_df):
        preds  = model.predict(eval_df[FEATURE_COLS])
        recall = recall_score(eval_df[TARGET_COL], preds, average="weighted", zero_division=0)
        assert recall >= MIN_RECALL, "Recall " + str(round(recall, 4)) + " below threshold " + str(MIN_RECALL)

    def test_full_classification_report(self, model, eval_df):
        preds  = model.predict(eval_df[FEATURE_COLS])
        report = classification_report(eval_df[TARGET_COL], preds)
        print(report)
        assert True