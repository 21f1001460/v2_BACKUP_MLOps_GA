"""test_data.py — Data validation tests for the IRIS pipeline."""
import pandas as pd
import pytest

FEATURE_COLS  = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_COL    = "species"
VALID_SPECIES = {"setosa", "versicolor", "virginica"}


class TestTrainDataSchema:

    def test_required_columns_present(self, train_df):
        expected = set(FEATURE_COLS + [TARGET_COL])
        missing  = expected - set(train_df.columns)
        assert expected.issubset(set(train_df.columns)), "Missing columns: " + str(missing)

    def test_no_missing_values_in_features(self, train_df):
        nulls = train_df[FEATURE_COLS].isnull().sum()
        assert nulls.sum() == 0, "Null values found in feature columns"

    def test_no_missing_target(self, train_df):
        assert train_df[TARGET_COL].isnull().sum() == 0, "Null values in target column"

    def test_feature_dtypes_numeric(self, train_df):
        for col in FEATURE_COLS:
            assert pd.api.types.is_numeric_dtype(train_df[col]), col + " is not numeric"

    def test_target_valid_labels(self, train_df):
        actual  = set(train_df[TARGET_COL].unique())
        invalid = actual - VALID_SPECIES
        assert actual.issubset(VALID_SPECIES), "Invalid species: " + str(invalid)

    def test_minimum_row_count(self, train_df):
        assert len(train_df) >= 80, "Training set too small: " + str(len(train_df)) + " rows"

    def test_sepal_length_range(self, train_df):
        # Observed: min=4.3, max=7.9 — bounds set with margin
        assert train_df["sepal_length"].between(3.5, 9.0).all(), "sepal_length out of range"

    def test_sepal_width_range(self, train_df):
        # Observed: min=2.0, max=4.4 — bounds set with margin
        assert train_df["sepal_width"].between(1.5, 5.5).all(), "sepal_width out of range"

    def test_petal_length_range(self, train_df):
        # Observed: min=0.891 (augmented rows go below 1.0), max=6.9
        assert train_df["petal_length"].between(0.5, 8.0).all(), "petal_length out of range"

    def test_petal_width_range(self, train_df):
        # Observed: min=0.1, max=2.5 — bounds set with margin
        assert train_df["petal_width"].between(0.0, 3.5).all(), "petal_width out of range"


class TestEvalDataSchema:

    def test_required_columns_present(self, eval_df):
        expected = set(FEATURE_COLS + [TARGET_COL])
        missing  = expected - set(eval_df.columns)
        assert expected.issubset(set(eval_df.columns)), "Missing columns: " + str(missing)

    def test_no_missing_values_in_features(self, eval_df):
        nulls = eval_df[FEATURE_COLS].isnull().sum()
        assert nulls.sum() == 0, "Null values found in eval feature columns"

    def test_minimum_row_count(self, eval_df):
        assert len(eval_df) >= 20, "Eval set too small: " + str(len(eval_df)) + " rows"

    def test_target_valid_labels(self, eval_df):
        actual  = set(eval_df[TARGET_COL].unique())
        invalid = actual - VALID_SPECIES
        assert actual.issubset(VALID_SPECIES), "Invalid species: " + str(invalid)