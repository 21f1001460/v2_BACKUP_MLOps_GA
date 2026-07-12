# Week 4 MLOps Assignment — CI with GitHub Actions, DVC & CML

Adds **Continuous Integration** to the IRIS pipeline built in Weeks 1–3. Every push and pull request automatically pulls versioned data and models via DVC, runs a pytest suite, and posts a CML report as a PR comment.

---

## Why CI?

Weeks 1–3 built a reproducible, version-controlled ML pipeline. But nothing verified whether a code change broke the pipeline. CI closes this gap — every push is tested before it reaches `main`.

---

## Repository Structure (Week 4 additions)

```
.
├── .github/
│   └── workflows/
│       └── ci.yaml                  # GitHub Actions workflow (Tasks 3, 4, 5)
├── tests/
│   ├── __init__.py
│   ├── conftest.py                  # Shared pytest fixtures (paths, dataframes, model)
│   ├── test_data.py                 # Data validation tests (Task 1)
│   └── test_model.py                # Model evaluation tests (Task 2)
├── requirements.txt                 # CI dependency list
├── Week4_MLOps_Assignment.ipynb     # Main notebook
└── README.md
```

---

## Tasks

### Task 1 — Data Validation Tests (`tests/test_data.py`)

| Test | What it checks |
|---|---|
| `test_required_columns_present` | All 4 feature columns + species exist |
| `test_no_missing_values_in_features` | Zero nulls in feature columns |
| `test_no_missing_target` | Zero nulls in species column |
| `test_feature_dtypes_numeric` | All features are numeric dtype |
| `test_target_valid_labels` | Species only contains setosa/versicolor/virginica |
| `test_minimum_row_count` | Train ≥ 80 rows, Eval ≥ 20 rows |
| `test_sepal_length_range` | Values between 4.0–8.0 cm |
| `test_sepal_width_range` | Values between 2.0–5.0 cm |
| `test_petal_length_range` | Values between 1.0–7.0 cm |
| `test_petal_width_range` | Values between 0.1–3.0 cm |

### Task 2 — Model Evaluation Tests (`tests/test_model.py`)

| Test | Threshold |
|---|---|
| `test_model_loads` | Model loads without error |
| `test_model_has_predict` | `predict` method exists |
| `test_model_has_classes` | 3 class labels present |
| `test_prediction_count_matches_input` | len(preds) == len(eval_df) |
| `test_predictions_are_valid_species` | All predictions are known species |
| `test_model_not_degenerate` | Model predicts > 1 unique class |
| `test_accuracy_above_threshold` | Accuracy ≥ **0.80** |
| `test_precision_above_threshold` | Weighted precision ≥ **0.75** |
| `test_recall_above_threshold` | Weighted recall ≥ **0.75** |
| `test_full_classification_report` | Prints report to CI logs |

### Task 3 — GitHub Actions with DVC

The workflow in `.github/workflows/ci.yaml`:

1. Checks out the repository
2. Sets up Python 3.10
3. Installs `requirements.txt`
4. Sets up CML (`iterative/setup-cml@v2`)
5. Authenticates to GCS using `GCP_SA_KEY` secret
6. Runs `dvc pull` to fetch `data/train.csv`, `data/eval.csv`, `model/model.joblib`
7. Runs `pytest tests/ -v`
8. Generates `metrics.txt` with accuracy, precision, recall
9. Posts a CML comment on the PR

### Task 4 — CI on Every Push & PR

```yaml
on:
  push:
    branches: ["**"]      # every branch
  pull_request:
    branches: ["**"]      # every PR target
```

No branch restrictions — CI runs for every developer on every branch.

### Task 5 — CML Report

The CML step posts a markdown comment to the PR containing:
- Full pytest output (pass/fail per test)
- Model accuracy, precision, recall
- Full per-class classification report

### Task 6 — Merge to Main via PR

1. Push `week_4` branch to GitHub
2. Create a PR: `week_4` → `main`
3. CI runs automatically — wait for the green check
4. Review the CML comment on the PR
5. Merge

---

## Setup — GitHub Secret

The CI workflow needs a GCP service account key to authenticate `dvc pull`.

**One-time setup:**

1. On GCP: go to **IAM → Service Accounts → Keys → Add Key → JSON**. The service account needs **Storage Object Admin** on `bucket_dsai_1`.

2. On GitHub: go to **Repo → Settings → Secrets and variables → Actions → New repository secret**
   - Name: `GCP_SA_KEY`
   - Value: paste the entire JSON key file contents

---

## Run Tests Locally

```bash
cd ~/mlops_assignment
dvc pull                          # restore data and model
python -m pytest tests/ -v        # run all tests
```

---

## CI Workflow Summary

```
git push / PR opened
        ↓
GitHub Actions triggered
        ↓
actions/checkout@v4
        ↓
pip install -r requirements.txt
        ↓
iterative/setup-cml@v2
        ↓
GCP auth (GCP_SA_KEY secret)
        ↓
dvc pull  →  data/train.csv, data/eval.csv, model/model.joblib
        ↓
pytest tests/  →  14 tests
        ↓
Generate metrics.txt
        ↓
cml comment create report.md  →  PR comment posted
```

---

## Branch

`week_4`
