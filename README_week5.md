# Week 5 MLOps Assignment — MLflow Experiment Tracking & Model Registry

Integrates **MLflow** into the IRIS pipeline to bring structured experiment tracking, hyperparameter comparison, and a central model registry — replacing ad-hoc model artifact management with a proper ML lifecycle tool.

---

## Why MLflow?

Weeks 1–4 gave us reproducibility (DVC), validation (CI), and feature serving (Feast). But when tuning hyperparameters or trying a new algorithm, there was no structured way to compare experiments or track which parameters produced which metrics. MLflow fills this gap with:

- **Experiment Tracking**: log parameters, metrics, and artifacts for every run
- **Tracking UI**: compare experiments visually side-by-side
- **Model Registry**: version and manage trained models centrally
- **Registry-based Inference**: downstream pipelines load models by name, not by file path

---

## Repository Structure (Week 5 additions)

```
.
├── Week5_MLOps_Assignment.ipynb     # Main notebook (Tasks 1–6)
├── inference_mlflow.py              # Updated inference script — loads from MLflow registry
├── mlruns/                          # Local MLflow tracking store (auto-created)
│   └── <experiment_id>/
│       └── <run_id>/
│           ├── params/              # Logged hyperparameters
│           ├── metrics/             # Logged evaluation metrics
│           └── artifacts/model/     # Logged model artifacts
├── requirements.txt                 # Updated — includes mlflow
├── .github/workflows/ci.yaml        # Updated — fetches model from MLflow, not DVC
├── data/
│   ├── train.csv.dvc                # DVC still tracks data ✅
│   └── eval.csv.dvc                 # DVC still tracks data ✅
└── README.md
```

**What changed from Week 4:**
- `model/model.joblib.dvc` — removed (model no longer tracked by DVC)
- `mlruns/` — new (MLflow tracking store)
- `inference_mlflow.py` — new (replaces `inference.py`)
- `requirements.txt` — added `mlflow`
- `.github/workflows/ci.yaml` — model fetched from MLflow registry

---

## Tasks

### Task 1 — Hyperparameter Tuning

The training loop iterates over a grid of two hyperparameters:

| Hyperparameter | Values tried |
|---|---|
| `max_depth` | 2, 3, 5 |
| `min_samples_split` | 2, 5 |

This produces **6 training runs** with different configurations.

### Task 2 — Log Experiments with MLflow

Each run logs:

```python
mlflow.log_params({'max_depth': 3, 'min_samples_split': 2, 'random_state': 42})
mlflow.log_metrics({'accuracy': 1.0, 'precision': 1.0, 'recall': 1.0, 'f1_score': 1.0})
mlflow.set_tags({'algorithm': 'DecisionTreeClassifier', 'train_rows': '160'})
mlflow.sklearn.log_model(model, 'model', registered_model_name='iris_decision_tree')
```

The `registered_model_name` parameter automatically registers each run's model in the MLflow Model Registry.

### Task 3 — Compare Experiments in the MLflow UI

Launch the UI from the notebook (Cell 8), then:

1. Select all runs in the experiment
2. Click **Compare** to see metrics side-by-side
3. Use the **Chart** tab for visual comparison of accuracy / F1 across runs

Access URL (Vertex AI Workbench):
```
https://<INSTANCE-ID>-dot-us-central1.notebooks.googleusercontent.com/proxy/5000/
```

### Task 4 — Remove Model from DVC

```bash
dvc remove model/model.joblib.dvc
dvc remove model/metrics.txt.dvc
```

After this, DVC only tracks `data/train.csv` and `data/eval.csv`. All model versioning goes through MLflow.

### Task 5 — Fetch Models from MLflow for Evaluation

```python
# Load latest registered model
mlflow.set_tracking_uri(f'file://{MLRUNS_DIR}')
model = mlflow.sklearn.load_model('models:/iris_decision_tree/latest')

# Or load best by metric
client = MlflowClient()
best_run = client.search_runs(experiment_ids=[...], order_by=['metrics.f1_score DESC'])[0]
model = mlflow.sklearn.load_model(f'runs:/{best_run.info.run_id}/model')
```

### Task 6 (Optional) — MLflow in CI

The updated `ci.yaml` replaces the DVC model pull with an MLflow fetch:

```yaml
- name: DVC pull (data only)
  run: dvc pull data/

- name: Fetch model from MLflow Registry
  run: |
    python -c "
    import mlflow.sklearn, joblib, os
    mlflow.set_tracking_uri('file://' + os.path.join(os.getcwd(), 'mlruns'))
    model = mlflow.sklearn.load_model('models:/iris_decision_tree/latest')
    joblib.dump(model, 'model/model.joblib')
    "
```

---

## Setup & Run

### Install

```bash
pip install mlflow scikit-learn pandas numpy joblib dvc[gs] pytest
```

### Run the notebook

Open `Week5_MLOps_Assignment.ipynb` in Vertex AI Workbench and run all cells in order.

### Launch MLflow UI manually

```bash
cd ~/mlops_assignment
mlflow ui --backend-store-uri file://$(pwd)/mlruns --host 0.0.0.0 --port 5000
```

### Run inference from registry

```bash
python inference_mlflow.py --eval data/eval.csv --version latest
```

---

## MLflow Concepts Reference

| Concept | What it is |
|---|---|
| **Experiment** | A named group of runs (here: `iris_classification`) |
| **Run** | One training execution with logged params, metrics, and artifacts |
| **Artifact** | Any file logged to a run — model, plots, CSVs |
| **Model Registry** | Central catalogue of registered model versions |
| **Model Version** | A specific registered snapshot — auto-incremented |
| **Champion tag** | Custom tag marking the best-performing version |

---

## Branch

`week_5`
