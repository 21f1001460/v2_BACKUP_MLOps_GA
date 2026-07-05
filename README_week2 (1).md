# Week 2 MLOps Assignment — DVC Integration for IRIS Pipeline

Extends the Week 1 IRIS pipeline with **Data Version Control (DVC)**, giving every data file and trained model a full version history backed by Google Cloud Storage — without bloating the Git repository.

---

## Why DVC?

The Week 1 pipeline organised artifacts by execution timestamp. That tells you *when* a model was trained, but not *which data* produced it or how to go back to it. DVC solves this by storing lightweight `.dvc` pointer files in Git while the actual data and models live in GCS. The result: one `dvc checkout` restores any historical dataset and its matching model instantly.

---

## Learning Objectives

- Understand how DVC extends Git to handle large files, datasets, and ML models
- Configure a cloud-based remote storage backend (GCS) for DVC
- Practice versioning data and models across multiple training iterations
- Navigate between data versions using `dvc checkout`

---

## Repository Structure

```
.
├── Week2_MLOps_Assignment.ipynb   # Main notebook (Tasks 1–5)
├── train.py                       # Standalone DVC-aware training script
├── inference.py                   # Standalone DVC-aware inference script
├── data/
│   ├── train.csv.dvc              # DVC pointer — actual file lives in GCS
│   └── eval.csv.dvc               # DVC pointer — actual file lives in GCS
├── model/
│   ├── model.joblib.dvc           # DVC pointer — actual file lives in GCS
│   └── metrics.txt.dvc            # DVC pointer — actual file lives in GCS
├── .dvc/
│   └── config                     # DVC remote configuration
├── .dvcignore
├── .gitignore
└── README.md
```

GCS DVC store layout:

```
gs://bucket_dsai_1/
└── dvc-store/
    └── <hash[0:2]>/<hash[2:]>     # Content-addressed storage (managed by DVC)
```

---

## Tasks

### Task 1 — Initialise DVC

```bash
dvc init
git add .dvc .dvcignore
git commit -m "chore: initialise DVC"
```

DVC creates `.dvc/` and `.dvcignore`. Both are committed to Git.

### Task 2 — Configure GCS as DVC Remote

```bash
dvc remote add -d gcs_remote gs://bucket_dsai_1/dvc-store
git add .dvc/config
git commit -m "chore: add GCS DVC remote"
```

The Vertex AI Workbench service account is used for authentication — no separate credential file is needed.

### Task 3 — Version Data & Models Across 3 Iterations

The IRIS dataset is augmented with Gaussian-noised samples to simulate data growth:

| Iteration | Dataset Size | Strategy           |
|-----------|--------------|--------------------|
| 1         | 150 rows     | Base IRIS          |
| 2         | 180 rows     | +30 augmented rows |
| 3         | 200 rows     | +50 augmented rows |

Each iteration follows the same flow:

```bash
# After writing train.csv / eval.csv and training the model:
dvc add data/train.csv data/eval.csv
dvc add model/model.joblib model/metrics.txt
git add data/*.dvc model/*.dvc
git commit -m "data: iteration N ..."
dvc push
```

### Task 4 — Switch Between Data/Model Versions

```bash
# Go back to iteration 1
git checkout <iter1-commit> -- data/train.csv.dvc data/eval.csv.dvc \
                                model/model.joblib.dvc model/metrics.txt.dvc
dvc checkout

# Go back to iteration 2
git checkout <iter2-commit> -- data/train.csv.dvc ...
dvc checkout

# Return to latest (iteration 3)
git checkout <iter3-commit> -- data/train.csv.dvc ...
dvc checkout
```

After each checkout, `data/train.csv` and `model/metrics.txt` reflect the state at that commit, confirming correct version switching.

### Task 5 — Push All Relevant Files

```bash
dvc push          # push all data + model versions to GCS
git push origin week_2   # push .dvc pointers, config, scripts, README
```

A reviewer can reproduce the full pipeline from scratch with:

```bash
git clone <repo> && cd <repo>
git checkout week_2
dvc pull          # restores data/train.csv, data/eval.csv, model/model.joblib
python inference.py
```

---

## Setup & Usage

### Prerequisites

- GCP project with billing enabled, Vertex AI Workbench instance
- Python 3.8+, Git

### Install dependencies

```bash
pip install dvc 'dvc-gs>=2.22.0' scikit-learn pandas joblib google-cloud-aiplatform fsspec gcsfs
```

### Train standalone

```bash
python train.py --train data/train.csv --eval data/eval.csv --model_dir model --iteration 1
```

### Run inference standalone

```bash
python inference.py --model model/model.joblib --eval data/eval.csv
```

---

## Key DVC Commands Reference

| Command | Purpose |
|---|---|
| `dvc init` | Initialise DVC in a Git repo |
| `dvc remote add -d <name> <url>` | Add a default remote |
| `dvc add <file>` | Track a file with DVC (creates `.dvc` pointer) |
| `dvc push` | Upload tracked files to the remote |
| `dvc pull` | Download tracked files from the remote |
| `dvc checkout` | Restore local files to match the current `.dvc` pointers |
| `dvc status` | Show which tracked files differ from the remote |

---

## Branch

`week_2`
