# Week 6 MLOps Assignment — Continuous Deployment: Docker + GKE + GitHub Actions

Completes the MLOps lifecycle by packaging the IRIS inference API into a Docker container, pushing it to Google Artifact Registry, and deploying it to Google Kubernetes Engine — all triggered automatically by GitHub Actions on every push to `week_6`.

---

## Why Continuous Deployment?

Weeks 1–5 built a pipeline that trains, tests, and tracks models. But nothing automatically moved a validated model into a running, accessible API. CD closes this gap. Every push to `week_6` triggers a workflow that builds a Docker image, pushes it to Artifact Registry, and rolls it out to GKE — with zero manual steps.

---

## Task 1 — Pod vs Container

| Dimension | Docker Container | Kubernetes Pod |
|---|---|---|
| Unit | Single isolated process | One or more containers sharing network + storage |
| IP address | One per container | One shared IP across all containers in the Pod |
| Scheduling | Manual | Kubernetes scheduler places Pods on nodes |
| Lifecycle | Manual start/stop | Kubernetes manages restarts, health checks |
| Scaling | Manual | Horizontal Pod Autoscaler |

**Why Pods?** Kubernetes uses Pods because co-located containers (e.g. an API + a sidecar logging agent) need to share the same network namespace and storage volumes. The Pod is the atomic unit of scheduling, scaling, and lifecycle management in Kubernetes. A container alone cannot express these co-location requirements.

---

## Repository Structure (Week 6 additions)

```
.
├── Week6_MLOps_Assignment.ipynb     # Main notebook
├── app.py                           # FastAPI inference API
├── Dockerfile                       # Docker image definition
├── Dockerfile.mlflow                # Task 6 variant — bundles MLflow model
├── .dockerignore                    # Excludes DVC, MLflow, notebooks from image
├── requirements-api.txt             # API-only dependencies
├── fetch_model.py                   # Task 6 — fetches best MLflow model at build time
├── deploy/
│   ├── deployment.yaml              # Kubernetes Deployment (2 replicas)
│   └── service.yaml                 # Kubernetes LoadBalancer Service
├── .github/workflows/
│   ├── ci.yaml                      # Week 4/5 CI workflow (unchanged)
│   └── cd.yaml                      # Week 6 CD workflow (build → push → deploy)
└── README.md
```

---

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | API info and links |
| `/health` | GET | Liveness probe — returns `{"status": "ok"}` |
| `/predict` | POST | Accepts JSON features, returns predicted species |
| `/docs` | GET | Auto-generated Swagger UI |

### Sample request

```bash
curl -X POST http://<EXTERNAL_IP>/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

### Sample response

```json
{
  "predicted_species": "setosa",
  "probabilities": {
    "setosa": 1.0,
    "versicolor": 0.0,
    "virginica": 0.0
  }
}
```

---

## Tasks

### Task 2 — Dockerfile

The Dockerfile uses `python:3.10-slim` as the base image and:
1. Installs system dependencies (`gcc`)
2. Copies and installs `requirements-api.txt` (layer-cached for fast rebuilds)
3. Copies `app.py` and `model/model.joblib`
4. Exposes port 8000
5. Runs `uvicorn app:app --host 0.0.0.0 --port 8000`

### Task 3 — GCP Service Account

**Service account:** `iris-cd-sa`  
**Roles required:**
- `roles/artifactregistry.writer` — push Docker images
- `roles/container.developer` — deploy to GKE

**GitHub Secrets required:**

| Secret | Value |
|---|---|
| `GCP_SA_KEY_CD` | Full JSON key of `iris-cd-sa` |
| `GCP_PROJECT_ID` | GCP project ID |
| `GKE_CLUSTER` | `iris-cluster` |
| `GKE_REGION` | `us-central1` |

### Task 4 — Build & Push via GitHub Actions

The `cd.yaml` workflow:
1. Authenticates via `google-github-actions/auth@v2`
2. Configures Docker for Artifact Registry
3. Pulls model from DVC (`dvc pull model/`)
4. Builds image tagged with `github.sha` for traceability
5. Pushes both `:<sha>` and `:latest` tags to Artifact Registry

### Task 5 — Deploy to GKE

1. Gets GKE credentials via `google-github-actions/get-gke-credentials@v2`
2. Updates the image tag in `deployment.yaml` to the current SHA
3. Applies `deployment.yaml` (2 replicas) and `service.yaml` (LoadBalancer)
4. Waits for rollout to complete (`kubectl rollout status`)
5. Polls for external IP and runs a smoke test against `/predict`

### Task 6 (Optional) — Bundle MLflow Model

`Dockerfile.mlflow` adds a build step that runs `fetch_model.py`, which:
- Connects to the local `mlflow.db` SQLite database
- Loads the latest registered `iris_decision_tree` model
- Saves it as `model/model.joblib` inside the image

The deployed container needs no runtime MLflow connection.

---

## Manual Steps

### 1. Create GKE cluster and Artifact Registry

```bash
# Artifact Registry
gcloud artifacts repositories create iris-mlops \
  --repository-format=docker \
  --location=us-central1 \
  --project=<PROJECT_ID>

# GKE Autopilot cluster
gcloud container clusters create-auto iris-cluster \
  --region=us-central1 \
  --project=<PROJECT_ID>
```

### 2. Create service account

```bash
gcloud iam service-accounts create iris-cd-sa \
  --display-name="IRIS CD Service Account" \
  --project=<PROJECT_ID>

gcloud projects add-iam-policy-binding <PROJECT_ID> \
  --member="serviceAccount:iris-cd-sa@<PROJECT_ID>.iam.gserviceaccount.com" \
  --role="roles/artifactregistry.writer"

gcloud projects add-iam-policy-binding <PROJECT_ID> \
  --member="serviceAccount:iris-cd-sa@<PROJECT_ID>.iam.gserviceaccount.com" \
  --role="roles/container.developer"

gcloud iam service-accounts keys create /tmp/iris_cd_sa_key.json \
  --iam-account=iris-cd-sa@<PROJECT_ID>.iam.gserviceaccount.com
```

### 3. Add GitHub Secrets

Go to **Repo → Settings → Secrets and variables → Actions** and add the four secrets listed above.

### 4. Push to trigger CD

```bash
git checkout week_6
git push origin week_6
```

### 5. Get the external IP

```bash
kubectl get service iris-api-service
```

Wait until `EXTERNAL-IP` shows an IP address (takes 2–3 minutes after deployment).

### 6. Test the live API

```bash
curl http://<EXTERNAL_IP>/health
curl -X POST http://<EXTERNAL_IP>/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

---

## Branch

`week_6`
