<div align="center">

# Rain Tomorrow Prediction — Australia

### End-to-End Machine Learning | ML Zoomcamp 2026 — Capstone 2

[![Python](https://img.shields.io/badge/Python-3.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)](https://xgboost.readthedocs.io/)
[![ONNX](https://img.shields.io/badge/Inference-ONNX_Runtime-purple)](https://onnxruntime.ai/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker)](https://www.docker.com/)
[![Kubernetes](https://img.shields.io/badge/Orchestration-Kubernetes-326CE5?logo=kubernetes)](https://kubernetes.io/)
[![AWS](https://img.shields.io/badge/Cloud-AWS-232F3E?logo=amazonaws&logoColor=white)](https://aws.amazon.com/)
[![ECS](https://img.shields.io/badge/Deployment-ECS_Express-FF9900?logo=amazonecs&logoColor=white)](https://aws.amazon.com/ecs/)

**A complete machine learning workflow for predicting whether it will rain tomorrow using Australian weather observations.**

</div>

---

## Table of Contents

<details open>
<summary><strong>Browse the project documentation</strong></summary>

1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Dataset](#3-dataset)
4. [Exploratory Data Analysis](#4-exploratory-data-analysis)
5. [Temporal Data Preparation](#5-temporal-data-preparation)
6. [Feature Engineering](#6-feature-engineering)
7. [Preprocessing](#7-preprocessing)
8. [Model Development](#8-model-development)
9. [Model Evaluation](#9-model-evaluation)
10. [Model Export and ONNX](#10-model-export-and-onnx)
11. [Prediction Pipeline](#11-prediction-pipeline)
12. [FastAPI Service](#12-fastapi-service)
13. [Docker Deployment](#13-docker-deployment)
14. [Kubernetes Deployment](#14-kubernetes-deployment)
15. [Horizontal Pod Autoscaling](#15-horizontal-pod-autoscaling)
16. [Load Testing](#16-load-testing)
17. [AWS Deployment](#17-aws-deployment)
18. [Challenges and Solutions](#18-challenges-and-solutions)
19. [Reproducing the Project](#19-reproducing-the-project)
20. [Repository Structure](#20-repository-structure)
21. [Limitations and Future Work](#21-limitations-and-future-work)
22. [Technology Stack](#22-technology-stack)
23. [References](#23-references)
24. [ML Zoomcamp Capstone Alignment](#24-ml-zoomcamp-capstone-alignment)

</details>

---

# 1. Project Overview

Rain Tomorrow Prediction is an end-to-end machine learning project developed as **ML Zoomcamp 2026 — Capstone 2**.

The objective is to predict whether it will rain the following day (`RainTomorrow`) using historical weather observations collected from Australian weather stations.

This project covers the complete machine learning engineering workflow:

- Exploratory data analysis and data quality assessment.
- Chronological data splitting and temporal leakage prevention.
- Location-aware lag feature engineering.
- Missing-value handling and categorical preprocessing.
- Model comparison, hyperparameter tuning, and threshold selection.
- Evaluation on an unseen chronological Test partition.
- Model serialization and ONNX conversion.
- Batch prediction through a command-line interface.
- REST API development using FastAPI.
- Containerization using Docker.
- Deployment and service discovery using Kubernetes.
- Automatic scaling using Horizontal Pod Autoscaler (HPA) in a local Kubernetes cluster.
- Container publishing to Amazon Elastic Container Registry (ECR).
- Cloud deployment using Amazon ECS Express Mode with a public HTTPS endpoint.
- AWS service monitoring, CPU target-tracking configuration, and cloud load testing.

## Project Goals

| Goal | Implementation |
|---|---|
| Understand the weather data | EDA and statistical analysis |
| Avoid temporal leakage | Chronological splitting and date-boundary purging |
| Build predictive models | Scikit-learn and XGBoost |
| Evaluate generalization | Independent chronological Test set |
| Optimize inference | ONNX Runtime |
| Expose predictions | FastAPI |
| Package the service | Docker |
| Orchestrate containers | Kubernetes with kind |
| Scale locally with workload | Kubernetes Horizontal Pod Autoscaler |
| Publish a container image | Amazon ECR |
| Deploy a public cloud API | Amazon ECS Express Mode |
| Observe the cloud service | Amazon CloudWatch |

---

# 2. Architecture

The project follows a complete lifecycle, from historical weather observations to a deployed prediction service.

```mermaid
flowchart TD
    A[WeatherAUS Dataset] --> B[Data Validation and EDA]
    B --> C[Temporal Feature Engineering]
    C --> D[Chronological Splitting]
    D --> E[Preprocessing Pipeline]
    E --> F[Model Training and Comparison]
    F --> G[Final XGBoost Model]
    G --> H[Evaluation on Test]
    H --> I[Model Export]
    I --> J[ONNX and Preprocessing Artifacts]
    J --> K[FastAPI Service]
    K --> L[Docker Image]
    L --> M[Kubernetes Deployment]
    M --> N[Service and Replicas]
    N --> O[Horizontal Pod Autoscaler]
    O --> P[Local Load Testing]
```

## AWS Deployment Architecture

```mermaid
flowchart LR
    A[Docker Image] --> B[Amazon ECR]
    B --> C[Amazon ECS Express Mode]
    C --> D[Application Load Balancer]
    D --> E[Public HTTPS FastAPI]
    C --> F[CloudWatch Logs and Metrics]
    F --> G[Application Auto Scaling]
```

The project uses kind for the Kubernetes exercises and AWS ECS Express Mode for the cloud-hosted API. These are separate deployments of the same containerized application.

## Inference Flow

```mermaid
flowchart TD
    A[Client Request] --> B[FastAPI Endpoint]
    B --> C[Pydantic Input Validation]
    C --> D[Feature Preparation]
    D --> E[Fitted Preprocessor]
    E --> F[ONNX Runtime]
    F --> G[Rain Probability]
    G --> H[Decision Threshold]
    H --> I[JSON Prediction Response]
```

**Input contract:** the API accepts 20 engineered weather fields. These fields include measurements from the current day and selected measurements from the previous day. The API does not reconstruct previous-day measurements from a single raw WeatherAUS row.

---

# 3. Dataset

The project uses the Australian weather dataset commonly known as **WeatherAUS** or the **Rattle Weather Dataset**.

| Property | Description |
|---|---|
| Dataset | Rain in Australia / WeatherAUS |
| Original observations | 145,460 |
| Original columns | 23 |
| Weather stations | 49 |
| Target | `RainTomorrow` |
| Task | Binary classification |
| Positive class | `Yes` |
| Negative class | `No` |

## Dataset Sources

- [Kaggle — Rain in Australia](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)
- [WeatherAUS CSV mirror](https://rattle.togaware.com/weatherAUS.csv)

The raw dataset is not included in this repository. Download it separately and place it at:

```text
data/raw/weatherAUS.csv
```

The raw dataset and derived local CSV files are excluded from Git to keep the repository focused on source code, model artifacts, notebooks, and documentation.

## Target Definition

`RainTomorrow` indicates whether rainfall was recorded on the following day. Rows with missing target labels are not treated as negative examples; they are excluded from supervised training and evaluation.

---

# 4. Exploratory Data Analysis

EDA was performed before model development to understand the structure, quality, and statistical characteristics of the dataset.

## Main Investigations

- Dataset dimensions, data types, and feature meanings.
- Missing-value distribution across features and locations.
- Target class distribution and imbalance.
- Weather station coverage and observation frequency.
- Rainfall distribution by month and season.
- Temporal patterns and changes in rainfall rates.
- Numerical feature distributions.
- Categorical feature frequencies.
- Relationships between weather measurements and the target.

## Notebooks and Figures

| Path | Purpose |
|---|---|
| `notebooks/02_target_analysis.ipynb` | Target distribution and rainfall analysis |
| `notebooks/03_temporal_split.ipynb` | Chronological split and temporal analysis |
| `reports/figures/rain_rate_by_month.png` | Monthly rainfall rate |
| `reports/figures/rain_rate_by_season.png` | Seasonal rainfall rate |

The notebooks and selected figures provide the exploratory evidence used to guide data preparation and model development.

---

# 5. Temporal Data Preparation

A central challenge in this project is the temporal nature of the prediction task. A random split could mix observations from nearby dates across training and evaluation partitions, producing an unrealistic evaluation setup.

The project therefore uses chronological splitting.

## Chronological Partitions

| Partition | Records | Date range |
|---|---:|---|
| Train | 93,029 | 2007-11-01 to 2014-08-28 |
| Validation | 24,311 | 2014-08-30 to 2016-01-25 |
| Test | 24,759 | 2016-01-27 to 2017-06-25 |

The Test partition represents the latest chronological period and is kept separate from model selection and threshold tuning.

## Boundary Purging

Two dates were purged from supervised training and evaluation:

```text
2014-08-29
2016-01-26
```

These dates were excluded to reduce overlap between adjacent target horizons at split boundaries. Historical observations can still provide context for legitimate lag construction, but purged dates are not used as supervised samples in the corresponding partitions.

## Why Chronological Splitting?

The intended use case is to learn from historical weather and make predictions for later observations. A time-ordered evaluation is therefore more representative than a random split for this forecasting-style classification problem.

---

# 6. Feature Engineering

Feature engineering follows a prediction-time constraint. The prediction decision is made using information available at 9 AM on day D, combined with selected measurements from day D-1.

## Current-Day Features

| Feature | Description |
|---|---|
| `MinTemp` | Minimum temperature |
| `Rainfall` | Rainfall measurement |
| `Evaporation` | Evaporation measurement |
| `Humidity9am` | Relative humidity at 9 AM |
| `Pressure9am` | Atmospheric pressure at 9 AM |
| `Cloud9am` | Cloud observation at 9 AM |
| `WindSpeed9am` | Wind speed at 9 AM |
| `Temp9am` | Temperature at 9 AM |

## Previous-Day Features

| Feature | Description |
|---|---|
| `MaxTemp_D_minus_1` | Previous-day maximum temperature |
| `Sunshine_D_minus_1` | Previous-day sunshine duration |
| `WindGustSpeed_D_minus_1` | Previous-day maximum wind gust speed |
| `Temp3pm_D_minus_1` | Previous-day 3 PM temperature |
| `Humidity3pm_D_minus_1` | Previous-day 3 PM humidity |
| `Pressure3pm_D_minus_1` | Previous-day 3 PM atmospheric pressure |
| `Cloud3pm_D_minus_1` | Previous-day 3 PM cloud observation |
| `WindSpeed3pm_D_minus_1` | Previous-day 3 PM wind speed |

## Categorical Features

- `Location`
- `WindDir9am`
- `WindGustDir_D_minus_1`
- `WindDir3pm_D_minus_1`

## Location-Aware Lag Construction

Previous-day measurements are calculated independently for each weather station. A lag is accepted only when the previous observation belongs to the immediately preceding calendar day. If that condition is not met, the lagged values are treated as missing.

This prevents an observation from several days earlier from being incorrectly treated as yesterday's weather.

## Special Handling of Cloud Code 9

Cloud code `9` represents an obscured-sky observation rather than an ordinary cloud amount on the 0–8 scale.

The feature engineering process:

1. Preserves the obscured-sky information using a separate indicator.
2. Replaces the original cloud measurement with a missing value.
3. Lets the fitted preprocessing pipeline handle the missing observation.

This avoids treating code 9 as a normal cloud amount.

---

# 7. Preprocessing

The preprocessing pipeline is fitted on Train only. The same fitted transformations are applied to Validation, Test, and inference data.

## Numerical Processing

- Missing-value imputation.
- Missingness indicators where configured by the pipeline.
- Numerical transformations defined by the fitted preprocessor.

## Categorical Processing

- Missing-value imputation.
- One-hot encoding.
- Handling of unknown categories during transformation.

## Leakage Prevention

Preprocessing parameters are learned from the Train partition only. Validation and Test are transformed using the already-fitted pipeline; they are not used to estimate imputation or encoding parameters.

The API accepts 20 engineered request fields. Feature preparation and fitted preprocessing transform those inputs into the model input representation used for inference.

---

# 8. Model Development

Several classification algorithms were evaluated using the same chronological partitions:

- Logistic Regression.
- Balanced Logistic Regression.
- Decision Tree.
- Random Forest.
- XGBoost.

Model selection and threshold selection were performed on Validation. The Test partition was held out for final evaluation.

## Validation Comparison

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.26 | 0.4560 | 0.6179 | 0.5247 | 0.8110 | 0.5234 |
| Balanced Logistic Regression | 0.54 | 0.4581 | 0.6220 | 0.5276 | 0.8114 | 0.5217 |
| Decision Tree | 0.52 | 0.4212 | 0.6244 | 0.5031 | 0.7801 | 0.4848 |
| Random Forest | 0.50 | 0.4502 | 0.6351 | 0.5269 | 0.8015 | 0.5296 |
| XGBoost | 0.23 | 0.4676 | 0.6863 | 0.5562 | 0.8285 | 0.5812 |

XGBoost achieved the strongest Validation F1 and PR-AUC among the evaluated candidates.

## Final XGBoost Configuration

| Parameter | Value |
|---|---:|
| `n_estimators` maximum | 1000 |
| Best iteration | 599 |
| `max_depth` | 6 |
| `learning_rate` | 0.05 |
| `min_child_weight` | 3 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `reg_lambda` | 1.0 |
| `reg_alpha` | 0 |
| Decision threshold | 0.23 |

Early stopping was used during training. The selected model uses the first 600 boosting rounds.

## Threshold Selection

The final decision threshold is 0.23 rather than the default 0.50. The threshold was selected using Validation and prioritizes detecting rainy days. Threshold selection was not performed on Test.

---

# 9. Model Evaluation

The Test partition was kept independent from model comparison and threshold tuning.

## Final Test Metrics

| Metric | Test result |
|---|---:|
| Accuracy | 75.45% |
| Precision | 47.74% |
| Recall | 74.88% |
| F1 score | 58.30% |
| Specificity | 75.62% |
| ROC-AUC | 0.8321 |
| Average Precision (PR-AUC) | 0.6251 |
| Brier score | 0.1272 |

## Confusion Matrix

| Actual / Predicted | No Rain | Rain |
|---|---:|---:|
| No Rain | 14,430 | 4,653 |
| Rain | 1,426 | 4,250 |

## Interpreting the Results

The selected threshold improves the detection of rainy days. The resulting Recall is 74.88%, while Precision is 47.74%. This is a deliberate trade-off: the model identifies a larger proportion of actual rainy days while producing some false positive predictions.

A classifier that always predicts `No Rain` achieves approximately 77.08% accuracy on this Test partition. The selected model has lower overall accuracy than that simple majority-class baseline, but it identifies many actual rainy days that the baseline would miss. Accuracy alone is therefore insufficient to assess this project; Recall, Precision, F1, ROC-AUC, Average Precision, and the confusion matrix provide a more informative view.

The reported Test Brier score is 0.1272. Probability quality should be interpreted alongside the classification metrics and the selected decision threshold.

---

# 10. Model Export and ONNX

The trained model is saved in multiple formats for training, evaluation, and inference use cases.

| Artifact | Purpose |
|---|---|
| `models/model.bin` | Serialized model bundle used by the application |
| `models/model.ubj` | Native XGBoost model |
| `models/model.onnx` | ONNX representation used for inference |
| `models/preprocessor.joblib` | Fitted preprocessing pipeline |
| `models/metadata.json` | Model configuration and metadata |

## Export Process

```bash
python export_onnx.py
```

The ONNX model is executed using ONNX Runtime. The API loads the fitted preprocessing artifacts and ONNX model, prepares the transformed feature matrix, and runs inference through the ONNX session.

## Sparse Input and Missing-Value Semantics

Sparse preprocessing output must preserve the intended missing-value representation when converted to dense input for XGBoost ONNX inference. Replacing absent sparse entries with zero can change predictions because XGBoost may handle zero and missing values differently.

The inference code uses a sparse-to-dense conversion that preserves missing values as NaN.

## Prediction Equivalence

ONNX predictions were compared with predictions from the original XGBoost model. The project verification reported matching probabilities and threshold-based classes within numerical tolerance on the evaluated data.

---

# 11. Prediction Pipeline

The repository includes a prediction script:

```text
predict.py
```

The pipeline prepares the engineered input features, applies the fitted preprocessing pipeline, runs model inference, and produces a probability and threshold-based class.

Inspect the supported command-line arguments before running it:

```bash
python predict.py --help
```

The prediction pipeline expects the engineered feature set described in [Feature Engineering](#6-feature-engineering). A raw WeatherAUS row is not sufficient by itself because previous-day measurements must already have been constructed.

---

# 12. FastAPI Service

The trained model is exposed through a REST API built with FastAPI. The service uses ONNX Runtime for inference.

## Available Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Check service health and model metadata |
| POST | `/predict` | Generate a rain probability and class |
| GET | `/docs` | Interactive Swagger documentation |

## Run Locally

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## Health Check

```bash
curl -i http://127.0.0.1:8000/health
```

Observed response:

```json
{
  "status": "healthy",
  "model": "XGBoost",
  "backend": "ONNX Runtime",
  "decision_threshold": 0.23
}
```

The local health check returned HTTP 200 OK.

## Prediction Request

The API accepts 20 engineered weather features: current-day measurements, selected previous-day measurements, and categorical station/wind-direction fields.

Example request body:

```json
{
  "MinTemp": 12.3,
  "Rainfall": 0.0,
  "Evaporation": 4.0,
  "Humidity9am": 75.0,
  "Pressure9am": 1015.0,
  "Cloud9am": 6.0,
  "WindSpeed9am": 13.0,
  "Temp9am": 17.5,
  "MaxTemp_D_minus_1": 25.0,
  "Sunshine_D_minus_1": 7.5,
  "WindGustSpeed_D_minus_1": 35.0,
  "Temp3pm_D_minus_1": 23.0,
  "Humidity3pm_D_minus_1": 50.0,
  "Pressure3pm_D_minus_1": 1012.0,
  "Cloud3pm_D_minus_1": 5.0,
  "WindSpeed3pm_D_minus_1": 20.0,
  "Location": "Adelaide",
  "WindDir9am": "NE",
  "WindGustDir_D_minus_1": "NNW",
  "WindDir3pm_D_minus_1": "W"
}
```

This is an illustrative request payload. The values are not claimed to be an original observation from the Test set.

Send a request using a JSON file on the local machine:

```bash
curl -i -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @path/to/sample_request.json
```

## Response Schema

```json
{
  "rain_probability": 0.42,
  "predicted_rain": "Yes",
  "decision_threshold": 0.23,
  "model": "XGBoost",
  "backend": "ONNX Runtime"
}
```

The probability above illustrates the response structure; it is not a guaranteed output for the example payload.

## Verified Prediction

A real prepared sample from the project's local prediction check was submitted to the API. The observed response was:

```json
{
  "rain_probability": 0.07393962144851685,
  "predicted_rain": "No",
  "decision_threshold": 0.23,
  "model": "XGBoost",
  "backend": "ONNX Runtime"
}
```

The request returned HTTP 200 OK. The observed prediction matched the local API inference result.

## Call the API from Python

The project includes `predict_api.py`, a small client example that reads the prepared sample request and calls the public ECS endpoint.

```bash
python predict_api.py
```

To call a local API instead, override the endpoint:

```bash
RAIN_TOMORROW_API_URL="http://127.0.0.1:8000/predict" python predict_api.py
```

The client uses HTTPX, which is already included in the project dependencies. It reads the 20 engineered fields from `examples/sample_request.json`; it does not perform raw-weather feature engineering.

## Input Contract and Scope

The endpoint validates the engineered request schema. It does not accept a raw WeatherAUS CSV record and does not fetch or construct previous-day measurements. A production ingestion component would need to retrieve the relevant weather history, build the D and D-1 features, validate them, and then call this API.

---

# 13. Docker Deployment

The FastAPI application is packaged in a Docker image. The image contains the Python runtime, required dependencies, API code, feature preparation code, the serialized bundle, the fitted preprocessor, and the ONNX model.

## Build the Image

```bash
docker build -t rain-tomorrow-australia:api .
```

## Run the Container

The following command maps host port 8001 to container port 8000:

```bash
docker run -d \
  --name rain-tomorrow-api \
  -p 8001:8000 \
  rain-tomorrow-australia:api
```

## Verify the Container

```bash
curl -i http://127.0.0.1:8001/health
```

## Send a Prediction

```bash
curl -i -X POST http://127.0.0.1:8001/predict \
  -H "Content-Type: application/json" \
  --data-binary @path/to/sample_request.json
```

## Inspect the Running Container

```bash
docker ps
docker logs rain-tomorrow-api
```

## Observed Docker Verification

| Check | Result |
|---|---|
| Container startup | Successful |
| `/health` | HTTP 200 |
| `/predict` | HTTP 200 |
| Prediction consistency with local API | Verified |

The container returned the same prediction probability as the local FastAPI service for the tested request.

---

# 14. Kubernetes Deployment

The API was deployed locally to Kubernetes using [kind](https://kind.sigs.k8s.io/).

## Cluster Information

| Component | Value |
|---|---|
| Cluster | `mlzoomcamp-2026` |
| Context | `kind-mlzoomcamp-2026` |
| Node | `mlzoomcamp-2026-control-plane` |
| Kubernetes version | `v1.37.0` |
| Container runtime | containerd |

## Load the Local Docker Image into kind

Docker images on the host are not automatically available inside the kind node. The image was loaded into the cluster with:

```bash
kind load docker-image rain-tomorrow-australia:api \
  --name mlzoomcamp-2026
```

The Deployment uses `imagePullPolicy: Never` so Kubernetes uses the already-loaded local image rather than attempting to pull it from a registry.

## Kubernetes Manifests

```text
k8s/
├── deployment.yaml
├── service.yaml
├── hpa.yaml
└── load-generator.yaml
```

### Deployment

The Deployment maintains two initial replicas of the FastAPI service. It defines:

- Container port 8000.
- CPU and memory requests and limits.
- Startup probe.
- Readiness probe.
- Liveness probe.
- Graceful termination period.

Apply the Deployment:

```bash
kubectl apply -f k8s/deployment.yaml
```

### Service

A ClusterIP Service provides a stable internal endpoint and distributes requests across Ready Pods.

```bash
kubectl apply -f k8s/service.yaml
```

### Verify the Deployment

```bash
kubectl get deployments
kubectl get pods -l app=rain-tomorrow-api -o wide
kubectl get services
kubectl rollout status deployment/rain-tomorrow-api
```

## Verified Deployment State

The application reached the following state:

```text
Deployment: 2/2 Ready
Pod 1:      1/1 Running
Pod 2:      1/1 Running
Service:    ClusterIP
Endpoints:  Two Ready Pod addresses
```

## Access the Service Locally

Start port forwarding:

```bash
kubectl port-forward service/rain-tomorrow-service 8002:8000
```

In another terminal, check health:

```bash
curl -i http://127.0.0.1:8002/health
```

Send a prediction:

```bash
curl -i -X POST http://127.0.0.1:8002/predict \
  -H "Content-Type: application/json" \
  --data-binary @path/to/sample_request.json
```

Both `/health` and `/predict` were tested successfully through the Kubernetes Service and returned HTTP 200 OK.

---

# 15. Horizontal Pod Autoscaling

The project uses the Kubernetes Horizontal Pod Autoscaler to adjust the number of API replicas based on CPU utilization.

## HPA Configuration

| Parameter | Value |
|---|---:|
| Minimum replicas | 2 |
| Maximum replicas | 4 |
| CPU utilization target | 50% |
| Target Deployment | `rain-tomorrow-api` |

The cluster's Metrics Server and `metrics.k8s.io` API were verified to be healthy before configuring HPA. CPU requests were configured on the API containers so CPU utilization could be calculated relative to the requested CPU.

Apply the HPA:

```bash
kubectl apply -f k8s/hpa.yaml
```

Monitor autoscaling:

```bash
kubectl get hpa rain-tomorrow-api-hpa --watch
```

Inspect detailed conditions and events:

```bash
kubectl describe hpa rain-tomorrow-api-hpa
```

## Verified Scaling Behavior

```mermaid
flowchart LR
    A[2 Replicas] --> B[High CPU Load]
    B --> C[4 Replicas]
    C --> D[Load Ends]
    D --> E[CPU Falls]
    E --> F[2 Replicas]
```

**Scale up event:**

```text
SuccessfulRescale
New size: 4
Reason: CPU resource utilization above target
```

**Scale down event:**

```text
SuccessfulRescale
New size: 2
Reason: All metrics below target
```

The final state was verified using both Deployment and HPA status:

```text
Deployment desired replicas: 2
Deployment ready replicas:   2
HPA current replicas:         2
HPA desired replicas:         2
```

The HPA minimum replica setting prevents the application from scaling below two replicas. A `ScalingLimited: True` condition with reason `TooFewReplicas` can occur when the calculated desired count is below the configured minimum; this is expected with `minReplicas: 2` and low CPU usage.

---

# 16. Load Testing

A custom asynchronous load-testing script was implemented using HTTPX:

```text
scripts/load_test.py
```

The test ran from inside the Kubernetes cluster and sent requests to the Kubernetes Service rather than directly targeting one Pod.

## Test Configuration

| Parameter | Value |
|---|---:|
| Duration | 60 seconds |
| Concurrent workers | 16 |
| Endpoint | `/predict` |
| HTTP method | POST |
| Payload | Prepared JSON request |

## Observed Results

<details open>
<summary><strong>Load test results</strong></summary>

| Metric | Result |
|---|---:|
| Successful requests | 827 |
| Failed requests | 0 |
| Total requests | 827 |
| Average latency | 1,150.86 ms |
| P95 latency | 2,147.66 ms |
| HTTP 200 responses | 827 |

**Observed success rate: 100%.**

</details>

## Autoscaling During the Test

The test demonstrated the following sequence:

1. The API started with two replicas.
2. CPU utilization rose above the configured 50% target.
3. HPA increased the desired replica count to four.
4. The two additional Pods started and became Ready.
5. All 827 prediction requests completed successfully.
6. After the load generator finished, CPU utilization decreased.
7. HPA scaled the Deployment back to two replicas.

The HPA events confirmed both the scale-up and scale-down operations.

## Reproducing the Load Test

Create or update the ConfigMap containing the load-test script and request payload:

```bash
kubectl create configmap rain-tomorrow-load-test \
  --from-file=load_test.py=scripts/load_test.py \
  --from-file=sample_request.json=path/to/sample_request.json \
  --dry-run=client -o yaml | kubectl apply -f -
```

Apply the load generator Pod:

```bash
kubectl apply -f k8s/load-generator.yaml
```

Read its output:

```bash
kubectl logs -f rain-tomorrow-load-generator
```

Monitor HPA and Pods in separate terminals:

```bash
kubectl get hpa rain-tomorrow-api-hpa --watch
```

```bash
kubectl get pods -l app=rain-tomorrow-api --watch
```

The `k8s/load-generator.yaml` manifest expects the ConfigMap `rain-tomorrow-load-test` and a request payload named `sample_request.json`.

## Performance Disclaimer

These measurements were collected using a local kind cluster on a development machine. They are environment-specific and should not be interpreted as production cloud performance or a universal throughput benchmark.

---

# 17. AWS Deployment

The containerized FastAPI application was published to Amazon ECR and deployed as an Amazon ECS Express Mode service in `eu-north-1`.

## Cloud Resources

| Component | Configuration / observed state |
|---|---|
| AWS Region | `eu-north-1` |
| ECR repository | `rain-tomorrow-australia` |
| Published image tag | `api-v1` |
| ECS cluster | `default` |
| ECS Express service | `rain-tomorrow-api` |
| CPU per task | 256 CPU units (0.25 vCPU) |
| Memory per task | 1,024 MiB |
| CPU architecture | `X86_64` |
| Health-check path | `/health` |
| Desired / observed tasks | 1 desired, 1 running at verification |
| ECS target-tracking range | 1–2 tasks |
| ECS target CPU utilization | 60% |

The ECS Express service provisions and connects the load balancer, target group, network security resources, and service scaling configuration. The service uses the `/health` endpoint for load-balancer health checks.

## IAM Prerequisites

The deployment used two IAM roles:

- `ecsTaskExecutionRole`: trusted by `ecs-tasks.amazonaws.com` and attached to `AmazonECSTaskExecutionRolePolicy`. ECS uses this role for tasks to pull the ECR image and write container logs.
- `ecsInfrastructureRoleForExpressServices`: trusted by `ecs.amazonaws.com` and attached to `AmazonECSInfrastructureRoleforExpressGatewayServices`. ECS Express Mode uses this role to provision supporting infrastructure.

Use credentials with the required ECR, ECS, IAM PassRole, and related resource permissions. Do not commit access keys, secret keys, session tokens, or local AWS credential files to the repository.

## Build and Push the Image to ECR

The project contains `scripts/push_to_ecr.sh`. It builds the API image for the AWS `linux/amd64` platform, tags it for the ECR repository, and pushes it using the configured AWS ECR Credential Helper.

Configure an AWS CLI profile with the required permissions, then run:

```bash
export AWS_REGION="eu-north-1"
# Optional: select the profile already configured on your machine.
# export AWS_PROFILE="your-aws-profile"

bash scripts/push_to_ecr.sh
```

The successful push used the `api-v1` tag. The resulting ECR image digest was:

```text
sha256:ba038f97a0e70529ccef3a2767a2d1345ea49bbc755b5cfed41e78c3ae3a198c
```

The account ID is intentionally not hard-coded in this documentation. To check the identity and the pushed image in your own AWS account:

```bash
aws sts get-caller-identity
aws ecr describe-images \
  --repository-name rain-tomorrow-australia \
  --image-ids imageTag=api-v1 \
  --region "$AWS_REGION"
```

## Create the ECS Express Service (First Deployment)

The following command records the initial service configuration. It assumes that the ECR image and the two IAM roles above already exist. The service name and cluster match the deployed project.

```bash
AWS_REGION="eu-north-1"
export AWS_REGION AWS_DEFAULT_REGION="$AWS_REGION" AWS_PAGER=""

# Git Bash on Windows: prevent MSYS from rewriting /health.
export MSYS_NO_PATHCONV=1

AWS_ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text --region "$AWS_REGION")"
IMAGE_URI="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/rain-tomorrow-australia:api-v1"
EXECUTION_ROLE_ARN="arn:aws:iam::${AWS_ACCOUNT_ID}:role/ecsTaskExecutionRole"
INFRASTRUCTURE_ROLE_ARN="arn:aws:iam::${AWS_ACCOUNT_ID}:role/ecsInfrastructureRoleForExpressServices"

aws ecs create-express-gateway-service \
  --service-name rain-tomorrow-api \
  --execution-role-arn "$EXECUTION_ROLE_ARN" \
  --infrastructure-role-arn "$INFRASTRUCTURE_ROLE_ARN" \
  --primary-container "{\"image\":\"${IMAGE_URI}\",\"containerPort\":8000}" \
  --health-check-path "/health" \
  --cpu 256 \
  --memory 1024 \
  --cpu-architecture X86_64 \
  --scaling-target '{"minTaskCount":1,"maxTaskCount":2,"autoScalingMetric":"AVERAGE_CPU","autoScalingTargetValue":60}' \
  --tags key=Project,value=rain-tomorrow-australia key=Environment,value=capstone \
  --monitor-resources DEPLOYMENT \
  --monitor-mode TEXT-ONLY \
  --region "$AWS_REGION" \
  --no-cli-pager
```

For later image versions, `scripts/deploy_aws.sh` updates the existing ECS Express service to a new ECR image revision. It checks that the requested ECR tag and service exist before submitting the update:

```bash
IMAGE_TAG="api-v1" bash scripts/deploy_aws.sh
```

After pushing a new tag, pass that tag to the deployment script, for example `IMAGE_TAG=api-v2`. The script uses the active AWS CLI credentials and derives the account ID from `aws sts get-caller-identity`.

## Public API Endpoints

The deployed service exposed the following HTTPS URLs during verification:

| Endpoint | URL |
|---|---|
| API base | [ECS Express API](https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws) |
| Health | [GET /health](https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws/health) |
| Interactive API docs | [Swagger UI /docs](https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws/docs) |
| Prediction | `POST https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws/predict` |

The deployed health endpoint returned HTTP 200 with the model identified as XGBoost and the inference backend identified as ONNX Runtime.

## Verify a Cloud Prediction

From the project root, submit the prepared request file:

```bash
curl -i -X POST \
  "https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws/predict" \
  -H "Content-Type: application/json" \
  --data-binary @examples/sample_request.json
```

The verified response was:

```json
{
  "rain_probability": 0.20424509048461914,
  "predicted_rain": "No",
  "decision_threshold": 0.23,
  "model": "XGBoost",
  "backend": "ONNX Runtime"
}
```

The public AWS result matched the prediction produced by the local API for the same prepared request.

## Cloud Load Test

The public `/predict` endpoint was load-tested using the project's asynchronous HTTPX load-test script.

| Metric | Observed result |
|---|---:|
| Duration | 120 seconds |
| Concurrent workers | 8 |
| Successful requests | 2,870 |
| Failed requests | 0 |
| HTTP status codes | 2,870 × HTTP 200 |
| Average latency | 327.36 ms |
| P95 latency | 585.99 ms |

These are measurements from this test run and environment, not a general production performance guarantee.

## ECS Auto Scaling: Configuration vs. Observed Result

ECS target tracking was configured with a minimum of one task, a maximum of two tasks, and a target average CPU utilization of 60%. CloudWatch high and low alarms were created as part of this configuration.

The API load test succeeded, but the observed CPU metric did not remain above the high-alarm threshold for the required evaluation periods. The high alarm did not enter the `ALARM` state, and the ECS service remained at one running task during the recorded verification. Therefore, **AWS scale-out from one task to two tasks was configured but not demonstrated by this test**.

This is separate from the local Kubernetes HPA exercise, where scale-up from two to four Pods and scale-down back to two Pods were observed and recorded in [Horizontal Pod Autoscaling](#15-horizontal-pod-autoscaling). The project does not claim that ECS scale-out was verified.

## AWS Cost Note

ECS Express Mode creates billable AWS resources, including compute and load-balancing infrastructure. Review the resources in the AWS account and remove them when the cloud demonstration is no longer needed. Never put AWS credentials or private account configuration files in Git.

---

# 18. Challenges and Solutions

This section records the practical issues encountered during implementation and how they were resolved.

<details>
<summary><strong>Challenge 1 — Temporal leakage risk</strong></summary>

**Problem:** A random split could distribute observations from nearby dates across Train, Validation, and Test. This would not represent a realistic future-prediction scenario.

**Solution:** Use chronological partitions, construct previous-day features by location, require the previous observation to be from the immediately preceding calendar day, and purge selected dates at split boundaries.

**Outcome:** Evaluation follows the intended direction of time and avoids using later observations to train a model evaluated on earlier observations.

</details>

<details>
<summary><strong>Challenge 2 — Class imbalance and threshold selection</strong></summary>

**Problem:** The default probability threshold of 0.50 did not reflect the project's goal of detecting rainy days.

**Solution:** Compare multiple classifiers and select the decision threshold using Validation rather than Test.

**Outcome:** The final threshold was set to 0.23, producing 74.88% Recall on the independent Test partition.

</details>

<details>
<summary><strong>Challenge 3 — Cloud code 9</strong></summary>

**Problem:** Cloud code 9 represents an obscured-sky observation, not a normal value on the 0–8 scale.

**Solution:** Create a separate obscured-sky indicator and treat the original cloud measurement as missing.

**Outcome:** The model can retain the special observation information without interpreting 9 as an ordinary cloud amount.

</details>

<details>
<summary><strong>Challenge 4 — ONNX sparse input and missing values</strong></summary>

**Problem:** Converting sparse preprocessing output to dense input can change inference behavior if missing entries are replaced with zero.

**Solution:** Use an explicit sparse-to-dense conversion that preserves missing entries as NaN.

**Outcome:** The ONNX inference output was checked against the original XGBoost prediction output and matched within numerical tolerance.

</details>

<details>
<summary><strong>Challenge 5 — Docker image not found</strong></summary>

**Problem:** Starting a container before building the image produced an error similar to:

```text
Unable to find image locally
pull access denied
```

**Solution:** Build the tagged image before running it:

```bash
docker build -t rain-tomorrow-australia:api .
```

Then run the same local tag.

</details>

<details>
<summary><strong>Challenge 6 — kind could not see the host Docker image</strong></summary>

**Problem:** The image existed in the host Docker image store but was not automatically available to the kind node, which uses its own container runtime.

**Solution:** Load the image into the cluster:

```bash
kind load docker-image rain-tomorrow-australia:api \
  --name mlzoomcamp-2026
```

Set `imagePullPolicy: Never` in the Deployment.

**Outcome:** Kubernetes started the application using the locally loaded image without pulling from Docker Hub.

</details>

<details>
<summary><strong>Challenge 7 — Pods were initially not Ready</strong></summary>

**Problem:** New Pods initially appeared as `0/1 Running` while the application and model were starting.

**Solution:** Configure a startup probe and wait for the Deployment rollout:

```bash
kubectl rollout status deployment/rain-tomorrow-api
```

**Outcome:** Both replicas eventually became Ready.

</details>

<details>
<summary><strong>Challenge 8 — HPA did not scale while the service was idle</strong></summary>

**Problem:** HPA remained at two replicas while CPU utilization was below the configured target.

**Solution:** Verify Metrics Server, confirm CPU requests are set, and generate concurrent prediction traffic.

**Outcome:** Under load, CPU utilization exceeded the target and HPA scaled the Deployment to four replicas.

</details>

<details>
<summary><strong>Challenge 9 — Scale down was not immediate</strong></summary>

**Problem:** HPA continued to report four replicas shortly after the load test ended.

**Solution:** Allow the autoscaler to apply its scale-down stabilization behavior and inspect the actual Deployment and HPA states.

**Outcome:** Kubernetes recorded a successful rescale to two replicas because all metrics were below target.

</details>

<details>
<summary><strong>Challenge 10 — Legacy Endpoints deprecation warning</strong></summary>

**Problem:** Kubernetes warned that the legacy v1 Endpoints resource is deprecated in recent versions.

**Solution:** Inspect EndpointSlice resources instead:

```bash
kubectl get endpointslices \
  -l kubernetes.io/service-name=rain-tomorrow-service
```

**Outcome:** The warning did not indicate a Service failure; both Pod addresses were registered and the Service routed traffic successfully.

</details>

<details>
<summary><strong>Challenge 11 — Cleanup commands returned NotFound</strong></summary>

**Problem:** Cleanup attempts reported that the temporary load-generator Pod or local Docker container did not exist.

**Solution:** Check the current resource state before deleting it, or use idempotent cleanup commands:

```bash
kubectl delete pod rain-tomorrow-load-generator --ignore-not-found
kubectl delete configmap rain-tomorrow-load-test --ignore-not-found
```

For Docker, verify the container first:

```bash
docker ps -a --filter name=rain-tomorrow-api
```

**Outcome:** A `NotFound` response means the named resource was already absent; it does not by itself indicate that the Kubernetes Deployment is unhealthy.

</details>

---

# 19. Reproducing the Project

The following commands describe the main workflow. Exact command-line options for project scripts should be checked with each script's `--help` output where available.

## 18.1 Requirements

- Python 3.13.16.
- uv package manager.
- Docker Desktop.
- kubectl.
- kind.
- A Kubernetes cluster with Metrics Server for HPA.
- The WeatherAUS dataset.

## 18.2 Create and Activate the Environment

```bash
uv venv --python 3.13.16
```

Windows Git Bash:

```bash
source .venv/Scripts/activate
```

Install dependencies:

```bash
uv pip install -r requirements.txt
```

Check installed dependencies:

```bash
uv pip check
```

## 18.3 Prepare the Dataset

Place the downloaded file at:

```text
data/raw/weatherAUS.csv
```

## 18.4 Train the Model

```bash
python train.py
```

## 18.5 Export ONNX

```bash
python export_onnx.py
```

## 18.6 Evaluate the Model

```bash
python test.py
```

## 18.7 Run FastAPI

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000/docs
```

## 18.8 Build and Run Docker

```bash
docker build -t rain-tomorrow-australia:api .
```

```bash
docker run -d --name rain-tomorrow-api -p 8001:8000 rain-tomorrow-australia:api
```

## 18.9 Deploy to kind

```bash
kind load docker-image rain-tomorrow-australia:api --name mlzoomcamp-2026
```

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/hpa.yaml
```

Verify the rollout:

```bash
kubectl rollout status deployment/rain-tomorrow-api
```

Inspect the resources:

```bash
kubectl get deployments
kubectl get pods -l app=rain-tomorrow-api
kubectl get services
kubectl get hpa
```

## 19.10 Publish and Deploy to AWS

After configuring the AWS CLI profile, ECR Credential Helper, ECR repository, and the two ECS IAM roles, publish the image and update the existing ECS Express service:

```bash
export AWS_REGION="eu-north-1"
bash scripts/push_to_ecr.sh
IMAGE_TAG="api-v1" bash scripts/deploy_aws.sh
```

The deployment script updates an existing ECS Express service; it does not create IAM roles or the service from scratch. See [AWS Deployment](#17-aws-deployment) for the first-deployment command, settings, endpoint, and verification details.

---

# 20. Repository Structure

```text
rain-tomorrow-australia/
|
|-- app/
|   |-- __init__.py
|   `-- main.py
|
|-- examples/
|   `-- sample_request.json
|
|-- data/
|   |-- raw/
|   `-- processed/
|
|-- k8s/
|   |-- deployment.yaml
|   |-- service.yaml
|   |-- hpa.yaml
|   `-- load-generator.yaml
|
|-- models/
|   |-- metadata.json
|   |-- model.bin
|   |-- model.ubj
|   |-- model.onnx
|   `-- preprocessor.joblib
|
|-- notebooks/
|   |-- 02_target_analysis.ipynb
|   `-- 03_temporal_split.ipynb
|
|-- reports/
|   `-- figures/
|       |-- rain_rate_by_month.png
|       `-- rain_rate_by_season.png
|
|-- scripts/
|   |-- load_test.py
|   |-- push_to_ecr.sh
|   `-- deploy_aws.sh
|
|-- train.py
|-- test.py
|-- predict.py
|-- predict_api.py
|-- export_onnx.py
|-- Dockerfile
|-- .dockerignore
|-- .gitignore
|-- .python-version
|-- pyproject.toml
|-- requirements.txt
|-- uv.lock
`-- README.md
```

Raw datasets, local processed CSV files, temporary prediction outputs, virtual environments, and Python cache files are intentionally excluded from version control.

---

# 21. Limitations and Future Work

## Current Limitations

- Evaluation uses a chronological holdout from the same dataset rather than an independent external weather dataset.
- Weather station measurement availability varies over time and by location.
- The selected threshold prioritizes Recall and produces false positive predictions.
- The API expects engineered current-day and previous-day features; it does not construct D/D-1 fields from raw weather observations.
- Kubernetes deployment and HPA scaling were tested locally using kind; the cloud deployment uses AWS ECS Express Mode.
- ECS target tracking and CloudWatch alarms were configured, but scale-out from one to two ECS tasks was not observed during the recorded AWS test.
- Load-test measurements are environment-specific and should not be generalized to production traffic or other compute environments.

## Potential Improvements

- Implement automated weather data ingestion and a feature service that constructs and validates D and D-1 measurements.
- Evaluate model performance by weather station and season.
- Explore more extensive time-based cross-validation.
- Perform additional probability calibration analysis.
- Add CI tests for feature preparation, preprocessing, API schemas, and ONNX equivalence.
- Add production monitoring and structured logging.
- Add authentication and request rate limiting.
- Verify ECS task scale-out under a sustained, controlled load in a future test.

---

# 22. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.13 |
| Data processing | NumPy, Pandas, SciPy |
| Machine learning | Scikit-learn, XGBoost |
| Model conversion | ONNXMLTools, ONNX |
| Inference | ONNX Runtime |
| Serialization | Joblib |
| API | FastAPI, Pydantic, Uvicorn |
| HTTP testing | HTTPX |
| Containerization | Docker |
| Orchestration | Kubernetes |
| Local Kubernetes | kind |
| Container registry | Amazon ECR |
| Cloud deployment | Amazon ECS Express Mode |
| Load balancing | Application Load Balancer (managed by ECS Express Mode) |
| Monitoring and scaling | Amazon CloudWatch, Application Auto Scaling |
| Cloud identity | AWS IAM |
| Package management | uv |
| Version control | Git and GitHub |
| Exploration | Jupyter Notebooks |

---

# 23. References

- [Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp)
- [ML Zoomcamp Project Requirements](https://datatalks.club/docs/courses/ml-zoomcamp/project/)
- [ML Zoomcamp Project FAQ](https://datatalks.club/courses/ml-zoomcamp/faq/projects)
- [WeatherAUS Kaggle Dataset](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [ONNX Documentation](https://onnx.ai/)
- [ONNX Runtime Documentation](https://onnxruntime.ai/docs/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Docker Documentation](https://docs.docker.com/)
- [Kubernetes Documentation](https://kubernetes.io/docs/)
- [kind Documentation](https://kind.sigs.k8s.io/)
- [Amazon ECS Express Mode — Create service](https://docs.aws.amazon.com/cli/latest/reference/ecs/create-express-gateway-service.html)
- [Amazon ECS Express Mode — Update service](https://docs.aws.amazon.com/cli/latest/reference/ecs/update-express-gateway-service.html)
- [Amazon Elastic Container Registry](https://docs.aws.amazon.com/AmazonECR/latest/userguide/what-is-ecr.html)
- [Amazon CloudWatch](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/WhatIsCloudWatch.html)

# 24. ML Zoomcamp Capstone Alignment

The project has been organized around the publicly documented ML Zoomcamp project expectations. The live course submission page may include cohort-specific instructions or a more detailed scoring rubric; those should be checked before submission.

| Common project criterion | Evidence in this project |
|---|---|
| Problem definition and motivation | Binary prediction of `RainTomorrow`, with an explicit prediction-time constraint and an operational discussion of false negatives vs. false positives. |
| Data selection and preparation | Public WeatherAUS dataset, data-quality checks, EDA, chronological partitions, boundary purging, and location-aware D-1 feature engineering. |
| Model development and selection | Five model families compared; XGBoost selected using Validation metrics and a Validation-selected decision threshold. |
| Independent final evaluation | A separate chronological Test period, classification metrics, confusion matrix, and majority-class accuracy comparison. |
| Model deployment | FastAPI service, Docker image, local kind deployment, and a public AWS ECS Express Mode deployment. |
| Reproducibility and documentation | Training/evaluation scripts, model artifacts, dependency files, request sample, Kubernetes manifests, ECR push script, ECS deployment script, and this README. |

The project also documents important limitations: the service expects pre-engineered inputs, and ECS target-tracking scale-out was configured but not observed in the recorded AWS test. These are stated explicitly rather than presented as completed demonstrations.

For the current public project expectations and submission guidance, see the [ML Zoomcamp Project Requirements](https://datatalksclub.github.io/docs/courses/ml-zoomcamp/project/) and [Projects FAQ](https://datatalks.club/courses/ml-zoomcamp/faq/projects).

---

<div align="center">

**Rain Tomorrow Prediction — Australia**

*From historical weather observations to locally autoscaled and cloud-deployed machine learning services.*

</div>
