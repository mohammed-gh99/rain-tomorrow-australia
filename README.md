# Rain Tomorrow Australia — ML Prediction API

[![Python 3.13](https://img.shields.io/badge/Python-3.13+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-EC6B23)](https://xgboost.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED)](https://onnxruntime.ai/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Kubernetes](https://img.shields.io/badge/Orchestration-Kubernetes-326CE5?logo=kubernetes&logoColor=white)](https://kubernetes.io/)
[![AWS](https://img.shields.io/badge/Cloud-AWS-FF9900?logo=amazonaws&logoColor=white)](https://aws.amazon.com/)

A time-aware machine-learning project that predicts whether measurable rain is expected during the next 24-hour period for supported Australian weather stations. The project includes a chronological modelling workflow, a fitted XGBoost model, ONNX inference, a validated FastAPI service, Docker packaging, Kubernetes autoscaling, and an AWS ECS Express deployment.

> **Prediction framing:** the API is designed around a 9:00 AM observation time. It predicts whether rainfall will exceed **1 mm during the following 24 hours**. The API receives already-engineered weather features; it does not accept a raw WeatherAUS row and build previous-day features itself.

---

## Contents

- [At a glance](#at-a-glance)
- [Project purpose and intended users](#project-purpose-and-intended-users)
- [System architecture](#system-architecture)
- [Dataset](#dataset)
- [Target definition and prediction window](#target-definition-and-prediction-window)
- [Temporal validation strategy](#temporal-validation-strategy)
- [Feature engineering and preprocessing](#feature-engineering-and-preprocessing)
- [Model and decision threshold](#model-and-decision-threshold)
- [Evaluation results](#evaluation-results)
- [Exploratory analysis and feature importance](#exploratory-analysis-and-feature-importance)
- [Additional experiments and reproducibility notes](#additional-experiments-and-reproducibility-notes)
- [API reference](#api-reference)
- [Local setup](#local-setup)
- [Run the API](#run-the-api)
- [Tests and ONNX parity](#tests-and-onnx-parity)
- [Docker](#docker)
- [Kubernetes and autoscaling](#kubernetes-and-autoscaling)
- [AWS deployment](#aws-deployment)
- [Repository structure](#repository-structure)
- [Evidence and screenshot checklist](#evidence-and-screenshot-checklist)
- [Limitations](#limitations)

---

## At a glance

| Area | Implementation / verified result |
|---|---|
| Dataset | Australian weather observations (`WeatherAUS.csv`) |
| Label | `RainTomorrow` — rain greater than 1 mm in the following period |
| Prediction time | 9:00 AM observation; next 24 hours |
| Model | XGBoost binary classifier |
| Selected iteration | `best_iteration = 599` (600 trees) |
| Validation PR-AUC | `0.5812` (XGBoost early-stopping score: `0.5811755`) |
| Decision threshold | `0.23`, selected using Validation F1 |
| Inference | ONNX Runtime on CPU |
| API | FastAPI + Pydantic validation |
| API input | 20 engineered fields; at least 9 must be non-null |
| Automated tests | 21 passing tests in the verified test run |
| Docker runtime user | `appuser`, UID/GID `10001` |
| Local orchestration | Kind, Kubernetes v1.37.0 |
| Kubernetes autoscaling | 2–4 API Pods, CPU target 50% |
| AWS deployment | ECS Express, service revision 3, image tag `api-v2` |
| AWS region | `eu-north-1` |

## Project purpose and intended users

Rain is a consequential operational event. A false alarm can lead to unnecessary rescheduling or preparation, while a missed-rain prediction can leave people, equipment, crops, or outdoor activities exposed. This project therefore evaluates more than raw accuracy and reports precision, recall, F1, ROC-AUC, and Average Precision (PR-AUC).

Potential decision-support users include:

- Outdoor event and activity planners deciding whether weather contingencies are needed.
- Agricultural and field-operation teams planning work around likely rainfall.
- Tourism, recreation, and facilities operators managing weather-sensitive activities.
- Analysts exploring historical weather patterns across Australian stations.

This is a machine-learning capstone and decision-support demonstration, not an official meteorological warning service. Predictions should not replace authoritative weather forecasts or emergency advice.

### False alarms versus missed rain

| Actual weather | Model predicts **No rain** | Model predicts **Rain** |
|---|---|---|
| No qualifying rain | True Negative — correct no-rain decision | False Positive — false alarm; precautions may be unnecessary |
| Qualifying rain | False Negative — missed rain; users may be unprepared | True Positive — rain correctly identified |

The deployed threshold is `0.23`, not the default `0.50`. It was selected by maximising F1 on the **Validation** split. F1 balances precision and recall; it does not encode a user-specific financial cost function. A lower threshold can identify more rainy cases but can also generate more false alarms.

## System architecture

```mermaid
flowchart TD
    A[WeatherAUS historical observations] --> B[Chronological sorting by station and date]
    B --> C[Previous-day feature engineering]
    C --> D[Train / Validation / Test split with purge dates]
    D --> E[Preprocessing fitted on Train]
    E --> F[XGBoost model]
    F --> G[Model bundle and ONNX export]
    G --> H[FastAPI request validation]
    H --> I[Feature preparation and fitted preprocessing]
    I --> J[ONNX Runtime inference]
    J --> K[Rain probability]
    K --> L{Probability >= 0.23?}
    L -->|Yes| M[Predicted rain: Yes]
    L -->|No| N[Predicted rain: No]
    J --> O[Docker image / Kubernetes / AWS ECS]
```

### Deployed inference path

```mermaid
flowchart LR
    A[Client JSON: 20 engineered fields] --> B[FastAPI + Pydantic]
    B --> C[prepare_features]
    C --> D[Fitted preprocessor]
    D --> E[Sparse-to-dense conversion preserving NaN]
    E --> F[ONNX Runtime]
    F --> G[Probability and 0.23 threshold]
    G --> H[JSON response]
```

The API and command-line inference use the same trained feature contract. The ONNX model is the deployed prediction backend; the Joblib bundle supplies the fitted preprocessing pipeline, feature definitions, XGBoost reference model, and threshold.

## Dataset

The project uses the Australian weather observations dataset commonly distributed as **Rain in Australia / WeatherAUS**.

- Source: [Weather Dataset — Rain in Australia (Kaggle)](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)
- Local file expected at: `data/raw/weatherAUS.csv`
- Original dataset inspected during this project: **145,460 rows × 23 columns**.
- The target contains **110,316 `No`** and **31,877 `Yes`** observations among labelled rows; observations with an unknown target are excluded from supervised modelling.
- Raw and processed datasets are intentionally excluded from Git by `.gitignore`.

### Download and place the data

Download the dataset from the source above and place the CSV at:

```text
data/
└── raw/
    └── weatherAUS.csv
```

The training and analysis scripts expect this path by default. Do not commit the raw dataset or generated Test exports unless the repository's data policy is deliberately changed.

## Target definition and prediction window

The target is the dataset's `RainTomorrow` label. In this project, the operational prediction is framed at 9:00 AM on observation day **D**:

- Inputs available at the prediction point include selected measurements from day **D**.
- Additional afternoon measurements are carried from the previous calendar day **D−1**.
- The positive class (`Yes`) represents more than **1 mm** of rainfall during the following 24-hour prediction window.
- The negative class (`No`) represents no qualifying rainfall in that window.

The distinction between `D` and `D−1` is deliberate. The model must not use afternoon observations from day D when making a 9:00 AM prediction on day D.

## Temporal validation strategy

A random split would mix observations from different times and could make the evaluation less representative of future forecasting. The project instead sorts the complete dataset by station and date, constructs previous-day values, then assigns chronological partitions.

| Partition | Records | Split rule / boundary |
|---|---:|---|
| Train | 93,029 | Supervised observations through 2014-08-28 |
| Validation | 24,311 | Between the two purge boundaries; last retained date 2016-01-25 |
| Test | 24,759 | Starts 2016-01-27 |
| Purged | 94 | Observations on 2014-08-29 and 2016-01-26 |

The split configuration in `train.py` uses:

- `TRAIN_CUTOFF = 2014-08-29`
- `VALIDATION_CUTOFF = 2016-01-26`
- Purged dates: `2014-08-29` and `2016-01-26`

### Why the purge dates matter

Previous-day features are created from the complete station-sorted history before supervised split rows are selected. The final date at each split boundary is then purged from supervised samples. This prevents a retained target row on one side of a boundary from sharing an adjacent-day feature relationship across that boundary, while still allowing a purged observation to act as historical context where the training pipeline requires it.

The previous-day feature is retained only when the previous observation for the same station is exactly one calendar day earlier. If a station has a date gap, its lag values for that row are set to missing rather than borrowing an older observation.

### Leakage controls

1. Chronological splitting is performed by date, not by random row sampling.
2. Previous-day features are generated by station and checked for consecutive calendar dates.
3. Preprocessing is fitted on Train only.
4. Validation is used for early stopping and threshold selection.
5. Test is held out for final performance reporting; it is not used to choose features, model settings, or the deployed threshold.

## Feature engineering and preprocessing

The request contract contains **20 input fields**: 16 numeric measurements and 4 categorical fields. Two additional indicators are derived from cloud observations, giving 22 candidate features before preprocessing.

### Input feature groups

| Input field | Time reference | Meaning / unit |
|---|---|---|
| `MinTemp` | D | Minimum temperature, °C |
| `Rainfall` | D | Rainfall measurement, mm |
| `Evaporation` | D | Evaporation, mm |
| `Humidity9am` | D | Relative humidity at 9 AM, % |
| `Pressure9am` | D | Atmospheric pressure at 9 AM, hPa |
| `Cloud9am` | D | Cloud observation code, 0–9 |
| `WindSpeed9am` | D | Wind speed at 9 AM, km/h |
| `Temp9am` | D | Temperature at 9 AM, °C |
| `MaxTemp_D_minus_1` | D−1 | Previous-day maximum temperature, °C |
| `Sunshine_D_minus_1` | D−1 | Previous-day sunshine duration, hours |
| `WindGustSpeed_D_minus_1` | D−1 | Previous-day maximum gust speed, km/h |
| `Temp3pm_D_minus_1` | D−1 | Previous-day 3 PM temperature, °C |
| `Humidity3pm_D_minus_1` | D−1 | Previous-day 3 PM relative humidity, % |
| `Pressure3pm_D_minus_1` | D−1 | Previous-day 3 PM pressure, hPa |
| `Cloud3pm_D_minus_1` | D−1 | Previous-day 3 PM cloud code, 0–9 |
| `WindSpeed3pm_D_minus_1` | D−1 | Previous-day 3 PM wind speed, km/h |
| `Location` | Station | Australian weather station |
| `WindDir9am` | D | Wind direction at 9 AM |
| `WindGustDir_D_minus_1` | D−1 | Previous-day maximum gust direction |
| `WindDir3pm_D_minus_1` | D−1 | Previous-day 3 PM wind direction |

### Cloud code 9: sky obscured

A cloud code of `9` means the sky is obscured. It is not treated as a normal cloud-amount value:

- The model retains a `Cloud9am_SkyObscured` indicator for `Cloud9am`.
- The model retains a `Cloud3pm_D_minus_1_SkyObscured` indicator for the previous-day afternoon cloud observation.
- The original cloud measurement is converted to missing for imputation.

This same policy is used by training and API feature preparation. Do not replace cloud code `9` with `0`.

### Fitted preprocessing

| Feature group | Pipeline |
|---|---|
| Numeric | Median imputation with missing indicators, followed by `StandardScaler` |
| Categorical | Constant imputation using `Missing`, followed by `OneHotEncoder(handle_unknown="ignore")` |
| Cloud code 9 | Sky-obscured indicator retained; original cloud value treated as missing |

The saved preprocessor transforms the 22 candidate features into **134 model input columns**. The API's raw request remains 20 fields; the two cloud indicators are derived internally.

## Model and decision threshold

The selected classifier is an `XGBClassifier` with the following recorded configuration:

| Parameter | Value |
|---|---:|
| `n_estimators` | 1000 (early stopping selects the effective iteration) |
| `max_depth` | 6 |
| `learning_rate` | 0.05 |
| `min_child_weight` | 3 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.8 |
| `reg_lambda` | 1.0 |
| `reg_alpha` | 0 |
| `scale_pos_weight` | 1 |
| `tree_method` | `hist` |
| `eval_metric` | `aucpr` |
| `random_state` | 42 |

Early stopping selected `best_iteration = 599`, corresponding to 600 trees. The recorded best Validation PR-AUC from XGBoost early stopping is `0.5811755325`.

### Threshold selection

The final decision threshold is **0.23**. It was selected by evaluating F1 on Validation, not by optimising Test metrics. The API returns both `rain_probability` and `decision_threshold`, so a client can inspect the probability as well as the binary decision.

## Evaluation results

### Validation

| Metric | Validation result |
|---|---:|
| Precision | 0.4676 |
| Recall | 0.6863 |
| F1 | 0.5562 |
| ROC-AUC | 0.8285 |
| PR-AUC / Average Precision | approximately 0.5812 |
| Decision threshold | 0.23 |

The early-stopping `aucpr` score is `0.5811755`. The separate validation-analysis script calculates scikit-learn Average Precision of `0.581238` for the saved model. These values are close but not identical because they are produced by different metric implementations.

### Held-out Test set

The recorded final Test metrics at the Validation-selected threshold of `0.23` are:

| Metric | Test result |
|---|---:|
| Accuracy | 0.7545 (75.45%) |
| Precision | 0.4774 (47.74%) |
| Recall | 0.7488 (74.88%) |
| F1 | 0.5830 (58.30%) |
| Specificity | 0.7562 (75.62%) |
| ROC-AUC | 0.8321 |
| PR-AUC / Average Precision | 0.6251 |

Confusion matrix (actual rows, predicted columns):

| | Predicted No | Predicted Yes |
|---|---:|---:|
| **Actual No** | TN = 14,430 | FP = 4,653 |
| **Actual Yes** | FN = 1,426 | TP = 4,250 |

An always-`No` baseline has approximately **77.08% accuracy** on this Test partition because the classes are imbalanced, but it has **zero recall for rain**. The model's accuracy is lower than that baseline, while its recall for the positive rain class is approximately 74.88%. This illustrates why accuracy alone is not a sufficient measure for this task.

> Test metrics are reported for final evaluation. They were not used to select the deployed model, features, or threshold.

## Exploratory analysis and feature importance

The read-only notebook workflow was left unchanged. Additional analysis is produced by the standalone script `scripts/validation_analysis.py`, so EDA and permutation importance can be regenerated without editing or running a modified notebook.

### Reproduce the analysis

```bash
python scripts/validation_analysis.py --n-repeats 5
```

The script rebuilds the same temporal partitions through `train.py`, loads the saved model bundle, and writes reports to `reports/validation_analysis/`.

- EDA distributions and rain-rate summaries are generated from **Train**.
- Missing-value reports are generated for Train and Validation.
- Permutation importance is calculated on **Validation only** using Average Precision.
- Each cloud field is permuted together with its associated sky-obscured indicator.
- The Test partition is not scored for this analysis and is not used for feature selection.

### Validation permutation importance

Baseline Validation Average Precision from the analysis script: **0.581238**. Each feature group was permuted five times using random seed `42`. Importance is the decrease in Average Precision after permutation; larger positive values indicate that disrupting that feature reduced Validation performance more in this experiment.

| Rank | Feature | Mean AP decrease |
|---:|---|---:|
| 1 | `Pressure9am` | 0.203244 |
| 2 | `Humidity9am` | 0.105020 |
| 3 | `Rainfall` | 0.073008 |
| 4 | `MinTemp` | 0.057467 |
| 5 | `Pressure3pm_D_minus_1` | 0.048270 |
| 6 | `Location` | 0.042207 |
| 7 | `Cloud9am` | 0.032838 |
| 8 | `WindSpeed9am` | 0.012518 |
| 9 | `WindDir9am` | 0.010516 |
| 10 | `MaxTemp_D_minus_1` | 0.009908 |
| 11 | `Humidity3pm_D_minus_1` | 0.009564 |
| 12 | `Temp9am` | 0.006328 |
| 13 | `Temp3pm_D_minus_1` | 0.006299 |
| 14 | `Sunshine_D_minus_1` | 0.005437 |
| 15 | `WindGustSpeed_D_minus_1` | 0.002386 |
| 16 | `WindDir3pm_D_minus_1` | 0.002241 |
| 17 | `Evaporation` | 0.002003 |
| 18 | `Cloud3pm_D_minus_1` | 0.001594 |
| 19 | `WindGustDir_D_minus_1` | 0.001456 |
| 20 | `WindSpeed3pm_D_minus_1` | 0.000887 |

Permutation importance measures model reliance under this validation procedure. It does **not** establish that a feature causes rainfall, and correlated features can share or mask importance.

### Generated analysis files

<details>
<summary>Show the generated CSV, JSON, and PNG reports</summary>

| File | Contents |
|---|---|
| `analysis_summary.json` | Analysis scope, partition sizes, dates, baseline score, and run settings |
| `feature_missingness_train.csv` | Feature missingness on Train after the cloud policy |
| `feature_missingness_validation.csv` | Feature missingness on Validation after the cloud policy |
| `feature_missingness_train.png` | Train feature-missingness chart |
| `target_distribution_train.csv` | Train target counts and percentages |
| `target_distribution_train.png` | Train target distribution chart |
| `rain_rate_by_year_train.csv` | Train rain rate by year |
| `rain_rate_by_year_train.png` | Train rain-rate trend by year |
| `rain_rate_by_month_train.csv` | Train rain rate by calendar month |
| `rain_rate_by_month_train.png` | Train rain-rate trend by month |
| `rain_rate_by_location_train.csv` | Train rain rate by weather station |
| `rain_rate_by_location_train.png` | Train rain-rate chart by station |
| `rainfall_distribution_train.png` | Log-transformed rainfall distribution on Train |
| `permutation_importance_validation.csv` | Validation permutation importance values and standard deviations |
| `permutation_importance_validation.png` | Validation permutation-importance chart |

</details>

## Additional experiments and reproducibility notes

The following experiments are documented separately from the deployed baseline. They are not silently substituted for the model evaluated above.

### Linux retraining comparison

A separate Linux retraining run was reported with:

| Item | Published baseline | Reported Linux run |
|---|---:|---:|
| Best iteration | 599 | 468 |
| Test PR-AUC | 0.6251 | 0.6215 |

The reported Test PR-AUC difference is `0.0036`. The precise cause of the difference has **not been established**. No claim is made that it is caused by the operating system, library versions, hardware, nondeterminism, or any individual training parameter. A controlled reproduction with recorded environment versions, data checksum, and training logs would be required to isolate the cause.

The deployed artifact remains the published baseline with `best_iteration = 599`; the Linux run is a reproducibility observation, not the deployed model.

### Cyclic day-of-year features

An exploratory variant added cyclic day-of-year information using sine and cosine features. The reported Validation PR-AUC moved from approximately `0.581` to `0.585` (an absolute increase of about `0.004`). The reported station-level Test recall ranged from `0.46` to `0.91`.

These are reported experiment results; the corresponding per-station result table and full experiment artefacts are not part of the verified analysis output described above. The station recall range is recorded as a descriptive diagnostic, not as a basis for tuning the deployed model. The deployed API/model contract remains the 20-input baseline described in this README; the cyclic variant is not represented as the deployed model.

## API reference

The API accepts 20 engineered fields. Each field may be omitted or set to `null`, but at least **9 of the 20 fields must contain non-null values**. Unknown JSON fields are rejected.

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns service and model health information |
| `POST` | `/predict` | Validates weather features and returns a rain prediction |
| `GET` | `/docs` | Interactive Swagger UI |
| `GET` | `/openapi.json` | OpenAPI schema |

**Live service:** [API base URL](https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws) · [Interactive Swagger UI](https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws/docs) · [OpenAPI JSON](https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws/openapi.json)

### Request example

The full example is maintained at [`examples/sample_request.json`](examples/sample_request.json).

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

### Numeric validation rules

These are the API's broad input-validation bounds. They are not claims that every value inside a range is common in the training data.

| Field(s) | Accepted range |
|---|---:|
| `MinTemp`, `Temp9am`, `MaxTemp_D_minus_1`, `Temp3pm_D_minus_1` | −20 to 60 °C |
| `Rainfall` | 0 to 500 mm |
| `Evaporation` | 0 to 100 mm |
| `Humidity9am`, `Humidity3pm_D_minus_1` | 0 to 100% |
| `Pressure9am`, `Pressure3pm_D_minus_1` | 850 to 1100 hPa |
| `Cloud9am`, `Cloud3pm_D_minus_1` | 0 to 9 |
| `WindSpeed9am`, `WindSpeed3pm_D_minus_1`, `WindGustSpeed_D_minus_1` | 0 to 250 km/h |
| `Sunshine_D_minus_1` | 0 to 24 hours |

Non-finite numeric values such as infinity and NaN are rejected by request validation. Use JSON `null` for a missing field.

### Categorical validation rules

Only station names represented in the fitted model's training categories are accepted. Wind directions must be one of the 16 compass labels below. A missing direction should be sent as `null`; the fitted categorical imputer converts it internally to `Missing`.

<details>
<summary>Show the 49 supported Australian weather stations</summary>

`Adelaide`, `Albany`, `Albury`, `AliceSprings`, `BadgerysCreek`, `Ballarat`, `Bendigo`, `Brisbane`, `Cairns`, `Canberra`, `Cobar`, `CoffsHarbour`, `Dartmoor`, `Darwin`, `GoldCoast`, `Hobart`, `Katherine`, `Launceston`, `Melbourne`, `MelbourneAirport`, `Mildura`, `Moree`, `MountGambier`, `MountGinini`, `Newcastle`, `Nhil`, `NorahHead`, `NorfolkIsland`, `Nuriootpa`, `PearceRAAF`, `Penrith`, `Perth`, `PerthAirport`, `Portland`, `Richmond`, `Sale`, `SalmonGums`, `Sydney`, `SydneyAirport`, `Townsville`, `Tuggeranong`, `Uluru`, `WaggaWagga`, `Walpole`, `Watsonia`, `Williamtown`, `Witchcliffe`, `Wollongong`, `Woomera`.

</details>

<details>
<summary>Show the 16 supported wind directions</summary>

`N`, `NNE`, `NE`, `ENE`, `E`, `ESE`, `SE`, `SSE`, `S`, `SSW`, `SW`, `WSW`, `W`, `WNW`, `NW`, `NNW`.

The literal string `Missing` is an internal imputation category and is not accepted as a client-supplied wind direction.

</details>

### Request example with cURL

From the repository root:

```bash
curl -i -X POST \
  "https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws/predict" \
  -H "Content-Type: application/json" \
  --data-binary @examples/sample_request.json
```

### Example response

A verified response for the repository's sample request:

```json
{
  "rain_probability": 0.20424509048461914,
  "predicted_rain": "No",
  "decision_threshold": 0.23,
  "model": "XGBoost",
  "backend": "ONNX Runtime"
}
```

The predicted class is `No` because the probability is below the `0.23` decision threshold.

### Validation and error behaviour

- Extra fields are rejected (`extra="forbid"`).
- Numeric fields are checked against the ranges above.
- `Location` and wind directions are checked against the fitted categories.
- At least 9 of the 20 inputs must be non-null.
- `null` is supported for missing observations; the fitted preprocessing handles the missing values.
- Unexpected prediction-time exceptions are logged server-side and returned to clients as a generic HTTP 500 response. Internal exception details are not exposed in the response body.

## Local setup

### Requirements

- Python `>=3.13`
- [`uv`](https://docs.astral.sh/uv/)
- Git
- Docker Desktop or Docker Engine for container workflows
- Kind and `kubectl` for the local Kubernetes workflow
- AWS CLI access and ECR permissions for AWS deployment

### Clone and synchronise dependencies

```bash
git clone https://github.com/mohammed-gh99/rain-tomorrow-australia.git
cd rain-tomorrow-australia
uv sync --locked --all-groups
```

The project dependencies are managed by `pyproject.toml` and `uv.lock`. Dependency groups are separated as follows:

| Group | Purpose |
|---|---|
| Core project dependencies | Shared data, model, and inference dependencies |
| `service` | FastAPI, Pydantic, and Uvicorn |
| `training` | ONNX conversion dependencies (`onnx`, `onnxmltools`) |
| `notebooks` | JupyterLab, IPython kernel, Matplotlib, and Seaborn |
| `dev` | Pytest, HTTPX, and Requests |

`requirements.txt` is the pinned service-runtime export used by the API Docker image. It intentionally does not include notebook and test-only dependencies.

### Activate the environment

Git Bash on Windows:

```bash
source .venv/Scripts/activate
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Train the model

After placing `weatherAUS.csv` under `data/raw/`:

```bash
python train.py
```

**Caution:** `train.py` retrains the model and writes model artefacts and the processed Test export. Do not run it merely to start the API. The deployed baseline described here is the saved model with `best_iteration = 599`.

### Export ONNX

After training, or when deliberately reproducing the export for the current saved model:

```bash
python export_onnx.py
```

The export script slices the booster to the selected early-stopping iteration, converts it to ONNX, and verifies predictions on a deterministic sample containing missing values.

## Run the API

After dependency synchronisation and model files are present:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open:

- Health: <http://127.0.0.1:8000/health>
- Prediction: <http://127.0.0.1:8000/predict>
- Interactive API documentation: <http://127.0.0.1:8000/docs>

The `/predict` endpoint accepts `POST` requests with the JSON schema described above.

## Tests and ONNX parity

Run the complete API test module:

```bash
pytest -v tests/test_api.py
```

The verified test run completed with **21 passed**. Coverage includes:

- Health endpoint and a real sample prediction.
- Omitted fields, `null` categorical values, and cloud code `9`.
- Numeric bounds, invalid stations, invalid wind directions, and unknown fields.
- The minimum nine non-null input rule.
- Sanitised internal error responses.
- Numerical parity between XGBoost and ONNX for ordinary, missing-value, and sky-obscured requests.

### Sparse values and ONNX parity

One export-notebook comparison originally converted a sparse matrix with `.toarray()`. This makes implicit sparse entries zero, while XGBoost's missing-value path treats those entries as missing. That caused a misleading comparison (maximum probability difference `0.73401845`).

The API conversion uses `sparse_to_dense_nan()` from `predict.py`, which preserves implicit sparse entries as `NaN`. A direct Validation comparison produced:

| Comparison | Maximum absolute probability difference | Mean absolute difference |
|---|---:|---:|
| ONNX with zero-filled dense input | 0.73401845 | 0.19507566 |
| ONNX with missing values preserved as NaN | 0.000000417 | 0.000000083 |

The NaN-preserving comparison passed `np.allclose` at `rtol=1e-5`, `atol=1e-6`. The API parity tests protect this behaviour. The notebook files were not modified as part of this repair; the corrected behaviour is implemented in the shared inference path and tests.

## Docker

### API image

The API image is defined by `Dockerfile`. It installs the pinned runtime requirements, copies the API and model artefacts, and sets the container's default user to `10001:10001` (`appuser`). The container does not need root privileges to read its application and model files.

Build:

```bash
docker build --platform linux/amd64 --provenance=false \
  -t rain-tomorrow-australia:api .
```

Run:

```bash
docker run -d --name rain-api -p 8000:8000 \
  rain-tomorrow-australia:api
```

Check the container identity and endpoints:

```bash
docker exec rain-api id
curl -i http://localhost:8000/health
curl -i -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @examples/sample_request.json
```

The verified runtime identity is `uid=10001(appuser) gid=10001(appuser)`. The image was also tested on `linux/amd64`; `/health` and `/predict` returned HTTP 200.

### Separate load-test image

`Dockerfile.loadtest` builds an independent image containing `httpx==0.29.0`. This keeps test-only HTTP dependencies out of the production API image. The load-test image also runs as UID `10001`.

```bash
docker build --platform linux/amd64 --provenance=false \
  -f Dockerfile.loadtest \
  -t rain-tomorrow-australia:loadtest .

docker run --rm --entrypoint python rain-tomorrow-australia:loadtest \
  -c "import httpx, os; print(httpx.__version__); print(os.getuid())"
```

## Kubernetes and autoscaling

The local Kubernetes deployment was tested on Kind:

| Setting | Verified configuration |
|---|---|
| Kind cluster | `mlzoomcamp-2026` |
| Kubernetes version | `v1.37.0` |
| Deployment | `rain-tomorrow-api` |
| Service | `rain-tomorrow-service` (`ClusterIP`, port 8000) |
| API image | `rain-tomorrow-australia:api-nonroot` |
| Replicas | Minimum 2, maximum 4 |
| HPA metric | CPU utilisation, target 50% of CPU request |
| Probes | Startup, readiness, and liveness on `/health` |
| Pod security | UID/GID 10001, non-root, no privilege escalation, drop all capabilities |

The deployment uses `imagePullPolicy: Never`; the local image must be loaded into Kind before applying the manifest.

### Load test configuration

The load generator is a separate Pod using the `rain-tomorrow-australia:loadtest` image. A ConfigMap provides `load_test.py` and `sample_request.json` to the Pod.

Build and load the image:

```bash
docker build --platform linux/amd64 --provenance=false \
  -f Dockerfile.loadtest \
  -t rain-tomorrow-australia:loadtest .

kind load docker-image rain-tomorrow-australia:loadtest \
  --name mlzoomcamp-2026
```

Create or update the ConfigMap from the real repository paths:

```bash
kubectl create configmap rain-tomorrow-load-test \
  --from-file=load_test.py=scripts/load_test.py \
  --from-file=sample_request.json=examples/sample_request.json \
  --dry-run=client -o yaml | kubectl apply -f -
```

Run the load generator:

```bash
kubectl delete pod rain-tomorrow-load-generator --ignore-not-found
kubectl apply -f k8s/load-generator.yaml
kubectl wait --for=jsonpath='{.status.phase}'=Succeeded \
  pod/rain-tomorrow-load-generator --timeout=180s
kubectl logs rain-tomorrow-load-generator
```

### Verified Kind load-test result

The following result was observed with **16 concurrent workers for 60 seconds**:

| Metric | Result |
|---|---:|
| Total requests | 749 |
| Successful requests | 749 |
| Failed requests | 0 |
| HTTP status | 749 × 200 |
| Average latency | 1,277.68 ms |
| P95 latency | 2,008.81 ms |

During the test, HPA reported CPU utilisation at **158% against the 50% target** and scaled the API Deployment from 2 to 4 Pods. After load stopped, CPU utilisation fell to approximately 1–2%, and HPA scaled the Deployment back from 4 to 2 Pods. Both scale-out and scale-down were observed through Kubernetes `SuccessfulRescale` events.

All four Pods were observed `Running` and `Ready` during scale-out. The two Pods remaining after scale-down were verified to run as UID `10001`.

> These are measurements from a local, single-node Kind environment. They should not be interpreted as AWS or production capacity benchmarks.

## AWS deployment

The API is deployed as an Amazon ECS Express service in `eu-north-1`.

| Setting | Verified value |
|---|---|
| ECS service | `rain-tomorrow-api` |
| Cluster | `default` |
| Service status | `ACTIVE` |
| Active service revision | `9126547959944011265` |
| Task definition | `default-rain-tomorrow-api:3` |
| ECR repository | `rain-tomorrow-australia` |
| Deployed image tag | `api-v2` |
| Image architecture | `X86_64` |
| CPU / memory | 256 CPU units / 1024 MiB |
| Health check | `/health` |
| Auto scaling | 1–2 tasks, average CPU target 60% |
| Public endpoint | `https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws` |

### Published image and rollback reference

The `api-v2` image was pushed to ECR and verified with this digest:

```text
sha256:d9c0fdc47f5da8c1931113277647508752db35a67d02ddaef8d7afa5eb28f4fd
```

The image was pulled back from ECR and its Docker configuration reported:

```text
USER=10001:10001
```

The previous `api-v1` tag and ECS task definition revision 2 were retained as the previous deployment reference. The current ECS service configuration reports `api-v2` on task definition revision 3.

### AWS endpoint verification

Verified on 2026-12-29:

- `GET /health` returned HTTP 200.
- `POST /predict` using `examples/sample_request.json` returned HTTP 200.
- The returned sample prediction was `rain_probability = 0.20424509048461914`, `predicted_rain = No`, threshold `0.23`.

Useful links:

- [Live API health](https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws/health)
- [Live Swagger UI](https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws/docs)
- [Live OpenAPI schema](https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws/openapi.json)

### Push a new image revision

AWS credentials must be valid before running deployment commands. The ECR push script verifies the caller account against `EXPECTED_ACCOUNT_ID` (default configured for this project) and uses the ECR credential helper.

```bash
aws login

IMAGE_TAG=api-v2 ./scripts/push_to_ecr.sh
IMAGE_TAG=api-v2 ./scripts/deploy_aws.sh
```

For a later release, use a new immutable-in-practice release label such as `api-v3` in both commands rather than overwriting the retained `api-v1` reference. After deployment, verify the active ECS service revision and call `/health` and `/predict` before treating the release as complete.

The scripts are:

- `scripts/push_to_ecr.sh` — builds the API Docker image, validates AWS identity and ECR access, tags, pushes, and verifies the image.
- `scripts/deploy_aws.sh` — updates the existing ECS Express service to the requested image tag and reports deployment monitoring information.

## Repository structure

```text
rain-tomorrow-australia/
├── app/
│   └── main.py                       # FastAPI app, request validation, ONNX inference
├── data/
│   ├── raw/                           # Local WeatherAUS.csv (not tracked)
│   └── processed/                     # Local generated data (not tracked)
├── examples/
│   └── sample_request.json            # Valid 20-field API request
├── k8s/
│   ├── deployment.yaml                # API Deployment and probes
│   ├── service.yaml                   # ClusterIP Service
│   ├── hpa.yaml                       # CPU-based autoscaling
│   └── load-generator.yaml             # Load-test Pod
├── models/
│   ├── metadata.json                  # Model metadata and validation record
│   ├── model.bin                      # Joblib model bundle
│   ├── model.onnx                     # ONNX inference model
│   ├── model.ubj                      # XGBoost model export
│   └── preprocessor.joblib            # Fitted preprocessing pipeline
├── notebooks/
│   ├── 02_target_analysis.ipynb
│   └── 03_temporal_split.ipynb
├── reports/
│   └── validation_analysis/           # Generated EDA and importance reports
├── scripts/
│   ├── deploy_aws.sh                  # ECS Express update
│   ├── load_test.py                   # Async HTTP load test
│   ├── push_to_ecr.sh                 # ECR build and push
│   └── validation_analysis.py         # Train EDA + Validation importance
├── tests/
│   └── test_api.py                    # API and ONNX parity tests
├── Dockerfile                         # Non-root API image
├── Dockerfile.loadtest                # Separate HTTPX load-test image
├── export_onnx.py                     # XGBoost-to-ONNX conversion and verification
├── predict.py                         # Shared feature preparation and inference helpers
├── train.py                           # Training and temporal split pipeline
├── pyproject.toml                     # Project and dependency-group definition
├── requirements.txt                   # Pinned API runtime export
└── uv.lock                            # Locked dependency graph
```

The existing notebooks were left unchanged. EDA and Validation permutation importance are reproducible through `scripts/validation_analysis.py`.

## Evidence and screenshot checklist

The following screenshots are useful for a capstone submission. Capture the real terminal or AWS console state after running the corresponding command; do not fabricate or edit metrics.


### Captured evidence gallery

The following screenshots document the actual local Kubernetes tests and AWS deployment checks.

<details>
<summary>Kind cluster and load test</summary>

![Kind cluster, API Pods, and non-root identity](docs/screenshots/kind-cluster-nonroot.png)

![Kind load-test results](docs/screenshots/kind-load-test.png)

</details>

<details>
<summary>Horizontal Pod Autoscaler</summary>

![HPA scale-out to four replicas](docs/screenshots/hpa-scale-out.png)

![HPA scale-down to two replicas](docs/screenshots/hpa-scale-down.png)

![HPA scaling events](docs/screenshots/hpa-scaling-events.png)

</details>

<details>
<summary>AWS ECR and ECS deployment</summary>

![ECR published image tags](docs/screenshots/aws-ecr-images.png)

![ECS Express service using api-v2](docs/screenshots/aws-ecs-api-v2.png)

![Public AWS health and prediction endpoints](docs/screenshots/aws-public-api.png)

</details>


<details>
<summary>Local API and Docker evidence</summary>

- [ ] `docker image inspect ... --format 'User={{.Config.User}} OS={{.Os}} Architecture={{.Architecture}}'` showing UID 10001 and `linux/amd64`.
- [ ] `docker exec <container> id` showing `uid=10001(appuser)`.
- [ ] Docker `/health` and `/predict` returning HTTP 200.
- [ ] `pytest -v tests/test_api.py` showing 21 passing tests.
- [ ] ONNX parity test output showing the XGBoost and ONNX probabilities match within tolerance.

</details>

<details>
<summary>Kind and HPA evidence</summary>

- [ ] `kubectl get nodes -o wide` showing the Kind node Ready.
- [ ] `kubectl get pods -l app=rain-tomorrow-api -o wide` showing API Pods Ready.
- [ ] `kubectl exec <api-pod> -- id` showing UID 10001.
- [ ] Load-generator logs showing 749 successful requests and zero failures.
- [ ] `kubectl get hpa rain-tomorrow-api-hpa` during load showing scale-out to 4 replicas and CPU above target.
- [ ] `kubectl describe hpa rain-tomorrow-api-hpa` showing successful scale-out events.
- [ ] A later HPA screenshot showing scale-down to 2 replicas after the load ends.

</details>

<details>
<summary>AWS evidence</summary>

- [ ] ECR image list showing `api-v1` and `api-v2` tags.
- [ ] ECR `api-v2` digest matching `d9c0fdc47f5da8c1931113277647508752db35a67d02ddaef8d7afa5eb28f4fd`.
- [ ] ECS Express service showing `ACTIVE`, task definition revision 3, and image tag `api-v2`.
- [ ] ECS scaling configuration showing 1–2 tasks and CPU target 60%.
- [ ] Public `/health` endpoint returning HTTP 200.
- [ ] Public `/predict` endpoint returning HTTP 200 and the sample response.

</details>

**Security when capturing evidence:** never include AWS access keys, secret keys, session tokens, passwords, private environment files, or credential-helper contents in screenshots or commits. Account identifiers and public service endpoints should only be shown where the submission requires them.

## Limitations

- The API accepts engineered day-D and day-D−1 fields. It does not calculate lag features from a raw weather history request.
- Predictions are limited to the 49 Australian station categories represented in the fitted model.
- Historical class imbalance means accuracy alone can be misleading; false alarms and missed rain must be considered together.
- The reported Test metrics come from one chronological holdout and do not guarantee future operational performance.
- The Linux retraining discrepancy has not been causally explained.
- The cyclic day-of-year result is exploratory and is not part of the deployed baseline.
- Local Kind throughput and latency are environment-specific and should not be treated as AWS performance measurements.
- This API is a project demonstration and is not an official forecast or emergency alert system.

---

## Maintainer notes

- Keep `pyproject.toml` as the source of dependency declarations and `uv.lock` as the locked resolution.
- Regenerate the API `requirements.txt` from the `service` group when runtime dependencies change.
- Keep HTTP load-test dependencies in `Dockerfile.loadtest`, not the production API image.
- Preserve the temporal split, purge dates, day-D/day-D−1 feature logic, saved model artifacts, and Validation-selected threshold unless a deliberate, fully evaluated model revision is made.
- Re-run the API tests and local container checks after changes to validation, feature preparation, preprocessing, or ONNX export.

[Back to top](#rain-tomorrow-australia--ml-prediction-api)
