# 🚖 NYC Uber Demand Prediction — End-to-End MLOps System

[![Python Version](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![DVC](https://img.shields.io/badge/DVC-Data%20Versioning-945DD6?style=for-the-badge&logo=dvc&logoColor=white)](https://dvc.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![DAGsHub](https://img.shields.io/badge/DAGsHub-Remote%20Storage-0055FF?style=for-the-badge)](https://dagshub.com/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![AWS CodeDeploy](https://img.shields.io/badge/AWS-ECR%20%26%20CodeDeploy-232F3E?style=for-the-badge&logo=amazon-aws&logoColor=white)](https://aws.amazon.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?style=for-the-badge&logo=github-actions&logoColor=white)](https://github.com/features/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

An enterprise-grade, end-to-end Machine Learning Operations (**MLOps**) solution designed to forecast ride-hailing demand across New York City in **15-minute discrete intervals**. Built upon NYC Taxi & Limousine Commission (TLC) trip data, this system leverages geospatial clustering, time-series feature engineering, automated data pipelines, continuous experiment tracking, automated model staging, and cloud CI/CD deployment.

---

## 📌 Table of Contents

- [Overview & Problem Statement](#-overview--problem-statement)
- [System Architecture](#-system-architecture)
- [Key Features](#-key-features)
- [Project Structure](#-project-structure)
- [Machine Learning & Engineering Pipeline](#-machine-learning--engineering-pipeline)
  - [1. Scalable Outlier Removal & Ingestion](#1-scalable-outlier-removal--ingestion)
  - [2. Geospatial Segmentation (MiniBatch K-Means)](#2-geospatial-segmentation-minibatch-k-means)
  - [3. Time-Series Aggregation & Resampling](#3-time-series-aggregation--resampling)
  - [4. Advanced Feature Engineering (EWMA & Lags)](#4-advanced-feature-engineering-ewma--lags)
  - [5. Model Training & Evaluation](#5-model-training--evaluation)
- [MLOps: DVC, MLflow & Model Registry](#-mlops-dvc-mlflow--model-registry)
- [CI/CD & Cloud Deployment Pipeline](#-cicd--cloud-deployment-pipeline)
- [Interactive Streamlit Web Dashboard](#-interactive-streamlit-web-dashboard)
- [Local Setup & Installation](#-local-setup--installation)
- [Docker Instructions](#-docker-instructions)
- [Testing & Quality Assurance](#-testing--quality-assurance)
- [Configuration & Hyperparameters](#-configuration--hyperparameters)
- [License & Acknowledgments](#-license--acknowledgments)

---

## 🎯 Overview & Problem Statement

In on-demand urban mobility systems such as Uber and Lyft, demand fluctuates drastically across space and time due to weather, traffic patterns, transit delays, and localized events. Miscalculating demand leads to:
- **Prolonged passenger wait times** and surge dissatisfaction.
- **Driver supply imbalance**, causing uncompensated deadhead miles.
- **Suboptimal fleet utilization** across metropolitan clusters.

### Solution
This project partitions New York City into **30 distinct geospatial operating clusters** and models demand as a rolling time-series regression task. The system provides real-time demand forecasts for the upcoming 15-minute window, empowering dispatch platforms and drivers to proactively rebalance supply.

---

## 🏗 System Architecture

```mermaid
flowchart TD
    subgraph Data_Pipeline["1. Data & Feature Pipeline (DVC)"]
        RawData["Raw NYC TLC Trip Records"] --> DataIngestion["src/data/data_ingestion.py\n(Dask Outlier Filtering)"]
        DataIngestion --> CleanData["data/interim/df_without_outliers.csv"]
        CleanData --> ExtractFeatures["src/features/extract_features.py\n(MiniBatch K-Means & EWMA)"]
        ExtractFeatures --> FeatureProcessing["src/features/feature_processing.py\n(Lag Features & Temporal Split)"]
        FeatureProcessing --> TrainTest["train.csv & test.csv"]
    end

    subgraph Model_Pipeline["2. Training & MLOps Pipeline"]
        TrainTest --> Train["src/models/train.py\n(ColumnTransformer + Regressor)"]
        Train --> Artifacts["Serialized Artifacts\n(scaler, kmeans, encoder, model)"]
        Artifacts --> Evaluate["src/models/evaluate.py\n(MAPE Evaluation)"]
        Evaluate --> MLflow["MLflow & DAGsHub Tracking\n(Params, Metrics, Signatures)"]
        MLflow --> Registry["MLflow Model Registry\n(Staging)"]
    end

    subgraph CI_CD["3. Automated CI/CD (GitHub Actions)"]
        Commit["Git Push"] --> GHAction["CI/CD Runner"]
        GHAction --> DVCPull["dvc pull (AWS S3)"]
        DVCPull --> PytestReg["pytest tests/test_model_registry.py"]
        PytestReg --> PytestPerf["pytest tests/test_model_performance.py\n(Assert MAPE <= 0.10)"]
        PytestPerf --> Promote["python promote_model.py\n(Promote to Production)"]
        Promote --> DockerBuild["Build & Tag Docker Image"]
        DockerBuild --> ECR["Push Image to Amazon ECR"]
        ECR --> CodeDeploy["AWS CodeDeploy Deploy to EC2"]
    end

    subgraph Serving["4. Live Prediction & UI"]
        CodeDeploy --> StreamlitApp["Streamlit Dashboard (Port 8000)\nNYC Map & Neighbor Forecasts"]
    end
```

---

## ✨ Key Features

- **Scalable Out-of-Core Processing**: Uses **Dask** to process large-scale NYC TLC trip records without running out of RAM.
- **Geographic Partitioning**: Clusters coordinates into **30 macro-regions** using `MiniBatchKMeans` with incremental partial fitting.
- **Leakage-Free Time Series Engineering**: 
  - 15-minute regularized temporal resampling.
  - **Exponentially Weighted Moving Average (EWMA)** shifted by 1 step to model momentum without lookahead bias.
  - **Autoregressive Lag Features** ($t-15\text{m}, t-30\text{m}, t-45\text{m}, t-60\text{m}$).
- **Reproducible Data Pipelines**: Full 5-stage **DVC pipeline** linking data, parameters, code dependencies, and model outputs.
- **Centralized Experiment Tracking**: Seamless logging of hyperparameters, MAPE metrics, dataset artifacts, and model signatures to **MLflow** hosted on **DAGsHub**.
- **Automated Quality Gates**: CI/CD runs unit/integration tests to ensure model inference error does not breach the strict production threshold ($\text{MAPE} \le 10\%$).
- **Zero-Downtime Deployment**: Continuous Delivery pipeline building Docker containers, publishing to **Amazon ECR**, and orchestrating rolling deployment on **AWS EC2 via AWS CodeDeploy**.
- **Interactive Geospatial Dashboard**: A **Streamlit** web app allowing users to inspect full NYC demand or isolate the **9 closest geographic neighbors** relative to any simulated coordinate.

---

## 📂 Project Structure

```text
├── .dvc/                   <- DVC configuration and remote storage definitions
├── .github/
│   └── workflows/
│       └── ci_cd.yaml      <- GitHub Actions CI/CD automation workflow
├── data/
│   ├── external/           <- Plotting metadata & external references (DVC tracked)
│   ├── interim/            <- Cleaned intermediate datasets without outliers
│   └── processed/          <- Canonical datasets (train.csv, test.csv, resampled_data.csv)
├── deploy/
│   └── scripts/
│       ├── install_dependencies.sh <- EC2 provisioning script (Docker, AWS CLI)
│       └── start_docker.sh         <- Container lifecycle & ECR run script
├── docs/                   <- Sphinx documentation configuration and source
├── models/                 <- Trained serialized models & transformers (.joblib)
├── notebooks/              <- Jupyter notebooks for exploratory data analysis
│   ├── Breaking_NYC_to_Regions.ipynb
│   ├── Creating-Historical-Data.ipynb
│   ├── EDA-Demand-Prediction.ipynb
│   ├── Model-Selection.ipynb
│   ├── Plot-Map.ipynb
│   └── Training-Baseline-Model.ipynb
├── reports/                <- Analysis reports and figures
├── src/                    <- Source code for end-to-end pipeline
│   ├── data/
│   │   └── data_ingestion.py       <- Dask-powered data filtering and outlier removal
│   ├── features/
│   │   ├── extract_features.py     <- K-Means region assignment, resampling, EWMA
│   │   └── feature_processing.py   <- Lag generation, temporal encoding, train/test split
│   ├── models/
│   │   ├── train.py                <- ColumnTransformer and model fitting
│   │   ├── evaluate.py             <- Model evaluation and MLflow tracking
│   │   └── register_model.py       <- Model registration in MLflow registry
│   └── visualization/
│       └── visualize.py            <- Custom plotting utilities
├── app.py                  <- Streamlit interactive web application
├── appspec.yml             <- AWS CodeDeploy configuration
├── Dockerfile              <- Container configuration for production serving
├── dvc.lock                <- DVC pipeline state and file checksums
├── dvc.yaml                <- DVC 5-stage pipeline specification
├── params.yaml             <- Hyperparameter definitions for DVC stages
├── promote_model.py        <- Automated model promotion script (Staging -> Production)
├── requirements.txt        <- Comprehensive dependencies
├── requirements-dev.txt    <- Lightweight dependencies for CI/CD runners
├── requirements-docker.txt <- Production container dependencies
└── tests/
    ├── test_model_performance.py   <- Performance threshold tests (MAPE <= 0.1)
    └── test_model_registry.py      <- Model registry validation tests
```

---

## 🔬 Machine Learning & Engineering Pipeline

### 1. Scalable Outlier Removal & Ingestion
[`src/data/data_ingestion.py`](src/data/data_ingestion.py) employs Dask dataframes to process high-volume NYC taxi trip data. Outliers are filtered using realistic bounding rules:
- **Latitude Boundary**: $40.60 \le \text{lat} \le 40.85$
- **Longitude Boundary**: $-74.05 \le \text{lon} \le -73.70$
- **Fare Amount**: $\$0.50 \le \text{fare} \le \$81.00$
- **Trip Distance**: $0.25 \le \text{distance} \le 24.43\text{ miles}$

### 2. Geospatial Segmentation (MiniBatch K-Means)
[`src/features/extract_features.py`](src/features/extract_features.py) groups the continuous coordinate space into discrete zones:
- Coordinates are normalized using `StandardScaler` (`models/scaler.joblib`).
- Incremental partial fitting of `MiniBatchKMeans` with $K=30$ clusters (`models/mb_kmeans.joblib`) maps each pickup to a designated `region`.

### 3. Time-Series Aggregation & Resampling
- Pickups within each region are resampled into uniform **15-minute intervals** (`resample("15min")`).
- Zero-demand intervals are replaced with an $\epsilon = 10$ smoothing factor to maintain continuity and prevent undefined division in percentage error calculations.

### 4. Advanced Feature Engineering (EWMA & Lags)
[`src/features/feature_processing.py`](src/features/feature_processing.py) builds features that capture short-term velocity and periodic trends:
- **Exponentially Weighted Moving Average (EWMA)** with decay rate $\alpha = 0.4$, shifted by 1 interval to eliminate lookahead bias:
  $$\text{EWMA}_t = \alpha \cdot X_{t-1} + (1 - \alpha) \cdot \text{EWMA}_{t-1}$$
- **Autoregressive Lags**: $\text{lag}_1 (t-15\text{m})$, $\text{lag}_2 (t-30\text{m})$, $\text{lag}_3 (t-45\text{m})$, $\text{lag}_4 (t-60\text{m})$.
- **Temporal Encodings**: `day_of_week` (0–6) and `month`.
- **Temporal Split**: Months 1 and 2 are allocated to `train.csv`; Month 3 is reserved for out-of-time evaluation in `test.csv`.

### 5. Model Training & Evaluation
[`src/models/train.py`](src/models/train.py) & [`src/models/evaluate.py`](src/models/evaluate.py):
- Categorical features (`region`, `day_of_week`) are one-hot encoded via `ColumnTransformer` with `drop="first"`.
- Continuous regressors predict future 15-minute volume.
- Metric: **Mean Absolute Percentage Error (MAPE)**:
  $$\text{MAPE} = \frac{100\%}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{y_i}\right|$$

---

## 📊 MLOps: DVC, MLflow & Model Registry

### DVC Reproducibility
The entire feature extraction and training pipeline is defined as a directed acyclic graph (DAG) in [`dvc.yaml`](dvc.yaml):
```bash
# Execute or reproduce the pipeline
dvc repro
```
Artifacts and processed datasets are tracked and pushed to remote cloud storage:
```bash
dvc push
dvc pull
```

### MLflow & DAGsHub Tracking
During `evaluate.py`:
- Model hyperparameters, input dataset signatures, and validation MAPE metrics are logged to MLflow.
- The model pipeline is registered in the **MLflow Model Registry** under `uber_demand_prediction_model`.
- Successful runs place candidates in the `Staging` environment, ready for automated promotion tests.

---

## 🚀 CI/CD & Cloud Deployment Pipeline

The workflow in [`.github/workflows/ci_cd.yaml`](.github/workflows/ci_cd.yaml) automates validation and deployment on every commit to `main`:

```text
  ┌─────────────────────────────────────────────────────────────┐
  │                 GitHub Actions Runner                       │
  ├─────────────────────────────────────────────────────────────┤
  │ 1. Checkout repository & setup Python 3.12                  │
  │ 2. Authenticate AWS credentials                             │
  │ 3. DVC Pull: Download test datasets & models from S3        │
  │ 4. Run Pytest: Test Model Registry & Performance Thresholds │
  │ 5. Model Promotion: Transition model from Staging to Prod   │
  │ 6. Docker: Build, tag & push image to Amazon ECR            │
  │ 7. Package CodeDeploy bundle (appspec.yml + scripts) to S3  │
  │ 8. Trigger AWS CodeDeploy to update running EC2 instances   │
  └─────────────────────────────────────────────────────────────┘
```

### Required GitHub Secrets
To execute the automated deployment pipeline, configure the following secrets in your repository settings:
- `AWS_ACCESS_KEY_ID`: IAM user access key.
- `AWS_SECRET_ACCESS_KEY`: IAM user secret key.
- `ECR_REPOSITORY_URI`: Full Amazon ECR repository URI (e.g., `<account_id>.dkr.ecr.<region>.amazonaws.com/<repo_name>`).
- `DAGSHUB_TOKEN`: DAGsHub access token for MLflow registry authentication.

---

## 🖥 Interactive Streamlit Web Dashboard

The web app in [`app.py`](app.py) provides an intuitive operations command center:

- **Temporal Selector**: Pick any operational date and time to project the immediate $+15\text{ minute}$ window demand.
- **Geographic Simulator**: Samples realistic NYC latitude/longitude pickup coordinates.
- **Centroid Distance Matching**: Automatically calculates Euclidean distance to cluster centroids and identifies the active `Region ID`.
- **Dual Map Views**:
  - **Complete NYC Map**: Full view of all 30 partitioned regions with color-coded demand densities.
  - **Neighborhood Regions View**: Filters and highlights the **9 nearest neighboring regions** around the user's current coordinate to facilitate localized driver routing.
- **Dynamic Demand Legend**: Real-time breakdown of predicted ride pickups per region.

---

## 💻 Local Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/ZeeshanAhmad85/Uber_Demand_Prediction.git
cd Uber_Demand_Prediction
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Fetch Versioned Data & Models via DVC
Ensure your cloud credentials or remote storage endpoints are configured, then run:
```bash
dvc pull
```

### 5. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🐳 Docker Instructions

### Build the Image
```bash
docker build -t uber-demand-prediction:latest .
```

### Run the Container
```bash
docker run -d \
  -p 8000:8000 \
  -e DAGSHUB_USER_TOKEN="<your_dagshub_token>" \
  --name uber-demand-app \
  uber-demand-prediction:latest
```
Access the dashboard at `http://localhost:8000`.

---

## 🧪 Testing & Quality Assurance

Unit and regression tests ensure that serialized models meet strict accuracy criteria before entering production:

```bash
# Run model registry accessibility checks
pytest tests/test_model_registry.py

# Run model performance benchmark (validates MAPE <= 0.10)
pytest tests/test_model_performance.py
```

---

## ⚙️ Configuration & Hyperparameters

Global pipeline parameters are centralized in [`params.yaml`](params.yaml):

```yaml
extract_features:
  mini_batch_kmeans:
    n_clusters: 30       # Total NYC macro-regions
    n_init: 10           # Number of random initializations
    random_state: 42     # Seed for reproducibility
  ewma:
    alpha: 0.4           # Exponential smoothing weight factor
```

---

## 📄 License & Acknowledgments

- **Dataset**: Trip record data provided by the [NYC Taxi and Limousine Commission (TLC)](https://www1.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
- **Template**: Inspired by the [Cookiecutter Data Science](https://drivendata.github.io/cookiecutter-data-science/) structure.
- **License**: Released under the [MIT License](LICENSE).
