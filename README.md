# 🏭 MLOps Jenkins Shared Library CI/CD Project (JSLCD)

> **Industrial IoT machine efficiency classification — trained with Logistic Regression on 100,000 time-series records and deployed via a 4-stage Jenkins Shared Library CI/CD pipeline to Kubernetes**
>
> A production-grade MLOps system where the CI/CD pipeline is built with reusable Jenkins Shared Library steps (`gitCheckout`, `dockerBuildAndPush`, `installKubectl`, `k8sDeploy`) — promoting pipeline code reuse across projects. The Flask app classifies machine operational efficiency as High / Medium / Low from 14 IoT sensor and operational features.

---

<div align="center">

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue?logo=python)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Model-LogisticRegression-orange)](https://scikit-learn.org/)
[![Jenkins](https://img.shields.io/badge/CI%2FCD-Jenkins%20Shared%20Library-D24939?logo=jenkins)](https://www.jenkins.io/)
[![Docker](https://img.shields.io/badge/Container-Docker%20Hub-2496ED?logo=docker)](https://hub.docker.com/)
[![Kubernetes](https://img.shields.io/badge/Deploy-Kubernetes-326CE5?logo=kubernetes)](https://kubernetes.io/)
[![Flask](https://img.shields.io/badge/Serving-Flask-black?logo=flask)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## 📊 Project Slides

👉 **[View the Project Presentation (PPTX)](https://docs.google.com/presentation/d/1Om1Pcu8kZ3FFqKLLGwNR9wORnhKN0XBb/edit?usp=sharing&ouid=117459468470211543781&rtpof=true&sd=true)**

---

## 📋 Table of Contents

| # | Section |
|---|---------|
| 1 | [Problem Statement](#1-problem-statement) |
| 2 | [Project Overview](#2-project-overview) |
| 3 | [Tech Stack](#3-tech-stack) |
| 4 | [System Architecture](#4-system-architecture) |
| 5 | [Repository Structure](#5-repository-structure) |
| 6 | [Dataset & Features](#6-dataset--features) |
| 7 | [Credentials & Configuration to Update](#7-credentials--configuration-to-update) |
| 8 | [ML Pipeline — Training](#8-ml-pipeline--training) |
| 9 | [Jenkins Shared Library CI/CD Pipeline](#9-jenkins-shared-library-cicd-pipeline) |
| 10 | [Kubernetes Deployment](#10-kubernetes-deployment) |
| 11 | [Flask Serving Application](#11-flask-serving-application) |
| 12 | [How to Replicate — Full Setup Guide](#12-how-to-replicate--full-setup-guide) |
| 13 | [Business Applications & Other Domains](#13-business-applications--other-domains) |
| 14 | [How to Improve This Project](#14-how-to-improve-this-project) |
| 15 | [Troubleshooting](#15-troubleshooting) |
| 16 | [Glossary](#16-glossary) |

---

## 1. Problem Statement

### What problem are we solving?

Manufacturing and industrial operations generate continuous time-series sensor data at minute-level granularity — temperature, vibration, power consumption, network latency, defect rates, and more. Manually monitoring this data to assess machine efficiency is impractical at scale. A real-time classifier that can label equipment operational state as **High**, **Medium**, or **Low** efficiency enables proactive maintenance scheduling, energy optimisation, and production throughput improvement.

Beyond the ML problem, the CI/CD challenge is equally important: how do you build a Jenkins pipeline that is **reusable across projects** rather than duplicating pipeline logic in every repository? Jenkins Shared Libraries solve this by centralising common pipeline steps — checkout, build, push, deploy — into a shared library that any Jenkinsfile can import with a single `@Library` annotation.

### What does JSLCD answer?

> *"Given 14 real-time operational and sensor readings from an industrial machine — is it operating at High, Medium, or Low efficiency right now?"*

---

## 2. Project Overview

| Aspect | Detail |
|--------|--------|
| **Dataset** | Industrial IoT machine efficiency — 100,000 minute-level records |
| **Task** | Multiclass classification: High / Medium / Low efficiency |
| **Class distribution** | Low 77,825 (77.8%) · Medium 19,189 (19.2%) · High 2,986 (3.0%) |
| **Features** | 14 after feature engineering (10 sensor + 4 temporal) |
| **Preprocessing** | Timestamp decomposition · LabelEncoder · StandardScaler |
| **Model** | LogisticRegression(max_iter=1000, random_state=42) |
| **Test accuracy** | **91.7%** (weighted F1: 0.92) |
| **Top feature** | Error_Rate_% (permutation importance 0.2349) — 2× more important than #2 |
| **Serving** | Flask on port 5000 — 14-feature HTML form → High/Medium/Low label |
| **Container** | Docker — `python:3.11` — pushed to Docker Hub |
| **CI/CD** | Jenkins 4-stage Shared Library pipeline |
| **Deployment** | Kubernetes Deployment + NodePort Service (port 30080) |
| **Shared library** | `@Library('jenkins-shared')` — `gitCheckout`, `dockerBuildAndPush`, `installKubectl`, `k8sDeploy` |

---

## 3. Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Language** | Python 3.11 | Core language |
| **ML** | Scikit-learn (`LogisticRegression`) | Classifier with StandardScaler |
| **Data** | Pandas, NumPy | Loading, EDA, feature engineering |
| **Feature importance** | `sklearn.inspection.permutation_importance` | Identifies top predictive features |
| **Serialisation** | joblib | Save/load `model.pkl` + `scaler.pkl` |
| **Web framework** | Flask | Serve prediction form at port 5000 |
| **Templating** | Jinja2 / HTML | `index.html` form + `style.css` |
| **Containerisation** | Docker (`python:3.11`) | Build + push to Docker Hub |
| **CI/CD** | Jenkins Shared Library | Reusable `@Library('jenkins-shared')` pipeline |
| **Source control trigger** | GitHub webhook | Triggers Jenkins on push to `main` |
| **Container registry** | Docker Hub | Stores versioned images (`flask-app:latest`) |
| **Orchestration** | Kubernetes | Deploys 1-replica Deployment + NodePort Service |
| **Logging** | Python `logging` | Daily log files in `logs/` |
| **Packaging** | `setup.py` | Installs project as editable package |

---

## 4. System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         ML PIPELINE                                 │
│                                                                     │
│  artifacts/raw/data.csv (100,000 rows)                              │
│         │                                                           │
│  DataProcessing:                                                    │
│    Timestamp → Year/Month/Day/Hour                                  │
│    Drop Timestamp + Machine_ID                                       │
│    LabelEncoder: Operation_Mode + Efficiency_Status                 │
│    StandardScaler → fit on X_train                                  │
│    → X_train/X_test/y_train/y_test .pkl + scaler.pkl               │
│         │                                                           │
│  ModelTraining:                                                     │
│    LogisticRegression(max_iter=1000).fit()                          │
│    Evaluate: accuracy/precision/recall/F1                           │
│    → artifacts/models/model.pkl                                     │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
                     git push origin main
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│              JENKINS SHARED LIBRARY CI/CD PIPELINE                  │
│              @Library('jenkins-shared')                             │
│                                                                     │
│  Stage 1: Checkout                                                  │
│    gitCheckout(repo_url, branch, credentials)                       │
│                                                                     │
│  Stage 2: Build & Push Image                                        │
│    dockerBuildAndPush(DOCKER_REPO, dockerhub-token)                 │
│    → tanmoy/jenkins-shared-mlops-project:latest                │
│                                                                     │
│  Stage 3: Install Kubectl                                           │
│    installKubectl()                                                 │
│                                                                     │
│  Stage 4: Deploy to Kubernetes                                      │
│    k8sDeploy(kubeconfig)                                            │
│    → kubectl apply -f k8s/                                          │
└──────────────────────────────┬──────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────┐
│                   KUBERNETES CLUSTER                                 │
│                                                                     │
│  Deployment: flask-deployment (1 replica)                           │
│  Image: <your-dockerhub>/jenkins-shared-mlops-project:latest       │
│  Container port: 5000                                               │
│                                                                     │
│  Service: flask-service (NodePort)                                  │
│  port 5000 → targetPort 5000 → nodePort 30080                     │
│                                                                     │
│  Access: http://<node-ip>:30080                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 5. Repository Structure

```
MLOPS-Jenkins-Shared-Library-CI-CD-Project/
│
├── src/                              # ML pipeline components
│   ├── __init__.py
│   ├── logger.py                     # get_logger() — daily log file in logs/
│   ├── custom_exception.py           # CustomException with file + line traceback
│   ├── data_processing.py            # DataProcessing — load, engineer, scale, split, save
│   └── model_training.py             # ModelTraining — LogisticRegression, eval, save
│
├── pipeline/
│   └── training_pipeline.py          # Entry point: DataProcessing → ModelTraining
│
├── artifacts/
│   ├── raw/data.csv                  # Source: 100,000-row IoT sensor dataset
│   ├── processed/                    # X_train/X_test/y_train/y_test .pkl + scaler.pkl
│   └── models/model.pkl              # Trained LogisticRegression classifier
│
├── notebook/
│   └── notebook.ipynb                # EDA, feature engineering, training, permutation importance
│
├── templates/
│   └── index.html                    # Flask prediction form (Jinja2)
│
├── static/
│   └── style.css                     # Form styling
│
├── application.py                    # Flask app — 14-feature form → High/Medium/Low
│
├── k8s/
│   ├── deployment.yaml               # Kubernetes Deployment (1 replica, port 5000)
│   └── service.yaml                  # NodePort Service (port 30080)
│
├── Jenkinsfile                       # 4-stage pipeline using @Library('jenkins-shared')
├── Dockerfile                        # python:3.11 · pip install -e . · EXPOSE 5000
├── requirements.txt                  # pandas, numpy, sklearn, flask, joblib, matplotlib, seaborn
└── setup.py                          # Package: MLOPS-Jenkins-Shared-Library-CI-CD-Project
```

---

## 6. Dataset & Features

### Dataset

| Property | Detail |
|----------|--------|
| **File** | `artifacts/raw/data.csv` |
| **Rows** | 100,000 minute-level machine observations |
| **Original columns** | 13 (Timestamp, Machine_ID + 10 sensor metrics + target) |
| **Machines** | IDs 1–50 (inferred from sample) |
| **Date range** | Starting 2024-01-01 00:00:00 at 1-minute intervals |
| **Target** | `Efficiency_Status` — High / Medium / Low |

### Class Distribution (Severely Imbalanced)

```
Low       77,825  (77.8%)   ← dominant class
Medium    19,189  (19.2%)
High       2,986  ( 3.0%)   ← rarest — most operationally critical
```

Encoded by LabelEncoder: High→0 · Low→1 · Medium→2

### Feature Set (14 model inputs)

| # | Feature | Type | Description |
|---|---------|------|-------------|
| 1 | `Operation_Mode` | Categorical (encoded) | Active / Idle operating state |
| 2 | `Temperature_C` | Numeric | Machine temperature in Celsius |
| 3 | `Vibration_Hz` | Numeric | Vibration frequency in Hertz |
| 4 | `Power_Consumption_kW` | Numeric | Power draw in kilowatts |
| 5 | `Network_Latency_ms` | Numeric | Network response time in milliseconds |
| 6 | `Packet_Loss_%` | Numeric | Network packet loss percentage |
| 7 | `Quality_Control_Defect_Rate_%` | Numeric | Defect rate from QC monitoring |
| 8 | `Production_Speed_units_per_hr` | Numeric | Output units per hour |
| 9 | `Predictive_Maintenance_Score` | Numeric | Maintenance health score |
| 10 | `Error_Rate_%` | Numeric | **#1 feature** — system error percentage |
| 11 | `Year` | Temporal | Extracted from Timestamp |
| 12 | `Month` | Temporal | Extracted from Timestamp |
| 13 | `Day` | Temporal | Extracted from Timestamp |
| 14 | `Hour` | Temporal | Extracted from Timestamp |

### Permutation Feature Importance

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | `Error_Rate_%` | **0.2349** — dominant driver |
| 2 | `Production_Speed_units_per_hr` | 0.1177 — half the weight of #1 |
| 3 | `Network_Latency_ms` | 0.0002 |
| 4–14 | All others | < 0.0002 |

`Error_Rate_%` dominates with 2× the importance of the second-ranked feature, confirming that system error rate is the primary signal for machine efficiency classification. Features 3–14 have near-zero permutation importance, suggesting the model primarily relies on error rate and production speed.

---

## 7. Credentials & Configuration to Update

### 7.1 `Jenkinsfile` — Docker Hub Repository

```groovy
// CURRENT
environment {
    DOCKER_REPO = "tanmoy/jenkins-shared-mlops-project"
}

// CHANGE TO your Docker Hub username:
environment {
    DOCKER_REPO = "<your-dockerhub-username>/jenkins-shared-mlops-project"
}
```

### 7.2 `k8s/deployment.yaml` — Container Image

```yaml
# CURRENT 
image: tanmoy/jenkins-shared-mlops-project:latest

# CHANGE TO your Docker Hub image:
image: <your-dockerhub-username>/jenkins-shared-mlops-project:latest
```

### 7.3 `Jenkinsfile` — GitHub Repository URL

```groovy
// CURRENT 
gitCheckout('https://github.com/sahatanmoyofficial/MLOPS-Jenkins-Shared-Library-CI-CD-Project.git','*/main','github-token')

// CHANGE TO your repository:
gitCheckout('https://github.com/<your-username>/<your-repo>.git','*/main','github-token')
```

### 7.4 Jenkins Credentials to Configure

In the Jenkins UI (Manage Jenkins → Credentials), add:

| Credential ID | Type | Value |
|---------------|------|-------|
| `github-token` | Secret text / Username+Password | Your GitHub personal access token |
| `dockerhub-token` | Username + Password | Your Docker Hub username + token |
| `kubeconfig` | Secret file | Your `~/.kube/config` file |

### 7.5 Jenkins Shared Library — Separate Repository

The `@Library('jenkins-shared')` annotation loads from a **separate repository** not included here. You must:

1. Create a repository named `jenkins-shared` (or configure the name in Jenkins)
2. Implement the four shared library steps:
   - `vars/gitCheckout.groovy`
   - `vars/dockerBuildAndPush.groovy`
   - `vars/installKubectl.groovy`
   - `vars/k8sDeploy.groovy`
3. Register the library in Jenkins: Manage Jenkins → Configure System → Global Pipeline Libraries

---

## 8. ML Pipeline — Training

### DataProcessing (`src/data_processing.py`)

The processing pipeline runs three sequential steps via `DataProcessing.run()`:

**Step 1: `preprocess()`**
- Parse `Timestamp` → datetime → extract `Year`, `Month`, `Day`, `Hour`
- Drop `Timestamp` and `Machine_ID` (not predictive)
- Cast `Operation_Mode` and `Efficiency_Status` to category dtype
- LabelEncode both categorical columns:
  - `Operation_Mode`: Active/Idle → integer
  - `Efficiency_Status` (target): High→0 · Low→1 · Medium→2

**Step 2: `split_and_scale_and_save()`**
- Select 14 features (10 sensor + 4 temporal)
- Fit `StandardScaler` on X training set only
- `train_test_split(test_size=0.2, random_state=42, stratify=y)`
- Save to `artifacts/processed/`:
  - `X_train.pkl`, `X_test.pkl`, `y_train.pkl`, `y_test.pkl`
  - `scaler.pkl` — used at inference time in `application.py`

### ModelTraining (`src/model_training.py`)

```python
clf = LogisticRegression(random_state=42, max_iter=1000)
clf.fit(X_train, y_train)
```

`max_iter=1000` ensures convergence on the large dataset (default 100 is insufficient).

**Evaluation metrics (weighted average):**

| Metric | Score |
|--------|-------|
| **Accuracy** | **91.7%** |
| Precision (weighted) | 0.91 |
| Recall (weighted) | 0.92 |
| F1-score (weighted) | 0.92 |

**Per-class performance:**

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| High (0) | 0.85 | 0.83 | 0.84 | 597 |
| Low (1) | 0.95 | 0.96 | 0.95 | 15,565 |
| Medium (2) | 0.80 | 0.76 | 0.78 | 3,838 |

Despite 77.8% class imbalance, Logistic Regression achieves strong weighted metrics because the dominant `Low` class is well-separated. However, the rare `High` class (3.0%) has F1 = 0.84 — lower than the overall weighted average. Class weighting (`class_weight='balanced'`) would improve High and Medium recall.

---

## 9. Jenkins Shared Library CI/CD Pipeline

### What is a Jenkins Shared Library?

A Jenkins Shared Library is a separate Git repository containing reusable pipeline step definitions. Rather than repeating `sh 'docker build ...'` in every project's Jenkinsfile, you define `dockerBuildAndPush()` once in the library and call it from any pipeline.

```
jenkins-shared/                    ← separate repo (not this project)
  vars/
    gitCheckout.groovy             ← def call(url, branch, credId)
    dockerBuildAndPush.groovy      ← def call(repo, credId)
    installKubectl.groovy          ← def call()
    k8sDeploy.groovy               ← def call(credId)
```

### The Jenkinsfile

```groovy
@Library('jenkins-shared') _                // Import the shared library

pipeline {
    agent any
    environment {
        DOCKER_REPO = "tanmoy/jenkins-shared-mlops-project"  // ← UPDATE THIS
    }
    stages {
        stage('Checkout') {
            steps {
                gitCheckout(                  // Shared library step
                    'https://github.com/sahatanmoyofficial/MLOPS-Jenkins-Shared-Library-CI-CD-Project.git',  // ← UPDATE
                    '*/main',
                    'github-token'            // Jenkins credential ID
                )
            }
        }
        stage('Build & Push Image') {
            steps {
                dockerBuildAndPush(DOCKER_REPO, 'dockerhub-token')  // Shared step
            }
        }
        stage('Install Kubectl') {
            steps {
                installKubectl()              // Shared step — installs kubectl on agent
            }
        }
        stage('Deploy to Kubernetes') {
            steps {
                k8sDeploy('kubeconfig')       // Shared step — kubectl apply -f k8s/
            }
        }
    }
}
```

### Pipeline Flow

```
git push origin main
         │
   Jenkins webhook triggered
         │
Stage 1: Checkout
    gitCheckout() → clones repo at */main branch using github-token credential
         │
Stage 2: Build & Push Image
    dockerBuildAndPush() → docker build -t DOCKER_REPO:latest .
                         → docker push DOCKER_REPO:latest
         │
Stage 3: Install Kubectl
    installKubectl() → installs kubectl CLI on Jenkins agent if not present
         │
Stage 4: Deploy to Kubernetes
    k8sDeploy() → kubectl apply -f k8s/deployment.yaml
                → kubectl apply -f k8s/service.yaml
                (using kubeconfig credential from Jenkins)
```

### Shared Library Step Responsibilities

| Step | What it does |
|------|-------------|
| `gitCheckout(url, branch, credId)` | Clones the specified Git repo at the given branch using stored credentials |
| `dockerBuildAndPush(repo, credId)` | Builds Docker image from Dockerfile, tags as `repo:latest`, authenticates with Docker Hub, pushes |
| `installKubectl()` | Downloads and installs the `kubectl` binary on the Jenkins build agent |
| `k8sDeploy(credId)` | Configures kubeconfig from Jenkins credentials, runs `kubectl apply -f k8s/` |

### Why Shared Libraries?

| Without Shared Library | With Shared Library |
|------------------------|---------------------|
| Every project duplicates 50+ lines of pipeline logic | Every project has a clean 25-line Jenkinsfile |
| Bug fix must be applied to every project's Jenkinsfile | Fix once in the library — all projects inherit the fix |
| No consistency across teams | Enforced standards — same checkout/build/deploy patterns everywhere |
| Hard to test pipeline steps | Library steps can be unit-tested independently |

---

## 10. Kubernetes Deployment

### `k8s/deployment.yaml`

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: flask-deployment
spec:
  replicas: 1
  selector:
    matchLabels:
      app: flask-app
  template:
    spec:
      containers:
        - name: flask-container
          image: tanmoy/jenkins-shared-mlops-project:latest  # ← UPDATE
          ports:
            - containerPort: 5000
```

### `k8s/service.yaml`

```yaml
apiVersion: v1
kind: Service
metadata:
  name: flask-service
spec:
  type: NodePort
  selector:
    app: flask-app
  ports:
    - port: 5000
      targetPort: 5000
      nodePort: 30080
```

The NodePort service exposes the Flask app at `http://<node-ip>:30080` on any node in the cluster.

### Access After Deployment

```bash
# Verify pods are running
kubectl get pods -l app=flask-app

# Get node IP (minikube)
minikube ip

# Access the app
http://<node-ip>:30080
```

---

## 11. Flask Serving Application

### `application.py`

The Flask app loads both `model.pkl` and `scaler.pkl` at startup, then applies the scaler at inference time — ensuring the same StandardScaler fit on training data is applied to every prediction:

```python
model  = joblib.load("artifacts/models/model.pkl")
scaler = joblib.load("artifacts/processed/scaler.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        input_data = [float(request.form[feature]) for feature in FEATURES]
        input_array = np.array(input_data).reshape(1, -1)
        scaled_array = scaler.transform(input_array)     # ← applies saved scaler
        pred = model.predict(scaled_array)[0]
        prediction = LABELS.get(pred, "Unknown")
         # 0→"High", 1→"Low", 2→"Medium"
```

### Label Mapping

| Model output | Display label |
|--------------|--------------|
| `0` | High |
| `1` | Low |
| `2` | Medium |

---

## 12. How to Replicate — Full Setup Guide

### Prerequisites

- Python 3.11+
- Docker Desktop
- Jenkins (local or hosted) with Docker + Kubernetes plugins
- Kubernetes cluster (minikube / kind)
- `kubectl` configured

---

### Step 1 — Install Dependencies

```bash
pip install -e .
```

---

### Step 2 — Train the Model

```bash
python pipeline/training_pipeline.py
# Generates:
#   artifacts/processed/X_train.pkl  X_test.pkl  y_train.pkl  y_test.pkl  scaler.pkl
#   artifacts/models/model.pkl
```

---

### Step 3 — Test Flask Locally

```bash
python application.py
# http://localhost:5000 — enter 14 feature values → get High/Medium/Low
```

---

### Step 4 — Build Docker Image

```bash
docker build -t <your-username>/jenkins-shared-mlops-project:latest .
docker push <your-username>/jenkins-shared-mlops-project:latest
```

---

### Step 5 — Set Up Jenkins Shared Library

1. Create a `jenkins-shared` repo with `vars/` directory containing the four `.groovy` step files
2. In Jenkins: Manage Jenkins → Configure System → Global Pipeline Libraries
3. Name: `jenkins-shared`, Default version: `main`, Retrieval: Modern SCM → Git → your repo URL

---

### Step 6 — Configure Jenkins Credentials

Add three credentials in Jenkins (Manage Jenkins → Credentials):
- `github-token` — GitHub personal access token
- `dockerhub-token` — Docker Hub username + access token
- `kubeconfig` — your `~/.kube/config` as a Secret File

---

### Step 7 — Create Jenkins Pipeline Job

1. New Item → Pipeline
2. Definition: Pipeline script from SCM → Git → your repo URL
3. Branches: `*/main`
4. Script path: `Jenkinsfile`
5. Save → Build Now

---

### Step 8 — Deploy to Kubernetes Manually (without Jenkins)

```bash
# Update image in k8s/deployment.yaml first
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl get pods
# Access: http://<node-ip>:30080
```

---

## 13. Business Applications & Other Domains

### Primary Use Case — Industrial IoT Efficiency Monitoring

| Stakeholder | Value |
|-------------|-------|
| **Operations managers** | Real-time dashboard flagging machines in Low efficiency state |
| **Maintenance teams** | Proactive scheduling based on predicted efficiency drop |
| **Energy managers** | Identify machines in Low efficiency with high power draw |
| **Quality teams** | Correlate efficiency state with defect rate trends |
| **Production planners** | Adjust throughput targets based on predicted efficiency class |

### The CI/CD Architecture Generalises

The Jenkins Shared Library pattern applies to any ML project team managing multiple pipelines:

| Pattern | Value |
|---------|-------|
| Shared `gitCheckout` | Standardised Git credentials and branch strategy across all projects |
| Shared `dockerBuildAndPush` | Consistent tagging, registry, and build caching strategy |
| Shared `k8sDeploy` | Enforced namespace, resource limits, and rollout strategy |
| Shared library versioning | Pin projects to library version `v1.2.0`; test `main` in staging |

The ML model itself could be retargeted to:

| Domain | Target | Analogous features |
|--------|--------|--------------------|
| **Server health** | CPU/memory state | CPU%, memory%, disk I/O, network latency |
| **HVAC systems** | Heating/cooling efficiency | Temperature, humidity, power draw, zone demand |
| **Renewable energy** | Wind turbine output class | Wind speed, blade pitch, vibration, power output |
| **Fleet management** | Vehicle condition | Speed, RPM, fuel consumption, error codes |

---

## 14. How to Improve This Project

### 🧠 Model Improvements

| Area | Priority | Recommendation |
|------|----------|---------------|
| **Address class imbalance** | 🔴 High | `class_weight='balanced'` in LogisticRegression — High class (3%) gets 26× the weight; would improve High F1 from 0.84 |
| **Try ensemble models** | 🟡 Medium | RandomForest or XGBoost — Logistic Regression is near-linear; ensemble methods handle the non-linear interaction between Error_Rate_% and Production_Speed better |
| **Feature selection** | 🟡 Medium | 12 of 14 features have near-zero permutation importance — dropping them would reduce inference time and prevent noise overfitting |
| **Add MLflow tracking** | 🟡 Medium | Log accuracy, F1, and model artifacts per training run — currently no experiment tracking |
| **Cross-validation** | 🟢 Low | Add StratifiedKFold CV to confirm accuracy generalises across time periods |

### 🏗️ CI/CD & Engineering Improvements

| Area | Recommendation |
|------|---------------|
| **Add unit test stage** | Replace `echo "Running unit tests"` in the shared library with actual pytest execution |
| **Add lint stage** | Add `flake8` or `ruff` linting in the CI stage before Docker build |
| **Pin Docker base image** | `FROM python:3.11` uses the latest patch — pin to `python:3.11.9` for reproducibility |
| **Multi-stage Dockerfile** | Use a build stage for pip install + a slim runtime stage to reduce image size |
| **Add health check** | Add `HEALTHCHECK` to Dockerfile and `/health` endpoint to Flask |
| **Shared library versioning** | Use `@Library('jenkins-shared@v1.0.0')` with semantic versioning for production stability |
| **Kubernetes resource limits** | Add `resources.requests` and `resources.limits` to `deployment.yaml` |

---

## 15. Troubleshooting

| Error / Symptom | Fix |
|----------------|-----|
| `model.pkl not found` | Run `python pipeline/training_pipeline.py` first to generate artifacts |
| Jenkins stage fails: `Library jenkins-shared not found` | Register the shared library in Jenkins Global Pipeline Libraries with correct repo URL and name |
| Jenkins stage fails: credential not found | Add the three credentials (`github-token`, `dockerhub-token`, `kubeconfig`) in Jenkins Credentials store |
| Docker push 401 Unauthorized | Update `DOCKER_REPO` to your own Docker Hub username; re-authenticate with `docker login` |
| `ImagePullBackOff` in K8s | Update `k8s/deployment.yaml` image field to your Docker Hub repo; ensure image is public or add imagePullSecret |
| Flask returns `Error: scaler not fitted` | Ensure `scaler.pkl` exists at `artifacts/processed/scaler.pkl` — run training pipeline to regenerate |
| `LogisticRegression ConvergenceWarning` | Already handled — `max_iter=1000` is set; if it persists, increase to 2000 |
| Permutation importance takes long | `n_repeats=10` on 20,000 test rows — normal runtime 2–5 minutes; reduce `n_repeats` to 5 if needed |

---

## 16. Glossary

| Term | Definition |
|------|-----------|
| **Jenkins Shared Library** | A separate Git repository containing reusable Groovy pipeline step definitions, imported via `@Library` into any Jenkinsfile |
| **`@Library('jenkins-shared')`** | Groovy annotation importing the shared library named `jenkins-shared` as configured in Jenkins global settings |
| **`vars/` directory** | Conventional directory in a Jenkins Shared Library containing one `.groovy` file per reusable step |
| **`gitCheckout()`** | Shared library step encapsulating `git checkout` with credentials and branch parameters |
| **`dockerBuildAndPush()`** | Shared library step that builds a Docker image and pushes it to a registry |
| **`installKubectl()`** | Shared library step that installs the kubectl CLI on the Jenkins build agent |
| **`k8sDeploy()`** | Shared library step that applies Kubernetes manifests using a stored kubeconfig credential |
| **NodePort** | Kubernetes Service type that exposes a port on every cluster node — accessible externally at `<node-ip>:<nodePort>` |
| **Permutation importance** | Model-agnostic feature importance — measures accuracy drop when a feature's values are randomly shuffled |
| **StandardScaler** | Scikit-learn transformer that standardises features to zero mean and unit variance — must be saved and reused at inference |
| **`max_iter=1000`** | LogisticRegression convergence limit — default 100 is too low for 80,000 training rows; 1000 ensures convergence |
| **Efficiency_Status** | Target variable: High / Medium / Low machine operational efficiency |
| **LabelEncoder** | Scikit-learn encoder for ordinal/categorical → integer conversion; applied to Operation_Mode and Efficiency_Status |
| **Stratified split** | `train_test_split` with `stratify=y` — preserves class proportions in train and test sets, critical given 77:20:3 imbalance |

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Tanmoy Saha**
[linkedin.com/in/sahatanmoyofficial](https://linkedin.com/in/sahatanmoyofficial) | sahatanmoyofficial@gmail.com

---

<div align="center">
<sub>Built with ❤️ using Python 3.11, Scikit-learn, Flask, Docker, Jenkins Shared Library, and Kubernetes</sub>
</div>
