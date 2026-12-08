# Credit Priority Intelligence System

An end-to-end Machine Learning and MLOps project that classifies customers into four credit priority categories (P1–P4) using customer financial and demographic data.

## Project Overview

The Credit Priority Intelligence System demonstrates an end-to-end machine learning lifecycle, from data preparation and model development to experiment tracking, containerization, CI/CD, and application monitoring.

The system provides customer-level credit priority predictions through an interactive Flask web application.

## Technology Stack

- **Programming:** Python
- **Machine Learning:** Pandas, NumPy, Scikit-learn, XGBoost
- **Data Versioning:** DVC
- **Experiment Tracking:** MLflow
- **Containerization:** Docker, Docker Compose
- **CI/CD:** GitHub Actions
- **Monitoring:** Prometheus, Grafana
- **Web Application:** Flask

## Machine Learning Workflow

1. Data loading, cleaning, and preprocessing
2. Feature selection using statistical techniques
3. Train-test splitting with stratification
4. Decision Tree, Random Forest, and XGBoost model comparison
5. Hyperparameter optimization using GridSearchCV
6. Final model training and evaluation
7. Model artifact generation

## Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 77.45% |
| Test Macro F1-score | 68.28% |
| Best Cross-validation Macro F1 | 68.50% |

The model predicts four credit priority categories: **P1, P2, P3, and P4**.

## MLOps Implementation

### 1. DVC – Data Versioning and Pipelines
- Dataset versioning
- Local DVC remote storage
- Reproducible data preparation and training stages
- Pipeline configuration through `dvc.yaml`

### 2. MLflow – Experiment Tracking
- Experiment and run tracking
- Hyperparameter logging
- Model performance tracking
- XGBoost model artifact logging
- SQLite-backed tracking database

### 3. Docker – Containerization
- Flask application containerization
- Docker image build
- Docker Compose service orchestration

### 4. GitHub Actions – CI/CD
- Automated Python validation
- Docker image build workflow
- Workflow execution on GitHub

### 5. Prometheus and Grafana – Monitoring
- HTTP request monitoring
- Request duration metrics
- Application memory monitoring
- Request rate visualization
- Grafana monitoring dashboard

## Application

The Flask application allows users to retrieve customer records and generate credit priority classifications using an existing Customer ID.

The application displays:
- Customer information
- Predicted credit priority
- Prediction confidence
- Relevant customer attributes


## 📸 Application Screenshots

The following screenshots demonstrate the original machine learning application's customer classification and prediction outputs, which formed the foundation for the MLOps implementation.

### Model Prediction Outputs
<img width="784" height="802" alt="image" src="https://github.com/user-attachments/assets/c677856e-bc20-4a2f-88fb-bb4fce00c368" />

<img width="811" height="783" alt="image" src="https://github.com/user-attachments/assets/c190d704-e0b3-4a2a-ad79-3ba746ae0dc6" />

<img width="762" height="757" alt="image" src="https://github.com/user-attachments/assets/3cea5092-2b16-423e-a29b-7ef202337945" />

<img width="742" height="792" alt="image" src="https://github.com/user-attachments/assets/4c6ba9c5-ff5e-4604-9113-fae171028727" />



## Run Locally

Clone the repository:

```bash
git clone https://github.com/MihirDeshpande10/MLOps_CreditRisk.git
cd MLOps_CreditRisk
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the Flask application:

```bash
python app.py
```

## Docker Deployment

Build and start the application and monitoring services:

```bash
docker compose up -d --build
```

Access the services:

| Service | Local URL |
|---|---|
| Flask Application | http://localhost:5001 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |
| MLflow UI | http://localhost:5000 |

Stop Docker services:

```bash
docker compose down
```

## Project Structure

```text
CreditRiskML/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── src/
│   ├── prepare.py
│   └── train.py
│
├── data/
│   └── processed/
│
├── reports/
├── templates/
│
├── app.py
├── prepare_app.py
├── model.pkl
├── label_encoder.pkl
├── feature_columns.pkl
├── preprocessing.pkl
├── customer_records.pkl
│
├── dvc.yaml
├── dvc.lock
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── prometheus.yml
└── README.md
```

## Key Highlights

- End-to-end multiclass machine learning workflow
- Reproducible ML pipeline using DVC
- Experiment tracking and model logging using MLflow
- Containerized application deployment
- Automated CI workflow using GitHub Actions
- Application observability using Prometheus and Grafana

## Disclaimer

This project is an educational machine learning decision-support system. Predictions are not automatic lending decisions and should not replace responsible credit assessment or human review.

## Author

**Mihir Ajit Deshpande**

Computer Engineering | Data Science | Machine Learning | MLOps

GitHub: https://github.com/MihirDeshpande10
