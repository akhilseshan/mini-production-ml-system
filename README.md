# Telco Customer Churn Prediction — Production ML System

End-to-end machine learning pipeline for predicting customer churn on the IBM Telco Customer Churn dataset (~7,043 records, ~26.54% churn rate), engineered with a leak-free preprocessing pipeline, baseline vs. gradient boosting evaluation, a FastAPI + Pydantic inference service, automated API tests, and empirical latency profiling.

## Repository Structure

```text
mini-production-ml-system/
├── README.md
├── requirements.txt
├── data/
│   └── telco_churn.csv
├── artifacts/
│   ├── baseline_logreg.joblib
│   ├── hist_gradient_boosting.joblib
│   ├── production_model.joblib
│   ├── model_metadata.json
│   ├── test_evaluation.json
│   ├── benchmark_results.json
│   ├── pr_curve.png
│   └── confusion_matrix.png
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py
│   ├── train.py
│   └── evaluate.py
├── serving/
│   ├── __init__.py
│   ├── app.py
│   ├── schemas.py
│   └── benchmark.py
└── tests/
    └── test_api.py
```

## Environment Setup

Create and activate a virtual environment, then install pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --only-binary=:all: --no-cache-dir -r requirements.txt
```

## Reproducible Execution Commands

### 1. Data Ingestion & Leak-Free Stratified Split (70% Train / 15% Val / 15% Test)
```bash
python src/data_pipeline.py
```

### 2. Model Training, Class Weighting, Threshold Tuning & Artifact Export
```bash
python -m src.train
```

### 3. Held-Out Test Evaluation & Diagnostic Plots
```bash
python -m src.evaluate
```

### 4. Run FastAPI Inference Service Locally
```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Sample `curl` Requests (`/health` and `/predict`)
```bash
curl -s [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
```

```bash
curl -s -X POST [http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict) \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 4,
    "MonthlyCharges": 89.5,
    "TotalCharges": 358.0,
    "gender": "Female",
    "SeniorCitizen": "0",
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check"
  }'
```

### 6. Empirical Latency Benchmark (200 Requests) & Unit Tests
```bash
python -m serving.benchmark --requests 200
python -m pytest -v
```

## Summary of Results

* **Test Set (1,057 rows):** `hist_gradient_boosting` (threshold `0.50`) achieved `0.6418` PR-AUC, `0.6975` churn recall, and `$51,100` estimated business cost (`$50` FP / `$500` FN), vs. `baseline_logreg` (threshold `0.72`) at `0.6588` PR-AUC, `0.5445` churn recall, and `$67,800` estimated business cost.
* **Latency Benchmark (200 requests):** `p50 = 10.731 ms`, `p95 = 24.832 ms`, `p99 = 26.640 ms`, `74.79 req/sec`.
