import argparse
import json
import time
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient

from serving.app import app

SAMPLE_PAYLOAD = {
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
    "PaymentMethod": "Electronic check",
}


def run_benchmark(n_requests: int = 200):
    latencies_ms = []
    with TestClient(app) as client:
        # Warmup request
        client.post("/predict", json=SAMPLE_PAYLOAD)

        t_start = time.perf_counter()
        for _ in range(n_requests):
            t0 = time.perf_counter()
            resp = client.post("/predict", json=SAMPLE_PAYLOAD)
            resp.raise_for_status()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed_s = time.perf_counter() - t_start

    arr = np.array(latencies_ms)
    results = {
        "requests": n_requests,
        "total_time_sec": round(elapsed_s, 4),
        "throughput_req_per_sec": round(n_requests / elapsed_s, 2),
        "latency_ms": {
            "p50": round(float(np.percentile(arr, 50)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "p99": round(float(np.percentile(arr, 99)), 3),
            "mean": round(float(np.mean(arr)), 3),
            "max": round(float(np.max(arr)), 3),
        },
    }
    Path("artifacts/benchmark_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=200)
    args = parser.parse_args()
    run_benchmark(args.requests)
