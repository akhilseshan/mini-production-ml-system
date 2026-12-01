from fastapi.testclient import TestClient
from serving.app import app

VALID_PAYLOAD = {
    "tenure": 12,
    "MonthlyCharges": 70.0,
    "TotalCharges": 840.0,
    "gender": "Male",
    "SeniorCitizen": "0",
    "Partner": "Yes",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Bank transfer (automatic)",
}


def test_health():
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"


def test_predict_valid():
    with TestClient(app) as client:
        res = client.post("/predict", json=VALID_PAYLOAD)
        assert res.status_code == 200
        data = res.json()
        assert 0.0 <= data["churn_probability"] <= 1.0
        assert data["churn_prediction"] in (0, 1)


def test_predict_optional_total_charges_and_unseen_category():
    payload = dict(VALID_PAYLOAD)
    payload["TotalCharges"] = None
    payload["PaymentMethod"] = "NewUnseenPaymentMethod"
    with TestClient(app) as client:
        res = client.post("/predict", json=payload)
        assert res.status_code == 200


def test_predict_invalid_schema_returns_422():
    bad_payload = dict(VALID_PAYLOAD)
    bad_payload["tenure"] = -5
    with TestClient(app) as client:
        res = client.post("/predict", json=bad_payload)
        assert res.status_code == 422
