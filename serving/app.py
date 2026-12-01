import json
from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from serving.schemas import ChurnPredictionRequest, ChurnPredictionResponse

ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "production_model.joblib"
META_PATH = ARTIFACTS_DIR / "model_metadata.json"

state: dict = {}


def _heuristic_fallback(payload: ChurnPredictionRequest) -> float:
    """Simple deterministic fallback if primary model artifact/scoring fails."""
    score = 0.25
    if payload.Contract == "Month-to-month":
        score += 0.25
    if payload.tenure < 6:
        score += 0.20
    if payload.MonthlyCharges > 75:
        score += 0.10
    return min(max(score, 0.05), 0.95)


@asynccontextmanager
async def lifespan(app: FastAPI):
    meta = json.loads(META_PATH.read_text())
    state["model"] = joblib.load(MODEL_PATH)
    state["model_name"] = meta.get("production_model", "unknown")
    state["threshold"] = float(meta.get("decision_threshold", 0.5))
    yield
    state.clear()


app = FastAPI(title="Telco Churn Inference Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    loaded = "model" in state
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "model_name": state.get("model_name"),
    }


@app.post("/predict", response_model=ChurnPredictionResponse)
def predict(request: ChurnPredictionRequest):
    threshold = state.get("threshold", 0.5)
    model_name = state.get("model_name", "fallback_heuristic")
    fallback_used = False

    try:
        model = state.get("model")
        if model is None:
            raise RuntimeError("Model not loaded")
        row_df = pd.DataFrame([request.model_dump()])
        proba = float(model.predict_proba(row_df)[:, 1][0])
    except Exception:
        proba = _heuristic_fallback(request)
        model_name = f"{model_name}_fallback"
        fallback_used = True

    pred = int(proba >= threshold)
    if proba >= 0.70:
        tier = "High"
    elif proba >= threshold:
        tier = "Medium"
    else:
        tier = "Low"

    return ChurnPredictionResponse(
        churn_probability=round(proba, 4),
        churn_prediction=pred,
        risk_tier=tier,
        decision_threshold=threshold,
        model_name=model_name,
        fallback_used=fallback_used,
    )
