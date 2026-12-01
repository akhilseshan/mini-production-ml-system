import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src.data_pipeline import load_and_clean, split_data, build_preprocessor

ARTIFACTS_DIR = Path("artifacts")


def find_best_threshold(y_true, y_proba) -> tuple[float, float]:
    best_thresh, best_f1 = 0.5, 0.0
    for thresh in np.arange(0.20, 0.81, 0.02):
        score = f1_score(y_true, (y_proba >= thresh).astype(int), average="macro")
        if score > best_f1:
            best_f1 = score
            best_thresh = float(round(thresh, 2))
    return best_thresh, best_f1


def train_and_export():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_clean()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    # 1. Baseline: Logistic Regression with balanced class weights
    baseline_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced", max_iter=1000, random_state=42
                ),
            ),
        ]
    )
    baseline_pipe.fit(X_train, y_train)
    base_val_proba = baseline_pipe.predict_proba(X_val)[:, 1]
    base_thresh, base_f1 = find_best_threshold(y_val, base_val_proba)

    # 2. Primary Model: HistGradientBoostingClassifier with balanced class weights
    hgb_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    hgb_pipe.fit(X_train, y_train)
    hgb_val_proba = hgb_pipe.predict_proba(X_val)[:, 1]
    hgb_thresh, hgb_f1 = find_best_threshold(y_val, hgb_val_proba)

    val_summary = {
        "baseline_logreg": {
            "val_pr_auc": round(float(average_precision_score(y_val, base_val_proba)), 4),
            "val_roc_auc": round(float(roc_auc_score(y_val, base_val_proba)), 4),
            "val_f1_macro": round(float(base_f1), 4),
            "optimal_threshold": base_thresh,
        },
        "hist_gradient_boosting": {
            "val_pr_auc": round(float(average_precision_score(y_val, hgb_val_proba)), 4),
            "val_roc_auc": round(float(roc_auc_score(y_val, hgb_val_proba)), 4),
            "val_f1_macro": round(float(hgb_f1), 4),
            "optimal_threshold": hgb_thresh,
        },
    }

    if (
        val_summary["hist_gradient_boosting"]["val_pr_auc"]
        >= val_summary["baseline_logreg"]["val_pr_auc"]
    ):
        winner_name, winner_pipe, winner_thresh = (
            "hist_gradient_boosting",
            hgb_pipe,
            hgb_thresh,
        )
    else:
        winner_name, winner_pipe, winner_thresh = (
            "baseline_logreg",
            baseline_pipe,
            base_thresh,
        )

    joblib.dump(baseline_pipe, ARTIFACTS_DIR / "baseline_logreg.joblib")
    joblib.dump(hgb_pipe, ARTIFACTS_DIR / "hist_gradient_boosting.joblib")
    joblib.dump(winner_pipe, ARTIFACTS_DIR / "production_model.joblib")

    metadata = {
        "production_model": winner_name,
        "decision_threshold": winner_thresh,
        "validation_metrics": val_summary,
    }
    (ARTIFACTS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    print("Training complete. Validation summary:")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    train_and_export()
