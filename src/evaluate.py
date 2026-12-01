import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
)

from src.data_pipeline import load_and_clean, split_data

ARTIFACTS_DIR = Path("artifacts")
COST_FP = 50    # Cost of unnecessary retention offer
COST_FN = 500   # Estimated cost of missing a churning customer


def evaluate_model(name: str, pipe, X_test, y_test, threshold: float) -> dict:
    y_proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    total_cost = int(fp * COST_FP + fn * COST_FN)

    return {
        "model": name,
        "threshold": threshold,
        "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "precision_churn": round(float(precision_score(y_test, y_pred)), 4),
        "recall_churn": round(float(recall_score(y_test, y_pred)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "estimated_business_cost_usd": total_cost,
        "y_proba": y_proba,
        "y_pred": y_pred,
    }


def main():
    df = load_and_clean()
    _, _, X_test, _, _, y_test = split_data(df)
    meta = json.loads((ARTIFACTS_DIR / "model_metadata.json").read_text())

    base_pipe = joblib.load(ARTIFACTS_DIR / "baseline_logreg.joblib")
    hgb_pipe = joblib.load(ARTIFACTS_DIR / "hist_gradient_boosting.joblib")

    base_res = evaluate_model(
        "baseline_logreg",
        base_pipe,
        X_test,
        y_test,
        meta["validation_metrics"]["baseline_logreg"]["optimal_threshold"],
    )
    hgb_res = evaluate_model(
        "hist_gradient_boosting",
        hgb_pipe,
        X_test,
        y_test,
        meta["validation_metrics"]["hist_gradient_boosting"]["optimal_threshold"],
    )

    plt.figure(figsize=(7, 5))
    for res, label in [
        (base_res, "Baseline (LogReg)"),
        (hgb_res, "HistGradientBoosting"),
    ]:
        prec, rec, _ = precision_recall_curve(y_test, res["y_proba"])
        plt.plot(rec, prec, label=f"{label} (PR-AUC = {res['pr_auc']:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Test Set)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "pr_curve.png", dpi=150)
    plt.close()

    prod_name = meta["production_model"]
    prod_res = hgb_res if prod_name == "hist_gradient_boosting" else base_res
    cm = confusion_matrix(y_test, prod_res["y_pred"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {prod_res['model']} (Test Set)")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    for r in (base_res, hgb_res):
        r.pop("y_proba")
        r.pop("y_pred")

    report = {"test_results": [base_res, hgb_res]}
    (ARTIFACTS_DIR / "test_evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
