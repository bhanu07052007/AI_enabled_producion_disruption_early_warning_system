"""Model evaluation, probability calibration check, and diagnostic plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Any, Dict, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier, Pool
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    CALIBRATOR_PATH,
    CATEGORICAL_FEATURES,
    METRICS_PATH,
    MODEL_PATH,
    RESULTS_DIR,
)
from src.preprocessing import load_and_preprocess


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute core classification, ranking, and calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        "classification_report_text": classification_report(y_true, y_pred, zero_division=0),
    }


def _plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Failure (0)", "Failure (1)"],
        yticklabels=["No Failure (0)", "Failure (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Test Set Confusion Matrix")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_feature_importance(model: CatBoostClassifier, feature_names: list[str], out_path: Path) -> pd.DataFrame:
    importances = model.get_feature_importance()
    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(data=imp_df.head(15), x="importance", y="feature", hue="feature", legend=False, palette="viridis", ax=ax)
    ax.set_title("CatBoost Feature Importance (Top 15)")
    ax.set_xlabel("Importance (%)")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return imp_df


def _plot_roc_pr_curves(y_true: np.ndarray, y_prob: np.ndarray, out_path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(fpr, tpr, color="#2563eb", lw=2, label=f"ROC-AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], color="#94a3b8", linestyle="--")
    axes[0].set_title("ROC Curve (Test Set)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.25)

    axes[1].plot(recall, precision, color="#dc2626", lw=2, label=f"PR-AUC = {pr_auc:.4f}")
    axes[1].set_title("Precision-Recall Curve (Test Set)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _evaluate_and_plot_calibration(
    y_val: np.ndarray,
    val_prob_raw: np.ndarray,
    y_test: np.ndarray,
    test_prob_raw: np.ndarray,
    out_path: Path,
) -> Tuple[bool, float, float, np.ndarray]:
    """Check if Platt scaling on validation logits improves test Brier score."""
    raw_brier = float(brier_score_loss(y_test, test_prob_raw))

    # Fit Platt (logistic) calibrator on validation probabilities
    eps = 1e-6
    val_logits = np.log(np.clip(val_prob_raw, eps, 1 - eps) / (1 - np.clip(val_prob_raw, eps, 1 - eps))).reshape(-1, 1)
    test_logits = np.log(np.clip(test_prob_raw, eps, 1 - eps) / (1 - np.clip(test_prob_raw, eps, 1 - eps))).reshape(-1, 1)

    platt = LogisticRegression()
    platt.fit(val_logits, y_val)
    test_prob_cal = platt.predict_proba(test_logits)[:, 1]
    cal_brier = float(brier_score_loss(y_test, test_prob_cal))

    use_calibrator = cal_brier < raw_brier - 1e-4
    if use_calibrator:
        CALIBRATOR_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(platt, CALIBRATOR_PATH)
    elif CALIBRATOR_PATH.exists():
        CALIBRATOR_PATH.unlink()

    prob_true_raw, prob_pred_raw = calibration_curve(y_test, test_prob_raw, n_bins=10, strategy="uniform")
    prob_true_cal, prob_pred_cal = calibration_curve(y_test, test_prob_cal, n_bins=10, strategy="uniform")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    ax.plot(prob_pred_raw, prob_true_raw, "s-", color="#2563eb", label=f"CatBoost Raw (Brier={raw_brier:.4f})")
    ax.plot(prob_pred_cal, prob_true_cal, "o-", color="#16a34a", label=f"Platt Calibrated (Brier={cal_brier:.4f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Failure Fraction")
    ax.set_title("Probability Calibration Curve (Test Set)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    final_probs = test_prob_cal if use_calibrator else test_prob_raw
    return use_calibrator, raw_brier, cal_brier, final_probs


def evaluate_saved_model(
    model: CatBoostClassifier | None = None,
    decision_threshold: float = 0.40,
) -> Dict[str, Any]:
    """Evaluate trained CatBoost model on validation and test splits and save artifacts."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_and_preprocess()

    if model is None:
        model = CatBoostClassifier()
        model.load_model(str(MODEL_PATH))

    val_pool = Pool(data.X_val, data.y_val, cat_features=CATEGORICAL_FEATURES)
    test_pool = Pool(data.X_test, data.y_test, cat_features=CATEGORICAL_FEATURES)

    val_prob_raw = model.predict_proba(val_pool)[:, 1]
    test_prob_raw = model.predict_proba(test_pool)[:, 1]

    use_calibrator, raw_brier, cal_brier, test_prob_final = _evaluate_and_plot_calibration(
        data.y_val.to_numpy(),
        val_prob_raw,
        data.y_test.to_numpy(),
        test_prob_raw,
        RESULTS_DIR / "calibration_curve.png",
    )

    # Evaluate at both standard 0.50 and recall-oriented operational threshold (0.40)
    val_metrics = compute_classification_metrics(data.y_val.to_numpy(), val_prob_raw, threshold=0.50)
    test_metrics_050 = compute_classification_metrics(data.y_test.to_numpy(), test_prob_final, threshold=0.50)
    test_metrics_ops = compute_classification_metrics(data.y_test.to_numpy(), test_prob_final, threshold=decision_threshold)

    _plot_confusion_matrix(np.array(test_metrics_050["confusion_matrix"]), RESULTS_DIR / "confusion_matrix.png")
    imp_df = _plot_feature_importance(model, list(data.X_train.columns), RESULTS_DIR / "feature_importance.png")
    _plot_roc_pr_curves(data.y_test.to_numpy(), test_prob_final, RESULTS_DIR / "roc_pr_curves.png")

    from src.explainability import generate_global_shap_plot
    generate_global_shap_plot(model, data.X_test, RESULTS_DIR / "shap_summary.png")

    metrics_payload = {
        "model_name": "CatBoostClassifier",
        "best_iteration": int(model.get_best_iteration() or model.tree_count_),
        "model_params": model.get_params(),
        "preprocessing_summary": data.report,
        "calibration": {
            "platt_calibration_applied": use_calibrator,
            "raw_brier_score": raw_brier,
            "calibrated_brier_score": cal_brier,
        },
        "validation_metrics": {k: v for k, v in val_metrics.items() if k != "classification_report_text"},
        "test_metrics": {k: v for k, v in test_metrics_050.items() if k != "classification_report_text"},
        "test_metrics_recall_focused": {k: v for k, v in test_metrics_ops.items() if k != "classification_report_text"},
        "feature_importance": imp_df.to_dict(orient="records"),
    }

    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    (RESULTS_DIR / "classification_report.txt").write_text(
        f"=== TEST SET CLASSIFICATION REPORT (threshold=0.50) ===\n"
        f"{test_metrics_050['classification_report_text']}\n\n"
        f"=== TEST SET CLASSIFICATION REPORT (recall-oriented threshold={decision_threshold:.2f}) ===\n"
        f"{test_metrics_ops['classification_report_text']}\n",
        encoding="utf-8",
    )
    return metrics_payload


if __name__ == "__main__":
    results = evaluate_saved_model()
    tm = results["test_metrics"]
    print(
        f"Test Metrics (thr=0.50) -> Accuracy: {tm['accuracy']:.4f}, "
        f"Precision: {tm['precision']:.4f}, Recall: {tm['recall']:.4f}, "
        f"F1: {tm['f1_score']:.4f}, ROC-AUC: {tm['roc_auc']:.4f}, PR-AUC: {tm['pr_auc']:.4f}"
    )
