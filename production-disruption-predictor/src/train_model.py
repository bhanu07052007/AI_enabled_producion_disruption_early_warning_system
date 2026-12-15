"""CatBoost training, validation-based hyperparameter tuning, and model persistence."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Any, Dict, List

from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import CATEGORICAL_FEATURES, MODEL_PATH
from src.evaluate_model import evaluate_saved_model
from src.preprocessing import load_and_preprocess


def train_and_tune_catboost() -> Dict[str, Any]:
    """Train and tune CatBoostClassifier using validation AUC and early stopping."""
    data = load_and_preprocess()

    train_pool = Pool(data.X_train, data.y_train, cat_features=CATEGORICAL_FEATURES)
    val_pool = Pool(data.X_val, data.y_val, cat_features=CATEGORICAL_FEATURES)

    # Check class imbalance ratio
    neg_count = int((data.y_train == 0).sum())
    pos_count = int((data.y_train == 1).sum())
    imbalance_ratio = neg_count / max(pos_count, 1)

    candidate_configs: List[Dict[str, Any]] = [
        {"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "scale_pos_weight": 1.0},
        {"depth": 7, "learning_rate": 0.03, "l2_leaf_reg": 3.0, "scale_pos_weight": 1.0},
        {"depth": 7, "learning_rate": 0.03, "l2_leaf_reg": 7.0, "scale_pos_weight": 1.0},
        {"depth": 8, "learning_rate": 0.025, "l2_leaf_reg": 5.0, "scale_pos_weight": 1.0},
    ]

    # If severe class imbalance (>3:1), include a moderate positive-weight candidate
    if imbalance_ratio > 3.0:
        candidate_configs.append(
            {"depth": 7, "learning_rate": 0.03, "l2_leaf_reg": 5.0, "scale_pos_weight": min(2.0, imbalance_ratio * 0.5)}
        )

    best_model: CatBoostClassifier | None = None
    best_val_auc = -1.0
    best_config: Dict[str, Any] = {}

    for idx, cfg in enumerate(candidate_configs, start=1):
        print(f"\n--- Training Candidate {idx}/{len(candidate_configs)}: {cfg} ---")
        model = CatBoostClassifier(
            iterations=1000,
            learning_rate=cfg["learning_rate"],
            depth=cfg["depth"],
            l2_leaf_reg=cfg["l2_leaf_reg"],
            scale_pos_weight=cfg["scale_pos_weight"],
            loss_function="Logloss",
            eval_metric="AUC",
            random_seed=42,
            early_stopping_rounds=80,
            verbose=200,
        )
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)

        val_probs = model.predict_proba(val_pool)[:, 1]
        val_auc = float(roc_auc_score(data.y_val, val_probs))
        val_pr_auc = float(average_precision_score(data.y_val, val_probs))
        print(
            f"Candidate {idx} -> Validation ROC-AUC: {val_auc:.4f}, "
            f"PR-AUC: {val_pr_auc:.4f}, Best Iteration: {model.get_best_iteration()}"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_model = model
            best_config = cfg

    assert best_model is not None
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_model.save_model(str(MODEL_PATH))
    print(f"\nSaved best CatBoost model ({best_config}) to {MODEL_PATH} (Val ROC-AUC={best_val_auc:.4f})")

    eval_results = evaluate_saved_model(model=best_model)
    return {
        "best_config": best_config,
        "best_val_auc": best_val_auc,
        "evaluation": eval_results,
    }


if __name__ == "__main__":
    summary = train_and_tune_catboost()
    test_m = summary["evaluation"]["test_metrics"]
    print("\n=== FINAL TEST EVALUATION ===")
    print(f"Accuracy : {test_m['accuracy']:.4f}")
    print(f"Precision: {test_m['precision']:.4f}")
    print(f"Recall   : {test_m['recall']:.4f}")
    print(f"F1-Score : {test_m['f1_score']:.4f}")
    print(f"ROC-AUC  : {test_m['roc_auc']:.4f}")
    print(f"PR-AUC   : {test_m['pr_auc']:.4f}")
