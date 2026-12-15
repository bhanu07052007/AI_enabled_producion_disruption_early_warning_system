"""Prediction engine using the trained CatBoost model, SHAP, and recommendations."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from src.config import (
    ALL_FEATURES,
    CALIBRATOR_PATH,
    CATEGORICAL_CHOICES,
    CATEGORICAL_FEATURES,
    DEFAULT_RISK_THRESHOLDS,
    FEATURE_BOUNDS,
    HISTORY_PATH,
    MODEL_PATH,
    NUMERICAL_FEATURES,
)
from src.explainability import explain_single_prediction, get_tree_explainer
from src.recommendation import generate_risk_factors_and_actions


def load_trained_model(model_path: Path = MODEL_PATH) -> Tuple[CatBoostClassifier, Any]:
    """Load the saved CatBoost model and optional Platt calibrator."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run 'python src/train_model.py' first."
        )
    model = CatBoostClassifier()
    model.load_model(str(model_path))
    calibrator = joblib.load(CALIBRATOR_PATH) if CALIBRATOR_PATH.exists() else None
    return model, calibrator


def validate_input_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize all 18 manufacturing parameters."""
    missing = [f for f in ALL_FEATURES if f not in params]
    if missing:
        raise ValueError(f"Missing required input parameters: {missing}")

    validated: Dict[str, Any] = {}
    for feat in NUMERICAL_FEATURES:
        try:
            val = float(params[feat])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Parameter '{feat}' must be numeric, got {params[feat]!r}") from exc
        if np.isnan(val) or np.isinf(val):
            raise ValueError(f"Parameter '{feat}' cannot be NaN or infinite.")
        bounds = FEATURE_BOUNDS[feat]
        if val < bounds["min"] or val > bounds["max"]:
            raise ValueError(
                f"Parameter '{feat}'={val} is outside supported range [{bounds['min']}, {bounds['max']}]."
            )
        validated[feat] = int(round(val)) if feat in ("maintenance_days", "previous_failures") else val

    for feat in CATEGORICAL_FEATURES:
        val_str = str(params[feat]).strip()
        allowed = CATEGORICAL_CHOICES[feat]
        if val_str not in allowed:
            raise ValueError(f"Parameter '{feat}'={val_str!r} must be one of {allowed}.")
        validated[feat] = val_str

    return validated


def classify_risk(
    failure_probability: float,
    thresholds: Dict[str, Tuple[float, float]] = DEFAULT_RISK_THRESHOLDS,
) -> str:
    """Classify failure probability using configurable operational risk thresholds."""
    prob = float(np.clip(failure_probability, 0.0, 1.0))
    for level, (low, high) in thresholds.items():
        if low <= prob < high:
            return level
    return "CRITICAL"


def load_prediction_history(history_path: Path = HISTORY_PATH) -> List[Dict[str, Any]]:
    """Load saved prediction history records."""
    if not history_path.exists():
        return []
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def append_prediction_history(entry: Dict[str, Any], history_path: Path = HISTORY_PATH, max_items: int = 200) -> None:
    """Persist a prediction entry to JSON history."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history = load_prediction_history(history_path)
    history.insert(0, entry)
    history = history[:max_items]
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def predict_failure(
    params: Dict[str, Any],
    model: CatBoostClassifier | None = None,
    calibrator: Any = None,
    explainer: Any = None,
    thresholds: Dict[str, Tuple[float, float]] = DEFAULT_RISK_THRESHOLDS,
    log_history: bool = False,
) -> Dict[str, Any]:
    """Predict machine failure probability, risk level, SHAP factors, and actions."""
    validated = validate_input_params(params)

    if model is None:
        model, loaded_calibrator = load_trained_model()
        if calibrator is None:
            calibrator = loaded_calibrator

    input_df = pd.DataFrame([validated])[ALL_FEATURES]
    for col in CATEGORICAL_FEATURES:
        input_df[col] = input_df[col].astype(str)

    pool = Pool(input_df, cat_features=CATEGORICAL_FEATURES)
    raw_prob = float(model.predict_proba(pool)[0][1])

    if calibrator is not None:
        eps = 1e-6
        clipped = float(np.clip(raw_prob, eps, 1.0 - eps))
        logit = np.array([[np.log(clipped / (1.0 - clipped))]])
        failure_probability = float(calibrator.predict_proba(logit)[0][1])
    else:
        failure_probability = raw_prob

    failure_probability = float(np.clip(failure_probability, 0.0, 1.0))
    no_failure_probability = float(1.0 - failure_probability)
    risk_level = classify_risk(failure_probability, thresholds=thresholds)

    if explainer is None:
        explainer = get_tree_explainer(model)
    shap_explanation = explain_single_prediction(model, input_df, explainer=explainer)

    risk_factors, recommended_actions = generate_risk_factors_and_actions(
        validated, shap_explanation=shap_explanation, risk_level=risk_level
    )

    result = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "failure_probability": round(failure_probability, 4),
        "no_failure_probability": round(no_failure_probability, 4),
        "failure_percentage": round(failure_probability * 100.0, 1),
        "no_failure_percentage": round(no_failure_probability * 100.0, 1),
        "risk_level": risk_level,
        "risk_factors": risk_factors,
        "recommended_actions": recommended_actions,
        "shap_explanation": shap_explanation,
        "input_parameters": validated,
    }

    if log_history:
        history_entry = {
            "timestamp": result["timestamp"],
            "failure_probability": result["failure_probability"],
            "failure_percentage": result["failure_percentage"],
            "risk_level": risk_level,
            "risk_factors": risk_factors,
            "input_parameters": validated,
        }
        append_prediction_history(history_entry)

    return result
