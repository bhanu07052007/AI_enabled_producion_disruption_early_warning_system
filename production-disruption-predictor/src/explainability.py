"""SHAP explainability utilities for global and single-prediction explanations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier

from src.config import ALL_FEATURES, RESULTS_DIR


HUMAN_FEATURE_LABELS = {
    "machine_temperature": "Machine Temperature",
    "vibration_level": "Vibration Level",
    "operating_hours": "Operating Hours",
    "pressure": "Operating Pressure",
    "humidity": "Ambient Humidity",
    "power_consumption": "Power Consumption",
    "maintenance_days": "Days Since Maintenance",
    "previous_failures": "Previous Failures",
    "production_load": "Production Load",
    "cooling_efficiency": "Cooling Efficiency",
    "material_availability": "Material Availability",
    "machine_age": "Machine Age",
    "machine_type": "Machine Type",
    "shift": "Shift",
    "production_line": "Production Line",
    "maintenance_status": "Maintenance Status",
    "operator_experience": "Operator Experience",
    "material_type": "Material Type",
}


def get_tree_explainer(model: CatBoostClassifier) -> shap.TreeExplainer:
    """Create a SHAP TreeExplainer for a trained CatBoostClassifier."""
    return shap.TreeExplainer(model)


def _extract_positive_shap_values(shap_values: Any) -> np.ndarray:
    """Normalize SHAP output across versions to a 2D array for class 1 (Failure)."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[1])
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    return arr


def explain_single_prediction(
    model: CatBoostClassifier,
    input_df: pd.DataFrame,
    explainer: shap.TreeExplainer | None = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Compute local SHAP attributions for a single machine parameter row."""
    if explainer is None:
        explainer = get_tree_explainer(model)

    raw_shap = explainer.shap_values(input_df[ALL_FEATURES])
    shap_arr = _extract_positive_shap_values(raw_shap)[0]

    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = float(np.asarray(base_val).ravel()[-1])
    else:
        base_val = float(base_val)

    contributions: List[Dict[str, Any]] = []
    for idx, feat in enumerate(ALL_FEATURES):
        val = input_df.iloc[0][feat]
        s_val = float(shap_arr[idx])
        contributions.append(
            {
                "feature": feat,
                "label": HUMAN_FEATURE_LABELS.get(feat, feat),
                "value": float(val) if isinstance(val, (int, float, np.number)) else str(val),
                "shap_value": s_val,
                "abs_shap": abs(s_val),
                "direction": "increases_risk" if s_val > 0 else "reduces_risk",
            }
        )

    contributions.sort(key=lambda item: item["abs_shap"], reverse=True)
    increasing = [c for c in contributions if c["shap_value"] > 0][:top_k]
    decreasing = [c for c in contributions if c["shap_value"] < 0][:top_k]

    return {
        "base_value": base_val,
        "contributions": contributions,
        "increasing_factors": increasing,
        "decreasing_factors": decreasing,
        "note": "SHAP values reflect model feature attribution, not causal proof.",
    }


def generate_global_shap_plot(
    model: CatBoostClassifier,
    X_sample: pd.DataFrame,
    out_path: Path = RESULTS_DIR / "shap_summary.png",
) -> pd.DataFrame:
    """Generate and save a global SHAP beeswarm summary plot on a sample dataframe."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    explainer = get_tree_explainer(model)
    sample = X_sample[ALL_FEATURES].head(500).copy()
    raw_shap = explainer.shap_values(sample)
    shap_arr = _extract_positive_shap_values(raw_shap)

    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    summary_df = (
        pd.DataFrame({"feature": ALL_FEATURES, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    top_df = summary_df.head(15).iloc[::-1]
    ax.barh(top_df["feature"], top_df["mean_abs_shap"], color="#0284c7")
    ax.set_xlabel("Mean |SHAP value| (impact on failure log-odds)")
    ax.set_title("Global SHAP Feature Impact (Top 15)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return summary_df
