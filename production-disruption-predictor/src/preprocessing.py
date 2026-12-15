"""Data preprocessing pipeline with leakage-safe splitting and validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_CHOICES,
    CATEGORICAL_FEATURES,
    DATASET_PATH,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
)


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    report: Dict[str, Any]


def validate_and_clean_raw_df(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate schema, remove duplicates, and coerce feature types."""
    required_cols = set(ALL_FEATURES + [TARGET_COLUMN])
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    cleaned = df[ALL_FEATURES + [TARGET_COLUMN]].copy()
    initial_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(cleaned)

    for col in NUMERICAL_FEATURES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].astype(str).str.strip()
        cleaned.loc[cleaned[col].isin(["", "nan", "None", "NaN"]), col] = np.nan

    # Drop rows with missing target, then coerce target to {0, 1}
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).copy()
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    if not set(cleaned[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Target column 'failure' must contain only binary values 0 and 1.")

    missing_before_split = {col: int(cleaned[col].isna().sum()) for col in ALL_FEATURES if cleaned[col].isna().sum() > 0}
    target_dist = {int(k): int(v) for k, v in cleaned[TARGET_COLUMN].value_counts().sort_index().items()}

    info = {
        "initial_rows": initial_rows,
        "rows_after_dedup": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "missing_values_detected": missing_before_split,
        "target_distribution": target_dist,
        "failure_rate": float(cleaned[TARGET_COLUMN].mean()),
    }
    return cleaned, info


def _fit_imputers_and_outlier_bounds(X_train: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Tuple[float, float]]]:
    """Fit imputation statistics and IQR outlier bounds strictly on training data."""
    imputers: Dict[str, Any] = {}
    outlier_bounds: Dict[str, Tuple[float, float]] = {}

    for col in NUMERICAL_FEATURES:
        median_val = float(X_train[col].median())
        imputers[col] = median_val
        q1 = float(X_train[col].quantile(0.25))
        q3 = float(X_train[col].quantile(0.75))
        iqr = q3 - q1
        outlier_bounds[col] = (q1 - 3.0 * iqr, q3 + 3.0 * iqr)

    for col in CATEGORICAL_FEATURES:
        mode_series = X_train[col].dropna().mode()
        imputers[col] = str(mode_series.iloc[0]) if not mode_series.empty else CATEGORICAL_CHOICES[col][0]

    return imputers, outlier_bounds


def _apply_imputers(df: pd.DataFrame, imputers: Dict[str, Any]) -> pd.DataFrame:
    """Apply training-fitted imputation values and enforce CatBoost-ready dtypes."""
    out = df.copy()
    for col in NUMERICAL_FEATURES:
        out[col] = out[col].fillna(imputers[col]).astype(float)
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].fillna(imputers[col]).astype(str)
    return out


def _count_extreme_values(df: pd.DataFrame, outlier_bounds: Dict[str, Tuple[float, float]]) -> Dict[str, int]:
    """Count extreme values beyond 3*IQR bounds for monitoring (without dropping valid sensor spikes)."""
    counts: Dict[str, int] = {}
    for col, (low, high) in outlier_bounds.items():
        n_extreme = int(((df[col] < low) | (df[col] > high)).sum())
        if n_extreme > 0:
            counts[col] = n_extreme
    return counts


def load_and_preprocess(
    dataset_path=DATASET_PATH,
    random_state: int = 42,
) -> SplitData:
    """Load dataset, validate, and perform leakage-free stratified 70/15/15 split."""
    raw_df = pd.read_csv(dataset_path)
    cleaned_df, clean_info = validate_and_clean_raw_df(raw_df)

    X = cleaned_df[ALL_FEATURES]
    y = cleaned_df[TARGET_COLUMN]

    # 70% train, 30% temp (then split temp 50/50 -> 15% val, 15% test)
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )

    imputers, outlier_bounds = _fit_imputers_and_outlier_bounds(X_train_raw)

    X_train = _apply_imputers(X_train_raw, imputers).reset_index(drop=True)
    X_val = _apply_imputers(X_val_raw, imputers).reset_index(drop=True)
    X_test = _apply_imputers(X_test_raw, imputers).reset_index(drop=True)

    y_train = y_train.reset_index(drop=True)
    y_val = y_val.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    extreme_counts = _count_extreme_values(X_train, outlier_bounds)

    report = {
        **clean_info,
        "split_sizes": {
            "train": len(X_train),
            "validation": len(X_val),
            "test": len(X_test),
        },
        "split_failure_rates": {
            "train": float(y_train.mean()),
            "validation": float(y_val.mean()),
            "test": float(y_test.mean()),
        },
        "extreme_values_train_3iqr": extreme_counts,
        "categorical_features": CATEGORICAL_FEATURES,
        "numerical_features": NUMERICAL_FEATURES,
    }

    return SplitData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        report=report,
    )
