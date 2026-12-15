"""Synthetic manufacturing dataset generator (25,000 records).

NOTE: Synthetic data is intended for demonstrating the complete ML pipeline.
Do not represent its predictions as validated real-world manufacturing failure probabilities.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import CATEGORICAL_CHOICES, DATASET_PATH


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid transformation."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_manufacturing_dataset(
    n_samples: int = 25000,
    seed: int = 42,
    output_path=DATASET_PATH,
) -> pd.DataFrame:
    """Generate a synthetic manufacturing operational dataset with realistic interactions."""
    rng = np.random.default_rng(seed)

    # Categorical features
    machine_type = rng.choice(
        CATEGORICAL_CHOICES["machine_type"],
        size=n_samples,
        p=[0.26, 0.20, 0.22, 0.16, 0.16],
    )
    shift = rng.choice(
        CATEGORICAL_CHOICES["shift"],
        size=n_samples,
        p=[0.38, 0.36, 0.26],
    )
    production_line = rng.choice(
        CATEGORICAL_CHOICES["production_line"],
        size=n_samples,
        p=[0.28, 0.27, 0.25, 0.20],
    )
    operator_experience = rng.choice(
        CATEGORICAL_CHOICES["operator_experience"],
        size=n_samples,
        p=[0.25, 0.45, 0.30],
    )
    material_type = rng.choice(
        CATEGORICAL_CHOICES["material_type"],
        size=n_samples,
        p=[0.35, 0.25, 0.25, 0.15],
    )

    # Numerical features with realistic correlations
    machine_age = np.clip(rng.gamma(shape=2.8, scale=2.2, size=n_samples), 0.3, 22.0)
    operating_hours = np.clip(
        machine_age * rng.normal(680, 180, size=n_samples) + rng.normal(400, 250, size=n_samples),
        80.0,
        14500.0,
    )
    maintenance_days = np.clip(rng.gamma(shape=2.0, scale=22.0, size=n_samples), 0, 220).astype(int)

    # Derive maintenance_status from maintenance_days with slight operational variance
    maintenance_status = np.where(
        maintenance_days > 90,
        "Overdue",
        np.where(maintenance_days > 45, "Due_Soon", "On_Schedule"),
    )

    production_load = np.clip(rng.normal(74.0, 14.0, size=n_samples), 25.0, 100.0)
    cooling_efficiency = np.clip(
        92.0 - 0.85 * machine_age - 0.08 * maintenance_days + rng.normal(0, 8.0, size=n_samples),
        28.0,
        100.0,
    )
    machine_temperature = np.clip(
        56.0
        + 0.28 * production_load
        + 0.36 * (100.0 - cooling_efficiency)
        + np.where(machine_type == "Injection_Molder", 8.0, 0.0)
        + np.where(machine_type == "Hydraulic_Press", 4.5, 0.0)
        + rng.normal(0, 6.5, size=n_samples),
        35.0,
        135.0,
    )
    vibration_level = np.clip(
        1.4
        + 0.18 * machine_age
        + 0.025 * production_load
        + 0.014 * maintenance_days
        + np.where(machine_type == "Hydraulic_Press", 0.9, 0.0)
        + rng.normal(0, 1.2, size=n_samples),
        0.3,
        16.5,
    )
    pressure = np.clip(
        5.2
        + 0.03 * production_load
        + np.where(machine_type == "Hydraulic_Press", 2.4, 0.0)
        + np.where(machine_type == "Injection_Molder", 1.8, 0.0)
        + rng.normal(0, 1.1, size=n_samples),
        1.5,
        14.5,
    )
    humidity = np.clip(rng.normal(50.0, 14.0, size=n_samples), 18.0, 92.0)
    power_consumption = np.clip(
        22.0
        + 0.52 * production_load
        + 0.15 * machine_temperature
        + 1.1 * vibration_level
        + rng.normal(0, 6.0, size=n_samples),
        12.0,
        145.0,
    )
    previous_failures = np.clip(
        rng.poisson(lam=0.35 + 0.12 * machine_age + 0.005 * maintenance_days),
        0,
        9,
    )
    material_availability = np.clip(rng.normal(84.0, 13.0, size=n_samples), 25.0, 100.0)

    # Non-linear log-odds model for failure probability (no single obvious threshold)
    temp_excess = np.maximum(0.0, machine_temperature - 78.0) / 15.0
    vib_excess = np.maximum(0.0, vibration_level - 4.2) / 2.5
    cooling_deficit = np.maximum(0.0, 78.0 - cooling_efficiency) / 18.0
    load_stress = np.maximum(0.0, production_load - 72.0) / 15.0
    maint_overdue_score = np.maximum(0.0, maintenance_days - 40.0) / 40.0
    age_wear = np.maximum(0.0, machine_age - 6.0) / 5.0
    hours_wear = np.maximum(0.0, operating_hours - 4500.0) / 3500.0
    pressure_anomaly = np.maximum(0.0, np.abs(pressure - 7.0) - 2.5) / 2.0
    humidity_stress = np.maximum(0.0, humidity - 68.0) / 15.0
    material_shortage = np.maximum(0.0, 65.0 - material_availability) / 20.0

    # Categorical risk modifiers
    cat_effect = (
        np.where(shift == "Night", 0.28, np.where(shift == "Afternoon", 0.08, -0.08))
        + np.where(operator_experience == "Junior", 0.35, np.where(operator_experience == "Senior", -0.32, 0.0))
        + np.where(maintenance_status == "Overdue", 0.55, np.where(maintenance_status == "Due_Soon", 0.18, -0.15))
        + np.where(production_line == "Line_C", 0.22, np.where(production_line == "Line_D", 0.12, 0.0))
        + np.where(material_type == "Composite", 0.18, np.where(material_type == "Polymer", 0.08, 0.0))
    )

    # Feature interactions
    thermal_cooling_interaction = 0.85 * temp_excess * cooling_deficit
    mechanical_load_interaction = 0.75 * vib_excess * load_stress
    wear_maintenance_interaction = 0.50 * age_wear * maint_overdue_score
    recurring_failure_effect = 0.38 * np.log1p(previous_failures) + 0.22 * previous_failures * hours_wear

    logit = (
        -2.75
        + 0.78 * temp_excess
        + 0.85 * vib_excess
        + 0.62 * cooling_deficit
        + 0.45 * load_stress
        + 0.55 * maint_overdue_score
        + 0.32 * age_wear
        + 0.28 * hours_wear
        + 0.25 * pressure_anomaly
        + 0.18 * humidity_stress
        + 0.30 * material_shortage
        + thermal_cooling_interaction
        + mechanical_load_interaction
        + wear_maintenance_interaction
        + recurring_failure_effect
        + cat_effect
        + rng.normal(0.0, 0.45, size=n_samples)
    )

    failure_prob = _sigmoid(logit)
    failure = rng.binomial(n=1, p=failure_prob)

    df = pd.DataFrame(
        {
            "machine_temperature": np.round(machine_temperature, 2),
            "vibration_level": np.round(vibration_level, 2),
            "operating_hours": np.round(operating_hours, 1),
            "pressure": np.round(pressure, 2),
            "humidity": np.round(humidity, 2),
            "power_consumption": np.round(power_consumption, 2),
            "maintenance_days": maintenance_days,
            "previous_failures": previous_failures,
            "production_load": np.round(production_load, 2),
            "cooling_efficiency": np.round(cooling_efficiency, 2),
            "material_availability": np.round(material_availability, 2),
            "machine_age": np.round(machine_age, 2),
            "machine_type": machine_type,
            "shift": shift,
            "production_line": production_line,
            "maintenance_status": maintenance_status,
            "operator_experience": operator_experience,
            "material_type": material_type,
            "failure": failure.astype(int),
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    generated = generate_manufacturing_dataset()
    failure_rate = generated["failure"].mean() * 100
    print(f"Generated {len(generated):,} records at {DATASET_PATH}")
    print(f"Failure class rate: {failure_rate:.2f}% ({generated['failure'].sum():,} failures)")
