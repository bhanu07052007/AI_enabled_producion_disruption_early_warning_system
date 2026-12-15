"""Central configuration for features, paths, and operational risk thresholds."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

DATASET_PATH = DATA_DIR / "manufacturing_dataset.csv"
MODEL_PATH = MODELS_DIR / "catboost_failure_model.cbm"
CALIBRATOR_PATH = MODELS_DIR / "calibrator.joblib"
METRICS_PATH = RESULTS_DIR / "evaluation_metrics.json"
HISTORY_PATH = DATA_DIR / "prediction_history.json"

NUMERICAL_FEATURES = [
    "machine_temperature",
    "vibration_level",
    "operating_hours",
    "pressure",
    "humidity",
    "power_consumption",
    "maintenance_days",
    "previous_failures",
    "production_load",
    "cooling_efficiency",
    "material_availability",
    "machine_age",
]

CATEGORICAL_FEATURES = [
    "machine_type",
    "shift",
    "production_line",
    "maintenance_status",
    "operator_experience",
    "material_type",
]

ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "failure"

CATEGORICAL_CHOICES = {
    "machine_type": [
        "CNC_Mill",
        "Hydraulic_Press",
        "Injection_Molder",
        "Assembly_Robot",
        "Industrial_Lathe",
    ],
    "shift": ["Morning", "Afternoon", "Night"],
    "production_line": ["Line_A", "Line_B", "Line_C", "Line_D"],
    "maintenance_status": ["On_Schedule", "Due_Soon", "Overdue"],
    "operator_experience": ["Junior", "Mid_Level", "Senior"],
    "material_type": ["Steel", "Aluminum", "Polymer", "Composite"],
}

FEATURE_BOUNDS = {
    "machine_temperature": {"min": 30.0, "max": 140.0, "default": 72.0, "unit": "°C", "label": "Machine Temperature"},
    "vibration_level": {"min": 0.2, "max": 18.0, "default": 3.2, "unit": "mm/s", "label": "Vibration Level"},
    "operating_hours": {"min": 50.0, "max": 15000.0, "default": 3500.0, "unit": "hrs", "label": "Operating Hours"},
    "pressure": {"min": 1.0, "max": 15.0, "default": 6.5, "unit": "bar", "label": "Pressure"},
    "humidity": {"min": 15.0, "max": 95.0, "default": 48.0, "unit": "%", "label": "Humidity"},
    "power_consumption": {"min": 10.0, "max": 150.0, "default": 58.0, "unit": "kW", "label": "Power Consumption"},
    "maintenance_days": {"min": 0, "max": 240, "default": 35, "unit": "days", "label": "Days Since Maintenance"},
    "previous_failures": {"min": 0, "max": 10, "default": 1, "unit": "count", "label": "Previous Failures"},
    "production_load": {"min": 20.0, "max": 100.0, "default": 75.0, "unit": "%", "label": "Production Load"},
    "cooling_efficiency": {"min": 25.0, "max": 100.0, "default": 82.0, "unit": "%", "label": "Cooling Efficiency"},
    "material_availability": {"min": 20.0, "max": 100.0, "default": 88.0, "unit": "%", "label": "Material Availability"},
    "machine_age": {"min": 0.2, "max": 25.0, "default": 5.5, "unit": "yrs", "label": "Machine Age"},
}

# Configurable operational risk policy thresholds (upper exclusive bounds except CRITICAL)
DEFAULT_RISK_THRESHOLDS = {
    "LOW": (0.0, 0.20),
    "MODERATE": (0.20, 0.40),
    "ELEVATED": (0.40, 0.60),
    "HIGH": (0.60, 0.80),
    "CRITICAL": (0.80, 1.01),
}
