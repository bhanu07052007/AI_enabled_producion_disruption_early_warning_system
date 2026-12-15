"""Streamlit web application for AI-Enabled Production Disruption Early Warning System."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CATEGORICAL_CHOICES,
    DATASET_PATH,
    DEFAULT_RISK_THRESHOLDS,
    FEATURE_BOUNDS,
    HISTORY_PATH,
    METRICS_PATH,
    RESULTS_DIR,
)
from src.explainability import get_tree_explainer  # noqa: E402
from src.prediction import (  # noqa: E402
    load_prediction_history,
    load_trained_model,
    predict_failure,
)

st.set_page_config(
    page_title="AI Production Disruption Early Warning System",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

RISK_COLORS = {
    "LOW": "#16a34a",
    "MODERATE": "#65a30d",
    "ELEVATED": "#d97706",
    "HIGH": "#ea580c",
    "CRITICAL": "#dc2626",
}

PRESET_SCENARIOS = {
    "Nominal Operation": {
        "machine_temperature": 68.0,
        "vibration_level": 2.4,
        "operating_hours": 2100.0,
        "pressure": 6.4,
        "humidity": 44.0,
        "power_consumption": 52.0,
        "maintenance_days": 18,
        "previous_failures": 0,
        "production_load": 68.0,
        "cooling_efficiency": 88.0,
        "material_availability": 92.0,
        "machine_age": 3.5,
        "machine_type": "CNC_Mill",
        "shift": "Morning",
        "production_line": "Line_A",
        "maintenance_status": "On_Schedule",
        "operator_experience": "Senior",
        "material_type": "Steel",
    },
    "Elevated Thermal & Load": {
        "machine_temperature": 91.0,
        "vibration_level": 5.8,
        "operating_hours": 6200.0,
        "pressure": 8.9,
        "humidity": 65.0,
        "power_consumption": 89.0,
        "maintenance_days": 62,
        "previous_failures": 2,
        "production_load": 89.0,
        "cooling_efficiency": 64.0,
        "material_availability": 74.0,
        "machine_age": 8.5,
        "machine_type": "Injection_Molder",
        "shift": "Afternoon",
        "production_line": "Line_C",
        "maintenance_status": "Due_Soon",
        "operator_experience": "Mid_Level",
        "material_type": "Polymer",
    },
    "Critical Bearing & Overdue Risk": {
        "machine_temperature": 116.0,
        "vibration_level": 11.5,
        "operating_hours": 11200.0,
        "pressure": 11.8,
        "humidity": 78.0,
        "power_consumption": 124.0,
        "maintenance_days": 145,
        "previous_failures": 5,
        "production_load": 97.0,
        "cooling_efficiency": 41.0,
        "material_availability": 45.0,
        "machine_age": 15.0,
        "machine_type": "Hydraulic_Press",
        "shift": "Night",
        "production_line": "Line_C",
        "maintenance_status": "Overdue",
        "operator_experience": "Junior",
        "material_type": "Composite",
    },
}


@st.cache_resource
def get_model_bundle():
    model, calibrator = load_trained_model()
    explainer = get_tree_explainer(model)
    return model, calibrator, explainer


@st.cache_data
def get_evaluation_metrics():
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def get_dataset_summary():
    if not DATASET_PATH.exists():
        return None
    df = pd.read_csv(DATASET_PATH)
    return {
        "total_records": len(df),
        "failure_rate": float(df["failure"].mean()),
        "machine_types": df["machine_type"].value_counts().to_dict(),
        "lines": df["production_line"].value_counts().to_dict(),
    }


def render_probability_gauge(prob_pct: float, risk_level: str) -> go.Figure:
    color = RISK_COLORS.get(risk_level, "#dc2626")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "font": {"size": 42, "color": color}},
            title={"text": f"Failure Probability ({risk_level})", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 20], "color": "#dcfce7"},
                    {"range": [20, 40], "color": "#ecfccb"},
                    {"range": [40, 60], "color": "#fef3c7"},
                    {"range": [60, 80], "color": "#ffedd5"},
                    {"range": [80, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 3},
                    "thickness": 0.75,
                    "value": prob_pct,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def render_shap_chart(shap_explanation: dict) -> go.Figure:
    top_contribs = shap_explanation["contributions"][:10][::-1]
    labels = [f"{c['label']} ({c['value']})" for c in top_contribs]
    values = [c["shap_value"] for c in top_contribs]
    colors = ["#dc2626" if v > 0 else "#16a34a" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="SHAP Feature Contributions (Red = Increases Risk, Green = Reduces Risk)",
        xaxis_title="SHAP Impact on Failure Log-Odds",
        height=380,
        margin=dict(l=10, r=40, t=45, b=20),
    )
    return fig


def build_risk_thresholds_from_sidebar():
    st.sidebar.markdown("---")
    with st.sidebar.expander("Configurable Risk Policy", expanded=False):
        st.caption("Risk classification is a configurable operational policy, not a universal safety standard.")
        t_mod = st.slider("LOW -> MODERATE (%)", 10, 30, 20) / 100.0
        t_elev = st.slider("MODERATE -> ELEVATED (%)", 30, 50, 40) / 100.0
        t_high = st.slider("ELEVATED -> HIGH (%)", 50, 70, 60) / 100.0
        t_crit = st.slider("HIGH -> CRITICAL (%)", 70, 90, 80) / 100.0
    return {
        "LOW": (0.0, t_mod),
        "MODERATE": (t_mod, t_elev),
        "ELEVATED": (t_elev, t_high),
        "HIGH": (t_high, t_crit),
        "CRITICAL": (t_crit, 1.01),
    }


def main():
    st.markdown(
        """
        <style>
        .big-prob-card {
            padding: 1.25rem;
            border-radius: 0.75rem;
            border: 2px solid #e2e8f0;
            background-color: #f8fafc;
            text-align: center;
        }
        .prob-title { font-size: 0.95rem; font-weight: 700; letter-spacing: 0.08em; color: #475569; }
        .prob-value { font-size: 3.1rem; font-weight: 800; line-height: 1.1; margin: 0.35rem 0; }
        .risk-badge {
            display: inline-block;
            padding: 0.3rem 0.9rem;
            border-radius: 999px;
            color: white;
            font-weight: 700;
            font-size: 0.95rem;
            letter-spacing: 0.05em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("⚙️ AI-Enabled Production Disruption Early Warning System")
    st.caption(
        "CatBoost Machine Learning + SHAP Explainability | Synthetic demonstration pipeline (not validated real-world probabilities)"
    )

    try:
        model, calibrator, explainer = get_model_bundle()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    page = st.sidebar.radio(
        "Navigation",
        [
            "Machine Failure Prediction",
            "Operations Dashboard",
            "Model Performance",
            "Prediction History",
        ],
    )
    thresholds = build_risk_thresholds_from_sidebar()

    if page == "Machine Failure Prediction":
        render_prediction_page(model, calibrator, explainer, thresholds)
    elif page == "Operations Dashboard":
        render_dashboard_page()
    elif page == "Model Performance":
        render_performance_page()
    else:
        render_history_page()


def render_prediction_page(model, calibrator, explainer, thresholds):
    st.subheader("Machine Operational Parameters")

    preset_col1, preset_col2 = st.columns([2, 3])
    with preset_col1:
        selected_preset = st.selectbox("Load Operational Preset", list(PRESET_SCENARIOS.keys()))
    with preset_col2:
        st.info("Adjust any slider, numerical field, or dropdown below. Predictions are computed live by the trained CatBoost model.")

    defaults = PRESET_SCENARIOS[selected_preset]

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Thermal & Mechanical**")
            machine_temperature = st.slider(
                "Machine Temperature (°C)",
                float(FEATURE_BOUNDS["machine_temperature"]["min"]),
                float(FEATURE_BOUNDS["machine_temperature"]["max"]),
                float(defaults["machine_temperature"]),
                step=0.5,
            )
            vibration_level = st.slider(
                "Vibration Level (mm/s)",
                float(FEATURE_BOUNDS["vibration_level"]["min"]),
                float(FEATURE_BOUNDS["vibration_level"]["max"]),
                float(defaults["vibration_level"]),
                step=0.1,
            )
            cooling_efficiency = st.slider(
                "Cooling Efficiency (%)",
                float(FEATURE_BOUNDS["cooling_efficiency"]["min"]),
                float(FEATURE_BOUNDS["cooling_efficiency"]["max"]),
                float(defaults["cooling_efficiency"]),
                step=0.5,
            )
            pressure = st.number_input(
                "Pressure (bar)",
                min_value=float(FEATURE_BOUNDS["pressure"]["min"]),
                max_value=float(FEATURE_BOUNDS["pressure"]["max"]),
                value=float(defaults["pressure"]),
                step=0.1,
            )
            humidity = st.slider(
                "Humidity (%)",
                float(FEATURE_BOUNDS["humidity"]["min"]),
                float(FEATURE_BOUNDS["humidity"]["max"]),
                float(defaults["humidity"]),
                step=0.5,
            )
            power_consumption = st.number_input(
                "Power Consumption (kW)",
                min_value=float(FEATURE_BOUNDS["power_consumption"]["min"]),
                max_value=float(FEATURE_BOUNDS["power_consumption"]["max"]),
                value=float(defaults["power_consumption"]),
                step=1.0,
            )

        with c2:
            st.markdown("**Wear, Load & Supply**")
            production_load = st.slider(
                "Production Load (%)",
                float(FEATURE_BOUNDS["production_load"]["min"]),
                float(FEATURE_BOUNDS["production_load"]["max"]),
                float(defaults["production_load"]),
                step=0.5,
            )
            operating_hours = st.number_input(
                "Operating Hours (hrs)",
                min_value=float(FEATURE_BOUNDS["operating_hours"]["min"]),
                max_value=float(FEATURE_BOUNDS["operating_hours"]["max"]),
                value=float(defaults["operating_hours"]),
                step=50.0,
            )
            machine_age = st.slider(
                "Machine Age (years)",
                float(FEATURE_BOUNDS["machine_age"]["min"]),
                float(FEATURE_BOUNDS["machine_age"]["max"]),
                float(defaults["machine_age"]),
                step=0.5,
            )
            maintenance_days = st.number_input(
                "Days Since Maintenance",
                min_value=int(FEATURE_BOUNDS["maintenance_days"]["min"]),
                max_value=int(FEATURE_BOUNDS["maintenance_days"]["max"]),
                value=int(defaults["maintenance_days"]),
                step=1,
            )
            previous_failures = st.number_input(
                "Previous Failures",
                min_value=int(FEATURE_BOUNDS["previous_failures"]["min"]),
                max_value=int(FEATURE_BOUNDS["previous_failures"]["max"]),
                value=int(defaults["previous_failures"]),
                step=1,
            )
            material_availability = st.slider(
                "Material Availability (%)",
                float(FEATURE_BOUNDS["material_availability"]["min"]),
                float(FEATURE_BOUNDS["material_availability"]["max"]),
                float(defaults["material_availability"]),
                step=0.5,
            )

        with c3:
            st.markdown("**Operational Context**")
            machine_type = st.selectbox(
                "Machine Type",
                CATEGORICAL_CHOICES["machine_type"],
                index=CATEGORICAL_CHOICES["machine_type"].index(defaults["machine_type"]),
            )
            shift = st.selectbox(
                "Shift",
                CATEGORICAL_CHOICES["shift"],
                index=CATEGORICAL_CHOICES["shift"].index(defaults["shift"]),
            )
            production_line = st.selectbox(
                "Production Line",
                CATEGORICAL_CHOICES["production_line"],
                index=CATEGORICAL_CHOICES["production_line"].index(defaults["production_line"]),
            )
            maintenance_status = st.selectbox(
                "Maintenance Status",
                CATEGORICAL_CHOICES["maintenance_status"],
                index=CATEGORICAL_CHOICES["maintenance_status"].index(defaults["maintenance_status"]),
            )
            operator_experience = st.selectbox(
                "Operator Experience",
                CATEGORICAL_CHOICES["operator_experience"],
                index=CATEGORICAL_CHOICES["operator_experience"].index(defaults["operator_experience"]),
            )
            material_type = st.selectbox(
                "Material Type",
                CATEGORICAL_CHOICES["material_type"],
                index=CATEGORICAL_CHOICES["material_type"].index(defaults["material_type"]),
            )

        submitted = st.form_submit_button("PREDICT FAILURE PROBABILITY", type="primary", use_container_width=True)

    params = {
        "machine_temperature": machine_temperature,
        "vibration_level": vibration_level,
        "operating_hours": operating_hours,
        "pressure": pressure,
        "humidity": humidity,
        "power_consumption": power_consumption,
        "maintenance_days": int(maintenance_days),
        "previous_failures": int(previous_failures),
        "production_load": production_load,
        "cooling_efficiency": cooling_efficiency,
        "material_availability": material_availability,
        "machine_age": machine_age,
        "machine_type": machine_type,
        "shift": shift,
        "production_line": production_line,
        "maintenance_status": maintenance_status,
        "operator_experience": operator_experience,
        "material_type": material_type,
    }

    # Always compute live prediction; log to history when button is clicked
    result = predict_failure(
        params,
        model=model,
        calibrator=calibrator,
        explainer=explainer,
        thresholds=thresholds,
        log_history=submitted,
    )

    st.markdown("---")
    res_col1, res_col2 = st.columns([1, 1.3])
    risk_level = result["risk_level"]
    color = RISK_COLORS.get(risk_level, "#dc2626")

    with res_col1:
        st.markdown(
            f"""
            <div class="big-prob-card">
                <div class="prob-title">MACHINE FAILURE PROBABILITY</div>
                <div class="prob-value" style="color: {color};">{result['failure_percentage']:.1f}%</div>
                <div style="margin-bottom: 0.75rem;">
                    <span class="risk-badge" style="background-color: {color};">{risk_level} RISK</span>
                </div>
                <div style="font-size: 1rem; color: #334155;">
                    <strong>No Failure Probability:</strong> {result['no_failure_percentage']:.1f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with res_col2:
        st.plotly_chart(render_probability_gauge(result["failure_percentage"], risk_level), use_container_width=True)

    f_col, a_col = st.columns(2)
    with f_col:
        st.markdown("### Main Risk-Contributing Factors")
        for idx, factor in enumerate(result["risk_factors"], start=1):
            st.markdown(f"{idx}. {factor}")

    with a_col:
        st.markdown("### Recommended Preventive Actions")
        for idx, action in enumerate(result["recommended_actions"], start=1):
            st.markdown(f"{idx}. {action}")

    st.markdown("### Explainable AI (SHAP Local Attribution)")
    st.plotly_chart(render_shap_chart(result["shap_explanation"]), use_container_width=True)
    st.caption("Note: SHAP feature importance explains model attribution for this prediction and does not prove causation.")


def render_dashboard_page():
    st.subheader("Production Monitoring Overview")
    history = load_prediction_history()
    ds_summary = get_dataset_summary()

    total_monitored = len(history) if history else (ds_summary["total_records"] if ds_summary else 0)
    high_risk_count = sum(1 for h in history if h.get("risk_level") in ("HIGH", "CRITICAL"))
    avg_prob = (
        sum(h.get("failure_probability", 0.0) for h in history) / len(history) * 100.0
        if history
        else (ds_summary["failure_rate"] * 100.0 if ds_summary else 0.0)
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Predictions Logged", f"{len(history)}")
    k2.metric("High/Critical Alerts", f"{high_risk_count}")
    k3.metric("Avg Failure Probability", f"{avg_prob:.1f}%")
    k4.metric("Training Dataset Records", f"{ds_summary['total_records']:,}" if ds_summary else "N/A")

    if history:
        hist_df = pd.DataFrame(
            [
                {
                    "Timestamp": h["timestamp"],
                    "Machine Type": h["input_parameters"]["machine_type"],
                    "Line": h["input_parameters"]["production_line"],
                    "Failure Prob (%)": h["failure_percentage"],
                    "Risk Level": h["risk_level"],
                }
                for h in history
            ]
        )
        c1, c2 = st.columns(2)
        with c1:
            dist = hist_df["Risk Level"].value_counts().reset_index()
            dist.columns = ["Risk Level", "Count"]
            fig = go.Figure(
                go.Bar(
                    x=dist["Risk Level"],
                    y=dist["Count"],
                    marker_color=[RISK_COLORS.get(r, "#64748b") for r in dist["Risk Level"]],
                )
            )
            fig.update_layout(title="Predicted Risk Distribution", height=320)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown("#### Recent Predictions")
            st.dataframe(hist_df.head(10), use_container_width=True, hide_index=True)
    else:
        st.info("No live predictions logged yet. Run a prediction on the 'Machine Failure Prediction' page and click the button to populate live monitoring metrics.")


def render_performance_page():
    st.subheader("CatBoost Model Evaluation & Explainability")
    metrics = get_evaluation_metrics()
    if not metrics:
        st.warning("Evaluation metrics not found. Run `python src/train_model.py` first.")
        return

    tm = metrics["test_metrics"]
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Accuracy", f"{tm['accuracy']*100:.2f}%")
    m2.metric("Precision", f"{tm['precision']*100:.2f}%")
    m3.metric("Recall (Failure)", f"{tm['recall']*100:.2f}%")
    m4.metric("F1-Score", f"{tm['f1_score']*100:.2f}%")
    m5.metric("ROC-AUC", f"{tm['roc_auc']:.4f}")
    m6.metric("PR-AUC", f"{tm['pr_auc']:.4f}")

    cal = metrics.get("calibration", {})
    st.caption(
        f"Best Iteration: {metrics.get('best_iteration')} | "
        f"Raw Brier Score: {cal.get('raw_brier_score', 0):.4f} | "
        f"Platt Calibration Applied: {cal.get('platt_calibration_applied')}"
    )

    p1, p2 = st.columns(2)
    with p1:
        if (RESULTS_DIR / "confusion_matrix.png").exists():
            st.image(str(RESULTS_DIR / "confusion_matrix.png"), caption="Test Set Confusion Matrix")
        if (RESULTS_DIR / "calibration_curve.png").exists():
            st.image(str(RESULTS_DIR / "calibration_curve.png"), caption="Probability Calibration Curve")
    with p2:
        if (RESULTS_DIR / "feature_importance.png").exists():
            st.image(str(RESULTS_DIR / "feature_importance.png"), caption="CatBoost Feature Importance")
        if (RESULTS_DIR / "shap_summary.png").exists():
            st.image(str(RESULTS_DIR / "shap_summary.png"), caption="Global SHAP Feature Impact")

    if (RESULTS_DIR / "roc_pr_curves.png").exists():
        st.image(str(RESULTS_DIR / "roc_pr_curves.png"), caption="ROC & Precision-Recall Curves")


def render_history_page():
    st.subheader("Prediction History Log")
    history = load_prediction_history()
    if not history:
        st.info("Prediction history is currently empty. Submit a prediction to log it here.")
        return

    rows = []
    for h in history:
        p = h["input_parameters"]
        rows.append(
            {
                "Timestamp": h["timestamp"],
                "Failure Prob (%)": h["failure_percentage"],
                "Risk Level": h["risk_level"],
                "Machine Type": p["machine_type"],
                "Line": p["production_line"],
                "Temp (°C)": p["machine_temperature"],
                "Vibration (mm/s)": p["vibration_level"],
                "Cooling (%)": p["cooling_efficiency"],
                "Load (%)": p["production_load"],
                "Maint Status": p["maintenance_status"],
                "Top Risk Factor": h["risk_factors"][0] if h.get("risk_factors") else "",
            }
        )
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns([1, 4])
    with c1:
        st.download_button(
            "Download History CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv",
        )
    with c2:
        if st.button("Clear History"):
            HISTORY_PATH.write_text("[]", encoding="utf-8")
            st.rerun()


if __name__ == "__main__":
    main()
