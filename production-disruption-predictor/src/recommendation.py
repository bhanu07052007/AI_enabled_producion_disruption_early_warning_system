"""Rule-based and SHAP-informed preventive recommendation engine."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple


def generate_risk_factors_and_actions(
    params: Dict[str, Any],
    shap_explanation: Dict[str, Any] | None = None,
    risk_level: str = "LOW",
) -> Tuple[List[str], List[str]]:
    """Derive human-readable risk factors and prioritized preventive actions."""
    risk_factors: List[str] = []
    actions: List[str] = []

    temp = float(params["machine_temperature"])
    vib = float(params["vibration_level"])
    cooling = float(params["cooling_efficiency"])
    maint_days = int(params["maintenance_days"])
    maint_status = str(params["maintenance_status"])
    mat_avail = float(params["material_availability"])
    load = float(params["production_load"])
    prev_failures = int(params["previous_failures"])
    hours = float(params["operating_hours"])
    pressure = float(params["pressure"])
    humidity = float(params["humidity"])
    age = float(params["machine_age"])
    shift = str(params["shift"])
    op_exp = str(params["operator_experience"])

    # Condition-based checks
    if vib >= 5.5:
        risk_factors.append(f"High vibration ({vib:.1f} mm/s)")
        actions.append("Inspect machine bearings, shaft alignment, and mounting bolts")
    if temp >= 85.0:
        risk_factors.append(f"Excessive machine temperature ({temp:.1f} °C)")
        actions.append("Inspect thermal sensors and verify heat dissipation")
    if cooling <= 70.0:
        risk_factors.append(f"Poor cooling efficiency ({cooling:.1f}%)")
        actions.append("Check cooling system, coolant flow, and radiator/fan filters")
    if maint_status == "Overdue" or maint_days >= 90:
        risk_factors.append(f"Maintenance overdue ({maint_days} days since last service)")
        actions.append("Schedule immediate preventive maintenance and lubrication")
    elif maint_status == "Due_Soon" or maint_days >= 50:
        risk_factors.append(f"Maintenance due soon ({maint_days} days since last service)")
        actions.append("Plan upcoming preventive maintenance window")
    if load >= 88.0:
        risk_factors.append(f"High production load ({load:.1f}%)")
        actions.append("Rebalance production load across parallel lines to reduce mechanical stress")
    if mat_avail <= 60.0:
        risk_factors.append(f"Low material availability ({mat_avail:.1f}%)")
        actions.append("Check raw material inventory and adjust production scheduling")
    if prev_failures >= 2:
        risk_factors.append(f"Recurring failure history ({prev_failures} previous failures)")
        actions.append("Conduct root-cause diagnostics on recurring subsystem faults")
    if pressure >= 10.5 or pressure <= 3.0:
        risk_factors.append(f"Abnormal operating pressure ({pressure:.1f} bar)")
        actions.append("Calibrate pressure relief valves and inspect hydraulic/pneumatic seals")
    if humidity >= 75.0:
        risk_factors.append(f"Elevated ambient humidity ({humidity:.1f}%)")
        actions.append("Verify enclosure dehumidification and electrical cabinet seals")
    if age >= 12.0 or hours >= 8500.0:
        risk_factors.append(f"High cumulative wear (Age: {age:.1f} yrs, Hours: {hours:.0f} hrs)")
        actions.append("Perform wear-part thickness and fatigue inspection")
    if shift == "Night" and op_exp == "Junior":
        risk_factors.append("Night shift operation with junior operator supervision")
        actions.append("Provide senior technician checklist review for night shift")

    # Augment with top SHAP risk-increasing features if few rule triggers fired
    if shap_explanation and len(risk_factors) < 3:
        for item in shap_explanation.get("increasing_factors", []):
            label = item["label"]
            if not any(label.lower() in rf.lower() for rf in risk_factors):
                risk_factors.append(f"Elevated model attribution: {label} ({item['value']})")
            if len(risk_factors) >= 4:
                break

    # Deduplicate while preserving order
    unique_factors = list(dict.fromkeys(risk_factors))
    unique_actions = list(dict.fromkeys(actions))

    # Prioritize inspection when multiple risk factors or high/critical risk are detected
    if risk_level in ("HIGH", "CRITICAL") or len(unique_factors) >= 3:
        priority_msg = "PRIORITIZE INSPECTION: Escalate to maintenance lead and prepare backup line capacity"
        if priority_msg not in unique_actions:
            unique_actions.insert(0, priority_msg)

    if not unique_factors:
        unique_factors.append("All operational parameters within nominal operating ranges")
    if not unique_actions:
        unique_actions.append("Continue routine monitoring and standard scheduled maintenance")

    return unique_factors[:6], unique_actions[:6]
