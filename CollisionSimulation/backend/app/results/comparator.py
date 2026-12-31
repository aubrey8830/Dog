"""Side-by-side simulation comparison, condition-locking verification, and export utilities."""
from __future__ import annotations

import csv
import io
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from app.schemas.simulation import CompareRequest, ComparisonMetricDelta, ComparisonResponse


LOCKED_BASELINE_FIELDS = [
    ("dog", "weight_kg", "Dog weight (kg)"),
    ("dog", "body_length_m", "Body length (m)"),
    ("dog", "shoulder_height_m", "Shoulder height (m)"),
    ("dog", "chest_circumference_m", "Chest circumference (m)"),
    ("dog", "neck_circumference_m", "Neck circumference (m)"),
    ("dog", "body_proportion", "Body proportion"),
    ("dog", "posture", "Starting posture"),
    ("dog", "vehicle_position", "Vehicle seat position"),
    ("collision", "vehicle_id", "Vehicle configuration"),
    ("collision", "collision_type", "Collision type"),
    ("collision", "initial_speed_kmh", "Initial speed (km/h)"),
    ("collision", "peak_deceleration_g", "Peak deceleration (g)"),
    ("collision", "pulse_duration_s", "Pulse duration (s)"),
    ("collision", "pulse_shape", "Deceleration pulse shape"),
    ("collision", "simulation_duration_s", "Simulation duration (s)"),
    ("solver", "timestep_s", "Solver timestep (s)"),
    ("solver", "integrator", "Solver integrator"),
]

COMPARED_METRICS = [
    ("max_com_displacement_m", "Maximum COM Displacement"),
    ("final_com_displacement_m", "Final COM Displacement"),
    ("max_segment_displacement_m", "Maximum Segment (Skull) Displacement"),
    ("peak_acceleration_m_s2", "Peak COM Acceleration"),
    ("peak_acceleration_g", "Peak COM Acceleration (g)"),
    ("peak_skull_acceleration_m_s2", "Peak Skull Acceleration"),
    ("peak_restraint_force_n", "Peak Restraint Force"),
    ("max_relative_harness_movement_m", "Max Relative Dog-Harness Movement"),
    ("peak_contact_force_n", "Peak Interior Contact Force"),
    ("peak_cervical_angle_deg", "Peak Cervical Flexion Angle"),
    ("peak_lumbar_angle_deg", "Peak Lumbar Flexion Angle"),
]

NON_CERTIFICATION_DISCLAIMER = (
    "COMPARISON RESEARCH NOTICE: Differences shown reflect numerical simulation outputs under idealized "
    "prescribed crash pulses and simplified restraint models. Do NOT interpret lower displacement or force "
    "alone as proof that one harness configuration is safer in real-world crashes without physical sled testing "
    "and qualified veterinary/biomechanical review."
)


def build_comparison(
    req: CompareRequest,
    sim_a: Dict[str, Any],
    res_a: Dict[str, Any],
    sim_b: Dict[str, Any],
    res_b: Dict[str, Any],
) -> ComparisonResponse:
    mismatches: List[Dict[str, Any]] = []
    warnings: List[str] = []

    allowed = set(req.allowed_varied_dimensions)
    for group, key, label in LOCKED_BASELINE_FIELDS:
        if group in allowed:
            continue
        va = sim_a[group].get(key)
        vb = sim_b[group].get(key)
        if va != vb:
            disp_a, disp_b = va, vb
            if key == "weight_kg" and va is not None and vb is not None:
                disp_a = f"{round(va * 2.20462262185, 1)} lbs ({va} kg)"
                disp_b = f"{round(vb * 2.20462262185, 1)} lbs ({vb} kg)"
            elif key == "initial_speed_kmh" and va is not None and vb is not None:
                disp_a = f"{round(va * 0.621371192237, 1)} mph ({round(va, 1)} km/h)"
                disp_b = f"{round(vb * 0.621371192237, 1)} mph ({round(vb, 1)} km/h)"
            mismatches.append({
                "group": group,
                "field": key,
                "label": label,
                "value_a": disp_a,
                "value_b": disp_b,
            })

    if sim_a["physics_engine"] != sim_b["physics_engine"] or sim_a["model_version"] != sim_b["model_version"]:
        mismatches.append({
            "group": "engine",
            "field": "physics_engine_or_model",
            "label": "Physics engine / model version",
            "value_a": f"{sim_a['physics_engine']} ({sim_a['model_version']})",
            "value_b": f"{sim_b['physics_engine']} ({sim_b['model_version']})",
        })

    if mismatches:
        warnings.append(
            f"Condition-lock mismatch detected across {len(mismatches)} baseline parameter(s). "
            "Interpret differences carefully because baseline conditions are not identical."
        )

    metrics_out: List[ComparisonMetricDelta] = []
    ma = res_a.get("metrics", {})
    mb = res_b.get("metrics", {})

    for mkey, mlabel in COMPARED_METRICS:
        ea = ma.get(mkey, {})
        eb = mb.get(mkey, {})
        va = ea.get("value")
        vb = eb.get("value")
        delta = None
        pct = None
        if va is not None and vb is not None:
            delta = round(vb - va, 4)
            if abs(va) > 1e-6:
                pct = round(((vb - va) / abs(va)) * 100.0, 2)
        prov_a = ea.get("provenance")
        prov_b = eb.get("provenance")
        if prov_a and prov_a != "not_supported":
            resolved_prov = prov_a
        elif prov_b and prov_b != "not_supported":
            resolved_prov = prov_b
        else:
            resolved_prov = prov_a or prov_b or "calculated"

        metrics_out.append(
            ComparisonMetricDelta(
                key=mkey,
                label=mlabel,
                unit=ea.get("unit", eb.get("unit", "")),
                provenance=resolved_prov,
                value_a=va,
                value_b=vb,
                delta_b_minus_a=delta,
                percent_diff=pct,
            )
        )

    return ComparisonResponse(
        comparison_id=f"cmp_{uuid.uuid4().hex[:10]}",
        name=req.name,
        created_at=datetime.now(timezone.utc).isoformat(),
        simulation_a_id=sim_a["simulation_id"],
        simulation_b_id=sim_b["simulation_id"],
        simulation_a_label=sim_a["label"],
        simulation_b_label=sim_b["label"],
        conditions_matched=len(mismatches) == 0,
        mismatched_conditions=mismatches,
        warnings=warnings,
        metrics=metrics_out,
        disclaimer=NON_CERTIFICATION_DISCLAIMER,
        notes=req.notes,
    )


def export_comparison_csv(comp: Dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["# Canine Collision Simulation Comparison Export"])
    w.writerow(["# Comparison ID", comp["comparison_id"], "Name", comp["name"]])
    w.writerow(["# Simulation A", comp["simulation_a_id"], comp["simulation_a_label"]])
    w.writerow(["# Simulation B", comp["simulation_b_id"], comp["simulation_b_label"]])
    w.writerow(["# Conditions Matched", comp["conditions_matched"]])
    w.writerow(["# Disclaimer", comp["disclaimer"]])
    w.writerow(["metric_key", "label", "unit", "provenance", "value_a", "value_b", "delta_b_minus_a", "percent_diff"])
    for m in comp["metrics"]:
        w.writerow([
            m["key"], m["label"], m["unit"], m["provenance"],
            m["value_a"], m["value_b"], m["delta_b_minus_a"], m["percent_diff"],
        ])
    return buf.getvalue()
