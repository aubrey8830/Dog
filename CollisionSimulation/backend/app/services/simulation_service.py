"""Asynchronous background simulation execution and orchestration service."""
from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from app.biomechanics.dog_model import validate_and_scale_dog
from app.database.repository import SimulationRepository
from app.schemas.simulation import SimulationCreateRequest
from app.simulation.factory import create_simulation_engine


class SimulationService:
    """Manages queued/running/completed/failed simulation lifecycles without blocking HTTP requests."""

    def __init__(self, repository: SimulationRepository, max_workers: int = 2) -> None:
        self.repo = repository
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="sim_worker")

    def submit_simulation(self, request: SimulationCreateRequest, run_sync: bool = False) -> Dict[str, Any]:
        # Validate dog dimensions synchronously so invalid requests fail immediately with HTTP 422/400
        scaled = validate_and_scale_dog(request.dog)
        if not scaled["valid"]:
            raise ValueError("; ".join(scaled["validation_errors"]))

        # Validate engine availability upfront
        engine = create_simulation_engine(request.solver.engine)

        sim_id = f"sim_{uuid.uuid4().hex[:10]}"
        now = datetime.now(timezone.utc).isoformat()
        record = {
            "simulation_id": sim_id,
            "label": request.label,
            "status": "queued",
            "progress": 0.0,
            "created_at": now,
            "completed_at": None,
            "error_message": None,
            "model_version": scaled["model_version"],
            "physics_engine": engine.engine_name,
            "physics_engine_version": engine.engine_version,
            "dog": request.dog.model_dump(),
            "behavior": request.behavior.model_dump(),
            "collision": request.collision.model_dump(),
            "harness": request.harness.model_dump(),
            "solver": request.solver.model_dump(),
            "notes": request.notes,
            "quick_metrics": None,
        }
        self.repo.create_simulation(record)

        if run_sync:
            self._execute_simulation(sim_id, request)
            return self.repo.get_simulation(sim_id) or record

        self._executor.submit(self._execute_simulation, sim_id, request)
        return record

    def _execute_simulation(self, sim_id: str, request: SimulationCreateRequest) -> None:
        try:
            self.repo.update_simulation_status(sim_id, "running", 0.05)
            engine = create_simulation_engine(request.solver.engine)
            engine.load_model(request.dog.model_variant)
            engine.configure_model(request)
            engine.configure_collision(request)

            def on_progress(p: float) -> None:
                self.repo.update_simulation_status(sim_id, "running", round(0.05 + 0.85 * p, 3))

            engine.run_simulation(progress_callback=on_progress)
            results = engine.collect_results()
            frames = getattr(engine, "frames", [])

            # Attach simulation_id metadata into results
            results["simulation_id"] = sim_id
            results["label"] = request.label

            quick = {
                "max_com_displacement_m": results["metrics"]["max_com_displacement_m"]["value"],
                "peak_acceleration_g": results["metrics"]["peak_acceleration_g"]["value"],
                "peak_restraint_force_n": results["metrics"]["peak_restraint_force_n"]["value"],
                "peak_contact_force_n": results["metrics"]["peak_contact_force_n"]["value"],
                "frame_count": len(frames),
            }

            self.repo.save_simulation_outputs(sim_id, results, frames)
            self.repo.update_simulation_status(
                sim_id,
                status="completed",
                progress=1.0,
                completed_at=datetime.now(timezone.utc).isoformat(),
                quick_metrics=quick,
            )
        except Exception as exc:
            self.repo.update_simulation_status(
                sim_id,
                status="failed",
                progress=0.0,
                completed_at=datetime.now(timezone.utc).isoformat(),
                error_message=str(exc),
            )

    def export_simulation(self, sim_id: str, fmt: str = "csv") -> Optional[str]:
        sim = self.repo.get_simulation(sim_id)
        results = self.repo.get_simulation_results(sim_id)
        if not sim or not results:
            return None

        import csv
        import io
        import json

        if fmt == "config":
            return json.dumps({
                "simulation_id": sim["simulation_id"],
                "label": sim["label"],
                "created_at": sim["created_at"],
                "model_version": sim["model_version"],
                "physics_engine": sim["physics_engine"],
                "physics_engine_version": sim["physics_engine_version"],
                "dog": sim["dog"],
                "behavior": sim["behavior"],
                "collision": sim["collision"],
                "harness": sim["harness"],
                "solver": sim["solver"],
                "notes": sim["notes"],
            }, indent=2)

        if fmt == "summary" or fmt == "json":
            summary = dict(results)
            if fmt == "summary":
                summary.pop("timeseries", None)
            summary["configuration"] = {
                "dog": sim["dog"],
                "behavior": sim["behavior"],
                "collision": sim["collision"],
                "harness": sim["harness"],
                "solver": sim["solver"],
            }
            return json.dumps(summary, indent=2)

        # Default: CSV time-series with metadata provenance header
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["# Canine Automotive Collision Simulation Time-Series Export"])
        writer.writerow(["# Simulation ID", sim["simulation_id"], "Label", sim["label"]])
        writer.writerow(["# Timestamp", sim["created_at"], "Engine", f"{sim['physics_engine']} {sim['physics_engine_version']}"])
        writer.writerow(["# Model Version", sim["model_version"]])
        weight_kg = sim['dog']['weight_kg']
        weight_lbs = round(weight_kg * 2.20462262185, 2)
        speed_kmh = sim['collision']['initial_speed_kmh']
        speed_mph = round(speed_kmh * 0.621371192237, 2)
        writer.writerow(["# Dog", f"{weight_lbs} lbs ({weight_kg} kg)", sim["dog"]["posture"], sim["dog"]["vehicle_position"]])
        writer.writerow(["# Collision", sim["collision"]["collision_type"], f"{speed_mph} mph ({speed_kmh} km/h)", f"{sim['collision']['peak_deceleration_g']}g"])
        writer.writerow(["# Behavior", sim["behavior"]["mode"], "Harness", sim["harness"]["preset_id"]])
        writer.writerow(["# Notice", results.get("limitations_notice", "")])

        ts = results["timeseries"]
        att_ids = list(ts.get("attachments", {}).keys())
        headers = [
            "time_s", "vehicle_decel_g",
            "com_disp_mag_m", "com_disp_x_m", "com_disp_y_m", "com_disp_z_m",
            "com_acc_m_s2", "com_acc_g", "skull_acc_m_s2", "pelvis_acc_m_s2",
            "harness_force_n", "contact_force_n",
            "cervical_pitch_deg", "lumbar_pitch_deg", "hip_L_deg", "shoulder_L_deg",
            "muscle_activation", "estimated_muscle_force_n",
        ] + [f"attachment_{aid}_n" for aid in att_ids]
        writer.writerow(headers)

        n = len(ts["time_s"])
        for i in range(n):
            row = [
                ts["time_s"][i], ts["vehicle_decel_g"][i],
                ts["com_disp_mag_m"][i], ts["com_disp_x_m"][i], ts["com_disp_y_m"][i], ts["com_disp_z_m"][i],
                ts["com_acc_m_s2"][i], ts["com_acc_g"][i], ts["skull_acc_m_s2"][i], ts["pelvis_acc_m_s2"][i],
                ts["harness_force_n"][i], ts["contact_force_n"][i],
                ts["cervical_pitch_deg"][i], ts["lumbar_pitch_deg"][i], ts["hip_L_deg"][i], ts["shoulder_L_deg"][i],
                ts["muscle_activation"][i], ts["estimated_muscle_force_n"][i],
            ] + [ts["attachments"][aid][i] for aid in att_ids]
            writer.writerow(row)
        return buf.getvalue()
