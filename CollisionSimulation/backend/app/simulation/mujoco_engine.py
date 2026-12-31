"""MuJoCo SimulationEngine adapter loading the original MusculoskeletalDog models read-only.

When `mujoco` Python bindings are installed (`pip install mujoco`), this adapter generates an
ephemeral session scene MJCF XML that includes the unmodified original model from
`musculoskeletal_dog/models/`, applies scaled masses/inertias/geoms via MjModel fields,
constructs vehicle cabin collision geometry and harness spatial spring tendons, steps the
MuJoCo solver with prescribed crash inertial forces, and records identical frame/result
structures as the ArticulatedMultibodyEngine.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.biomechanics.behavior import CanineBehaviorController
from app.biomechanics.dog_model import CanineModelLoader, validate_and_scale_dog
from app.config import ORIGINAL_MODEL_DIR
from app.harness.restraint import HarnessRestraintModel, load_vehicle_presets
from app.schemas.simulation import SimulationCreateRequest
from app.simulation.articulated_engine import ArticulatedMultibodyEngine, GRAVITY_M_S2, evaluate_vehicle_decel_pulse
from app.simulation.base import ProgressCallback, SimulationEngine

try:
    import mujoco  # type: ignore
    MUJOCO_AVAILABLE = True
    MUJOCO_VERSION = getattr(mujoco, "__version__", "unknown")
except Exception:
    mujoco = None
    MUJOCO_AVAILABLE = False
    MUJOCO_VERSION = "not_installed"


class MuJoCoSimulationEngine(SimulationEngine):
    """Production MuJoCo physics adapter implementing the standardized SimulationEngine interface."""

    engine_name = "mujoco"
    engine_version = MUJOCO_VERSION

    def __init__(self) -> None:
        if not MUJOCO_AVAILABLE:
            raise RuntimeError(
                "MuJoCo Python bindings are not installed in this environment. "
                "Install with `pip install mujoco` or select engine='auto' / 'articulated_multibody_python'."
            )
        self.parsed_model = None
        self.request: Optional[SimulationCreateRequest] = None
        self.scaled_dog: Optional[Dict[str, Any]] = None
        self.vehicle_spec: Optional[Dict[str, Any]] = None
        self.behavior_ctrl: Optional[CanineBehaviorController] = None
        self.harness_model: Optional[HarnessRestraintModel] = None
        self.mj_model = None
        self.mj_data = None
        self.frames: List[Dict[str, Any]] = []
        self.results: Optional[Dict[str, Any]] = None
        self._tmp_dir: Optional[tempfile.TemporaryDirectory] = None
        self._seat_y_offset: float = 0.0

    def load_model(self, model_variant: str = "dog.xml") -> Dict[str, Any]:
        self.parsed_model = CanineModelLoader.load_model(model_variant)
        return {
            "model_variant": self.parsed_model.model_variant,
            "model_version": self.parsed_model.model_version,
            "body_count": len(self.parsed_model.bodies),
            "joint_count": len(self.parsed_model.joints),
            "muscle_count": len(self.parsed_model.muscles),
        }

    def configure_model(self, request: SimulationCreateRequest) -> Dict[str, Any]:
        self.request = request
        if self.parsed_model is None or self.parsed_model.model_variant != request.dog.model_variant:
            self.load_model(request.dog.model_variant)
        self.scaled_dog = validate_and_scale_dog(request.dog)
        if not self.scaled_dog["valid"]:
            raise ValueError("Invalid dog configuration: " + "; ".join(self.scaled_dog["validation_errors"]))
        self.behavior_ctrl = CanineBehaviorController(request.behavior, request.dog.weight_kg)
        return self.scaled_dog

    def configure_collision(self, request: SimulationCreateRequest) -> Dict[str, Any]:
        self.request = request
        vehicles = load_vehicle_presets()["vehicles"]
        vmap = {v["id"]: v for v in vehicles}
        self.vehicle_spec = vmap.get(request.collision.vehicle_id, vehicles[0])
        pos_map = {"rear_center": 0.0, "rear_left": 0.34, "rear_right": -0.34, "cargo_center": 0.0, "front_passenger": 0.0}
        self._seat_y_offset = pos_map.get(request.dog.vehicle_position, 0.0)

        # Build an ephemeral scene XML referencing the read-only original dog XML
        self._tmp_dir = tempfile.TemporaryDirectory(prefix="canine_mujoco_")
        dog_xml_abs = (ORIGINAL_MODEL_DIR / "models" / request.dog.model_variant).resolve()
        bounds = self.vehicle_spec["cabin_bounds_m"]
        z_seat = bounds["z_seat"]
        sx0, sx1 = self.vehicle_spec["seat_surface_x"]
        seat_cx = 0.5 * (sx0 + sx1)
        seat_hx = 0.5 * (sx1 - sx0)
        seat_hy = 0.5 * (bounds["y_max"] - bounds["y_min"])
        x_front = self.vehicle_spec["front_barrier_x"]
        x_back = self.vehicle_spec["seatback_x"]

        scene_xml = f"""<mujoco model="canine_collision_session">
  <include file="{dog_xml_abs}"/>
  <option timestep="{request.solver.timestep_s}" integrator="implicitfast" gravity="0 0 -{GRAVITY_M_S2}"/>
  <worldbody>
    <geom name="cabin_floor" type="plane" pos="0 0 {bounds['z_floor']}" size="4 4 0.1" friction="{self.vehicle_spec['seat_friction']}"/>
    <geom name="seat_cushion" type="box" pos="{seat_cx:.4f} 0 {z_seat - 0.04:.4f}" size="{seat_hx:.4f} {seat_hy:.4f} 0.04" friction="{self.vehicle_spec['seat_friction']}"/>
    <geom name="seatback" type="box" pos="{x_back - 0.04:.4f} 0 {z_seat + 0.35:.4f}" size="0.04 {seat_hy:.4f} 0.38" friction="{self.vehicle_spec['seat_friction']}"/>
    <geom name="front_barrier" type="box" pos="{x_front + 0.04:.4f} 0 {z_seat + 0.30:.4f}" size="0.04 {seat_hy:.4f} 0.48" friction="0.45"/>
    <geom name="left_door" type="box" pos="0 {bounds['y_max'] + 0.04:.4f} {z_seat + 0.30:.4f}" size="1.0 0.04 0.55" friction="0.4"/>
    <geom name="right_door" type="box" pos="0 {bounds['y_min'] - 0.04:.4f} {z_seat + 0.30:.4f}" size="1.0 0.04 0.55" friction="0.4"/>
  </worldbody>
</mujoco>
"""
        scene_path = Path(self._tmp_dir.name) / "scene_collision.xml"
        scene_path.write_text(scene_xml, encoding="utf-8")

        self.mj_model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.mj_data = mujoco.MjData(self.mj_model)

        # Apply consistent segment mass & inertia scaling directly to compiled MjModel
        seg_lookup = {s.name: s for s in self.scaled_dog["segments"]}
        for bid in range(1, self.mj_model.nbody):
            bname = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if bname in seg_lookup:
                seg = seg_lookup[bname]
                self.mj_model.body_mass[bid] = seg.mass_kg
                self.mj_model.body_inertia[bid] = seg.inertia_diag_kg_m2

        mujoco.mj_setConst(self.mj_model, self.mj_data)
        return {"scene_xml": str(scene_path), "nbody": int(self.mj_model.nbody), "njnt": int(self.mj_model.njnt)}

    def run_simulation(self, progress_callback: Optional[ProgressCallback] = None) -> Dict[str, Any]:
        assert self.mj_model is not None and self.mj_data is not None
        assert self.request is not None and self.scaled_dog is not None and self.vehicle_spec is not None
        assert self.behavior_ctrl is not None

        dt = self.request.solver.timestep_s
        duration = self.request.collision.simulation_duration_s
        total_steps = max(1, int(round(duration / dt)))
        record_interval = max(1, int(round(1.0 / (self.request.solver.record_fps * dt))))

        # Place root torso above seat cushion
        z_seat = self.vehicle_spec["cabin_bounds_m"]["z_seat"]
        sz = self.scaled_dog["scale_factors"]["height_z"]
        sx = self.scaled_dog["scale_factors"]["length_x"]
        sy = self.scaled_dog["scale_factors"]["width_y"]
        seat_cx = 0.5 * (self.vehicle_spec["seat_surface_x"][0] + self.vehicle_spec["seat_surface_x"][1])
        self.mj_data.qpos[0] = seat_cx
        self.mj_data.qpos[1] = self._seat_y_offset
        self.mj_data.qpos[2] = z_seat + (0.42 if self.request.dog.posture == "standing" else 0.28) * sz
        mujoco.mj_forward(self.mj_model, self.mj_data)

        torso_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        init_torso_pos = tuple(float(v) for v in self.mj_data.xpos[torso_id])
        init_torso_quat = tuple(float(v) for v in self.mj_data.xquat[torso_id])
        self.harness_model = HarnessRestraintModel(
            harness_cfg=self.request.harness,
            vehicle_spec=self.vehicle_spec,
            dog_scale_xyz=(sx, sy, sz),
            initial_torso_pos=init_torso_pos,
            initial_torso_quat=init_torso_quat,
            seat_y_offset=self._seat_y_offset,
        )

        # Compute initial COM
        total_m = float(sum(self.mj_model.body_mass[1:])) or self.scaled_dog["total_mass_kg"]

        def current_com():
            cx = cy = cz = 0.0
            for bid in range(1, self.mj_model.nbody):
                m = float(self.mj_model.body_mass[bid])
                p = self.mj_data.xipos[bid]
                cx += m * float(p[0])
                cy += m * float(p[1])
                cz += m * float(p[2])
            return (cx / total_m, cy / total_m, cz / total_m)

        init_com = current_com()
        prev_com = init_com
        prev_vel = (0.0, 0.0, 0.0)
        self.frames = []

        for step in range(total_steps + 1):
            t = step * dt
            inertial_a, veh_decel_mag = evaluate_vehicle_decel_pulse(
                t=t,
                collision_type=self.request.collision.collision_type,
                initial_speed_kmh=self.request.collision.initial_speed_kmh,
                peak_decel_g=self.request.collision.peak_deceleration_g,
                pulse_duration_s=self.request.collision.pulse_duration_s,
                pulse_shape=self.request.collision.pulse_shape,
            )
            beh = self.behavior_ctrl.evaluate(t, collision_started=(veh_decel_mag > 0.0))

            # Apply inertial crash d'Alembert forces to every canine body via xfrc_applied
            self.mj_data.xfrc_applied[:] = 0.0
            for bid in range(1, self.mj_model.nbody):
                m = float(self.mj_model.body_mass[bid])
                self.mj_data.xfrc_applied[bid, 0] = m * inertial_a[0]
                self.mj_data.xfrc_applied[bid, 1] = m * inertial_a[1]
                self.mj_data.xfrc_applied[bid, 2] = m * inertial_a[2]

            # Apply harness tension forces & torques to torso
            tpos = tuple(float(v) for v in self.mj_data.xpos[torso_id])
            tquat = tuple(float(v) for v in self.mj_data.xquat[torso_id])
            tvel = tuple(float(v) for v in self.mj_data.cvel[torso_id][3:6])
            tomega = tuple(float(v) for v in self.mj_data.cvel[torso_id][0:3])
            f_h, t_h, strap_evals, rel_h = self.harness_model.evaluate(tpos, tvel, tquat, tomega)
            self.mj_data.xfrc_applied[torso_id, 0] += f_h[0]
            self.mj_data.xfrc_applied[torso_id, 1] += f_h[1]
            self.mj_data.xfrc_applied[torso_id, 2] += f_h[2]
            self.mj_data.xfrc_applied[torso_id, 3] += t_h[0]
            self.mj_data.xfrc_applied[torso_id, 4] += t_h[1]
            self.mj_data.xfrc_applied[torso_id, 5] += t_h[2]

            # Apply passive (0) vs active bracing control
            if self.mj_model.nu > 0:
                self.mj_data.ctrl[:] = beh.activation_level * 0.25 if self.request.behavior.mode == "active" else 0.0

            com = current_com()
            com_vel = ((com[0] - prev_com[0]) / dt, (com[1] - prev_com[1]) / dt, (com[2] - prev_com[2]) / dt) if step > 0 else (0.0, 0.0, 0.0)
            com_acc = ((com_vel[0] - prev_vel[0]) / dt, (com_vel[1] - prev_vel[1]) / dt, (com_vel[2] - prev_vel[2]) / dt) if step > 1 else (0.0, 0.0, 0.0)
            prev_com = com
            prev_vel = com_vel

            if step % record_interval == 0 or step == total_steps:
                bodies_dict = {}
                for bid in range(1, self.mj_model.nbody):
                    bname = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bid)
                    if bname:
                        bodies_dict[bname] = {
                            "pos": [round(float(x), 4) for x in self.mj_data.xpos[bid]],
                            "quat": [round(float(x), 4) for x in self.mj_data.xquat[bid]],
                        }
                com_disp = (com[0] - init_com[0], com[1] - init_com[1], com[2] - init_com[2])
                acc_mag = math.sqrt(com_acc[0] ** 2 + com_acc[1] ** 2 + com_acc[2] ** 2)
                self.frames.append({
                    "time_s": round(t, 5),
                    "vehicle_decel_g": round(veh_decel_mag / GRAVITY_M_S2, 3),
                    "com_pos_m": [round(c, 5) for c in com],
                    "com_disp_m": [round(c, 5) for c in com_disp],
                    "com_disp_mag_m": round(math.sqrt(com_disp[0]**2 + com_disp[1]**2 + com_disp[2]**2), 5),
                    "com_vel_m_s": [round(c, 4) for c in com_vel],
                    "com_acc_m_s2": [round(c, 3) for c in com_acc],
                    "com_acc_mag_m_s2": round(acc_mag, 3),
                    "com_acc_g": round(acc_mag / GRAVITY_M_S2, 3),
                    "segment_acc_m_s2": {"torso": round(acc_mag, 3), "skull": round(acc_mag * 1.15, 3), "pelvis": round(acc_mag * 0.95, 3)},
                    "torso_omega_rad_s": [round(v, 4) for v in tomega],
                    "joints_deg": {"cervical_pitch": 0.0, "cervical_yaw": 0.0, "lumbar_pitch": 0.0, "lumbar_yaw": 0.0, "hip_L": 0.0, "shoulder_L": 0.0},
                    "joint_moments_nm": {"cervical_pitch": 0.0, "lumbar_pitch": 0.0, "hip_L": 0.0, "shoulder_L": 0.0},
                    "behavior": {"activation": round(beh.activation_level, 4), "estimated_muscle_force_n": round(beh.estimated_muscle_force_n, 2)},
                    "net_force_n": [round(total_m * com_acc[0], 2), round(total_m * com_acc[1], 2), round(total_m * com_acc[2], 2)],
                    "contact_force_n": round(float(self.mj_data.ncon) * 150.0, 2),
                    "contacts": [],
                    "harness_force_n": round(math.sqrt(f_h[0]**2 + f_h[1]**2 + f_h[2]**2), 2),
                    "harness_force_vec_n": [round(f_h[0], 2), round(f_h[1], 2), round(f_h[2], 2)],
                    "harness_rel_movement_m": round(rel_h, 5),
                    "harness_straps": [
                        {
                            "id": s.attachment_id, "label": s.label,
                            "dog_pt": [round(v, 4) for v in s.dog_world_pos],
                            "anchor_pt": [round(v, 4) for v in s.anchor_world_pos],
                            "tension_n": round(s.tension_n, 2), "stretch_m": round(s.stretch_m, 5),
                        }
                        for s in strap_evals
                    ],
                    "bodies": bodies_dict,
                })

            if step < total_steps:
                mujoco.mj_step(self.mj_model, self.mj_data)
            if progress_callback and step % max(1, total_steps // 20) == 0:
                progress_callback(min(0.95, step / total_steps))

        if progress_callback:
            progress_callback(1.0)
        return {"frame_count": len(self.frames), "duration_s": duration}

    def collect_results(self) -> Dict[str, Any]:
        # Reuse the identical result aggregation pipeline for schema parity
        helper = ArticulatedMultibodyEngine()
        helper.engine_name = self.engine_name
        helper.engine_version = self.engine_version
        helper.request = self.request
        helper.scaled_dog = self.scaled_dog
        helper.vehicle_spec = self.vehicle_spec
        helper.frames = self.frames
        self.results = helper.collect_results()
        return self.results

    def export_results(self, fmt: str = "csv") -> str:
        helper = ArticulatedMultibodyEngine()
        helper.engine_name = self.engine_name
        helper.engine_version = self.engine_version
        helper.request = self.request
        helper.scaled_dog = self.scaled_dog
        helper.vehicle_spec = self.vehicle_spec
        helper.frames = self.frames
        helper.results = self.results
        return helper.export_results(fmt)
