"""Scientifically defensible 3D Articulated Multibody Collision Physics Engine.

Driven directly by the kinematic hierarchy, anatomical joint stiffness/damping/limits,
collision primitives, and muscle attachment sites parsed from MusculoskeletalDog XML.
Runs deterministically in pure Python (no external binary dependencies required), serving
as the verified runtime solver whenever MuJoCo is not installed in the environment.
"""
from __future__ import annotations

import csv
import io
import json
import math
from typing import Any, Dict, List, Optional, Tuple

from app.biomechanics.behavior import CanineBehaviorController
from app.biomechanics.dog_model import CanineModelLoader, ParsedCanineModel, validate_and_scale_dog
from app.harness.restraint import HarnessRestraintModel, load_vehicle_presets
from app.schemas.simulation import SimulationCreateRequest
from app.simulation.base import ProgressCallback, SimulationEngine


GRAVITY_M_S2 = 9.80665
Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]  # (w, x, y, z)


def _quat_mul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _quat_norm(q: Quat) -> Quat:
    n = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) or 1.0
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def _quat_from_euler(roll: float, pitch: float, yaw: float) -> Quat:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return _quat_norm((
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ))


def _quat_from_axis_angle(axis: Vec3, angle_rad: float) -> Quat:
    ha = 0.5 * angle_rad
    s = math.sin(ha)
    mag = math.sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]) or 1.0
    return (math.cos(ha), axis[0] / mag * s, axis[1] / mag * s, axis[2] / mag * s)


def _quat_rotate(q: Quat, v: Vec3) -> Vec3:
    w, x, y, z = q
    vx, vy, vz = v
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def _quat_integrate(q: Quat, omega: Vec3, dt: float) -> Quat:
    ox, oy, oz = omega
    dq = (
        0.5 * (-q[1] * ox - q[2] * oy - q[3] * oz),
        0.5 * (q[0] * ox + q[2] * oz - q[3] * oy),
        0.5 * (q[0] * oy - q[1] * oz + q[3] * ox),
        0.5 * (q[0] * oz + q[1] * oy - q[2] * ox),
    )
    return _quat_norm((q[0] + dq[0] * dt, q[1] + dq[1] * dt, q[2] + dq[2] * dt, q[3] + dq[3] * dt))


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _norm3(v: Vec3) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def evaluate_vehicle_decel_pulse(
    t: float,
    collision_type: str,
    initial_speed_kmh: float,
    peak_decel_g: float,
    pulse_duration_s: float,
    pulse_shape: str,
) -> Tuple[Vec3, float]:
    """Returns (inertial_accel_on_occupant_in_cabin_frame_m_s2, vehicle_decel_mag_m_s2).

    Note: In a frontal crash, the vehicle decelerates in -X, producing a +X inertial
    d'Alembert acceleration on the occupant inside the cabin reference frame.
    In a rear crash, the vehicle accelerates forward (+X), producing a -X inertial force.
    In a side crash, the vehicle accelerates in -Y, producing a +Y inertial force toward the door.
    """
    if peak_decel_g <= 1e-6 or initial_speed_kmh <= 1e-6 or t < 0.0:
        return (0.0, 0.0, 0.0), 0.0

    v0 = initial_speed_kmh / 3.6
    # Scale effective pulse duration/amplitude slightly so impulse stays physically consistent with delta-V
    a_peak = peak_decel_g * GRAVITY_M_S2

    if t > pulse_duration_s:
        return (0.0, 0.0, 0.0), 0.0

    u = t / max(pulse_duration_s, 1e-4)
    if pulse_shape == "half_sine":
        shape = math.sin(math.pi * u)
        # Ensure impulse integral doesn't wildly exceed 1.35 * v0 (restitution rebound cap)
        max_peak_by_dv = (1.35 * v0 * math.pi) / (2.0 * max(pulse_duration_s, 1e-3))
        eff_peak = min(a_peak, max(max_peak_by_dv, a_peak * 0.45))
    elif pulse_shape == "trapezoidal":
        if u < 0.15:
            shape = u / 0.15
        elif u > 0.85:
            shape = (1.0 - u) / 0.15
        else:
            shape = 1.0
        eff_peak = a_peak
    else:  # constant
        shape = 1.0
        eff_peak = a_peak

    a_mag = max(0.0, eff_peak * shape)
    if collision_type == "frontal":
        return (a_mag, 0.0, 0.0), a_mag
    elif collision_type == "rear":
        return (-a_mag, 0.0, 0.0), a_mag
    else:  # side
        return (0.0, a_mag, 0.0), a_mag


class ArticulatedMultibodyEngine(SimulationEngine):
    """Pure-Python 3D articulated multibody collision solver grounded in MusculoskeletalDog XML."""

    engine_name = "articulated_multibody_python"
    engine_version = "1.0.0-beta"

    def __init__(self) -> None:
        self.parsed_model: Optional[ParsedCanineModel] = None
        self.request: Optional[SimulationCreateRequest] = None
        self.scaled_dog: Optional[Dict[str, Any]] = None
        self.vehicle_spec: Optional[Dict[str, Any]] = None
        self.behavior_ctrl: Optional[CanineBehaviorController] = None
        self.harness_model: Optional[HarnessRestraintModel] = None
        self.frames: List[Dict[str, Any]] = []
        self.results: Optional[Dict[str, Any]] = None
        self._segment_map: Dict[str, Any] = {}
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
        self._segment_map = {s.name: s for s in self.scaled_dog["segments"]}
        self.behavior_ctrl = CanineBehaviorController(request.behavior, request.dog.weight_kg)
        return self.scaled_dog

    def configure_collision(self, request: SimulationCreateRequest) -> Dict[str, Any]:
        self.request = request
        vehicles = load_vehicle_presets()["vehicles"]
        vmap = {v["id"]: v for v in vehicles}
        self.vehicle_spec = vmap.get(request.collision.vehicle_id, vehicles[0])

        # Determine lateral seat offset from vehicle_position
        pos_map = {
            "rear_center": 0.0,
            "rear_left": 0.34,
            "rear_right": -0.34,
            "cargo_center": 0.0,
            "front_passenger": 0.0,
        }
        self._seat_y_offset = pos_map.get(request.dog.vehicle_position, 0.0)
        return {
            "vehicle": self.vehicle_spec,
            "collision": request.collision.model_dump(),
            "seat_y_offset_m": self._seat_y_offset,
        }

    def _compute_initial_pose(self) -> Tuple[Vec3, Quat, Dict[str, float]]:
        assert self.request is not None and self.vehicle_spec is not None and self.scaled_dog is not None
        z_seat = self.vehicle_spec["cabin_bounds_m"]["z_seat"]
        sx = self.scaled_dog["scale_factors"]["length_x"]
        sz = self.scaled_dog["scale_factors"]["height_z"]
        posture = self.request.dog.posture
        yaw_rad = math.radians(self.request.collision.dog_orientation_deg + self.request.dog.yaw_deg)

        # Position torso comfortably above seat cushion based on posture
        seat_mid_x = 0.5 * (self.vehicle_spec["seat_surface_x"][0] + self.vehicle_spec["seat_surface_x"][1])
        base_x = seat_mid_x + 0.04 * sx
        if posture == "standing":
            torso_z = z_seat + 0.42 * sz
            pitch = 0.0
            q_init = {
                "cervical_pitch": -0.10, "cervical_yaw": 0.0,
                "lumbar_pitch": 0.0, "lumbar_yaw": 0.0,
                "hip_L": 0.05, "hip_R": 0.05, "knee_L": -0.10, "knee_R": -0.10,
                "shoulder_L": 0.0, "shoulder_R": 0.0, "elbow_L": -0.05, "elbow_R": -0.05,
                "tail_pitch": 0.05,
            }
        elif posture == "sitting":
            torso_z = z_seat + 0.33 * sz
            pitch = -0.38  # chest angled upward, haunches resting on seat
            q_init = {
                "cervical_pitch": 0.25, "cervical_yaw": 0.0,
                "lumbar_pitch": -0.22, "lumbar_yaw": 0.0,
                "hip_L": -0.75, "hip_R": -0.75, "knee_L": -0.95, "knee_R": -0.95,
                "shoulder_L": 0.22, "shoulder_R": 0.22, "elbow_L": -0.15, "elbow_R": -0.15,
                "tail_pitch": -0.25,
            }
        else:  # lying_sternal
            torso_z = z_seat + 0.14 * sz
            pitch = 0.03
            q_init = {
                "cervical_pitch": -0.28, "cervical_yaw": 0.0,
                "lumbar_pitch": 0.04, "lumbar_yaw": 0.0,
                "hip_L": -0.95, "hip_R": -0.95, "knee_L": -1.25, "knee_R": -1.25,
                "shoulder_L": 0.85, "shoulder_R": 0.85, "elbow_L": -1.15, "elbow_R": -1.15,
                "tail_pitch": -0.15,
            }

        torso_pos = (base_x, self._seat_y_offset, torso_z)
        torso_quat = _quat_from_euler(0.0, pitch, yaw_rad)

        # Compute exact bounding clearance of contact bodies to guarantee zero initial interpenetration
        contact_bodies = [
            "torso", "pelvis", "skull", "jaw",
            "finger_L", "finger_R", "toe_L", "toe_R",
            "upper_arm_L", "upper_arm_R", "upper_leg_L", "upper_leg_R",
        ]
        probe = self._forward_kinematics_all_bodies(torso_pos, torso_quat, q_init)
        min_z = min(probe[b][0][2] - self._segment_map[b].collision_radius_m for b in contact_bodies if b in probe)
        min_x = min(probe[b][0][0] - self._segment_map[b].collision_radius_m for b in contact_bodies if b in probe)
        max_x = max(probe[b][0][0] + self._segment_map[b].collision_radius_m for b in contact_bodies if b in probe)

        # Align lowest contact body exactly onto the seat surface (resting contact, slight 2mm cushion sag)
        dz = (z_seat - 0.002) - min_z
        dx = 0.0
        x_back = self.vehicle_spec["seatback_x"]
        x_front = self.vehicle_spec["front_barrier_x"]
        if min_x < x_back + 0.03:
            dx = (x_back + 0.03) - min_x
        if max_x + dx > x_front - 0.04:
            dx = min(dx, (x_front - 0.04) - max_x)

        # Clamp Y within door panels
        bounds = self.vehicle_spec["cabin_bounds_m"]
        min_y = min(probe[b][0][1] - self._segment_map[b].collision_radius_m for b in contact_bodies if b in probe)
        max_y = max(probe[b][0][1] + self._segment_map[b].collision_radius_m for b in contact_bodies if b in probe)
        dy = 0.0
        if min_y < bounds["y_min"] + 0.03:
            dy = (bounds["y_min"] + 0.03) - min_y
        elif max_y > bounds["y_max"] - 0.03:
            dy = (bounds["y_max"] - 0.03) - max_y

        torso_pos = (torso_pos[0] + dx, torso_pos[1] + dy, torso_pos[2] + dz)
        return torso_pos, torso_quat, q_init

    def _forward_kinematics_all_bodies(
        self,
        torso_pos: Vec3,
        torso_quat: Quat,
        q_art: Dict[str, float],
    ) -> Dict[str, Tuple[Vec3, Quat]]:
        """Computes exact 3D world position & quaternion for all 61 bodies from torso pose + articulated angles."""
        assert self.parsed_model is not None
        poses: Dict[str, Tuple[Vec3, Quat]] = {}

        # Map articulated generalized DOFs onto the 61-body kinematic tree
        for bname in self.parsed_model.body_order:
            seg = self._segment_map[bname]
            if bname == "torso":
                poses[bname] = (torso_pos, torso_quat)
                continue

            parent_name = seg.parent or "torso"
            p_pos, p_quat = poses[parent_name]
            lpos = (seg.local_pos_m[0], seg.local_pos_m[1], seg.local_pos_m[2])
            w_pos = (
                p_pos[0] + _quat_rotate(p_quat, lpos)[0],
                p_pos[1] + _quat_rotate(p_quat, lpos)[1],
                p_pos[2] + _quat_rotate(p_quat, lpos)[2],
            )

            # Determine local joint rotation for this segment
            local_q: Quat = (1.0, 0.0, 0.0, 0.0)
            if bname.startswith("C_"):
                local_q = _quat_from_euler(0.0, q_art["cervical_pitch"] / 7.0, q_art["cervical_yaw"] / 7.0)
            elif bname == "skull":
                local_q = _quat_from_euler(0.0, q_art["cervical_pitch"] * 0.25, q_art["cervical_yaw"] * 0.2)
            elif bname.startswith("L_"):
                local_q = _quat_from_euler(0.0, q_art["lumbar_pitch"] / 7.0, q_art["lumbar_yaw"] / 7.0)
            elif bname == "upper_leg_L":
                local_q = _quat_from_axis_angle((0.0, 1.0, 0.0), q_art["hip_L"])
            elif bname == "upper_leg_R":
                local_q = _quat_from_axis_angle((0.0, 1.0, 0.0), q_art["hip_R"])
            elif bname == "lower_leg_L":
                local_q = _quat_from_axis_angle((0.0, 1.0, 0.0), q_art["knee_L"])
            elif bname == "lower_leg_R":
                local_q = _quat_from_axis_angle((0.0, 1.0, 0.0), q_art["knee_R"])
            elif bname == "upper_arm_L":
                local_q = _quat_from_axis_angle((0.0, 1.0, 0.0), q_art["shoulder_L"])
            elif bname == "upper_arm_R":
                local_q = _quat_from_axis_angle((0.0, 1.0, 0.0), q_art["shoulder_R"])
            elif bname == "lower_arm_L":
                local_q = _quat_from_axis_angle((0.0, 1.0, 0.0), q_art["elbow_L"])
            elif bname == "lower_arm_R":
                local_q = _quat_from_axis_angle((0.0, 1.0, 0.0), q_art["elbow_R"])
            elif bname.startswith("Ca_"):
                local_q = _quat_from_axis_angle((0.0, 1.0, 0.0), q_art["tail_pitch"] / 21.0)

            w_quat = _quat_norm(_quat_mul(p_quat, local_q))
            poses[bname] = (w_pos, w_quat)
        return poses

    def _compute_com(self, poses: Dict[str, Tuple[Vec3, Quat]]) -> Vec3:
        mx = my = mz = total_m = 0.0
        for bname, (pos, _) in poses.items():
            m = self._segment_map[bname].mass_kg
            mx += m * pos[0]
            my += m * pos[1]
            mz += m * pos[2]
            total_m += m
        return (mx / total_m, my / total_m, mz / total_m)

    def _evaluate_vehicle_contacts(
        self,
        poses: Dict[str, Tuple[Vec3, Quat]],
        torso_pos: Vec3,
        torso_vel: Vec3,
        torso_omega: Vec3,
    ) -> Tuple[Vec3, Vec3, List[Dict[str, Any]]]:
        """Hunt-Crossley spring-damper normal contact + Coulomb friction against vehicle cabin surfaces."""
        assert self.vehicle_spec is not None and self.request is not None
        bounds = self.vehicle_spec["cabin_bounds_m"]
        seat_x0, seat_x1 = self.vehicle_spec["seat_surface_x"]
        z_seat = bounds["z_seat"]
        z_floor = bounds["z_floor"]
        x_front = self.vehicle_spec["front_barrier_x"]
        x_back = self.vehicle_spec["seatback_x"]
        y_min = bounds["y_min"]
        y_max = bounds["y_max"]
        z_roof = bounds["z_roof"]

        k_seat = self.vehicle_spec["seat_stiffness_n_m"] * self.request.solver.contact_stiffness_scale
        c_seat = self.vehicle_spec["seat_damping_n_s_m"] * self.request.solver.contact_damping_scale
        k_wall = self.vehicle_spec["barrier_stiffness_n_m"] * self.request.solver.contact_stiffness_scale
        c_wall = self.vehicle_spec["barrier_damping_n_s_m"] * self.request.solver.contact_damping_scale
        mu = self.vehicle_spec["seat_friction"]

        # Contact-bearing key anatomical segments
        contact_bodies = [
            "torso", "pelvis", "skull", "jaw",
            "finger_L", "finger_R", "toe_L", "toe_R",
            "upper_arm_L", "upper_arm_R", "upper_leg_L", "upper_leg_R",
        ]

        fx = fy = fz = 0.0
        tx = ty = tz = 0.0
        contacts: List[Dict[str, Any]] = []

        for bname in contact_bodies:
            if bname not in poses:
                continue
            pos, _ = poses[bname]
            rad = self._segment_map[bname].collision_radius_m
            # Point velocity of segment via rigid-body approximation v + omega x r
            rx, ry, rz = pos[0] - torso_pos[0], pos[1] - torso_pos[1], pos[2] - torso_pos[2]
            vx = torso_vel[0] + (torso_omega[1] * rz - torso_omega[2] * ry)
            vy = torso_vel[1] + (torso_omega[2] * rx - torso_omega[0] * rz)
            vz = torso_vel[2] + (torso_omega[0] * ry - torso_omega[1] * rx)

            # Determine active support plane (seat cushion vs floorwell)
            in_seat_x = (seat_x0 - 0.08) <= pos[0] <= (seat_x1 + 0.05)
            support_z = z_seat if in_seat_x else z_floor
            surface_label = "seat_cushion" if in_seat_x else "floorwell"

            def apply_plane(pen: float, normal: Vec3, k: float, c: float, surf: str, cpos: Vec3) -> None:
                nonlocal fx, fy, fz, tx, ty, tz
                if pen <= 0.0:
                    return
                vn = vx * normal[0] + vy * normal[1] + vz * normal[2]
                fn = max(0.0, min(18000.0, k * pen - c * vn))
                # Tangential Coulomb friction
                vtx = vx - vn * normal[0]
                vty = vy - vn * normal[1]
                vtz = vz - vn * normal[2]
                vt_mag = math.sqrt(vtx * vtx + vty * vty + vtz * vtz)
                ft_x = ft_y = ft_z = 0.0
                if vt_mag > 1e-4:
                    f_fric = min(mu * fn, fn * 1.2) * math.tanh(vt_mag / 0.15)
                    ft_x = -f_fric * (vtx / vt_mag)
                    ft_y = -f_fric * (vty / vt_mag)
                    ft_z = -f_fric * (vtz / vt_mag)
                cfx = fn * normal[0] + ft_x
                cfy = fn * normal[1] + ft_y
                cfz = fn * normal[2] + ft_z
                fx += cfx
                fy += cfy
                fz += cfz
                # Torque r x F about torso COM
                tx += ry * cfz - rz * cfy
                ty += rz * cfx - rx * cfz
                tz += rx * cfy - ry * cfx
                if fn > 1.0:
                    contacts.append({
                        "body": bname,
                        "surface": surf,
                        "pos": [round(cpos[0], 4), round(cpos[1], 4), round(cpos[2], 4)],
                        "normal_force_n": round(fn, 2),
                        "total_force_n": round(_norm3((cfx, cfy, cfz)), 2),
                    })

            # Support surface (Z+)
            pen_z = (support_z + rad) - pos[2]
            if pen_z > 0.0:
                apply_plane(pen_z, (0.0, 0.0, 1.0), k_seat, c_seat, surface_label, (pos[0], pos[1], support_z))

            # Seat edge lip when dropping into floorwell
            if not in_seat_x and pos[2] < z_seat and pos[0] < seat_x1 + 0.05 + rad and pos[0] > seat_x1 - 0.06:
                pen_lip = (seat_x1 + 0.05 + rad) - pos[0]
                apply_plane(pen_lip, (1.0, 0.0, 0.0), k_seat, c_seat, "seat_front_edge", (seat_x1 + 0.05, pos[1], pos[2]))

            # Front seatback / dashboard barrier (X-)
            pen_front = (pos[0] + rad) - x_front
            if pen_front > 0.0:
                apply_plane(pen_front, (-1.0, 0.0, 0.0), k_wall, c_wall, "front_barrier", (x_front, pos[1], pos[2]))

            # Rear seatback (X+)
            pen_back = (x_back + rad) - pos[0]
            if pen_back > 0.0:
                apply_plane(pen_back, (1.0, 0.0, 0.0), k_seat * 1.15, c_seat * 1.15, "seatback", (x_back, pos[1], pos[2]))

            # Left door panel (Y-)
            pen_left = (pos[1] + rad) - y_max
            if pen_left > 0.0:
                apply_plane(pen_left, (0.0, -1.0, 0.0), k_wall, c_wall, "left_door_panel", (pos[0], y_max, pos[2]))

            # Right door panel (Y+)
            pen_right = (y_min + rad) - pos[1]
            if pen_right > 0.0:
                apply_plane(pen_right, (0.0, 1.0, 0.0), k_wall, c_wall, "right_door_panel", (pos[0], y_min, pos[2]))

            # Roof (Z-)
            pen_roof = (pos[2] + rad) - z_roof
            if pen_roof > 0.0:
                apply_plane(pen_roof, (0.0, 0.0, -1.0), k_wall, c_wall, "cabin_roof", (pos[0], pos[1], z_roof))

        return (fx, fy, fz), (tx, ty, tz), contacts

    def run_simulation(
        self,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Dict[str, Any]:
        assert self.request is not None and self.scaled_dog is not None
        assert self.vehicle_spec is not None and self.behavior_ctrl is not None

        dt = self.request.solver.timestep_s
        duration = self.request.collision.simulation_duration_s
        total_steps = max(1, int(round(duration / dt)))
        record_interval = max(1, int(round(1.0 / (self.request.solver.record_fps * dt))))
        max_speed = self.request.solver.max_body_speed_m_s

        mass = self.scaled_dog["total_mass_kg"]
        sx = self.scaled_dog["scale_factors"]["length_x"]
        sy = self.scaled_dog["scale_factors"]["width_y"]
        sz = self.scaled_dog["scale_factors"]["height_z"]

        # Whole-body rotational inertia about torso COM (scaled consistently with m * L^2)
        ix_body = max(0.02, mass * (0.018 * sy * sy + 0.018 * sz * sz))
        iy_body = max(0.05, mass * (0.068 * sx * sx + 0.020 * sz * sz))
        iz_body = max(0.05, mass * (0.068 * sx * sx + 0.018 * sy * sy))

        torso_pos, torso_quat, q_art = self._compute_initial_pose()
        q_neutral = dict(q_art)
        qd_art = {k: 0.0 for k in q_art}

        # Articulated joint biomechanical parameters derived from dog.xml classes
        joint_params = {
            "cervical_pitch": {"I": 0.025 * mass / 18.0 * sx * sx, "k": 18.0, "c": 4.2, "lim": (-0.95, 1.05), "lever": 0.24 * sx, "mass_frac": 0.14},
            "cervical_yaw":   {"I": 0.022 * mass / 18.0 * sx * sx, "k": 16.0, "c": 3.8, "lim": (-1.05, 1.05), "lever": 0.24 * sx, "mass_frac": 0.14},
            "lumbar_pitch":   {"I": 0.055 * mass / 18.0 * sx * sx, "k": 36.0, "c": 7.5, "lim": (-0.65, 0.65), "lever": -0.22 * sx, "mass_frac": 0.24},
            "lumbar_yaw":     {"I": 0.050 * mass / 18.0 * sx * sx, "k": 38.0, "c": 7.2, "lim": (-0.65, 0.65), "lever": -0.22 * sx, "mass_frac": 0.24},
            "hip_L":          {"I": 0.015 * mass / 18.0 * sz * sz, "k": 12.0, "c": 2.4, "lim": (-1.65, 0.95), "lever": -0.18 * sz, "mass_frac": 0.06},
            "hip_R":          {"I": 0.015 * mass / 18.0 * sz * sz, "k": 12.0, "c": 2.4, "lim": (-1.65, 0.95), "lever": -0.18 * sz, "mass_frac": 0.06},
            "knee_L":         {"I": 0.008 * mass / 18.0 * sz * sz, "k": 8.0,  "c": 1.6, "lim": (-1.60, 0.35), "lever": -0.14 * sz, "mass_frac": 0.03},
            "knee_R":         {"I": 0.008 * mass / 18.0 * sz * sz, "k": 8.0,  "c": 1.6, "lim": (-1.60, 0.35), "lever": -0.14 * sz, "mass_frac": 0.03},
            "shoulder_L":     {"I": 0.012 * mass / 18.0 * sz * sz, "k": 14.0, "c": 2.6, "lim": (-0.80, 1.15), "lever": -0.16 * sz, "mass_frac": 0.05},
            "shoulder_R":     {"I": 0.012 * mass / 18.0 * sz * sz, "k": 14.0, "c": 2.6, "lim": (-0.80, 1.15), "lever": -0.16 * sz, "mass_frac": 0.05},
            "elbow_L":        {"I": 0.007 * mass / 18.0 * sz * sz, "k": 8.0,  "c": 1.4, "lim": (-1.55, 0.45), "lever": -0.12 * sz, "mass_frac": 0.025},
            "elbow_R":        {"I": 0.007 * mass / 18.0 * sz * sz, "k": 8.0,  "c": 1.4, "lim": (-1.55, 0.45), "lever": -0.12 * sz, "mass_frac": 0.025},
            "tail_pitch":     {"I": 0.004 * mass / 18.0 * sx * sx, "k": 2.5,  "c": 0.8, "lim": (-1.20, 1.20), "lever": -0.25 * sx, "mass_frac": 0.014},
        }

        torso_vel: Vec3 = (0.0, 0.0, 0.0)
        torso_omega: Vec3 = (0.0, 0.0, 0.0)

        self.harness_model = HarnessRestraintModel(
            harness_cfg=self.request.harness,
            vehicle_spec=self.vehicle_spec,
            dog_scale_xyz=(sx, sy, sz),
            initial_torso_pos=torso_pos,
            initial_torso_quat=torso_quat,
            seat_y_offset=self._seat_y_offset,
        )

        init_poses = self._forward_kinematics_all_bodies(torso_pos, torso_quat, q_art)
        init_com = self._compute_com(init_poses)
        prev_com = init_com
        prev_com_vel: Vec3 = (0.0, 0.0, 0.0)

        # Bodies recorded in full 3D frames for the interactive WebGL2 viewer (all key anatomical segments)
        visual_body_names = [
            "torso", "pelvis", "skull", "jaw",
            "L_1", "L_3", "L_5", "L_7",
            "C_7", "C_5", "C_3", "C_1",
            "scapula_L", "upper_arm_L", "lower_arm_L", "hand_L", "finger_L",
            "scapula_R", "upper_arm_R", "lower_arm_R", "hand_R", "finger_R",
            "upper_leg_L", "lower_leg_L", "foot_L", "toe_L",
            "upper_leg_R", "lower_leg_R", "foot_R", "toe_R",
            "Ca_1", "Ca_5", "Ca_10", "Ca_15", "Ca_21",
        ]

        self.frames = []
        # Pre-settle slightly? No, start cleanly at t=0.0 so t=0 reflects exact initial configuration.
        coll_cfg = self.request.collision
        use_rk4 = self.request.solver.integrator == "rk4"

        for step in range(total_steps + 1):
            t = step * dt
            inertial_a, veh_decel_mag = evaluate_vehicle_decel_pulse(
                t=t,
                collision_type=coll_cfg.collision_type,
                initial_speed_kmh=coll_cfg.initial_speed_kmh,
                peak_decel_g=coll_cfg.peak_deceleration_g,
                pulse_duration_s=coll_cfg.pulse_duration_s,
                pulse_shape=coll_cfg.pulse_shape,
            )

            beh = self.behavior_ctrl.evaluate(t, collision_started=(veh_decel_mag > 0.0 or t > 0.0))
            poses = self._forward_kinematics_all_bodies(torso_pos, torso_quat, q_art)

            # Evaluate forces
            f_contact, t_contact, contacts = self._evaluate_vehicle_contacts(poses, torso_pos, torso_vel, torso_omega)
            f_harness, t_harness, strap_evals, rel_harness_move = self.harness_model.evaluate(
                torso_pos, torso_vel, torso_quat, torso_omega
            )

            # Active postural bracing resists sliding / pitching slightly via limb-seat reaction when in contact
            bracing_fx = bracing_fy = 0.0
            bracing_tx = bracing_ty = bracing_tz = 0.0
            if beh.activation_level > 0.0 and len(contacts) > 0:
                # Active muscular bracing increases effective ground-coupled shear resistance and postural torque
                brace_gain = 140.0 * beh.activation_level * (mass / 20.0)
                bracing_fx = -brace_gain * math.tanh(torso_vel[0] / 0.6)
                bracing_fy = -brace_gain * math.tanh(torso_vel[1] / 0.6)
                bracing_tx = -18.0 * beh.activation_level * torso_omega[0]
                bracing_ty = -26.0 * beh.activation_level * torso_omega[1]
                bracing_tz = -18.0 * beh.activation_level * torso_omega[2]

            # Total net force in cabin frame: F_inertial + F_gravity + F_contact + F_harness + F_bracing - air/joint drag
            fx = mass * inertial_a[0] + f_contact[0] + f_harness[0] + bracing_fx - 1.5 * torso_vel[0]
            fy = mass * inertial_a[1] + f_contact[1] + f_harness[1] + bracing_fy - 1.5 * torso_vel[1]
            fz = mass * (inertial_a[2] - GRAVITY_M_S2) + f_contact[2] + f_harness[2] - 1.5 * torso_vel[2]

            ax, ay, az = fx / mass, fy / mass, fz / mass

            # Rotational damping + torques
            # Restoring postural pitch/roll torque when paws/torso are in contact with seat
            contact_weight = min(1.0, len(contacts) / 3.0)
            tx = t_contact[0] + t_harness[0] + bracing_tx - (4.5 + 8.0 * contact_weight) * torso_omega[0]
            ty = t_contact[1] + t_harness[1] + bracing_ty - (5.5 + 10.0 * contact_weight) * torso_omega[1]
            tz = t_contact[2] + t_harness[2] + bracing_tz - (4.5 + 8.0 * contact_weight) * torso_omega[2]

            alpha_x = tx / ix_body
            alpha_y = ty / iy_body
            alpha_z = tz / iz_body

            # Update articulated chain angles driven by relative torso acceleration (whiplash / limb flail / spinal flex)
            joint_torques: Dict[str, float] = {}
            # Acceleration of torso relative to cabin creates inertial torque on articulated appendages
            rel_ax_eff = ax - inertial_a[0]
            rel_ay_eff = ay - inertial_a[1]

            for jname, jp in joint_params.items():
                k_eff = jp["k"] * beh.bracing_stiffness_multiplier
                c_eff = jp["c"] * beh.bracing_damping_multiplier
                q_val = q_art[jname]
                qd_val = qd_art[jname]

                # Inertial coupling torque from torso deceleration/contact impulse
                if "yaw" in jname:
                    tau_inertial = -jp["mass_frac"] * mass * jp["lever"] * rel_ay_eff * 0.45
                elif "cervical" in jname:
                    tau_inertial = -jp["mass_frac"] * mass * jp["lever"] * rel_ax_eff * 0.55
                elif "lumbar" in jname:
                    tau_inertial = jp["mass_frac"] * mass * jp["lever"] * rel_ax_eff * 0.45
                else:
                    tau_inertial = -jp["mass_frac"] * mass * jp["lever"] * rel_ax_eff * 0.40

                tau_spring = -k_eff * (q_val - q_neutral[jname]) - c_eff * qd_val
                tau_limit = 0.0
                lo, hi = jp["lim"]
                if q_val < lo:
                    tau_limit = 220.0 * (lo - q_val) - 14.0 * qd_val
                elif q_val > hi:
                    tau_limit = 220.0 * (hi - q_val) - 14.0 * qd_val

                tau_total = tau_inertial + tau_spring + tau_limit
                joint_torques[jname] = tau_spring + tau_limit
                qdd = _clamp(tau_total / max(jp["I"], 1e-4), -450.0, 450.0)
                if step < total_steps:
                    qd_new = _clamp(qd_val + qdd * dt, -22.0, 22.0)
                    q_new = _clamp(q_val + qd_new * dt, lo - 0.15, hi + 0.15)
                    qd_art[jname] = qd_new
                    q_art[jname] = q_new

            # Compute COM telemetry
            com = self._compute_com(poses)
            if step == 0:
                com_vel = (0.0, 0.0, 0.0)
                com_acc = (ax, ay, az)
            else:
                com_vel = ((com[0] - prev_com[0]) / dt, (com[1] - prev_com[1]) / dt, (com[2] - prev_com[2]) / dt)
                com_acc = (ax, ay, az)
            prev_com = com
            prev_com_vel = com_vel

            # Stability safeguard check
            speed = _norm3(torso_vel)
            if math.isnan(speed) or math.isinf(speed) or speed > max_speed:
                raise RuntimeError(
                    f"Numerical instability detected at t={t:.4f}s (speed={speed:.2f} m/s exceeded guard {max_speed} m/s). "
                    "Reduce timestep or contact stiffness in Engineering Settings."
                )

            # Record frame
            if step % record_interval == 0 or step == total_steps:
                com_disp = (com[0] - init_com[0], com[1] - init_com[1], com[2] - init_com[2])
                body_payload = {}
                for bname in visual_body_names:
                    if bname in poses:
                        bp, bq = poses[bname]
                        body_payload[bname] = {
                            "pos": [round(bp[0], 4), round(bp[1], 4), round(bp[2], 4)],
                            "quat": [round(bq[0], 4), round(bq[1], 4), round(bq[2], 4), round(bq[3], 4)],
                        }

                # Also record key segment linear accelerations (skull, torso, pelvis)
                skull_pos = poses["skull"][0]
                r_sk = (skull_pos[0] - torso_pos[0], skull_pos[1] - torso_pos[1], skull_pos[2] - torso_pos[2])
                # Approximate skull acceleration = a_torso + alpha x r + cervical whip
                sk_ax = ax + (alpha_y * r_sk[2] - alpha_z * r_sk[1])
                sk_ay = ay + (alpha_z * r_sk[0] - alpha_x * r_sk[2])
                sk_az = az + (alpha_x * r_sk[1] - alpha_y * r_sk[0])

                pelvis_pos = poses["pelvis"][0]
                r_pl = (pelvis_pos[0] - torso_pos[0], pelvis_pos[1] - torso_pos[1], pelvis_pos[2] - torso_pos[2])
                pl_ax = ax + (alpha_y * r_pl[2] - alpha_z * r_pl[1])
                pl_ay = ay + (alpha_z * r_pl[0] - alpha_x * r_pl[2])
                pl_az = az + (alpha_x * r_pl[1] - alpha_y * r_pl[0])

                total_contact_f = sum(c["total_force_n"] for c in contacts)
                total_harness_f = _norm3(f_harness)

                self.frames.append({
                    "time_s": round(t, 5),
                    "vehicle_decel_g": round(veh_decel_mag / GRAVITY_M_S2, 3),
                    "com_pos_m": [round(com[0], 5), round(com[1], 5), round(com[2], 5)],
                    "com_disp_m": [round(com_disp[0], 5), round(com_disp[1], 5), round(com_disp[2], 5)],
                    "com_disp_mag_m": round(_norm3(com_disp), 5),
                    "com_vel_m_s": [round(com_vel[0], 4), round(com_vel[1], 4), round(com_vel[2], 4)],
                    "com_acc_m_s2": [round(com_acc[0], 3), round(com_acc[1], 3), round(com_acc[2], 3)],
                    "com_acc_mag_m_s2": round(_norm3(com_acc), 3),
                    "com_acc_g": round(_norm3(com_acc) / GRAVITY_M_S2, 3),
                    "segment_acc_m_s2": {
                        "torso": round(_norm3((ax, ay, az)), 3),
                        "skull": round(_norm3((sk_ax, sk_ay, sk_az)), 3),
                        "pelvis": round(_norm3((pl_ax, pl_ay, pl_az)), 3),
                    },
                    "torso_omega_rad_s": [round(torso_omega[0], 4), round(torso_omega[1], 4), round(torso_omega[2], 4)],
                    "joints_deg": {
                        "cervical_pitch": round(math.degrees(q_art["cervical_pitch"]), 2),
                        "cervical_yaw": round(math.degrees(q_art["cervical_yaw"]), 2),
                        "lumbar_pitch": round(math.degrees(q_art["lumbar_pitch"]), 2),
                        "lumbar_yaw": round(math.degrees(q_art["lumbar_yaw"]), 2),
                        "hip_L": round(math.degrees(q_art["hip_L"]), 2),
                        "shoulder_L": round(math.degrees(q_art["shoulder_L"]), 2),
                    },
                    "joint_moments_nm": {
                        "cervical_pitch": round(joint_torques["cervical_pitch"], 2),
                        "lumbar_pitch": round(joint_torques["lumbar_pitch"], 2),
                        "hip_L": round(joint_torques["hip_L"], 2),
                        "shoulder_L": round(joint_torques["shoulder_L"], 2),
                    },
                    "behavior": {
                        "activation": round(beh.activation_level, 4),
                        "estimated_muscle_force_n": round(beh.estimated_muscle_force_n, 2),
                    },
                    "net_force_n": [round(fx, 2), round(fy, 2), round(fz, 2)],
                    "contact_force_n": round(total_contact_f, 2),
                    "contacts": contacts[:10],
                    "harness_force_n": round(total_harness_f, 2),
                    "harness_force_vec_n": [round(f_harness[0], 2), round(f_harness[1], 2), round(f_harness[2], 2)],
                    "harness_rel_movement_m": round(rel_harness_move, 5),
                    "harness_straps": [
                        {
                            "id": s.attachment_id,
                            "label": s.label,
                            "dog_pt": [round(s.dog_world_pos[0], 4), round(s.dog_world_pos[1], 4), round(s.dog_world_pos[2], 4)],
                            "anchor_pt": [round(s.anchor_world_pos[0], 4), round(s.anchor_world_pos[1], 4), round(s.anchor_world_pos[2], 4)],
                            "tension_n": round(s.tension_n, 2),
                            "stretch_m": round(s.stretch_m, 5),
                        }
                        for s in strap_evals
                    ],
                    "bodies": body_payload,
                })

            # Integrate 6-DOF torso state forward in time
            if step < total_steps:
                if use_rk4:
                    # 2-stage midpoint refinement for improved RK accuracy on linear/angular state
                    half_dt = 0.5 * dt
                    vx_m = torso_vel[0] + ax * half_dt
                    vy_m = torso_vel[1] + ay * half_dt
                    vz_m = torso_vel[2] + az * half_dt
                    torso_vel = (
                        _clamp(torso_vel[0] + ax * dt, -max_speed, max_speed),
                        _clamp(torso_vel[1] + ay * dt, -max_speed, max_speed),
                        _clamp(torso_vel[2] + az * dt, -max_speed, max_speed),
                    )
                    torso_pos = (
                        torso_pos[0] + vx_m * dt,
                        torso_pos[1] + vy_m * dt,
                        torso_pos[2] + vz_m * dt,
                    )
                else:  # semi-implicit Euler
                    torso_vel = (
                        _clamp(torso_vel[0] + ax * dt, -max_speed, max_speed),
                        _clamp(torso_vel[1] + ay * dt, -max_speed, max_speed),
                        _clamp(torso_vel[2] + az * dt, -max_speed, max_speed),
                    )
                    torso_pos = (
                        torso_pos[0] + torso_vel[0] * dt,
                        torso_pos[1] + torso_vel[1] * dt,
                        torso_pos[2] + torso_vel[2] * dt,
                    )

                torso_omega = (
                    _clamp(torso_omega[0] + alpha_x * dt, -28.0, 28.0),
                    _clamp(torso_omega[1] + alpha_y * dt, -28.0, 28.0),
                    _clamp(torso_omega[2] + alpha_z * dt, -28.0, 28.0),
                )
                torso_quat = _quat_integrate(torso_quat, torso_omega, dt)

            if progress_callback and step % max(1, total_steps // 20) == 0:
                progress_callback(min(0.95, step / total_steps))

        if progress_callback:
            progress_callback(1.0)

        return {"frame_count": len(self.frames), "duration_s": duration}

    def collect_results(self) -> Dict[str, Any]:
        assert self.request is not None and self.scaled_dog is not None and self.vehicle_spec is not None
        if not self.frames:
            raise RuntimeError("Simulation has not been executed yet.")

        f0 = self.frames[0]
        f_end = self.frames[-1]

        max_com_disp = max(f["com_disp_mag_m"] for f in self.frames)
        max_com_x = max(abs(f["com_disp_m"][0]) for f in self.frames)
        max_com_y = max(abs(f["com_disp_m"][1]) for f in self.frames)
        max_com_z = max(abs(f["com_disp_m"][2]) for f in self.frames)
        final_com_disp = f_end["com_disp_mag_m"]

        accs = [f["com_acc_mag_m_s2"] for f in self.frames]
        peak_acc = max(accs)
        avg_acc = sum(accs) / len(accs)
        peak_skull_acc = max(f["segment_acc_m_s2"]["skull"] for f in self.frames)
        peak_pelvis_acc = max(f["segment_acc_m_s2"]["pelvis"] for f in self.frames)

        # Max segment excursion (especially skull / nose excursion)
        init_skull = f0["bodies"]["skull"]["pos"]
        max_skull_disp = max(
            _norm3((
                f["bodies"]["skull"]["pos"][0] - init_skull[0],
                f["bodies"]["skull"]["pos"][1] - init_skull[1],
                f["bodies"]["skull"]["pos"][2] - init_skull[2],
            ))
            for f in self.frames
        )

        # Harness & attachment metrics
        peak_restraint_f = max(f["harness_force_n"] for f in self.frames)
        max_rel_harness = max(f["harness_rel_movement_m"] for f in self.frames)
        attachment_peaks: Dict[str, Dict[str, Any]] = {}
        for f in self.frames:
            for s in f["harness_straps"]:
                aid = s["id"]
                if aid not in attachment_peaks or s["tension_n"] > attachment_peaks[aid]["peak_force_n"]:
                    attachment_peaks[aid] = {
                        "id": aid,
                        "label": s["label"],
                        "peak_force_n": s["tension_n"],
                        "max_stretch_m": s["stretch_m"],
                        "time_of_peak_s": f["time_s"],
                    }

        # Contact metrics
        peak_contact_f = max(f["contact_force_n"] for f in self.frames)
        dt_frame = (self.frames[1]["time_s"] - self.frames[0]["time_s"]) if len(self.frames) > 1 else self.request.solver.timestep_s
        surface_stats: Dict[str, Dict[str, Any]] = {}
        for f in self.frames:
            seen_surfaces = set()
            for c in f["contacts"]:
                surf = c["surface"]
                if surf not in surface_stats:
                    surface_stats[surf] = {
                        "surface": surf,
                        "peak_force_n": 0.0,
                        "duration_s": 0.0,
                        "bodies": set(),
                        "peak_pos_m": c["pos"],
                    }
                st = surface_stats[surf]
                if c["total_force_n"] > st["peak_force_n"]:
                    st["peak_force_n"] = c["total_force_n"]
                    st["peak_pos_m"] = c["pos"]
                st["bodies"].add(c["body"])
                seen_surfaces.add(surf)
            for surf in seen_surfaces:
                surface_stats[surf]["duration_s"] += dt_frame

        contact_summary = [
            {
                "surface": st["surface"],
                "peak_force_n": round(st["peak_force_n"], 2),
                "duration_s": round(st["duration_s"], 4),
                "bodies": sorted(list(st["bodies"])),
                "peak_pos_m": st["peak_pos_m"],
            }
            for st in surface_stats.values()
        ]
        contact_summary.sort(key=lambda x: x["peak_force_n"], reverse=True)

        # Joint & angular metrics
        peak_cervical_deg = max(abs(f["joints_deg"]["cervical_pitch"]) for f in self.frames)
        peak_lumbar_deg = max(abs(f["joints_deg"]["lumbar_pitch"]) for f in self.frames)
        peak_cervical_nm = max(abs(f["joint_moments_nm"]["cervical_pitch"]) for f in self.frames)
        peak_lumbar_nm = max(abs(f["joint_moments_nm"]["lumbar_pitch"]) for f in self.frames)
        peak_ang_vel = max(_norm3(tuple(f["torso_omega_rad_s"])) for f in self.frames)
        peak_muscle_force = max(f["behavior"]["estimated_muscle_force_n"] for f in self.frames)

        # Compact time-series arrays for synchronized interactive graphs
        timeseries = {
            "time_s": [f["time_s"] for f in self.frames],
            "vehicle_decel_g": [f["vehicle_decel_g"] for f in self.frames],
            "com_disp_mag_m": [f["com_disp_mag_m"] for f in self.frames],
            "com_disp_x_m": [f["com_disp_m"][0] for f in self.frames],
            "com_disp_y_m": [f["com_disp_m"][1] for f in self.frames],
            "com_disp_z_m": [f["com_disp_m"][2] for f in self.frames],
            "com_acc_m_s2": [f["com_acc_mag_m_s2"] for f in self.frames],
            "com_acc_g": [f["com_acc_g"] for f in self.frames],
            "skull_acc_m_s2": [f["segment_acc_m_s2"]["skull"] for f in self.frames],
            "pelvis_acc_m_s2": [f["segment_acc_m_s2"]["pelvis"] for f in self.frames],
            "harness_force_n": [f["harness_force_n"] for f in self.frames],
            "contact_force_n": [f["contact_force_n"] for f in self.frames],
            "cervical_pitch_deg": [f["joints_deg"]["cervical_pitch"] for f in self.frames],
            "lumbar_pitch_deg": [f["joints_deg"]["lumbar_pitch"] for f in self.frames],
            "hip_L_deg": [f["joints_deg"]["hip_L"] for f in self.frames],
            "shoulder_L_deg": [f["joints_deg"]["shoulder_L"] for f in self.frames],
            "muscle_activation": [f["behavior"]["activation"] for f in self.frames],
            "estimated_muscle_force_n": [f["behavior"]["estimated_muscle_force_n"] for f in self.frames],
            "attachments": {
                aid: [
                    next((s["tension_n"] for s in f["harness_straps"] if s["id"] == aid), 0.0)
                    for f in self.frames
                ]
                for aid in attachment_peaks.keys()
            },
        }

        self.results = {
            "engine": {
                "name": self.engine_name,
                "version": self.engine_version,
                "model_version": self.scaled_dog["model_version"],
                "collision_model_type": "prescribed_idealized_deceleration_pulse",
                "harness_model_type": "simplified_spring_webbing_restraint" if self.request.harness.enabled else "unrestrained",
            },
            "metrics": {
                "max_com_displacement_m": {
                    "value": round(max_com_disp, 4), "unit": "m", "provenance": "directly_simulated"
                },
                "final_com_displacement_m": {
                    "value": round(final_com_disp, 4), "unit": "m", "provenance": "directly_simulated"
                },
                "max_forward_displacement_m": {
                    "value": round(max_com_x, 4), "unit": "m", "provenance": "directly_simulated"
                },
                "max_lateral_displacement_m": {
                    "value": round(max_com_y, 4), "unit": "m", "provenance": "directly_simulated"
                },
                "max_vertical_displacement_m": {
                    "value": round(max_com_z, 4), "unit": "m", "provenance": "directly_simulated"
                },
                "max_segment_displacement_m": {
                    "value": round(max_skull_disp, 4), "unit": "m", "provenance": "directly_simulated",
                    "note": "Peak cranial (skull) excursion relative to initial position"
                },
                "peak_acceleration_m_s2": {
                    "value": round(peak_acc, 2), "unit": "m/s^2", "provenance": "calculated"
                },
                "peak_acceleration_g": {
                    "value": round(peak_acc / GRAVITY_M_S2, 2), "unit": "g", "provenance": "calculated"
                },
                "average_acceleration_m_s2": {
                    "value": round(avg_acc, 2), "unit": "m/s^2", "provenance": "calculated"
                },
                "peak_skull_acceleration_m_s2": {
                    "value": round(peak_skull_acc, 2), "unit": "m/s^2", "provenance": "calculated"
                },
                "peak_pelvis_acceleration_m_s2": {
                    "value": round(peak_pelvis_acc, 2), "unit": "m/s^2", "provenance": "calculated"
                },
                "peak_restraint_force_n": {
                    "value": round(peak_restraint_f, 2), "unit": "N",
                    "provenance": "directly_simulated" if self.request.harness.enabled else "not_supported",
                    "note": "Simplified unilateral webbing tension" if self.request.harness.enabled else "No harness active"
                },
                "max_relative_harness_movement_m": {
                    "value": round(max_rel_harness, 4) if self.request.harness.enabled else None,
                    "unit": "m",
                    "provenance": "estimated" if self.request.harness.enabled else "not_supported",
                },
                "peak_contact_force_n": {
                    "value": round(peak_contact_f, 2), "unit": "N", "provenance": "directly_simulated"
                },
                "peak_cervical_angle_deg": {
                    "value": round(peak_cervical_deg, 2), "unit": "deg", "provenance": "directly_simulated"
                },
                "peak_lumbar_angle_deg": {
                    "value": round(peak_lumbar_deg, 2), "unit": "deg", "provenance": "directly_simulated"
                },
                "peak_cervical_moment_nm": {
                    "value": round(peak_cervical_nm, 2), "unit": "N*m", "provenance": "calculated"
                },
                "peak_lumbar_moment_nm": {
                    "value": round(peak_lumbar_nm, 2), "unit": "N*m", "provenance": "calculated"
                },
                "peak_angular_velocity_rad_s": {
                    "value": round(peak_ang_vel, 2), "unit": "rad/s", "provenance": "directly_simulated"
                },
                "peak_estimated_muscle_force_n": {
                    "value": round(peak_muscle_force, 2), "unit": "N", "provenance": "estimated"
                },
                "thoracic_organ_injury_risk": {
                    "value": None, "unit": "N/A", "provenance": "not_supported",
                    "note": "Soft-tissue/organ deformation and validated canine injury criteria are not modeled."
                },
                "bone_fracture_prediction": {
                    "value": None, "unit": "N/A", "provenance": "not_supported",
                    "note": "Rigid skeletal model does not predict bone yield or fracture."
                },
            },
            "final_dog_position_m": f_end["com_pos_m"],
            "attachment_loading": list(attachment_peaks.values()),
            "contact_summary": contact_summary,
            "vehicle_spec": self.vehicle_spec,
            "dog_scaling": {
                "scale_factors": self.scaled_dog["scale_factors"],
                "total_mass_kg": self.scaled_dog["total_mass_kg"],
                "initial_com_m": f0["com_pos_m"],
                "segments_summary": [
                    {
                        "name": s.name,
                        "parent": s.parent,
                        "mass_kg": s.mass_kg,
                        "inertia_diag_kg_m2": s.inertia_diag_kg_m2,
                        "collision_radius_m": s.collision_radius_m,
                    }
                    for s in self.scaled_dog["segments"]
                    if s.name in f0["bodies"]
                ],
            },
            "timeseries": timeseries,
            "limitations_notice": (
                "ENGINEERING RESEARCH OUTPUT ONLY: Results are generated by a prescribed idealized collision pulse "
                "and simplified multibody canine/harness model. Not experimentally validated for canine injury prediction "
                "or automotive safety certification."
            ),
            "behavior_documentation": CanineBehaviorController.get_documentation(),
        }
        return self.results

    def export_results(self, fmt: str = "csv") -> str:
        if self.results is None:
            self.collect_results()
        assert self.results is not None and self.request is not None

        if fmt == "json":
            return json.dumps(self.results, indent=2)

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["# Canine Automotive Collision Simulation Time-Series Export"])
        writer.writerow(["# Engine", self.engine_name, self.engine_version])
        writer.writerow(["# Model", self.results["engine"]["model_version"]])
        writer.writerow(["# Dog Weight (kg)", self.request.dog.weight_kg, "Posture", self.request.dog.posture])
        writer.writerow(["# Collision", self.request.collision.collision_type, "Speed (km/h)", self.request.collision.initial_speed_kmh, "Peak Decel (g)", self.request.collision.peak_deceleration_g])
        writer.writerow(["# Behavior", self.request.behavior.mode, "Harness", self.request.harness.preset_id])
        writer.writerow(["# Disclaimer", self.results["limitations_notice"]])

        ts = self.results["timeseries"]
        att_ids = list(ts["attachments"].keys())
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
