"""Simplified webbing & anchor harness restraint modeling module.

Models unilateral tension-only spring-damper straps connecting scaled dog-body
attachment sites to vehicle interior anchor points. Clearly labeled as an
idealized engineering research model, NOT a physically validated safety harness.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from app.config import HARNESS_MODEL_DIR, VEHICLE_MODEL_DIR
from app.schemas.simulation import HarnessConfig


Vec3 = Tuple[float, float, float]


def _v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_norm(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _rotate_quat(q: Tuple[float, float, float, float], v: Vec3) -> Vec3:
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


def load_harness_presets() -> Dict[str, Any]:
    return json.loads((HARNESS_MODEL_DIR / "harnesses.json").read_text(encoding="utf-8"))


def load_vehicle_presets() -> Dict[str, Any]:
    return json.loads((VEHICLE_MODEL_DIR / "vehicles.json").read_text(encoding="utf-8"))


@dataclass
class StrapEvaluation:
    attachment_id: str
    label: str
    dog_world_pos: Vec3
    anchor_world_pos: Vec3
    current_length_m: float
    rest_length_m: float
    stretch_m: float
    tension_n: float
    force_on_dog: Vec3
    torque_on_torso: Vec3


class HarnessRestraintModel:
    """Computes unilateral webbing restraint forces, attachment loading, and relative movement."""

    def __init__(
        self,
        harness_cfg: HarnessConfig,
        vehicle_spec: Dict[str, Any],
        dog_scale_xyz: Tuple[float, float, float],
        initial_torso_pos: Vec3,
        initial_torso_quat: Tuple[float, float, float, float],
        seat_y_offset: float = 0.0,
    ) -> None:
        self.config = harness_cfg
        self.enabled = harness_cfg.enabled and len(harness_cfg.attachments) > 0
        self.dog_scale = dog_scale_xyz
        self.straps: List[Dict[str, Any]] = []
        self.plate_contact_compliance_m = 0.015 if (
            harness_cfg.components.chest_plate or harness_cfg.components.belly_plate
        ) else 0.028

        anchors = vehicle_spec.get("default_anchors", {})
        if not self.enabled:
            return

        for att in harness_cfg.attachments:
            # Scale dog-local attachment offset with dog dimensions
            local_off = (
                att.dog_local_offset_m[0] * dog_scale_xyz[0],
                att.dog_local_offset_m[1] * dog_scale_xyz[1],
                att.dog_local_offset_m[2] * dog_scale_xyz[2],
            )
            raw_anchor = anchors.get(att.vehicle_anchor, [-0.40, 0.0, 0.42])
            anchor_pos = (raw_anchor[0], raw_anchor[1] + seat_y_offset, raw_anchor[2])

            init_dog_pt = _v_add(initial_torso_pos, _rotate_quat(initial_torso_quat, local_off))
            init_dist = _v_norm(_v_sub(anchor_pos, init_dog_pt))
            # Effective slack is max(att.slack_m, harness global slack if basic/custom)
            slack = att.slack_m if att.slack_m is not None else harness_cfg.strap_slack_m
            rest_len = max(0.05, init_dist + slack)

            self.straps.append({
                "id": att.id,
                "label": att.label,
                "dog_body": att.dog_body,
                "local_offset": local_off,
                "anchor_pos": anchor_pos,
                "rest_length_m": rest_len,
                "stiffness": harness_cfg.strap_stiffness_n_m * att.stiffness_scale,
                "damping": harness_cfg.strap_damping_n_s_m * att.stiffness_scale,
                "init_dog_pt": init_dog_pt,
            })

    def evaluate(
        self,
        torso_pos: Vec3,
        torso_vel: Vec3,
        torso_quat: Tuple[float, float, float, float],
        torso_omega: Vec3,
    ) -> Tuple[Vec3, Vec3, List[StrapEvaluation], float]:
        """Returns (net_force_on_torso, net_torque_on_torso, strap_evals, dog_relative_harness_movement_m)."""
        if not self.enabled:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), [], 0.0

        fx = fy = fz = 0.0
        tx = ty = tz = 0.0
        evals: List[StrapEvaluation] = []
        max_stretch = 0.0

        for strap in self.straps:
            r_world = _rotate_quat(torso_quat, strap["local_offset"])
            dog_pt = _v_add(torso_pos, r_world)
            anchor = strap["anchor_pos"]
            diff = _v_sub(anchor, dog_pt)  # vector from dog attachment toward vehicle anchor
            dist = _v_norm(diff)
            if dist < 1e-6:
                continue

            ux, uy, uz = diff[0] / dist, diff[1] / dist, diff[2] / dist
            stretch = dist - strap["rest_length_m"]

            # Velocity of dog attachment point: v_pt = v_torso + omega x r
            v_rot = _v_cross(torso_omega, r_world)
            v_pt = _v_add(torso_vel, v_rot)
            # Rate of lengthening = -dot(v_pt, u_toward_anchor)
            stretch_rate = -(v_pt[0] * ux + v_pt[1] * uy + v_pt[2] * uz)

            if stretch > 0.0:
                # Progressive webbing stiffness + viscous damping (unilateral tension-only)
                tension = strap["stiffness"] * stretch + strap["damping"] * max(0.0, stretch_rate)
                # Cap extreme numerical spike at realistic webbing load limit (25 kN)
                tension = max(0.0, min(25000.0, tension))
                max_stretch = max(max_stretch, stretch)
            else:
                tension = 0.0

            f_vec = (tension * ux, tension * uy, tension * uz)
            t_vec = _v_cross(r_world, f_vec)

            fx += f_vec[0]
            fy += f_vec[1]
            fz += f_vec[2]
            tx += t_vec[0]
            ty += t_vec[1]
            tz += t_vec[2]

            evals.append(
                StrapEvaluation(
                    attachment_id=strap["id"],
                    label=strap["label"],
                    dog_world_pos=dog_pt,
                    anchor_world_pos=anchor,
                    current_length_m=dist,
                    rest_length_m=strap["rest_length_m"],
                    stretch_m=max(0.0, stretch),
                    tension_n=tension,
                    force_on_dog=f_vec,
                    torque_on_torso=t_vec,
                )
            )

        # Estimate relative dog-to-harness slippage/soft-tissue compliance under load
        rel_move = max_stretch * 0.35 + (self.plate_contact_compliance_m * min(1.0, _v_norm((fx, fy, fz)) / 3000.0))
        return (fx, fy, fz), (tx, ty, tz), evals, rel_move
