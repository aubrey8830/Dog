"""Decoupled passive and active canine muscle/bracing behavior controller."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from app.schemas.simulation import BehaviorConfig


PASSIVE_BEHAVIOR_DOCUMENTATION: Dict[str, List[str]] = {
    "represented": [
        "Gravitational loading (-9.80665 m/s^2)",
        "Articulated skeletal hierarchy and anatomical joint range limits from dog.xml",
        "Passive joint rotational stiffness and viscous damping from dog.xml",
        "Contact mechanics between canine collision primitives and vehicle interior surfaces",
        "Baseline passive muscle-tendon elastic resistance estimated along anatomical joint chains",
    ],
    "not_represented": [
        "Viscoelastic nonlinear soft-tissue hysteresis and skin-sliding mechanics",
        "Ligament tear, joint capsule rupture, or intervertebral disc failure",
        "Involuntary stretch-reflex / vestibulocollic neuro-muscular tone in passive mode",
        "Internal organ inertia coupling and thoracic cavity compression",
    ],
}

ACTIVE_BEHAVIOR_DOCUMENTATION: Dict[str, List[str]] = {
    "represented": [
        "Configurable initial muscle activation level (0.0 to 1.0)",
        "Configurable activation onset timing (simulating anticipation or reflex latency)",
        "Configurable activation intensity scaling active bracing joint stiffness and damping",
        "Constant, linear-ramp, and reflex-bracing activation time profiles",
        "Estimated aggregate muscle group force index derived from activation level and body mass scaling",
    ],
    "not_represented": [
        "Closed-loop predictive neural locomotion/balance controller",
        "Individual 127-muscle EMG recruitment patterns validated against live canine crash response",
        "Muscle fiber fatigue or eccentric muscle tearing under impulsive loading",
    ],
}


@dataclass
class BehaviorState:
    activation_level: float
    bracing_stiffness_multiplier: float
    bracing_damping_multiplier: float
    estimated_muscle_force_n: float


class CanineBehaviorController:
    """Computes passive or active canine neuromuscular activation independent of physics engine."""

    def __init__(self, config: BehaviorConfig, dog_mass_kg: float) -> None:
        self.config = config
        self.dog_mass_kg = dog_mass_kg
        # Nominal whole-body peak isometric bracing capacity index (~18 N/kg across major anti-gravity/neck/trunk groups)
        self._peak_force_scale_n = 18.0 * dog_mass_kg

    def evaluate(self, sim_time_s: float, collision_started: bool = True) -> BehaviorState:
        if self.config.mode == "passive":
            return BehaviorState(
                activation_level=0.0,
                bracing_stiffness_multiplier=1.0,
                bracing_damping_multiplier=1.0,
                estimated_muscle_force_n=0.0,
            )

        a0 = self.config.initial_activation
        peak = self.config.activation_intensity
        t_onset = self.config.activation_timing_s
        profile = self.config.activation_profile

        if profile == "constant":
            act = peak if sim_time_s >= t_onset else a0
        elif profile == "ramped":
            if sim_time_s <= t_onset:
                act = a0
            else:
                ramp_dur = 0.08  # 80 ms physiological rise time approximation
                frac = min(1.0, (sim_time_s - t_onset) / ramp_dur)
                act = a0 + (peak - a0) * frac
        else:  # reflex_bracing
            if not collision_started or sim_time_s < t_onset:
                act = a0
            else:
                # Smooth sigmoid-like neuromuscular rise after reflex latency
                elapsed = sim_time_s - t_onset
                tau = 0.045
                rise = 1.0 - (2.718281828 ** (-elapsed / tau))
                act = a0 + (peak - a0) * rise

        act = max(0.0, min(1.0, act))
        # Active muscle co-contraction increases effective joint stiffness & damping around neutral/braced posture
        stiff_mult = 1.0 + 3.8 * act
        damp_mult = 1.0 + 2.4 * act
        est_force = act * self._peak_force_scale_n

        return BehaviorState(
            activation_level=act,
            bracing_stiffness_multiplier=stiff_mult,
            bracing_damping_multiplier=damp_mult,
            estimated_muscle_force_n=est_force,
        )

    @staticmethod
    def get_documentation() -> Dict[str, Any]:
        return {
            "passive": PASSIVE_BEHAVIOR_DOCUMENTATION,
            "active": ACTIVE_BEHAVIOR_DOCUMENTATION,
        }
