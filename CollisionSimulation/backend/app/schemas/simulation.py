"""Pydantic schemas for dog configuration, collision simulation, harness design, results, and comparisons."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


ProvenanceType = Literal[
    "directly_simulated",
    "calculated",
    "estimated",
    "not_supported",
]


class MetricValue(BaseModel):
    value: Optional[float] = None
    unit: str
    provenance: ProvenanceType
    note: Optional[str] = None


class DogConfigurationInput(BaseModel):
    name: str = Field(default="Medium Reference Dog", min_length=1, max_length=120)
    preset_id: Literal["small", "medium", "large", "custom"] = "medium"
    model_variant: Literal["dog.xml", "dog_muscles_Sigmoid.xml", "dog_muscles_Millard.xml"] = "dog.xml"
    weight_kg: float = Field(default=20.0, gt=0.0)
    body_length_m: float = Field(default=0.68, gt=0.0)
    shoulder_height_m: float = Field(default=0.54, gt=0.0)
    chest_circumference_m: float = Field(default=0.65, gt=0.0)
    neck_circumference_m: float = Field(default=0.38, gt=0.0)
    body_proportion: Literal["slender", "balanced", "athletic", "stocky"] = "balanced"
    posture: Literal["standing", "sitting", "lying_sternal"] = "standing"
    vehicle_position: Literal["rear_center", "rear_left", "rear_right", "cargo_center", "front_passenger"] = "rear_center"
    yaw_deg: float = Field(default=0.0, ge=-180.0, le=180.0)


class ScaledSegmentSpec(BaseModel):
    name: str
    parent: Optional[str] = None
    mass_kg: float
    local_pos_m: List[float]
    world_pos_m: List[float]
    inertia_diag_kg_m2: List[float]
    collision_radius_m: float
    collision_half_length_m: float
    scale_xyz: List[float]


class DogConfigurationResponse(BaseModel):
    config_id: str
    created_at: str
    input: DogConfigurationInput
    valid: bool
    validation_errors: List[str] = Field(default_factory=list)
    validation_warnings: List[str] = Field(default_factory=list)
    scale_factors: Dict[str, float]
    total_mass_kg: float
    center_of_mass_m: List[float]
    segment_count: int
    joint_count: int
    muscle_count: int
    segments: List[ScaledSegmentSpec]
    supported_adjustments: List[str]
    unsupported_adjustments: List[str]
    model_version: str


class BehaviorConfig(BaseModel):
    mode: Literal["passive", "active"] = "passive"
    initial_activation: float = Field(default=0.0, ge=0.0, le=1.0)
    activation_timing_s: float = Field(default=0.04, ge=0.0, le=2.0)
    activation_intensity: float = Field(default=0.65, ge=0.0, le=1.0)
    activation_profile: Literal["constant", "ramped", "reflex_bracing"] = "reflex_bracing"


class CollisionConfig(BaseModel):
    scenario_id: str = "frontal_urban_48"
    collision_type: Literal["frontal", "rear", "side"] = "frontal"
    initial_speed_kmh: float = Field(default=48.0, ge=0.0, le=160.0)
    peak_deceleration_g: float = Field(default=22.0, ge=0.0, le=60.0)
    pulse_duration_s: float = Field(default=0.11, ge=0.02, le=2.0)
    simulation_duration_s: float = Field(default=0.45, ge=0.05, le=3.0)
    pulse_shape: Literal["half_sine", "trapezoidal", "constant"] = "half_sine"
    vehicle_id: Literal["sedan_rear_seat", "suv_cargo", "front_passenger"] = "sedan_rear_seat"
    dog_orientation_deg: float = Field(default=0.0, ge=-180.0, le=180.0)


class HarnessAttachmentConfig(BaseModel):
    id: str
    label: str
    dog_body: str = "torso"
    dog_local_offset_m: List[float] = Field(default_factory=lambda: [0.0, 0.0, 0.1])
    vehicle_anchor: str = "seatbelt_buckle"
    stiffness_scale: float = Field(default=1.0, gt=0.0, le=5.0)
    slack_m: float = Field(default=0.05, ge=0.0, le=1.0)


class HarnessComponentsConfig(BaseModel):
    chest_plate: bool = False
    belly_plate: bool = False
    back_plate: bool = False
    shoulder_support: bool = False


class HarnessConfig(BaseModel):
    preset_id: Literal["no_harness", "basic_chest_harness", "dual_point_tether", "crash_vest_plate", "custom"] = "no_harness"
    name: str = "No Harness (Unrestrained Baseline)"
    enabled: bool = False
    strap_stiffness_n_m: float = Field(default=28000.0, ge=0.0, le=250000.0)
    strap_damping_n_s_m: float = Field(default=450.0, ge=0.0, le=25000.0)
    strap_slack_m: float = Field(default=0.05, ge=0.0, le=1.0)
    components: HarnessComponentsConfig = Field(default_factory=HarnessComponentsConfig)
    attachments: List[HarnessAttachmentConfig] = Field(default_factory=list)


class SolverConfig(BaseModel):
    engine: Literal["auto", "mujoco", "articulated_multibody_python"] = "auto"
    timestep_s: float = Field(default=0.002, ge=0.0005, le=0.01)
    integrator: Literal["semi_implicit_euler", "rk4", "implicitfast"] = "semi_implicit_euler"
    record_fps: int = Field(default=120, ge=30, le=250)
    contact_stiffness_scale: float = Field(default=1.0, ge=0.25, le=4.0)
    contact_damping_scale: float = Field(default=1.0, ge=0.25, le=4.0)
    max_body_speed_m_s: float = Field(default=60.0, ge=10.0, le=200.0)


class SimulationCreateRequest(BaseModel):
    label: str = Field(default="Untitled Collision Study", min_length=1, max_length=160)
    dog: DogConfigurationInput = Field(default_factory=DogConfigurationInput)
    behavior: BehaviorConfig = Field(default_factory=BehaviorConfig)
    collision: CollisionConfig = Field(default_factory=CollisionConfig)
    harness: HarnessConfig = Field(default_factory=HarnessConfig)
    solver: SolverConfig = Field(default_factory=SolverConfig)
    notes: str = Field(default="", max_length=1000)


class SimulationSummaryResponse(BaseModel):
    simulation_id: str
    label: str
    status: Literal["queued", "running", "completed", "failed"]
    progress: float
    created_at: str
    completed_at: Optional[str] = None
    error_message: Optional[str] = None
    model_version: str
    physics_engine: str
    physics_engine_version: str
    dog: DogConfigurationInput
    behavior: BehaviorConfig
    collision: CollisionConfig
    harness: HarnessConfig
    solver: SolverConfig
    notes: str = ""
    quick_metrics: Optional[Dict[str, Any]] = None


class CompareRequest(BaseModel):
    name: str = Field(default="Restraint Comparison Study", min_length=1, max_length=160)
    simulation_a_id: str
    simulation_b_id: str
    enforce_condition_lock: bool = True
    allowed_varied_dimensions: List[str] = Field(default_factory=lambda: ["harness"])
    notes: str = ""


class ComparisonMetricDelta(BaseModel):
    key: str
    label: str
    unit: str
    provenance: ProvenanceType
    value_a: Optional[float] = None
    value_b: Optional[float] = None
    delta_b_minus_a: Optional[float] = None
    percent_diff: Optional[float] = None


class ComparisonResponse(BaseModel):
    comparison_id: str
    name: str
    created_at: str
    simulation_a_id: str
    simulation_b_id: str
    simulation_a_label: str
    simulation_b_label: str
    conditions_matched: bool
    mismatched_conditions: List[Dict[str, Any]] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    metrics: List[ComparisonMetricDelta]
    disclaimer: str
    notes: str = ""
