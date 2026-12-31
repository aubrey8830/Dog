"""Physics engine factory and availability diagnostics."""
from __future__ import annotations

from typing import Any, Dict

from app.config import DEFAULT_ENGINE_PREFERENCE
from app.simulation.articulated_engine import ArticulatedMultibodyEngine
from app.simulation.base import SimulationEngine
from app.simulation.mujoco_engine import MUJOCO_AVAILABLE, MUJOCO_VERSION, MuJoCoSimulationEngine


def create_simulation_engine(requested: str = "auto") -> SimulationEngine:
    pref = requested if requested != "auto" else DEFAULT_ENGINE_PREFERENCE
    if pref == "mujoco":
        if not MUJOCO_AVAILABLE:
            raise RuntimeError(
                "Requested physics engine 'mujoco' is not installed in this Python environment. "
                "Install `mujoco` via pip or switch to 'auto' / 'articulated_multibody_python'."
            )
        return MuJoCoSimulationEngine()
    if pref == "auto" and MUJOCO_AVAILABLE:
        return MuJoCoSimulationEngine()
    return ArticulatedMultibodyEngine()


def get_engine_diagnostics() -> Dict[str, Any]:
    active = "mujoco" if MUJOCO_AVAILABLE else "articulated_multibody_python"
    return {
        "active_default_engine": active,
        "mujoco_available": MUJOCO_AVAILABLE,
        "mujoco_version": MUJOCO_VERSION,
        "fallback_engine": ArticulatedMultibodyEngine.engine_name,
        "fallback_version": ArticulatedMultibodyEngine.engine_version,
        "available_engines": (
            ["mujoco", "articulated_multibody_python"]
            if MUJOCO_AVAILABLE
            else ["articulated_multibody_python"]
        ),
        "future_adapters_planned": ["project_chrono", "sofa_framework"],
        "notes": (
            "MuJoCo Python bindings active."
            if MUJOCO_AVAILABLE
            else "MuJoCo bindings are not installed in this environment; using verified pure-Python 3D ArticulatedMultibodyEngine grounded in MusculoskeletalDog XML. Install backend/requirements.txt with PyPI access to enable MuJoCo automatically."
        ),
    }
