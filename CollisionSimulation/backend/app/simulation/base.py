"""Standardized SimulationEngine interface decoupling the app from any single physics engine.

Supports MuJoCo (primary target), ArticulatedMultibodyEngine (pure-Python verified fallback),
and future adapters such as Project Chrono or SOFA.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional

from app.schemas.simulation import SimulationCreateRequest


ProgressCallback = Callable[[float], None]


class SimulationEngine(ABC):
    """Abstract physics engine adapter interface."""

    engine_name: str = "abstract"
    engine_version: str = "0.0.0"

    @abstractmethod
    def load_model(self, model_variant: str = "dog.xml") -> Dict[str, Any]:
        """Load the baseline canine model without modifying original assets."""

    @abstractmethod
    def configure_model(self, request: SimulationCreateRequest) -> Dict[str, Any]:
        """Apply dog dimension/mass scaling, posture, behavior controller, and harness setup."""

    @abstractmethod
    def configure_collision(self, request: SimulationCreateRequest) -> Dict[str, Any]:
        """Configure vehicle cabin boundaries, initial velocity, and prescribed deceleration pulse."""

    @abstractmethod
    def run_simulation(
        self,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> Dict[str, Any]:
        """Execute time-stepping physics simulation and record trajectory frames."""

    @abstractmethod
    def collect_results(self) -> Dict[str, Any]:
        """Compute summary KPIs, time-series telemetry, contact events, and provenance metadata."""

    @abstractmethod
    def export_results(self, fmt: str = "csv") -> str:
        """Serialize results into CSV or JSON format with full simulation provenance."""
