"""Application configuration and filesystem paths."""
from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
REPO_ROOT = PROJECT_ROOT.parent

ORIGINAL_MODEL_DIR = Path(
    os.environ.get("COLLISION_SIM_ORIGINAL_MODEL_DIR", str(REPO_ROOT / "musculoskeletal_dog"))
).resolve()

DOG_MODEL_DIR = PROJECT_ROOT / "DogModel"
VEHICLE_MODEL_DIR = PROJECT_ROOT / "VehicleModel"
HARNESS_MODEL_DIR = PROJECT_ROOT / "HarnessModel"
SIMULATION_DATA_DIR = PROJECT_ROOT / "simulation_data"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

DB_PATH = Path(
    os.environ.get("COLLISION_SIM_DB_PATH", str(SIMULATION_DATA_DIR / "simulations.db"))
).resolve()

DEFAULT_ENGINE_PREFERENCE = os.environ.get("COLLISION_SIM_ENGINE", "auto")
APP_VERSION = "0.9.0-beta"
