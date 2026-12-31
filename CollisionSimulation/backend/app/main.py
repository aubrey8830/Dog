"""FastAPI application entrypoint for the Canine Automotive Collision Simulation backend."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import create_api_router
from app.config import APP_VERSION, DB_PATH, FRONTEND_DIR
from app.database.repository import SQLiteSimulationRepository
from app.services.simulation_service import SimulationService


def create_app(db_path: Optional[Path] = None) -> FastAPI:
    app = FastAPI(
        title="Canine Automotive Collision Simulation API",
        version=APP_VERSION,
        description=(
            "Engineering R&D backend for simulating canine kinematics, restraint loading, "
            "and vehicle collision dynamics grounded in MusculoskeletalDog."
        ),
    )

    origins_raw = os.environ.get(
        "COLLISION_SIM_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8000,http://127.0.0.1:8000",
    )
    origins = [o.strip() for o in origins_raw.split(",") if o.strip()]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    repo = SQLiteSimulationRepository(db_path or DB_PATH)
    sim_service = SimulationService(repo)
    app.include_router(create_api_router(repo, sim_service))

    # Optionally serve frontend static files if built/present (also runnable separately on port 5173)
    if FRONTEND_DIR.exists() and (FRONTEND_DIR / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

    return app


app = create_app()
