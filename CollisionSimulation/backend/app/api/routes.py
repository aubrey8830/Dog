"""FastAPI REST API routes for Canine Automotive Collision Simulation."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse

from app.biomechanics.behavior import CanineBehaviorController
from app.biomechanics.dog_model import CanineModelLoader, validate_and_scale_dog
from app.config import APP_VERSION
from app.database.repository import SimulationRepository
from app.harness.restraint import load_harness_presets, load_vehicle_presets
from app.results.comparator import build_comparison, export_comparison_csv
from app.schemas.simulation import (
    CompareRequest,
    ComparisonResponse,
    DogConfigurationInput,
    DogConfigurationResponse,
    SimulationCreateRequest,
    SimulationSummaryResponse,
)
from app.services.simulation_service import SimulationService
from app.simulation.factory import get_engine_diagnostics


def create_api_router(repo: SimulationRepository, sim_service: SimulationService) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["collision-simulation"])

    @router.get("/health")
    def health() -> Dict[str, Any]:
        diag = get_engine_diagnostics()
        manifest = CanineModelLoader.get_manifest()
        return {
            "status": "ok",
            "app_version": APP_VERSION,
            "engine_diagnostics": diag,
            "baseline_model": manifest.get("baseline_model_for_beta", "dog.xml"),
            "models_available": len(manifest.get("models", [])),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    @router.get("/dogs/models")
    def list_dog_models() -> Dict[str, Any]:
        manifest = CanineModelLoader.get_manifest()
        # Enrich with live parsed verification for dog.xml
        parsed = CanineModelLoader.load_model("dog.xml")
        return {
            "manifest": manifest,
            "live_verification": {
                "baseline_loaded": True,
                "model_version": parsed.model_version,
                "body_count": len(parsed.bodies),
                "joint_count": len(parsed.joints),
                "muscle_count": len(parsed.muscles),
                "default_timestep_s": parsed.default_timestep_s,
            },
            "behavior_documentation": CanineBehaviorController.get_documentation(),
        }

    @router.get("/dogs/presets")
    def get_dog_presets() -> Dict[str, Any]:
        return CanineModelLoader.get_presets()

    @router.get("/dogs/meshes")
    def get_dog_visual_meshes() -> Dict[str, Any]:
        return CanineModelLoader.get_visual_bone_meshes()

    @router.post("/dogs/configure", response_model=DogConfigurationResponse)
    def configure_dog(
        cfg: DogConfigurationInput,
        save: bool = Query(default=True, description="Persist valid configuration to database"),
    ) -> DogConfigurationResponse:
        scaled = validate_and_scale_dog(cfg)
        config_id = f"dog_{uuid.uuid4().hex[:10]}"
        created_at = datetime.now(timezone.utc).isoformat()
        resp = DogConfigurationResponse(
            config_id=config_id,
            created_at=created_at,
            input=cfg,
            **scaled,
        )
        if save and resp.valid:
            repo.save_dog_config(config_id, resp.model_dump())
        return resp

    @router.get("/dogs/configs")
    def list_dog_configs(limit: int = Query(default=30, ge=1, le=100)) -> List[Dict[str, Any]]:
        return repo.list_dog_configs(limit=limit)

    @router.get("/vehicles/presets")
    def get_vehicles() -> Dict[str, Any]:
        return load_vehicle_presets()

    @router.get("/harnesses/presets")
    def get_harnesses() -> Dict[str, Any]:
        return load_harness_presets()

    @router.post("/simulations", response_model=SimulationSummaryResponse, status_code=202)
    def create_simulation(
        request: SimulationCreateRequest,
        sync: bool = Query(default=False, description="Run synchronously (useful for tests/CLI)"),
    ) -> SimulationSummaryResponse:
        try:
            record = sim_service.submit_simulation(request, run_sync=sync)
            return SimulationSummaryResponse(**record)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.get("/simulations/{simulation_id}", response_model=SimulationSummaryResponse)
    def get_simulation(simulation_id: str) -> SimulationSummaryResponse:
        rec = repo.get_simulation(simulation_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"Simulation '{simulation_id}' not found.")
        return SimulationSummaryResponse(**rec)

    @router.get("/simulations/{simulation_id}/results")
    def get_simulation_results(simulation_id: str) -> Dict[str, Any]:
        sim = repo.get_simulation(simulation_id)
        if not sim:
            raise HTTPException(status_code=404, detail=f"Simulation '{simulation_id}' not found.")
        if sim["status"] != "completed":
            raise HTTPException(
                status_code=409,
                detail=f"Simulation '{simulation_id}' is currently '{sim['status']}' (progress={sim['progress']}).",
            )
        results = repo.get_simulation_results(simulation_id)
        if not results:
            raise HTTPException(status_code=404, detail="Simulation results missing.")
        return {"simulation": sim, "results": results}

    @router.get("/simulations/{simulation_id}/frames")
    def get_simulation_frames(simulation_id: str) -> Dict[str, Any]:
        sim = repo.get_simulation(simulation_id)
        if not sim:
            raise HTTPException(status_code=404, detail=f"Simulation '{simulation_id}' not found.")
        if sim["status"] != "completed":
            raise HTTPException(status_code=409, detail=f"Simulation '{simulation_id}' is '{sim['status']}'.")
        frames = repo.get_simulation_frames(simulation_id)
        if frames is None:
            raise HTTPException(status_code=404, detail="Simulation frames missing.")
        return {
            "simulation_id": simulation_id,
            "frame_count": len(frames),
            "frames": frames,
        }

    @router.get("/simulations/{simulation_id}/export")
    def export_simulation(
        simulation_id: str,
        format: str = Query(default="csv", pattern="^(csv|json|config|summary)$"),
    ) -> PlainTextResponse:
        content = sim_service.export_simulation(simulation_id, fmt=format)
        if content is None:
            raise HTTPException(status_code=404, detail="Completed simulation not found for export.")
        ext = "csv" if format == "csv" else "json"
        media = "text/csv" if format == "csv" else "application/json"
        return PlainTextResponse(
            content=content,
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{simulation_id}_{format}.{ext}"'},
        )

    @router.post("/simulations/compare", response_model=ComparisonResponse)
    def compare_simulations(req: CompareRequest) -> ComparisonResponse:
        sim_a = repo.get_simulation(req.simulation_a_id)
        sim_b = repo.get_simulation(req.simulation_b_id)
        if not sim_a or not sim_b:
            raise HTTPException(status_code=404, detail="One or both simulations were not found.")
        if sim_a["status"] != "completed" or sim_b["status"] != "completed":
            raise HTTPException(status_code=409, detail="Both simulations must be completed before comparing.")
        res_a = repo.get_simulation_results(req.simulation_a_id)
        res_b = repo.get_simulation_results(req.simulation_b_id)
        if not res_a or not res_b:
            raise HTTPException(status_code=404, detail="Results missing for one or both simulations.")

        comp = build_comparison(req, sim_a, res_a, sim_b, res_b)
        repo.save_comparison(comp.model_dump())
        return comp

    @router.get("/comparisons")
    def list_comparisons(limit: int = Query(default=50, ge=1, le=100)) -> List[Dict[str, Any]]:
        return repo.list_comparisons(limit=limit)

    @router.get("/comparisons/{comparison_id}")
    def get_comparison(comparison_id: str) -> Dict[str, Any]:
        comp = repo.get_comparison(comparison_id)
        if not comp:
            raise HTTPException(status_code=404, detail="Comparison not found.")
        return comp

    @router.get("/comparisons/{comparison_id}/export")
    def export_comparison(
        comparison_id: str,
        format: str = Query(default="csv", pattern="^(csv|json)$"),
    ) -> PlainTextResponse:
        comp = repo.get_comparison(comparison_id)
        if not comp:
            raise HTTPException(status_code=404, detail="Comparison not found.")
        if format == "json":
            import json
            return PlainTextResponse(
                content=json.dumps(comp, indent=2),
                media_type="application/json",
                headers={"Content-Disposition": f'attachment; filename="{comparison_id}.json"'},
            )
        return PlainTextResponse(
            content=export_comparison_csv(comp),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{comparison_id}.csv"'},
        )

    @router.delete("/comparisons/{comparison_id}")
    def delete_comparison(comparison_id: str) -> Dict[str, Any]:
        ok = repo.delete_comparison(comparison_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Comparison not found.")
        return {"deleted": True, "comparison_id": comparison_id}

    @router.get("/history", response_model=List[SimulationSummaryResponse])
    def get_history(limit: int = Query(default=100, ge=1, le=200)) -> List[SimulationSummaryResponse]:
        return [SimulationSummaryResponse(**r) for r in repo.list_simulations(limit=limit)]

    @router.delete("/simulations/{simulation_id}")
    def delete_simulation(simulation_id: str) -> Dict[str, Any]:
        ok = repo.delete_simulation(simulation_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Simulation not found.")
        return {"deleted": True, "simulation_id": simulation_id}

    return router
