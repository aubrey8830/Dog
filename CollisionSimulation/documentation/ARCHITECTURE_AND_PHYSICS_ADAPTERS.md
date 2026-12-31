# Architecture & Future Physics Engine Integration Guide

## 1. System Architecture

The application enforces strict separation between physics computation (Python backend), persistent storage (Repository layer), and 3D visualization (browser WebGL frontend):

- **Frontend (`frontend/src/`)**: Pure presentation, configuration, synchronized playback, and telemetry charting. Contains **zero** collision physics calculations.
- **API & Orchestration (`backend/app/api/`, `services/`)**: FastAPI + Pydantic v2 schemas validate all inputs. Simulations execute on a `ThreadPoolExecutor` worker pool so HTTP calls and UI interactions never block.
- **Data Access (`backend/app/database/repository.py`)**: All persistence calls flow through the `SimulationRepository` abstract base class. Replacing `SQLiteSimulationRepository` with a `PostgreSQLSimulationRepository` (SQLAlchemy / psycopg) requires implementing that single class without touching any API or simulation code.
- **Physics Adapter Layer (`backend/app/simulation/`)**: All solvers implement the `SimulationEngine` interface.

## 2. Standardized `SimulationEngine` Interface

Every engine adapter (`MuJoCoSimulationEngine`, `ArticulatedMultibodyEngine`, or future `ChronoSimulationEngine` / `SOFASimulationEngine`) implements:

```python
class SimulationEngine(ABC):
    def load_model(self, model_variant: str = "dog.xml") -> Dict[str, Any]: ...
    def configure_model(self, request: SimulationCreateRequest) -> Dict[str, Any]: ...
    def configure_collision(self, request: SimulationCreateRequest) -> Dict[str, Any]: ...
    def run_simulation(self, progress_callback: Optional[ProgressCallback] = None) -> Dict[str, Any]: ...
    def collect_results(self) -> Dict[str, Any]: ...
    def export_results(self, fmt: str = "csv") -> str: ...
```

## 3. Integrating Project Chrono or SOFA in Future Releases

### Project Chrono (Full Vehicle Dynamics & Deformable Seat / Webbing FEA)
1. Create `backend/app/simulation/chrono_engine.py` subclassing `SimulationEngine`.
2. In `configure_collision()`, replace the prescribed crash pulse with a Chrono vehicle chassis / sled body and deformable ANCF webbing elements for harness straps.
3. Map Chrono body world frames `(pos, quat)` and contact/webbing forces into the identical frame schema consumed by `collect_results()` and `/api/simulations/{id}/frames`.
4. Register `"project_chrono"` in `backend/app/simulation/factory.py` and `SolverConfig.engine`.

### SOFA Framework (Soft-Tissue & Thoracic Biomechanics)
1. Create `backend/app/simulation/sofa_engine.py` subclassing `SimulationEngine`.
2. Couple tetrahedral finite-element soft-tissue volumes (thorax, cervical musculature) onto the rigid skeletal frames parsed from `musculoskeletal_dog/assets/meshes/`.
3. Emit validated soft-tissue strain/stress fields into `metrics` with appropriate provenance tags once experimental canine calibration data is available.
