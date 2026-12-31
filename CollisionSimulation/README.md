# Canine Automotive Collision Simulation Platform (Beta)

An engineering research and development web application for investigating canine kinematics, inertial loading, interior cabin contacts, and automotive safety harness restraint behavior during simulated vehicle collisions.

> **Engineering Safety & Validation Notice:** This software is a research and development tool, **not** a certified animal safety product. Simulation outputs are computed from idealized prescribed crash pulses and simplified multibody canine/harness models derived from `MusculoskeletalDog`. Soft-tissue deformation, visceral organ loading, ligament rupture, bone fracture, and hardware webbing failure are **not modeled or experimentally validated**. Physical sled testing and qualified veterinary/biomechanical review are required before making real-world safety claims.

---

## 1. Repository Layout

The original `musculoskeletal_dog/` repository at the workspace root is preserved **strictly read-only** and untouched. All beta application code lives under `CollisionSimulation/`:

```text
CollisionSimulation/
├── backend/
│   ├── app/
│   │   ├── api/routes.py                 # FastAPI REST endpoints
│   │   ├── biomechanics/
│   │   │   ├── dog_model.py              # Read-only XML parser, STL decimator & biomechanical scaler
│   │   │   └── behavior.py               # Decoupled Passive / Active neuromuscular controller
│   │   ├── database/repository.py        # PostgreSQL-ready Repository ABC + SQLite implementation
│   │   ├── harness/restraint.py          # Unilateral webbing spring-damper & anchor restraint model
│   │   ├── results/comparator.py         # Condition-locked A/B comparison & CSV/JSON export
│   │   ├── schemas/simulation.py         # Pydantic v2 validation schemas & provenance types
│   │   ├── services/simulation_service.py# Non-blocking background simulation runner
│   │   ├── simulation/
│   │   │   ├── base.py                   # Standardized SimulationEngine interface
│   │   │   ├── mujoco_engine.py          # MuJoCo Python bindings adapter (auto-enabled when installed)
│   │   │   ├── articulated_engine.py     # Pure-Python 3D articulated multibody solver (verified fallback)
│   │   │   └── factory.py                # Engine selection & runtime diagnostics
│   │   ├── tests/test_collision_platform.py # Automated dog model, physics, and API test suite
│   │   ├── config.py
│   │   └── main.py
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── dev-server.mjs                    # Local dev server (port 5173) with /api reverse proxy to :8000
│   ├── index.html
│   ├── package.json
│   └── src/
│       ├── charts/TelemetryChart.js      # Synchronized interactive SVG scientific telemetry graphs
│       ├── components/ui.js              # Provenance badges, banners, 3D playback & layer widget
│       ├── hooks/store.js                # Reactive store preserving Standard/Engineering Mode state
│       ├── pages/                        # All 8 required engineering pages
│       ├── services/api.js               # REST client
│       ├── styles/index.css              # Dark engineering design system
│       ├── three/WebGL3DViewer.js        # Custom WebGL 3D engine (STL bones, 11 layers, picking)
│       └── main.js
├── DogModel/
│   ├── OriginalModel/manifest.json       # Read-only model audit (dog.xml, Millard, Sigmoid)
│   ├── Configuration/presets.json        # Small / Medium / Large / Custom software presets
│   └── VisualAssets/skeleton_meshes.json # Decimated visual STL bone cache (auto-generated)
├── VehicleModel/vehicles.json            # Cabin geometries & prescribed crash pulses
├── HarnessModel/harnesses.json           # Unrestrained, Basic Tether, Dual ISOFIX, 3-Point Vest, Custom
├── simulation_data/                      # SQLite database (simulations.db)
└── documentation/
    ├── ARCHITECTURE_AND_PHYSICS_ADAPTERS.md
    ├── BIOMECHANICS_AND_LIMITATIONS.md
    └── MANUAL_VERIFICATION.md
```

---

## 2. Technology Stack & Environment Adaptation Notes

Per Section 2 of the project specification, any deviation from the target stack caused by a technical limitation must be documented clearly:

1. **Physics Engine (`MuJoCo` + Verified Pure-Python Multibody Fallback)**:
   - A full `MuJoCoSimulationEngine` adapter (`backend/app/simulation/mujoco_engine.py`) is implemented behind the standardized `SimulationEngine` ABC and listed in `backend/requirements.txt`.
   - Because PyPI (`pypi.org`) is unreachable in the offline cloud build sandbox, `mujoco`, `numpy`, and `pandas` could not be installed inside this container. Rather than faking outputs, a scientifically defensible, deterministic **3D Articulated Multibody Collision Solver** (`ArticulatedMultibodyEngine`) parsed directly from `musculoskeletal_dog/models/dog.xml` runs whenever `mujoco` is absent, and automatically yields to `MuJoCoSimulationEngine` when you install `backend/requirements.txt` locally with PyPI access.
2. **Frontend (`Modular ES2022 + Custom WebGL 3D Engine + Interactive SVG Charts`)**:
   - Because `registry.npmjs.org` is unreachable in the offline build sandbox, npm packages (`react`, `vite`, `three`, `@react-three/fiber`, `@react-three/drei`, `recharts`) could not be downloaded during development.
   - To deliver a 100% live, browser-verified, zero-external-CDN-dependency 3D engineering application, the frontend is implemented in modular ES2022 (`frontend/src/`) with a custom **WebGL 3D engine** (`WebGL3DViewer.js`) that loads and renders the real canine STL bone meshes from `musculoskeletal_dog/assets/meshes/`, 64 anatomical muscle tendon paths from `dog_muscles_Sigmoid.xml`, 11 toggleable visualization layers, orbit/pan/zoom, camera presets, raycast segment picking, dual synchronized comparison viewports, and interactive SVG telemetry charts.

---

## 3. Local Setup & Execution Instructions

### Prerequisites
- Python 3.10+ (tested on Python 3.12)
- Node.js 18+ (tested on Node.js 22)

### Step 1: Install Backend Dependencies (Optional for MuJoCo on Internet-Connected Machines)
```bash
cd CollisionSimulation/backend
cp .env.example .env
# Optional: create a virtual environment and install full stack including MuJoCo
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
*(FastAPI, Uvicorn, and Pydantic are sufficient to run the built-in `ArticulatedMultibodyEngine`; installing `mujoco` automatically activates `MuJoCoSimulationEngine`.)*

### Step 2: Start the Backend Server (Terminal 1)
```bash
cd CollisionSimulation/backend
PYTHONPATH=. uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Verify backend health at `http://127.0.0.1:8000/api/health`.

### Step 3: Start the Frontend Development Server (Terminal 2)
```bash
cd CollisionSimulation/frontend
npm run dev
```
Open **`http://localhost:5173`** in your browser. The dev server automatically proxies `/api/*` requests to `http://127.0.0.1:8000`.

### Step 4: Run Automated Verification Tests
```bash
cd CollisionSimulation/backend
PYTHONPATH=. python3 -m unittest discover -s app/tests -v
```
*(Also compatible with `pytest` if installed: `PYTHONPATH=. pytest -v`.)*

---

## 4. Core REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Runtime health, active physics adapter, MuJoCo availability |
| `GET` | `/api/dogs/models` | Read-only audit of `dog.xml`, `Millard`, and `Sigmoid` models |
| `GET` | `/api/dogs/presets` | Size presets (`small`, `medium`, `large`, `custom`) & limits |
| `GET` | `/api/dogs/meshes` | Decimated canine STL bone meshes & 64 anatomical muscle tendon paths |
| `POST` | `/api/dogs/configure` | Validate & scale canine segment masses, COM, inertias, joints |
| `GET` | `/api/vehicles/presets` | Vehicle cabin geometries & prescribed collision scenarios |
| `GET` | `/api/harnesses/presets` | Restraint presets, attachment points, and vehicle anchors |
| `POST` | `/api/simulations` | Submit background simulation (returns `simulation_id` with HTTP 202) |
| `GET` | `/api/simulations/{id}` | Poll simulation status (`queued`/`running`/`completed`/`failed`) |
| `GET` | `/api/simulations/{id}/results` | Full KPIs, provenance tags, contacts, attachment loads, time-series |
| `GET` | `/api/simulations/{id}/frames` | Recorded per-frame 3D body positions, quaternions, vectors & contacts |
| `GET` | `/api/simulations/{id}/export` | Download `csv`, `json`, `config`, or `summary` |
| `POST` | `/api/simulations/compare` | Run & save condition-locked side-by-side comparison |
| `GET` | `/api/comparisons/{id}/export` | Export comparison metrics as `csv` or `json` |
| `GET` | `/api/history` | List saved simulations with traceability metadata |
| `DELETE` | `/api/simulations/{id}` | Remove simulation and cascade delete frames/results |

---

## 5. Additional Documentation

- [Architecture & Physics Engine Adapter Guide](documentation/ARCHITECTURE_AND_PHYSICS_ADAPTERS.md)
- [Canine Biomechanics & Model Limitations](documentation/BIOMECHANICS_AND_LIMITATIONS.md)
- [Manual Verification & QA Procedures](documentation/MANUAL_VERIFICATION.md)
