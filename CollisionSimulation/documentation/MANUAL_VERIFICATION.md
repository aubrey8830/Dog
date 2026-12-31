# Verification & Manual QA Procedures

## 1. Automated Verification Suite

Execute the 14 automated unit & integration tests:
```bash
cd CollisionSimulation/backend
PYTHONPATH=. python3 -m unittest discover -s app/tests -v
```

Coverage includes:
- **Dog Model Tests (7)**: Loading all 3 XML variants, verifying 61 bodies / 73+ joints / 127 muscles, mass conservation across target weights, COM computation, consistent dimension/inertia/collision scaling, rejection of unsupported dimensions, and passive vs. active behavior differentiation.
- **Physics Tests (6)**: Static gravity stability (`0 km/h, 0 g`), finite/error-free crash integration, time-series integrity, deterministic repeatability, explainable sensitivity to harness/speed/behavior changes, and timestep convergence (`dt = 0.001 s` vs `0.004 s`).
- **Application / API Tests (1 full E2E workflow)**: Health check, dog config save/list, async submission & status polling, results & 3D frames alignment, condition-locked comparison, CSV/JSON/Config exports, history listing, and deletion.

## 2. Manual Browser Verification Checklist

1. **Mode Persistence**: Switch between **Standard Mode** and **Engineering Mode** in the top bar while editing dog weight and collision speed. Confirm all inputs remain intact and Engineering-only fields (pulse shape, solver timestep, segment inspector) toggle cleanly.
2. **Dog Configuration**: Select `Small`, `Medium`, `Large`, and `Custom` presets. Verify 3D preview scales visibly, validation status updates, and `Save Configuration` adds the preset to the saved table.
3. **Collision & Behavior**: Choose a predefined scenario, switch between `Passive` and `Active Bracing`, click **Run Simulation**, and confirm the non-blocking progress bar runs and automatically opens **Results and Analysis**.
4. **3D Playback & Chart Sync**: On **Results and Analysis**, test Play/Pause/Reset/Step buttons, speed selector, timeline scrubber, all 5 camera presets (`Side`, `Front`, `Rear`, `Top`, `Free`), and all 11 visualization layer checkboxes (including `Skeleton (STL)` and `Muscles (Tendons)`). Click any point on any telemetry chart and verify the 3D viewport and Segment Inspector jump to that exact timestamp.
5. **Condition-Locked Comparison**: On **Compare Simulations**, click **Run Pair: No Harness vs. 3-Point Vest**. Confirm the green **Condition Lock Verified** banner appears, both side-by-side 3D viewports play in sync, the delta table shows measurable restraint differences, and `Export CSV` downloads valid comparison data.
6. **History & Traceability**: On **Simulation History**, filter by ID or harness name, click `Reopen` to restore a prior run's settings, `View` to inspect results, `CSV` to export, and `Del` to remove test runs.
