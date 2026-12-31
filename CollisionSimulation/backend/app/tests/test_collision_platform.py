"""Comprehensive automated verification test suite for Canine Automotive Collision Simulation.

Covers all Section 16 requirements:
- Dog model tests (7)
- Physics & numerical sensitivity tests (6)
- Application & REST API integration tests (10)

Runnable via either `python3 -m unittest discover -s app/tests -v` or `pytest`.
"""
from __future__ import annotations

import json
import math
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import uvicorn

from app.biomechanics.behavior import CanineBehaviorController
from app.biomechanics.dog_model import CanineModelLoader, validate_and_scale_dog
from app.harness.restraint import load_harness_presets
from app.main import create_app
from app.schemas.simulation import (
    BehaviorConfig,
    CollisionConfig,
    DogConfigurationInput,
    HarnessAttachmentConfig,
    HarnessConfig,
    SimulationCreateRequest,
    SolverConfig,
)
from app.simulation.articulated_engine import ArticulatedMultibodyEngine


def _make_harness(preset_id: str) -> HarnessConfig:
    presets = {p["id"]: p for p in load_harness_presets()["presets"]}
    p = presets[preset_id]
    return HarnessConfig(
        preset_id=p["id"],
        name=p["name"],
        enabled=p["enabled"],
        strap_stiffness_n_m=p["strap_stiffness_n_m"],
        strap_damping_n_s_m=p["strap_damping_n_s_m"],
        strap_slack_m=p["strap_slack_m"],
        components=p["components"],
        attachments=[HarnessAttachmentConfig(**a) for a in p["attachments"]],
    )


class TestDogModel(unittest.TestCase):
    """Section 16 — Dog Model Tests."""

    def test_01_original_models_load_successfully(self) -> None:
        for variant in ("dog.xml", "dog_muscles_Sigmoid.xml", "dog_muscles_Millard.xml"):
            model = CanineModelLoader.load_model(variant)
            self.assertEqual(model.model_variant, variant)
            self.assertTrue(model.xml_path.exists())

    def test_02_expected_bodies_and_joints(self) -> None:
        model = CanineModelLoader.load_model("dog.xml")
        self.assertEqual(len(model.bodies), 61)
        self.assertGreaterEqual(len(model.joints), 70)
        for required_body in ("torso", "pelvis", "skull", "jaw", "L_1", "C_7", "scapula_L", "upper_leg_R"):
            self.assertIn(required_body, model.bodies)
        self.assertEqual(len(model.muscles), 127)

    def test_03_total_segment_mass_consistent_with_config(self) -> None:
        for target_kg in (8.5, 20.0, 42.0):
            cfg = DogConfigurationInput(weight_kg=target_kg)
            scaled = validate_and_scale_dog(cfg)
            self.assertTrue(scaled["valid"])
            seg_sum = sum(s.mass_kg for s in scaled["segments"])
            self.assertAlmostEqual(scaled["total_mass_kg"], target_kg, places=3)
            self.assertAlmostEqual(seg_sum, target_kg, places=2)

    def test_04_center_of_mass_calculated(self) -> None:
        scaled = validate_and_scale_dog(DogConfigurationInput(weight_kg=20.0))
        com = scaled["center_of_mass_m"]
        self.assertEqual(len(com), 3)
        self.assertTrue(all(math.isfinite(c) for c in com))
        # COM vertical coordinate for standing medium dog must be positive and below shoulder height
        self.assertGreater(com[2], 0.20)
        self.assertLess(com[2], 0.65)

    def test_05_dimensions_scaling_updates_geometry_inertia_and_joints(self) -> None:
        small = validate_and_scale_dog(DogConfigurationInput(weight_kg=10.0, body_length_m=0.48, shoulder_height_m=0.36, chest_circumference_m=0.48, neck_circumference_m=0.28))
        large = validate_and_scale_dog(DogConfigurationInput(weight_kg=40.0, body_length_m=0.88, shoulder_height_m=0.70, chest_circumference_m=0.86, neck_circumference_m=0.50))
        self.assertTrue(small["valid"] and large["valid"])
        t_small = next(s for s in small["segments"] if s.name == "torso")
        t_large = next(s for s in large["segments"] if s.name == "torso")
        self.assertGreater(t_large.mass_kg, t_small.mass_kg * 3.5)
        self.assertGreater(t_large.inertia_diag_kg_m2[1], t_small.inertia_diag_kg_m2[1] * 8.0)
        self.assertGreater(t_large.collision_radius_m, t_small.collision_radius_m * 1.4)

    def test_06_unsupported_dimensions_rejected(self) -> None:
        bad_weight = validate_and_scale_dog(DogConfigurationInput(weight_kg=120.0))
        self.assertFalse(bad_weight["valid"])
        self.assertTrue(len(bad_weight["validation_errors"]) >= 1)

        bad_neck = validate_and_scale_dog(DogConfigurationInput(chest_circumference_m=0.50, neck_circumference_m=0.49))
        self.assertFalse(bad_neck["valid"])

    def test_07_passive_and_active_behavior_modes(self) -> None:
        passive = CanineBehaviorController(BehaviorConfig(mode="passive"), 20.0)
        active = CanineBehaviorController(
            BehaviorConfig(mode="active", initial_activation=0.1, activation_timing_s=0.03, activation_intensity=0.85, activation_profile="reflex_bracing"),
            20.0,
        )
        sp = passive.evaluate(0.10, True)
        sa0 = active.evaluate(0.01, True)
        sa1 = active.evaluate(0.12, True)
        self.assertEqual(sp.activation_level, 0.0)
        self.assertEqual(sp.bracing_stiffness_multiplier, 1.0)
        self.assertAlmostEqual(sa0.activation_level, 0.1, places=3)
        self.assertGreater(sa1.activation_level, 0.65)
        self.assertGreater(sa1.bracing_stiffness_multiplier, sp.bracing_stiffness_multiplier)


class TestPhysicsSimulation(unittest.TestCase):
    """Section 16 — Physics & Numerical Stability Tests."""

    def _run(self, req: SimulationCreateRequest):
        eng = ArticulatedMultibodyEngine()
        eng.load_model(req.dog.model_variant)
        eng.configure_model(req)
        eng.configure_collision(req)
        eng.run_simulation()
        return eng.collect_results(), eng.frames

    def test_01_static_gravity_stability(self) -> None:
        req = SimulationCreateRequest(
            label="Static Gravity",
            collision=CollisionConfig(initial_speed_kmh=0.0, peak_deceleration_g=0.0, simulation_duration_s=0.40),
        )
        res, frames = self._run(req)
        self.assertGreater(len(frames), 20)
        self.assertLess(res["metrics"]["max_com_displacement_m"]["value"], 0.03)
        self.assertLess(res["metrics"]["peak_acceleration_g"]["value"], 3.0)

    def test_02_runs_without_numerical_errors(self) -> None:
        req = SimulationCreateRequest(label="Frontal High-G")
        res, frames = self._run(req)
        for f in frames:
            self.assertTrue(all(math.isfinite(v) for v in f["com_pos_m"]))
            self.assertTrue(math.isfinite(f["com_acc_mag_m_s2"]))
            self.assertTrue(math.isfinite(f["harness_force_n"]))

    def test_03_produces_timeseries_data(self) -> None:
        req = SimulationCreateRequest(label="Timeseries Check", harness=_make_harness("crash_vest_plate"))
        res, frames = self._run(req)
        ts = res["timeseries"]
        self.assertEqual(len(ts["time_s"]), len(frames))
        self.assertGreater(len(ts["time_s"]), 30)
        self.assertEqual(len(ts["com_disp_mag_m"]), len(ts["time_s"]))
        self.assertEqual(len(ts["harness_force_n"]), len(ts["time_s"]))
        self.assertGreater(len(ts["attachments"]), 0)

    def test_04_deterministic_repeatability(self) -> None:
        req = SimulationCreateRequest(label="Repeatability", harness=_make_harness("dual_point_tether"))
        res1, _ = self._run(req)
        res2, _ = self._run(req)
        self.assertAlmostEqual(
            res1["metrics"]["max_com_displacement_m"]["value"],
            res2["metrics"]["max_com_displacement_m"]["value"],
            places=6,
        )
        self.assertAlmostEqual(
            res1["metrics"]["peak_restraint_force_n"]["value"],
            res2["metrics"]["peak_restraint_force_n"]["value"],
            places=6,
        )

    def test_05_changing_inputs_produces_explainable_changes(self) -> None:
        # Unrestrained vs 3-Point Vest Harness
        res_none, _ = self._run(SimulationCreateRequest(label="Unrestrained", harness=_make_harness("no_harness")))
        res_vest, _ = self._run(SimulationCreateRequest(label="3-Point Vest", harness=_make_harness("crash_vest_plate")))
        self.assertLess(
            res_vest["metrics"]["max_forward_displacement_m"]["value"],
            res_none["metrics"]["max_forward_displacement_m"]["value"] * 0.4,
        )
        self.assertGreater(res_vest["metrics"]["peak_restraint_force_n"]["value"], 1000.0)
        self.assertEqual(res_none["metrics"]["peak_restraint_force_n"]["value"], 0.0)

        # Low deceleration vs high deceleration
        res_low, _ = self._run(SimulationCreateRequest(
            label="Low Decel",
            collision=CollisionConfig(initial_speed_kmh=25.0, peak_deceleration_g=6.0),
            harness=_make_harness("crash_vest_plate"),
        ))
        self.assertLess(
            res_low["metrics"]["peak_restraint_force_n"]["value"],
            res_vest["metrics"]["peak_restraint_force_n"]["value"],
        )

        # Passive vs Active behavior (cervical flexion reduced with active bracing)
        res_pass, _ = self._run(SimulationCreateRequest(
            label="Passive", behavior=BehaviorConfig(mode="passive"), harness=_make_harness("crash_vest_plate")
        ))
        res_act, _ = self._run(SimulationCreateRequest(
            label="Active",
            behavior=BehaviorConfig(mode="active", initial_activation=0.4, activation_timing_s=0.0, activation_intensity=0.9),
            harness=_make_harness("crash_vest_plate"),
        ))
        self.assertLess(
            res_act["metrics"]["peak_cervical_angle_deg"]["value"],
            res_pass["metrics"]["peak_cervical_angle_deg"]["value"],
        )

    def test_06_timestep_numerical_sensitivity(self) -> None:
        res_fine, _ = self._run(SimulationCreateRequest(
            label="dt=0.001",
            harness=_make_harness("crash_vest_plate"),
            solver=SolverConfig(timestep_s=0.001),
        ))
        res_coarse, _ = self._run(SimulationCreateRequest(
            label="dt=0.004",
            harness=_make_harness("crash_vest_plate"),
            solver=SolverConfig(timestep_s=0.004),
        ))
        d_fine = res_fine["metrics"]["max_com_displacement_m"]["value"]
        d_coarse = res_coarse["metrics"]["max_com_displacement_m"]["value"]
        # Timestep convergence within 20% tolerance for impulsive crash pulse
        rel_err = abs(d_fine - d_coarse) / max(d_fine, 1e-4)
        self.assertLess(rel_err, 0.20, f"Timestep sensitivity too high: fine={d_fine}, coarse={d_coarse}")


class TestApplicationAPI(unittest.TestCase):
    """Section 16 — Application & REST API End-to-End Integration Tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="canine_api_test_")
        db_path = Path(cls._tmp.name) / "test.db"
        cls.app = create_app(db_path=db_path)
        cls.port = 18765
        cls.base_url = f"http://127.0.0.1:{cls.port}"

        config = uvicorn.Config(cls.app, host="127.0.0.1", port=cls.port, log_level="error")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()

        # Wait until healthy
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"{cls.base_url}/api/health", timeout=1) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.1)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.should_exit = True
        cls.thread.join(timeout=3)
        cls._tmp.cleanup()

    def _req(self, method: str, path: str, body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
            ct = resp.headers.get("content-type", "")
            return resp.status, (json.loads(raw) if "application/json" in ct else raw)

    def test_full_application_workflow(self) -> None:
        # 1. Health & Dog Models & Meshes
        st, health = self._req("GET", "/api/health")
        self.assertEqual(st, 200)
        self.assertEqual(health["status"], "ok")

        st, models = self._req("GET", "/api/dogs/models")
        self.assertEqual(st, 200)
        self.assertTrue(models["live_verification"]["baseline_loaded"])

        # 2. Save dog configuration
        st, dog_cfg = self._req("POST", "/api/dogs/configure?save=true", {"name": "Test Lab", "weight_kg": 26.0, "body_length_m": 0.74, "shoulder_height_m": 0.58, "chest_circumference_m": 0.72, "neck_circumference_m": 0.42})
        self.assertEqual(st, 200)
        self.assertTrue(dog_cfg["valid"])
        st, configs = self._req("GET", "/api/dogs/configs")
        self.assertTrue(any(c["config_id"] == dog_cfg["config_id"] for c in configs))

        # 3. Submit async Simulation A (No Harness) & poll until completed
        payload_a = SimulationCreateRequest(label="API Sim A Unrestrained", dog=DogConfigurationInput(**dog_cfg["input"])).model_dump()
        st, created_a = self._req("POST", "/api/simulations", payload_a)
        self.assertEqual(st, 202)
        sim_a_id = created_a["simulation_id"]

        for _ in range(60):
            _, status_a = self._req("GET", f"/api/simulations/{sim_a_id}")
            if status_a["status"] in ("completed", "failed"):
                break
            time.sleep(0.08)
        self.assertEqual(status_a["status"], "completed")

        # 4. Fetch Results & Frames for Simulation A
        st, res_a = self._req("GET", f"/api/simulations/{sim_a_id}/results")
        self.assertEqual(st, 200)
        self.assertIn("timeseries", res_a["results"])

        st, frm_a = self._req("GET", f"/api/simulations/{sim_a_id}/frames")
        self.assertEqual(st, 200)
        self.assertGreater(frm_a["frame_count"], 20)
        self.assertEqual(len(res_a["results"]["timeseries"]["time_s"]), frm_a["frame_count"])

        # 5. Submit matched Simulation B (3-Point Vest)
        payload_b = SimulationCreateRequest(
            label="API Sim B 3-Point Vest",
            dog=DogConfigurationInput(**dog_cfg["input"]),
            harness=_make_harness("crash_vest_plate"),
        ).model_dump()
        st, created_b = self._req("POST", "/api/simulations?sync=true", payload_b)
        self.assertEqual(st, 202)
        self.assertEqual(created_b["status"], "completed")
        sim_b_id = created_b["simulation_id"]

        # 6. Compare Simulation A & B (condition locked)
        st, cmp_res = self._req("POST", "/api/simulations/compare", {
            "name": "API Matched Comparison",
            "simulation_a_id": sim_a_id,
            "simulation_b_id": sim_b_id,
            "enforce_condition_lock": True,
            "allowed_varied_dimensions": ["harness"],
        })
        self.assertEqual(st, 200)
        self.assertTrue(cmp_res["conditions_matched"])
        self.assertGreater(len(cmp_res["metrics"]), 5)

        # 7. Export CSV, Config, Summary, and Comparison CSV
        st, csv_txt = self._req("GET", f"/api/simulations/{sim_b_id}/export?format=csv")
        self.assertEqual(st, 200)
        self.assertIn("com_disp_mag_m", csv_txt)
        self.assertIn(sim_b_id, csv_txt)

        st, cfg_txt = self._req("GET", f"/api/simulations/{sim_b_id}/export?format=config")
        self.assertEqual(st, 200)
        self.assertEqual(cfg_txt["simulation_id"], sim_b_id)

        st, cmp_csv = self._req("GET", f"/api/comparisons/{cmp_res['comparison_id']}/export?format=csv")
        self.assertEqual(st, 200)
        self.assertIn("max_com_displacement_m", cmp_csv)

        # 8. History & Delete
        st, hist = self._req("GET", "/api/history")
        self.assertEqual(st, 200)
        ids = {h["simulation_id"] for h in hist}
        self.assertIn(sim_a_id, ids)
        self.assertIn(sim_b_id, ids)

        st, del_res = self._req("DELETE", f"/api/simulations/{sim_a_id}")
        self.assertEqual(st, 200)
        self.assertTrue(del_res["deleted"])


if __name__ == "__main__":
    unittest.main()
