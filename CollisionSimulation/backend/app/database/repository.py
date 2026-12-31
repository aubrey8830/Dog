"""Data-access layer with abstract Repository interface and SQLite implementation.

Structured so PostgreSQL (via SQLAlchemy/psycopg) can replace SQLite without changing
service or API layers.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import zlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional


class SimulationRepository(ABC):
    @abstractmethod
    def save_dog_config(self, config_id: str, payload: Dict[str, Any]) -> None: ...

    @abstractmethod
    def list_dog_configs(self, limit: int = 50) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def create_simulation(self, record: Dict[str, Any]) -> None: ...

    @abstractmethod
    def update_simulation_status(
        self,
        simulation_id: str,
        status: str,
        progress: float,
        completed_at: Optional[str] = None,
        error_message: Optional[str] = None,
        quick_metrics: Optional[Dict[str, Any]] = None,
    ) -> None: ...

    @abstractmethod
    def save_simulation_outputs(
        self,
        simulation_id: str,
        results: Dict[str, Any],
        frames: List[Dict[str, Any]],
    ) -> None: ...

    @abstractmethod
    def get_simulation(self, simulation_id: str) -> Optional[Dict[str, Any]]: ...

    @abstractmethod
    def get_simulation_results(self, simulation_id: str) -> Optional[Dict[str, Any]]: ...

    @abstractmethod
    def get_simulation_frames(self, simulation_id: str) -> Optional[List[Dict[str, Any]]]: ...

    @abstractmethod
    def list_simulations(self, limit: int = 100) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def delete_simulation(self, simulation_id: str) -> bool: ...

    @abstractmethod
    def save_comparison(self, comparison: Dict[str, Any]) -> None: ...

    @abstractmethod
    def get_comparison(self, comparison_id: str) -> Optional[Dict[str, Any]]: ...

    @abstractmethod
    def list_comparisons(self, limit: int = 50) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def delete_comparison(self, comparison_id: str) -> bool: ...


class SQLiteSimulationRepository(SimulationRepository):
    """Thread-safe SQLite repository with compressed trajectory frame storage."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS dog_configs (
                        config_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        name TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS simulations (
                        simulation_id TEXT PRIMARY KEY,
                        label TEXT NOT NULL,
                        status TEXT NOT NULL,
                        progress REAL NOT NULL DEFAULT 0.0,
                        created_at TEXT NOT NULL,
                        completed_at TEXT,
                        error_message TEXT,
                        model_version TEXT NOT NULL,
                        physics_engine TEXT NOT NULL,
                        physics_engine_version TEXT NOT NULL,
                        config_json TEXT NOT NULL,
                        quick_metrics_json TEXT,
                        notes TEXT DEFAULT ''
                    );

                    CREATE TABLE IF NOT EXISTS simulation_results (
                        simulation_id TEXT PRIMARY KEY,
                        results_blob BLOB NOT NULL,
                        FOREIGN KEY (simulation_id) REFERENCES simulations(simulation_id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS simulation_frames (
                        simulation_id TEXT PRIMARY KEY,
                        frames_blob BLOB NOT NULL,
                        FOREIGN KEY (simulation_id) REFERENCES simulations(simulation_id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS comparisons (
                        comparison_id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        simulation_a_id TEXT NOT NULL,
                        simulation_b_id TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    );
                    """
                )

    def save_dog_config(self, config_id: str, payload: Dict[str, Any]) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO dog_configs (config_id, created_at, name, payload_json) VALUES (?, ?, ?, ?)",
                    (config_id, payload["created_at"], payload["input"]["name"], json.dumps(payload)),
                )

    def list_dog_configs(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT payload_json FROM dog_configs ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
                return [json.loads(r["payload_json"]) for r in rows]

    def create_simulation(self, record: Dict[str, Any]) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO simulations (
                        simulation_id, label, status, progress, created_at, completed_at,
                        error_message, model_version, physics_engine, physics_engine_version,
                        config_json, quick_metrics_json, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record["simulation_id"],
                        record["label"],
                        record["status"],
                        record["progress"],
                        record["created_at"],
                        record.get("completed_at"),
                        record.get("error_message"),
                        record["model_version"],
                        record["physics_engine"],
                        record["physics_engine_version"],
                        json.dumps({
                            "dog": record["dog"],
                            "behavior": record["behavior"],
                            "collision": record["collision"],
                            "harness": record["harness"],
                            "solver": record["solver"],
                        }),
                        json.dumps(record.get("quick_metrics")) if record.get("quick_metrics") else None,
                        record.get("notes", ""),
                    ),
                )

    def update_simulation_status(
        self,
        simulation_id: str,
        status: str,
        progress: float,
        completed_at: Optional[str] = None,
        error_message: Optional[str] = None,
        quick_metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE simulations
                    SET status = ?, progress = ?, completed_at = COALESCE(?, completed_at),
                        error_message = ?, quick_metrics_json = COALESCE(?, quick_metrics_json)
                    WHERE simulation_id = ?
                    """,
                    (
                        status,
                        progress,
                        completed_at,
                        error_message,
                        json.dumps(quick_metrics) if quick_metrics is not None else None,
                        simulation_id,
                    ),
                )

    def save_simulation_outputs(
        self,
        simulation_id: str,
        results: Dict[str, Any],
        frames: List[Dict[str, Any]],
    ) -> None:
        res_blob = zlib.compress(json.dumps(results).encode("utf-8"), level=6)
        frm_blob = zlib.compress(json.dumps(frames).encode("utf-8"), level=6)
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO simulation_results (simulation_id, results_blob) VALUES (?, ?)",
                    (simulation_id, res_blob),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO simulation_frames (simulation_id, frames_blob) VALUES (?, ?)",
                    (simulation_id, frm_blob),
                )

    def _row_to_sim(self, row: sqlite3.Row) -> Dict[str, Any]:
        cfg = json.loads(row["config_json"])
        return {
            "simulation_id": row["simulation_id"],
            "label": row["label"],
            "status": row["status"],
            "progress": row["progress"],
            "created_at": row["created_at"],
            "completed_at": row["completed_at"],
            "error_message": row["error_message"],
            "model_version": row["model_version"],
            "physics_engine": row["physics_engine"],
            "physics_engine_version": row["physics_engine_version"],
            "dog": cfg["dog"],
            "behavior": cfg["behavior"],
            "collision": cfg["collision"],
            "harness": cfg["harness"],
            "solver": cfg["solver"],
            "notes": row["notes"] or "",
            "quick_metrics": json.loads(row["quick_metrics_json"]) if row["quick_metrics_json"] else None,
        }

    def get_simulation(self, simulation_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM simulations WHERE simulation_id = ?", (simulation_id,)
                ).fetchone()
                return self._row_to_sim(row) if row else None

    def get_simulation_results(self, simulation_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT results_blob FROM simulation_results WHERE simulation_id = ?", (simulation_id,)
                ).fetchone()
                if not row:
                    return None
                return json.loads(zlib.decompress(row["results_blob"]).decode("utf-8"))

    def get_simulation_frames(self, simulation_id: str) -> Optional[List[Dict[str, Any]]]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT frames_blob FROM simulation_frames WHERE simulation_id = ?", (simulation_id,)
                ).fetchone()
                if not row:
                    return None
                return json.loads(zlib.decompress(row["frames_blob"]).decode("utf-8"))

    def list_simulations(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM simulations ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
                return [self._row_to_sim(r) for r in rows]

    def delete_simulation(self, simulation_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM simulations WHERE simulation_id = ?", (simulation_id,))
                return cur.rowcount > 0

    def save_comparison(self, comparison: Dict[str, Any]) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO comparisons
                    (comparison_id, name, created_at, simulation_a_id, simulation_b_id, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        comparison["comparison_id"],
                        comparison["name"],
                        comparison["created_at"],
                        comparison["simulation_a_id"],
                        comparison["simulation_b_id"],
                        json.dumps(comparison),
                    ),
                )

    def get_comparison(self, comparison_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT payload_json FROM comparisons WHERE comparison_id = ?", (comparison_id,)
                ).fetchone()
                return json.loads(row["payload_json"]) if row else None

    def list_comparisons(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT payload_json FROM comparisons ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
                return [json.loads(r["payload_json"]) for r in rows]

    def delete_comparison(self, comparison_id: str) -> bool:
        with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM comparisons WHERE comparison_id = ?", (comparison_id,))
                return cur.rowcount > 0
