"""SQLite persistence layer for pipeline inspection sessions, anomalies, and rover telemetry."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class InspectionDatabase:
    """Thread-safe SQLite repository for inspection sessions and engineering reviews."""

    VALID_REVIEW_STATUSES = (
        "pending_review",
        "confirmed_defect",
        "false_positive",
        "inconclusive",
    )

    def __init__(self, db_path: str = "inspection_results/inspections.db") -> None:
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                PRAGMA foreign_keys = ON;

                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pipeline_segment TEXT NOT NULL,
                    operator_name TEXT NOT NULL,
                    camera_source TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    is_placeholder_model INTEGER NOT NULL DEFAULT 0,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    frames_processed INTEGER NOT NULL DEFAULT 0,
                    frames_rejected_quality INTEGER NOT NULL DEFAULT 0,
                    duplicates_suppressed INTEGER NOT NULL DEFAULT 0,
                    distance_covered_m REAL NOT NULL DEFAULT 0.0,
                    summary_json TEXT
                );

                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    defect_category TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    bbox_json TEXT NOT NULL,
                    needs_review INTEGER NOT NULL DEFAULT 0,
                    review_status TEXT NOT NULL DEFAULT 'pending_review',
                    reviewer_notes TEXT DEFAULT '',
                    is_placeholder_model INTEGER NOT NULL DEFAULT 0,
                    position_m REAL,
                    heading_deg REAL,
                    clock_position TEXT,
                    clock_angle_deg REAL,
                    latitude REAL,
                    longitude REAL,
                    weld_joint TEXT,
                    sharpness_score REAL,
                    brightness_score REAL,
                    raw_image_path TEXT,
                    annotated_image_path TEXT,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS rover_telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    position_m REAL NOT NULL,
                    heading_deg REAL NOT NULL,
                    linear_speed_mps REAL NOT NULL,
                    battery_pct REAL NOT NULL,
                    estop_active INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );
                """
            )
            existing_cols = {
                row["name"] for row in self._conn.execute("PRAGMA table_info(detections)").fetchall()
            }
            for col_name, col_type in (
                ("clock_position", "TEXT"),
                ("clock_angle_deg", "REAL"),
                ("latitude", "REAL"),
                ("longitude", "REAL"),
                ("weld_joint", "TEXT"),
            ):
                if col_name not in existing_cols:
                    self._conn.execute(f"ALTER TABLE detections ADD COLUMN {col_name} {col_type}")

    def create_session(
        self,
        pipeline_segment: str,
        operator_name: str,
        camera_source: str,
        model_name: str,
        is_placeholder_model: bool = False,
    ) -> int:
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO sessions (
                    pipeline_segment, operator_name, camera_source,
                    model_name, is_placeholder_model, started_at, status
                ) VALUES (?, ?, ?, ?, ?, ?, 'active')
                """,
                (
                    pipeline_segment,
                    operator_name,
                    camera_source,
                    model_name,
                    1 if is_placeholder_model else 0,
                    _utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def update_session_progress(
        self,
        session_id: int,
        frames_processed: int,
        frames_rejected_quality: int,
        duplicates_suppressed: int,
        distance_covered_m: float,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE sessions
                SET frames_processed = ?,
                    frames_rejected_quality = ?,
                    duplicates_suppressed = ?,
                    distance_covered_m = ?
                WHERE id = ?
                """,
                (
                    frames_processed,
                    frames_rejected_quality,
                    duplicates_suppressed,
                    round(distance_covered_m, 3),
                    session_id,
                ),
            )

    def end_session(self, session_id: int, summary: Optional[Dict[str, Any]] = None) -> None:
        with self._conn:
            self._conn.execute(
                """
                UPDATE sessions
                SET ended_at = ?, status = 'completed', summary_json = ?
                WHERE id = ?
                """,
                (_utc_now_iso(), json.dumps(summary) if summary else None, session_id),
            )

    def record_detection(
        self,
        session_id: int,
        frame_index: int,
        defect_category: str,
        confidence: float,
        bbox: tuple,
        needs_review: bool,
        is_placeholder_model: bool,
        position_m: Optional[float] = None,
        heading_deg: Optional[float] = None,
        clock_position: Optional[str] = None,
        clock_angle_deg: Optional[float] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        weld_joint: Optional[str] = None,
        sharpness_score: Optional[float] = None,
        brightness_score: Optional[float] = None,
        raw_image_path: Optional[str] = None,
        annotated_image_path: Optional[str] = None,
    ) -> int:
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO detections (
                    session_id, timestamp, frame_index, defect_category, confidence,
                    bbox_json, needs_review, review_status, is_placeholder_model,
                    position_m, heading_deg, clock_position, clock_angle_deg,
                    latitude, longitude, weld_joint,
                    sharpness_score, brightness_score,
                    raw_image_path, annotated_image_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending_review', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    _utc_now_iso(),
                    frame_index,
                    defect_category,
                    round(float(confidence), 4),
                    json.dumps(list(bbox)),
                    1 if needs_review else 0,
                    1 if is_placeholder_model else 0,
                    position_m,
                    heading_deg,
                    clock_position,
                    clock_angle_deg,
                    latitude,
                    longitude,
                    weld_joint,
                    sharpness_score,
                    brightness_score,
                    raw_image_path,
                    annotated_image_path,
                ),
            )
            return int(cur.lastrowid)

    def update_review_status(self, detection_id: int, review_status: str, notes: str = "") -> bool:
        if review_status not in self.VALID_REVIEW_STATUSES:
            raise ValueError(f"Invalid review_status '{review_status}'. Must be one of {self.VALID_REVIEW_STATUSES}")
        with self._conn:
            cur = self._conn.execute(
                """
                UPDATE detections
                SET review_status = ?, reviewer_notes = ?, needs_review = CASE WHEN ? = 'pending_review' THEN 1 ELSE 0 END
                WHERE id = ?
                """,
                (review_status, notes, review_status, detection_id),
            )
            return cur.rowcount > 0

    def record_telemetry(
        self,
        session_id: int,
        position_m: float,
        heading_deg: float,
        linear_speed_mps: float,
        battery_pct: float,
        estop_active: bool,
    ) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO rover_telemetry (
                    session_id, timestamp, position_m, heading_deg,
                    linear_speed_mps, battery_pct, estop_active
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    _utc_now_iso(),
                    round(position_m, 3),
                    round(heading_deg, 2),
                    round(linear_speed_mps, 3),
                    round(battery_pct, 2),
                    1 if estop_active else 0,
                ),
            )

    def get_session(self, session_id: int) -> Optional[Dict[str, Any]]:
        row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return dict(row) if row else None

    def list_sessions(self) -> List[Dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM sessions ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def list_detections(
        self,
        session_id: Optional[int] = None,
        review_status: Optional[str] = None,
        category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM detections WHERE 1=1"
        params: List[Any] = []
        if session_id is not None:
            query += " AND session_id = ?"
            params.append(session_id)
        if review_status:
            query += " AND review_status = ?"
            params.append(review_status)
        if category:
            query += " AND defect_category = ?"
            params.append(category)
        query += " ORDER BY id DESC"
        rows = self._conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_session_summary(self, session_id: int) -> Dict[str, Any]:
        session = self.get_session(session_id)
        if not session:
            return {}
        detections = self.list_detections(session_id=session_id)
        by_category: Dict[str, int] = {}
        by_review: Dict[str, int] = {status: 0 for status in self.VALID_REVIEW_STATUSES}
        uncertain_count = 0

        for det in detections:
            cat = det["defect_category"]
            by_category[cat] = by_category.get(cat, 0) + 1
            st = det["review_status"]
            by_review[st] = by_review.get(st, 0) + 1
            if det["needs_review"]:
                uncertain_count += 1

        return {
            "session": session,
            "total_detections": len(detections),
            "uncertain_for_review": uncertain_count,
            "by_category": by_category,
            "by_review_status": by_review,
        }

    def close(self) -> None:
        self._conn.close()
