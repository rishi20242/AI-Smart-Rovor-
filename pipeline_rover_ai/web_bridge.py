"""JSON stdin/stdout CLI bridge exposing InspectionDatabase and ReportGenerator to the web console."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_PACKAGE_PARENT = str(Path(__file__).resolve().parent.parent)
if _PACKAGE_PARENT not in sys.path:
    sys.path.insert(0, _PACKAGE_PARENT)

from pipeline_rover_ai.database import InspectionDatabase
from pipeline_rover_ai.report_generator import ReportGenerator


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: web_bridge.py <action>")
    action = sys.argv[1]
    raw_input = sys.stdin.read().strip()
    payload = json.loads(raw_input) if raw_input else {}

    base_dir = Path(__file__).resolve().parent
    db_path = str(base_dir / "inspection_results" / "inspections.db")
    db = InspectionDatabase(db_path)

    try:
        if action == "list_sessions":
            result = db.list_sessions()
        elif action == "create_session":
            sid = db.create_session(
                pipeline_segment=str(payload.get("pipeline_segment", "SEG-API5L-001")),
                operator_name=str(payload.get("operator_name", "Inspection Engineer")),
                camera_source=str(payload.get("camera_source", "browser_console")),
                model_name=str(payload.get("model_name", "placeholder_cv_heuristic")),
                is_placeholder_model=bool(payload.get("is_placeholder_model", True)),
            )
            result = db.get_session(sid)
        elif action == "update_progress":
            db.update_session_progress(
                session_id=int(payload["session_id"]),
                frames_processed=int(payload.get("frames_processed", 0)),
                frames_rejected_quality=int(payload.get("frames_rejected_quality", 0)),
                duplicates_suppressed=int(payload.get("duplicates_suppressed", 0)),
                distance_covered_m=float(payload.get("distance_covered_m", 0.0)),
            )
            result = db.get_session(int(payload["session_id"]))
        elif action == "end_session":
            sid = int(payload["session_id"])
            summary = db.get_session_summary(sid)
            db.end_session(sid, summary=summary)
            result = db.get_session_summary(sid)
        elif action == "session_summary":
            result = db.get_session_summary(int(payload["session_id"]))
        elif action == "list_detections":
            sid = payload.get("session_id")
            result = db.list_detections(
                session_id=int(sid) if sid is not None else None,
                review_status=payload.get("review_status") or None,
                category=payload.get("category") or None,
            )
        elif action == "record_detection":
            det_id = db.record_detection(
                session_id=int(payload["session_id"]),
                frame_index=int(payload.get("frame_index", 1)),
                defect_category=str(payload["defect_category"]),
                confidence=float(payload["confidence"]),
                bbox=tuple(payload.get("bbox", [0, 0, 0, 0])),
                needs_review=bool(payload.get("needs_review", False)),
                is_placeholder_model=bool(payload.get("is_placeholder_model", True)),
                position_m=payload.get("position_m"),
                heading_deg=payload.get("heading_deg"),
                clock_position=payload.get("clock_position"),
                clock_angle_deg=payload.get("clock_angle_deg"),
                latitude=payload.get("latitude"),
                longitude=payload.get("longitude"),
                weld_joint=payload.get("weld_joint"),
                sharpness_score=payload.get("sharpness_score"),
                brightness_score=payload.get("brightness_score"),
                raw_image_path=payload.get("raw_image_path"),
                annotated_image_path=payload.get("annotated_image_path"),
            )
            result = {"id": det_id}
        elif action == "review_detection":
            ok = db.update_review_status(
                detection_id=int(payload["detection_id"]),
                review_status=str(payload["review_status"]),
                notes=str(payload.get("notes", "")),
            )
            result = {"updated": ok}
        elif action == "export_csv":
            sid = int(payload["session_id"])
            out_path = str(base_dir / "inspection_results" / f"session_{sid}_report.csv")
            ReportGenerator(db).export_csv(sid, out_path)
            result = {"path": out_path}
        elif action == "export_pdf":
            sid = int(payload["session_id"])
            out_path = str(base_dir / "inspection_results" / f"session_{sid}_report.pdf")
            ReportGenerator(db).export_pdf(sid, out_path)
            result = {"path": out_path}
        else:
            raise ValueError(f"Unknown action: {action}")

        print(json.dumps(result))
    finally:
        db.close()


if __name__ == "__main__":
    main()
