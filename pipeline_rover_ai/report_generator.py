"""CSV and PDF inspection report generator."""

from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .database import InspectionDatabase


class ReportGenerator:
    """Exports inspection session findings to CSV and PDF formats."""

    def __init__(self, database: InspectionDatabase) -> None:
        self.database = database

    def export_csv(self, session_id: int, output_path: str) -> str:
        """Write session detections and metadata to a UTF-8 CSV file."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        detections = self.database.list_detections(session_id=session_id)
        session = self.database.get_session(session_id) or {}

        fieldnames = [
            "detection_id",
            "session_id",
            "pipeline_segment",
            "operator_name",
            "timestamp",
            "frame_index",
            "defect_category",
            "confidence",
            "needs_review",
            "review_status",
            "reviewer_notes",
            "position_m",
            "heading_deg",
            "clock_position",
            "clock_angle_deg",
            "weld_joint",
            "latitude",
            "longitude",
            "sharpness_score",
            "brightness_score",
            "is_placeholder_model",
            "raw_image_path",
            "annotated_image_path",
        ]

        with open(output_path, mode="w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for det in detections:
                writer.writerow(
                    {
                        "detection_id": det["id"],
                        "session_id": det["session_id"],
                        "pipeline_segment": session.get("pipeline_segment", ""),
                        "operator_name": session.get("operator_name", ""),
                        "timestamp": det["timestamp"],
                        "frame_index": det["frame_index"],
                        "defect_category": det["defect_category"],
                        "confidence": det["confidence"],
                        "needs_review": bool(det["needs_review"]),
                        "review_status": det["review_status"],
                        "reviewer_notes": det.get("reviewer_notes", ""),
                        "position_m": det.get("position_m", ""),
                        "heading_deg": det.get("heading_deg", ""),
                        "clock_position": det.get("clock_position", ""),
                        "clock_angle_deg": det.get("clock_angle_deg", ""),
                        "weld_joint": det.get("weld_joint", ""),
                        "latitude": det.get("latitude", ""),
                        "longitude": det.get("longitude", ""),
                        "sharpness_score": det.get("sharpness_score", ""),
                        "brightness_score": det.get("brightness_score", ""),
                        "is_placeholder_model": bool(det["is_placeholder_model"]),
                        "raw_image_path": det.get("raw_image_path", ""),
                        "annotated_image_path": det.get("annotated_image_path", ""),
                    }
                )
        return output_path

    def export_pdf(self, session_id: int, output_path: str) -> str:
        """Generate an engineering inspection report PDF (ReportLab with stdlib fallback)."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        summary = self.database.get_session_summary(session_id)
        detections = self.database.list_detections(session_id=session_id)
        session = summary.get("session", {})

        try:
            from reportlab.lib import colors  # type: ignore
            from reportlab.lib.pagesizes import letter  # type: ignore
            from reportlab.lib.styles import getSampleStyleSheet  # type: ignore
            from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # type: ignore

            doc = SimpleDocTemplate(output_path, pagesize=letter)
            styles = getSampleStyleSheet()
            story: List[Any] = [
                Paragraph("Petroleum Pipeline Surface Inspection Report", styles["Title"]),
                Spacer(1, 8),
                Paragraph(
                    f"Session #{session_id} | Segment: {session.get('pipeline_segment', 'N/A')} | "
                    f"Operator: {session.get('operator_name', 'N/A')}",
                    styles["Normal"],
                ),
                Paragraph(
                    f"Model: {session.get('model_name', 'N/A')} | Started: {session.get('started_at', '')} | "
                    f"Distance Covered: {session.get('distance_covered_m', 0.0)} m",
                    styles["Normal"],
                ),
                Spacer(1, 10),
                Paragraph(
                    "Engineering Disclaimer: Automated detections indicate potential surface anomalies "
                    "and require qualified inspection engineer verification before maintenance action.",
                    styles["Italic"],
                ),
                Spacer(1, 12),
            ]

            table_data = [["ID", "Timestamp", "Category", "Conf.", "Pos / Clock", "Review Status"]]
            for det in detections[:200]:
                pos_val = f"{det['position_m']:.2f}m" if det.get("position_m") is not None else "-"
                clk_val = det.get("clock_position") or "-"
                table_data.append(
                    [
                        str(det["id"]),
                        det["timestamp"][:19],
                        det["defect_category"],
                        f"{det['confidence']:.0%}",
                        f"{pos_val} @ {clk_val}",
                        det["review_status"],
                    ]
                )

            if len(table_data) == 1:
                table_data.append(["-", "-", "No anomalies recorded", "-", "-", "-"])

            table = Table(table_data, repeatRows=1)
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                        ("FONTSIZE", (0, 0), (-1, -1), 8),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ]
                )
            )
            story.append(table)
            doc.build(story)
            return output_path
        except ImportError:
            lines = [
                f"Pipeline Rover AI - Inspection Report (Session #{session_id})",
                f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
                f"Segment: {session.get('pipeline_segment', 'N/A')} | Operator: {session.get('operator_name', 'N/A')}",
                f"Model: {session.get('model_name', 'N/A')} | Distance: {session.get('distance_covered_m', 0.0)} m",
                f"Total Detections: {summary.get('total_detections', 0)}",
                "Disclaimer: All detections are potential anomalies requiring engineering verification.",
                "-" * 72,
            ]
            for det in detections[:80]:
                pos_val = f"{det['position_m']:.2f}m" if det.get("position_m") is not None else "N/A"
                lines.append(
                    f"#{det['id']} | {det['timestamp']} | {det['defect_category']} | "
                    f"conf={det['confidence']:.2f} | pos={pos_val} | {det['review_status']}"
                )
            self._write_minimal_pdf(output_path, lines)
            return output_path

    @staticmethod
    def _write_minimal_pdf(output_path: str, lines: List[str]) -> None:
        """Pure-Python valid PDF 1.4 writer used only when reportlab is unavailable."""
        def _esc(text: str) -> str:
            return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

        content_ops = ["BT", "/F1 10 Tf", "40 750 Td", "14 TL"]
        for idx, line in enumerate(lines[:48]):
            safe = _esc(line[:105])
            if idx == 0:
                content_ops.append(f"({safe}) Tj")
            else:
                content_ops.append(f"T* ({safe}) Tj")
        content_ops.append("ET")
        stream_bytes = "\n".join(content_ops).encode("latin-1", errors="replace")

        objects = [
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
            f"4 0 obj << /Length {len(stream_bytes)} >> stream\n".encode("ascii") + stream_bytes + b"\nendstream endobj\n",
            b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        ]

        header = b"%PDF-1.4\n"
        offsets: List[int] = []
        body = bytearray()
        cursor = len(header)
        for obj in objects:
            offsets.append(cursor)
            body.extend(obj)
            cursor += len(obj)

        xref_start = cursor
        xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
        for off in offsets:
            xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))
        trailer = (
            f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_start}\n%%EOF\n"
        ).encode("ascii")

        with open(output_path, "wb") as f:
            f.write(header)
            f.write(body)
            for xline in xref_lines:
                f.write(xline)
            f.write(trailer)
