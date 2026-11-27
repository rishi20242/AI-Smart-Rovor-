"""Agentic inspection workflow: quality gate, inference, deduplication, persistence, and session summary."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

from .camera import FramePacket
from .database import InspectionDatabase
from .detector import Detection, DetectionBatch, PipelineDefectDetector
from .image_processing import ImageProcessor, ImageQualityMetrics
from .rover_interface import RoverTelemetry

logger = logging.getLogger(__name__)


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


@dataclass
class AgentConfig:
    dedup_cooldown_sec: float = 4.0
    dedup_iou_threshold: float = 0.50
    dedup_odometry_delta_m: float = 0.25
    save_raw_and_annotated: bool = True
    output_dir: str = "inspection_results"


@dataclass
class _RecentAlert:
    label: str
    bbox: Tuple[int, int, int, int]
    timestamp: float
    position_m: float


@dataclass
class StepOutcome:
    frame_index: int
    quality_metrics: ImageQualityMetrics
    processed_frame: object
    annotated_frame: object
    batch: DetectionBatch
    saved_detection_ids: List[int] = field(default_factory=list)
    suppressed_duplicates: int = 0
    quality_rejected: bool = False


class InspectionAgent:
    """Autonomous inspection coordinator with duplicate suppression and uncertainty routing."""

    def __init__(
        self,
        session_id: int,
        processor: ImageProcessor,
        detector: PipelineDefectDetector,
        database: InspectionDatabase,
        config: Optional[AgentConfig] = None,
    ) -> None:
        self.session_id = session_id
        self.processor = processor
        self.detector = detector
        self.database = database
        self.config = config or AgentConfig()

        self.frames_processed = 0
        self.frames_rejected_quality = 0
        self.duplicates_suppressed = 0
        self.saved_count = 0
        self.review_queue_count = 0
        self.last_position_m = 0.0
        self.distance_traveled_m = 0.0
        self._recent_alerts: List[_RecentAlert] = []

        self._images_dir = os.path.join(self.config.output_dir, f"session_{self.session_id}")
        os.makedirs(self._images_dir, exist_ok=True)

    def process_frame(
        self,
        packet: FramePacket,
        telemetry: Optional[RoverTelemetry] = None,
    ) -> StepOutcome:
        """Execute one inspection cycle: enhance -> quality check -> detect -> deduplicate -> persist."""
        self.frames_processed += 1
        pos_m = telemetry.position_m if telemetry else 0.0
        heading_deg = telemetry.heading_deg if telemetry else 0.0
        self.last_position_m = max(self.last_position_m, pos_m)
        if telemetry is not None:
            self.distance_traveled_m = max(self.distance_traveled_m, telemetry.distance_traveled_m)

        enhanced, metrics = self.processor.process_and_validate(packet.frame)

        if not metrics.passed:
            self.frames_rejected_quality += 1
            self._sync_progress()
            logger.debug(
                "Frame %d rejected by quality gate: %s",
                packet.frame_index,
                "; ".join(metrics.issues),
            )
            return StepOutcome(
                frame_index=packet.frame_index,
                quality_metrics=metrics,
                processed_frame=enhanced,
                annotated_frame=enhanced,
                batch=DetectionBatch(
                    detections=[],
                    model_name=self.detector.model_label,
                    is_placeholder=self.detector.is_placeholder,
                ),
                quality_rejected=True,
            )

        batch = self.detector.detect(enhanced)
        annotated = self.detector.draw_overlays(enhanced, batch)

        to_save: List[Detection] = []
        suppressed_here = 0
        now = packet.timestamp or time.time()

        for det in batch.detections:
            if self._is_duplicate(det, now, pos_m):
                suppressed_here += 1
                self.duplicates_suppressed += 1
            else:
                to_save.append(det)
                self._recent_alerts.append(
                    _RecentAlert(label=det.label, bbox=det.bbox, timestamp=now, position_m=pos_m)
                )

        # Prune expired deduplication memory
        self._recent_alerts = [
            a for a in self._recent_alerts if (now - a.timestamp) <= max(self.config.dedup_cooldown_sec * 2.0, 10.0)
        ]

        saved_ids: List[int] = []
        if to_save:
            raw_path, ann_path = self._save_frame_artifacts(packet.frame, annotated, packet.frame_index)
            for det in to_save:
                det_id = self.database.record_detection(
                    session_id=self.session_id,
                    frame_index=packet.frame_index,
                    defect_category=det.label,
                    confidence=det.confidence,
                    bbox=det.bbox,
                    needs_review=det.needs_review,
                    is_placeholder_model=det.is_placeholder_model,
                    position_m=pos_m if telemetry else None,
                    heading_deg=heading_deg if telemetry else None,
                    clock_position=det.clock_position,
                    clock_angle_deg=det.clock_angle_deg,
                    latitude=telemetry.latitude if telemetry else None,
                    longitude=telemetry.longitude if telemetry else None,
                    weld_joint=telemetry.weld_joint_id if telemetry else None,
                    sharpness_score=metrics.sharpness_laplacian,
                    brightness_score=metrics.mean_brightness,
                    raw_image_path=raw_path,
                    annotated_image_path=ann_path,
                )
                saved_ids.append(det_id)
                self.saved_count += 1
                if det.needs_review:
                    self.review_queue_count += 1

        if telemetry is not None:
            self.database.record_telemetry(
                session_id=self.session_id,
                position_m=telemetry.position_m,
                heading_deg=telemetry.heading_deg,
                linear_speed_mps=telemetry.linear_speed_mps,
                battery_pct=telemetry.battery_pct,
                estop_active=telemetry.estop_active,
            )

        self._sync_progress()

        return StepOutcome(
            frame_index=packet.frame_index,
            quality_metrics=metrics,
            processed_frame=enhanced,
            annotated_frame=annotated,
            batch=batch,
            saved_detection_ids=saved_ids,
            suppressed_duplicates=suppressed_here,
            quality_rejected=False,
        )

    def _is_duplicate(self, det: Detection, now: float, pos_m: float) -> bool:
        for prev in self._recent_alerts:
            if prev.label != det.label:
                continue
            dt = now - prev.timestamp
            if dt > self.config.dedup_cooldown_sec:
                continue
            moved_far = abs(pos_m - prev.position_m) >= self.config.dedup_odometry_delta_m
            iou = compute_iou(det.bbox, prev.bbox)
            if not moved_far and iou >= self.config.dedup_iou_threshold:
                return True
        return False

    def _save_frame_artifacts(
        self, raw_frame: object, annotated_frame: object, frame_index: int
    ) -> Tuple[Optional[str], Optional[str]]:
        if not self.config.save_raw_and_annotated or cv2 is None:
            return None, None
        raw_path = os.path.join(self._images_dir, f"frame_{frame_index:06d}_raw.jpg")
        ann_path = os.path.join(self._images_dir, f"frame_{frame_index:06d}_annotated.jpg")
        try:
            cv2.imwrite(raw_path, raw_frame)
            cv2.imwrite(ann_path, annotated_frame)
            return raw_path, ann_path
        except Exception as exc:
            logger.warning("Failed to save inspection image artifacts: %s", exc)
            return None, None

    def _sync_progress(self) -> None:
        covered = self.distance_traveled_m if self.distance_traveled_m > 0.0 else self.last_position_m
        self.database.update_session_progress(
            session_id=self.session_id,
            frames_processed=self.frames_processed,
            frames_rejected_quality=self.frames_rejected_quality,
            duplicates_suppressed=self.duplicates_suppressed,
            distance_covered_m=covered,
        )

    def finalize_session(self) -> Dict[str, Any]:
        """Close the inspection session and store an actionable engineering summary."""
        covered = self.distance_traveled_m if self.distance_traveled_m > 0.0 else self.last_position_m
        summary = self.database.get_session_summary(self.session_id)
        summary["agent_metrics"] = {
            "frames_processed": self.frames_processed,
            "frames_rejected_quality": self.frames_rejected_quality,
            "duplicates_suppressed": self.duplicates_suppressed,
            "saved_anomalies": self.saved_count,
            "uncertain_pending_review": self.review_queue_count,
            "distance_covered_m": round(covered, 3),
            "distance_traveled_m": round(self.distance_traveled_m, 3),
        }
        summary["engineering_note"] = (
            "All saved detections represent potential surface anomalies requiring engineering verification."
        )
        self.database.end_session(self.session_id, summary=summary)
        return summary
