"""YOLO-compatible pipeline surface defect detector with explicit placeholder fallback."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

logger = logging.getLogger(__name__)

DEFECT_CLASSES = ["crack", "corrosion", "scratch", "coating_damage"]


@dataclass
class DetectorConfig:
    model_path: str = "models/pipeline_yolo.pt"
    device: str = "auto"
    img_size: int = 640
    confidence_threshold: float = 0.55
    review_threshold: float = 0.30
    iou_threshold: float = 0.45
    allow_placeholder_fallback: bool = True


def compute_pipe_clock_location(
    bbox: Tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> Tuple[str, float]:
    """Map a 2D bounding box inside a pipe bore frame to a circumferential clock position.

    Returns `(clock_label, angle_deg)` where 0 deg = 12:00 (top crown),
    90 deg = 3:00 (right wall), 180 deg = 6:00 (bottom invert), 270 deg = 9:00 (left wall).
    """
    import math

    if frame_width <= 0 or frame_height <= 0:
        return "12:00", 0.0
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    dx = cx - (frame_width / 2.0)
    dy = (frame_height / 2.0) - cy  # +Y is upward toward 12:00 crown
    angle_deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
    total_half_hours = int(round(angle_deg / 15.0)) % 24
    hour = (total_half_hours // 2) or 12
    minute = 30 if (total_half_hours % 2 == 1) else 0
    return f"{hour}:{minute:02d}", round(angle_deg, 1)


@dataclass
class Detection:
    """Single candidate anomaly emitted by the vision model.

    All detections start as unverified potential anomalies requiring human
    engineering review before being treated as confirmed pipeline defects.
    """

    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    needs_review: bool
    verification_status: str = "potential_anomaly"
    is_placeholder_model: bool = False
    clock_position: str = "12:00"
    clock_angle_deg: float = 0.0
    mask_polygon: Optional[List[Tuple[int, int]]] = None


@dataclass
class DetectionBatch:
    detections: List[Detection] = field(default_factory=list)
    model_name: str = "uninitialized"
    is_placeholder: bool = False
    inference_ms: float = 0.0


class PipelineDefectDetector:
    """Wraps Ultralytics YOLO weights with a clearly identified fallback heuristic."""

    def __init__(self, config: Optional[DetectorConfig] = None) -> None:
        self.config = config or DetectorConfig()
        self._yolo_model = None
        self._is_placeholder = False
        self._model_label = "unloaded"
        self._load_model()

    @property
    def is_placeholder(self) -> bool:
        return self._is_placeholder

    @property
    def model_label(self) -> str:
        return self._model_label

    def _load_model(self) -> None:
        weights_exist = os.path.isfile(self.config.model_path)
        if weights_exist:
            try:
                from ultralytics import YOLO  # type: ignore

                self._yolo_model = YOLO(self.config.model_path)
                self._is_placeholder = False
                self._model_label = f"yolo:{os.path.basename(self.config.model_path)}"
                logger.info("Loaded trained YOLO weights from %s", self.config.model_path)
                return
            except Exception as exc:
                logger.warning("Failed to load YOLO weights (%s): %s", self.config.model_path, exc)

        if self.config.allow_placeholder_fallback:
            self._yolo_model = None
            self._is_placeholder = True
            self._model_label = "placeholder_cv_heuristic (supply trained YOLO .pt weights)"
            logger.warning(
                "Trained YOLO model not found at '%s'. Running clearly marked placeholder heuristic.",
                self.config.model_path,
            )
        else:
            raise FileNotFoundError(
                f"Trained YOLO weights missing at '{self.config.model_path}' and placeholder fallback disabled."
            )

    def set_thresholds(self, confidence_threshold: float, review_threshold: Optional[float] = None) -> None:
        self.config.confidence_threshold = max(0.05, min(0.99, float(confidence_threshold)))
        if review_threshold is not None:
            self.config.review_threshold = max(0.05, min(self.config.confidence_threshold, float(review_threshold)))

    def detect(self, frame: object) -> DetectionBatch:
        """Run inference on a processed frame and classify detections by review status."""
        import time

        t0 = time.perf_counter()
        if self._yolo_model is not None:
            detections = self._infer_yolo(frame)
        else:
            detections = self._infer_placeholder_heuristic(frame)

        h, w = self._frame_dimensions(frame)
        for det in detections:
            clk, ang = compute_pipe_clock_location(det.bbox, w, h)
            det.clock_position = clk
            det.clock_angle_deg = ang

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return DetectionBatch(
            detections=detections,
            model_name=self._model_label,
            is_placeholder=self._is_placeholder,
            inference_ms=round(elapsed_ms, 2),
        )

    @staticmethod
    def _frame_dimensions(frame: object) -> Tuple[int, int]:
        if hasattr(frame, "shape"):
            sh = getattr(frame, "shape")
            return int(sh[0]), int(sh[1])
        if isinstance(frame, list) and frame:
            return len(frame), len(frame[0])
        return 0, 0

    def _infer_yolo(self, frame: object) -> List[Detection]:
        min_conf = min(self.config.review_threshold, self.config.confidence_threshold)
        results = self._yolo_model.predict(
            source=frame,
            conf=min_conf,
            iou=self.config.iou_threshold,
            imgsz=self.config.img_size,
            device=None if self.config.device == "auto" else self.config.device,
            verbose=False,
        )
        detections: List[Detection] = []
        for res in results:
            names = getattr(res, "names", {}) or {}
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            for idx, box in enumerate(boxes):
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = str(names.get(cls_id, f"class_{cls_id}"))
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                needs_review = conf < self.config.confidence_threshold
                mask_poly = None
                if getattr(res, "masks", None) is not None and len(res.masks.xy) > idx:
                    mask_poly = [(int(pt[0]), int(pt[1])) for pt in res.masks.xy[idx]]

                detections.append(
                    Detection(
                        label=label,
                        confidence=round(conf, 4),
                        bbox=(x1, y1, x2, y2),
                        needs_review=needs_review,
                        verification_status="needs_review" if needs_review else "potential_anomaly",
                        is_placeholder_model=False,
                        mask_polygon=mask_poly,
                    )
                )
        return detections

    def _infer_placeholder_heuristic(self, frame: object) -> List[Detection]:
        """Deterministic edge/color anomaly heuristic used ONLY when .pt weights are absent."""
        min_conf = min(self.config.review_threshold, self.config.confidence_threshold)
        detections: List[Detection] = []

        if cv2 is not None and np is not None and isinstance(frame, np.ndarray) and frame.ndim == 3:
            h, w = frame.shape[:2]
            # 1. Corrosion-like orange/brown hue regions in HSV
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            lower_rust = np.array([4, 70, 45], dtype=np.uint8)
            upper_rust = np.array([22, 255, 220], dtype=np.uint8)
            rust_mask = cv2.inRange(hsv, lower_rust, upper_rust)
            contours, _ = cv2.findContours(rust_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < max(180.0, 0.0012 * h * w):
                    continue
                x, y, bw, bh = cv2.boundingRect(cnt)
                score = min(0.84, 0.34 + (area / (h * w)) * 8.5)
                if score >= min_conf:
                    needs_review = score < self.config.confidence_threshold
                    detections.append(
                        Detection(
                            label="corrosion",
                            confidence=round(score, 4),
                            bbox=(x, y, x + bw, y + bh),
                            needs_review=needs_review,
                            verification_status="needs_review" if needs_review else "potential_anomaly",
                            is_placeholder_model=True,
                        )
                    )

            # 2. High-contrast linear crack/scratch candidates via Canny + morphological close
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 95, 195)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            edge_contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in edge_contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                aspect = max(bw, bh) / max(1, min(bw, bh))
                area = cv2.contourArea(cnt)
                if max(bw, bh) >= 45 and aspect >= 3.0 and area >= 80:
                    score = min(0.78, 0.32 + min(0.45, aspect * 0.04))
                    if score >= min_conf:
                        needs_review = score < self.config.confidence_threshold
                        detections.append(
                            Detection(
                                label="crack",
                                confidence=round(score, 4),
                                bbox=(x, y, x + bw, y + bh),
                                needs_review=needs_review,
                                verification_status="needs_review" if needs_review else "potential_anomaly",
                                is_placeholder_model=True,
                            )
                        )
        elif isinstance(frame, list) and frame and isinstance(frame[0], list):
            # Lightweight pure-Python matrix fallback for unit tests without OpenCV/NumPy
            h = len(frame)
            w = len(frame[0])
            rust_pixels = 0
            min_x, min_y, max_x, max_y = w, h, 0, 0
            for r, row in enumerate(frame):
                for c, px in enumerate(row):
                    if isinstance(px, (list, tuple)) and len(px) >= 3:
                        b, g, red = px[0], px[1], px[2]
                        if red > 110 and red > b * 1.6 and g < red * 0.85:
                            rust_pixels += 1
                            min_x = min(min_x, c)
                            min_y = min(min_y, r)
                            max_x = max(max_x, c)
                            max_y = max(max_y, r)
            if rust_pixels >= 12:
                score = min(0.75, 0.35 + (rust_pixels / max(1, h * w)) * 2.0)
                if score >= min_conf:
                    needs_review = score < self.config.confidence_threshold
                    detections.append(
                        Detection(
                            label="corrosion",
                            confidence=round(score, 4),
                            bbox=(min_x, min_y, max_x + 1, max_y + 1),
                            needs_review=needs_review,
                            verification_status="needs_review" if needs_review else "potential_anomaly",
                            is_placeholder_model=True,
                        )
                    )

        return detections

    @staticmethod
    def draw_overlays(frame: object, batch: DetectionBatch) -> object:
        """Render bounding boxes, confidence scores, and review indicators onto a copy."""
        if cv2 is None or np is None or not isinstance(frame, np.ndarray):
            return frame

        canvas = frame.copy()
        for det in batch.detections:
            x1, y1, x2, y2 = det.bbox
            color = (0, 165, 255) if det.needs_review else (0, 68, 220)  # Amber vs Crimson (BGR)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            status_tag = "REVIEW" if det.needs_review else "ANOMALY"
            text = f"{det.label} {det.confidence:.0%} @ {det.clock_position} [{status_tag}]"
            cv2.putText(
                canvas,
                text,
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )
            if det.mask_polygon:
                pts = np.array(det.mask_polygon, dtype=np.int32)
                cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=1)
        return canvas

    def detect_thermal_anomalies(
        self,
        temp_matrix_c: object,
        ambient_temp_c: float,
        hotspot_delta_c: float = 8.5,
        is_synthetic: bool = False,
    ) -> DetectionBatch:
        """Detect localized thermal hotspots or coating conductivity anomalies from °C matrix."""
        import time

        t0 = time.perf_counter()
        detections: List[Detection] = []
        threshold_c = ambient_temp_c + hotspot_delta_c

        if np is not None and isinstance(temp_matrix_c, np.ndarray) and temp_matrix_c.ndim == 2:
            h, w = temp_matrix_c.shape
            mask = (temp_matrix_c >= threshold_c).astype(np.uint8) * 255
            if cv2 is not None:
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < max(120.0, 0.001 * h * w):
                        continue
                    x, y, bw, bh = cv2.boundingRect(cnt)
                    peak = float(np.max(temp_matrix_c[y : y + bh, x : x + bw]))
                    delta = peak - ambient_temp_c
                    conf = min(0.92, 0.42 + (delta / max(1.0, hotspot_delta_c)) * 0.22)
                    needs_review = conf < self.config.confidence_threshold
                    detections.append(
                        Detection(
                            label="thermal_hotspot",
                            confidence=round(conf, 4),
                            bbox=(x, y, x + bw, y + bh),
                            needs_review=needs_review,
                            verification_status="needs_review" if needs_review else "potential_anomaly",
                            is_placeholder_model=is_synthetic,
                        )
                    )
        elif isinstance(temp_matrix_c, list) and temp_matrix_c:
            h = len(temp_matrix_c)
            w = len(temp_matrix_c[0])
            hot_pts = [(r, c, val) for r, row in enumerate(temp_matrix_c) for c, val in enumerate(row) if val >= threshold_c]
            if len(hot_pts) >= 6:
                min_y = min(p[0] for p in hot_pts)
                max_y = max(p[0] for p in hot_pts)
                min_x = min(p[1] for p in hot_pts)
                max_x = max(p[1] for p in hot_pts)
                peak = max(p[2] for p in hot_pts)
                delta = peak - ambient_temp_c
                conf = min(0.92, 0.42 + (delta / max(1.0, hotspot_delta_c)) * 0.22)
                needs_review = conf < self.config.confidence_threshold
                detections.append(
                    Detection(
                        label="thermal_hotspot",
                        confidence=round(conf, 4),
                        bbox=(min_x, min_y, max_x + 1, max_y + 1),
                        needs_review=needs_review,
                        verification_status="needs_review" if needs_review else "potential_anomaly",
                        is_placeholder_model=is_synthetic,
                    )
                )

        h_t, w_t = self._frame_dimensions(temp_matrix_c)
        for det in detections:
            clk, ang = compute_pipe_clock_location(det.bbox, w_t, h_t)
            det.clock_position = clk
            det.clock_angle_deg = ang

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DetectionBatch(
            detections=detections,
            model_name="thermal_radiometric_threshold",
            is_placeholder=is_synthetic,
            inference_ms=round(elapsed_ms, 2),
        )

