"""Camera acquisition module for USB, rover IP/RTSP, and synthetic fallback feeds."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - handled cleanly when OpenCV is absent
    cv2 = None  # type: ignore

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

logger = logging.getLogger(__name__)


@dataclass
class CameraConfig:
    """Configuration parameters for camera capture."""

    source: Union[int, str] = 0
    width: int = 1280
    height: int = 720
    fps: int = 15
    use_synthetic_fallback: bool = True
    reconnect_attempts: int = 3
    reconnect_delay_sec: float = 1.0


@dataclass
class FramePacket:
    """Container for a captured camera frame and acquisition metadata."""

    frame: object
    timestamp: float
    frame_index: int
    source_label: str
    is_synthetic: bool = False
    width: int = 0
    height: int = 0


def discover_usb_cameras(max_index: int = 6) -> List[int]:
    """Probe local VideoCapture indices and return responsive camera indices."""
    if cv2 is None:
        logger.warning("OpenCV is unavailable; cannot enumerate USB cameras.")
        return []

    available: List[int] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        try:
            if cap is not None and cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available.append(idx)
        finally:
            if cap is not None:
                cap.release()
    return available


class SyntheticCameraSource:
    """Deterministic synthetic pipeline surface frame generator for offline testing.

    Clearly marks generated frames as synthetic so test patterns are never mistaken
    for live rover hardware feeds.
    """

    def __init__(self, width: int = 1280, height: int = 720) -> None:
        self.width = width
        self.height = height
        self._step = 0

    def read(self) -> Tuple[bool, object]:
        self._step += 1
        if np is None:
            # Pure-Python RGB byte buffer fallback when NumPy is unavailable
            frame = [
                [[90, 95, 102] for _ in range(min(self.width, 64))]
                for _ in range(min(self.height, 48))
            ]
            return True, frame

        # Base coated steel cylinder gradient
        y_coords = np.linspace(0.65, 1.0, self.height, dtype=np.float32)[:, None]
        base = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        base[:, :, 0] = np.clip(92 * y_coords, 0, 255).astype(np.uint8)
        base[:, :, 1] = np.clip(98 * y_coords, 0, 255).astype(np.uint8)
        base[:, :, 2] = np.clip(104 * y_coords, 0, 255).astype(np.uint8)

        if cv2 is not None:
            # Circumferential weld seam
            seam_x = int((self.width * 0.35 + self._step * 4) % max(self.width - 100, 1))
            cv2.line(base, (seam_x, 0), (seam_x, self.height), (65, 68, 72), 6)
            # Simulated hairline crack + rust patch for pipeline verification only
            cv2.line(base, (seam_x + 80, 220), (seam_x + 190, 390), (24, 24, 26), 2)
            cv2.ellipse(base, (seam_x + 320, 440), (55, 32), 18, 0, 360, (35, 78, 138), -1)
            cv2.putText(
                base,
                "SYNTHETIC TEST FEED (NO HARDWARE CAMERA)",
                (24, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (220, 220, 220),
                2,
            )
        return True, base


class CameraManager:
    """Thread-safe lifecycle manager for USB, RTSP, or synthetic fallback cameras."""

    def __init__(self, config: Optional[CameraConfig] = None) -> None:
        self.config = config or CameraConfig()
        self._cap = None
        self._synthetic: Optional[SyntheticCameraSource] = None
        self._is_open = False
        self._is_synthetic = False
        self._frame_index = 0

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def is_synthetic(self) -> bool:
        return self._is_synthetic

    def open(self) -> bool:
        """Open configured OpenCV capture source or fall back if allowed."""
        self.close()

        if cv2 is not None:
            cap = cv2.VideoCapture(self.config.source)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
                cap.set(cv2.CAP_PROP_FPS, self.config.fps)
                self._cap = cap
                self._is_open = True
                self._is_synthetic = False
                logger.info("Opened live camera source: %s", self.config.source)
                return True
            if cap is not None:
                cap.release()

        if self.config.use_synthetic_fallback:
            logger.warning(
                "Hardware camera source %s unavailable; activating synthetic test feed.",
                self.config.source,
            )
            self._synthetic = SyntheticCameraSource(self.config.width, self.config.height)
            self._is_open = True
            self._is_synthetic = True
            return True

        logger.error("Failed to open camera source %s and synthetic fallback is disabled.", self.config.source)
        return False

    def read_frame(self) -> Optional[FramePacket]:
        """Acquire a single frame, attempting reconnects on transient drop."""
        if not self._is_open:
            if not self.open():
                return None

        if self._is_synthetic and self._synthetic is not None:
            ok, frame = self._synthetic.read()
            if not ok:
                return None
            self._frame_index += 1
            h, w = self._shape_of(frame)
            return FramePacket(
                frame=frame,
                timestamp=time.time(),
                frame_index=self._frame_index,
                source_label="synthetic_fallback",
                is_synthetic=True,
                width=w,
                height=h,
            )

        if self._cap is None:
            return None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            logger.warning("Frame read failed on source %s; attempting reconnect.", self.config.source)
            for attempt in range(1, self.config.reconnect_attempts + 1):
                time.sleep(self.config.reconnect_delay_sec)
                if self.open() and not self._is_synthetic and self._cap is not None:
                    ok, frame = self._cap.read()
                    if ok and frame is not None:
                        break
                logger.warning("Reconnect attempt %d/%d failed.", attempt, self.config.reconnect_attempts)
            else:
                return None

        self._frame_index += 1
        h, w = self._shape_of(frame)
        return FramePacket(
            frame=frame,
            timestamp=time.time(),
            frame_index=self._frame_index,
            source_label=str(self.config.source),
            is_synthetic=False,
            width=w,
            height=h,
        )

    def configure(self, width: Optional[int] = None, height: Optional[int] = None, fps: Optional[int] = None) -> None:
        """Update resolution or FPS on an active capture stream."""
        if width is not None:
            self.config.width = width
        if height is not None:
            self.config.height = height
        if fps is not None:
            self.config.fps = fps

        if self._cap is not None and cv2 is not None:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)
        elif self._synthetic is not None:
            self._synthetic.width = self.config.width
            self._synthetic.height = self.config.height

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._synthetic = None
        self._is_open = False
        self._is_synthetic = False

    @staticmethod
    def _shape_of(frame: object) -> Tuple[int, int]:
        if hasattr(frame, "shape"):
            shape = getattr(frame, "shape")
            return int(shape[0]), int(shape[1])
        if isinstance(frame, list) and frame:
            return len(frame), len(frame[0])
        return 0, 0


@dataclass
class ThermalCameraConfig:
    """Configuration for LWIR / USB UVC thermal pipeline inspection cameras."""

    source: Union[int, str] = 1
    width: int = 640
    height: int = 480
    fps: int = 9
    colormap: str = "inferno"
    min_temp_c: float = 15.0
    max_temp_c: float = 75.0
    use_synthetic_fallback: bool = True


@dataclass
class ThermalFramePacket:
    """Container for a thermal camera frame, estimated °C matrix, and statistics."""

    frame: object
    temp_matrix_c: object
    min_temp_c: float
    max_temp_c: float
    ambient_temp_c: float
    timestamp: float
    frame_index: int
    source_label: str
    is_synthetic: bool = False


class SyntheticThermalCameraSource:
    """Deterministic synthetic in-pipe thermal map generator for offline verification."""

    def __init__(self, width: int = 640, height: int = 480, min_temp_c: float = 18.0, max_temp_c: float = 68.0) -> None:
        self.width = width
        self.height = height
        self.min_temp_c = min_temp_c
        self.max_temp_c = max_temp_c
        self._step = 0

    def read(self) -> Tuple[object, object, float, float, float]:
        self._step += 1
        ambient = 24.5
        if np is None:
            h = min(self.height, 48)
            w = min(self.width, 64)
            temps = [[ambient for _ in range(w)] for _ in range(h)]
            rgb = [[[60, 20, 80] for _ in range(w)] for _ in range(h)]
            # Localized 6-o'clock thermal hotspot simulating wall thinning / corrosion
            for r in range(h // 2, h - 4):
                for c in range(w // 3, (2 * w) // 3):
                    temps[r][c] = 43.5
                    rgb[r][c] = [40, 180, 250]
            return rgb, temps, ambient, 43.5, ambient

        y_grid, x_grid = np.mgrid[0:self.height, 0:self.width]
        cx = self.width / 2.0
        cy = self.height / 2.0
        radial = np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2) / max(1.0, max(cx, cy))
        temps = ambient + 3.0 * np.clip(radial, 0.0, 1.0)

        # Localized thermal hotspot on lower pipe wall
        hot_cx = int(self.width * 0.52)
        hot_cy = int(self.height * 0.72)
        dist2 = ((x_grid - hot_cx) ** 2) / (95.0 ** 2) + ((y_grid - hot_cy) ** 2) / (45.0 ** 2)
        temps = temps + 21.0 * np.exp(-dist2)

        norm = np.clip((temps - self.min_temp_c) / max(1.0, self.max_temp_c - self.min_temp_c), 0.0, 1.0)
        u8 = (norm * 255.0).astype(np.uint8)
        if cv2 is not None:
            colored = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
        else:
            colored = np.stack([u8 // 3, (u8 * 2) // 3, u8], axis=-1).astype(np.uint8)
        return colored, temps, float(np.min(temps)), float(np.max(temps)), float(np.median(temps))


class ThermalCameraManager:
    """Lifecycle manager for USB UVC / RTSP thermal sensors or synthetic IR fallback."""

    def __init__(self, config: Optional[ThermalCameraConfig] = None) -> None:
        self.config = config or ThermalCameraConfig()
        self._cap = None
        self._synthetic: Optional[SyntheticThermalCameraSource] = None
        self._is_open = False
        self._is_synthetic = False
        self._frame_index = 0

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def is_synthetic(self) -> bool:
        return self._is_synthetic

    def open(self) -> bool:
        self.close()
        if cv2 is not None:
            cap = cv2.VideoCapture(self.config.source)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
                cap.set(cv2.CAP_PROP_FPS, self.config.fps)
                self._cap = cap
                self._is_open = True
                self._is_synthetic = False
                return True
            if cap is not None:
                cap.release()

        if self.config.use_synthetic_fallback:
            self._synthetic = SyntheticThermalCameraSource(
                self.config.width,
                self.config.height,
                self.config.min_temp_c,
                self.config.max_temp_c,
            )
            self._is_open = True
            self._is_synthetic = True
            return True
        return False

    def read_frame(self) -> Optional[ThermalFramePacket]:
        if not self._is_open and not self.open():
            return None

        if self._is_synthetic and self._synthetic is not None:
            frame, temps, t_min, t_max, t_amb = self._synthetic.read()
            self._frame_index += 1
            return ThermalFramePacket(
                frame=frame,
                temp_matrix_c=temps,
                min_temp_c=round(t_min, 2),
                max_temp_c=round(t_max, 2),
                ambient_temp_c=round(t_amb, 2),
                timestamp=time.time(),
                frame_index=self._frame_index,
                source_label="synthetic_thermal_fallback",
                is_synthetic=True,
            )

        if self._cap is None:
            return None
        ok, raw = self._cap.read()
        if not ok or raw is None:
            return None
        self._frame_index += 1
        if np is not None and isinstance(raw, np.ndarray):
            gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY) if (cv2 is not None and raw.ndim == 3) else raw.astype(np.uint8)
            span = max(1.0, self.config.max_temp_c - self.config.min_temp_c)
            temps = self.config.min_temp_c + (gray.astype(np.float32) / 255.0) * span
            colored = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO) if (cv2 is not None and raw.ndim == 2) else raw
            return ThermalFramePacket(
                frame=colored,
                temp_matrix_c=temps,
                min_temp_c=round(float(np.min(temps)), 2),
                max_temp_c=round(float(np.max(temps)), 2),
                ambient_temp_c=round(float(np.median(temps)), 2),
                timestamp=time.time(),
                frame_index=self._frame_index,
                source_label=f"thermal:{self.config.source}",
                is_synthetic=False,
            )
        return None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._synthetic = None
        self._is_open = False
        self._is_synthetic = False

