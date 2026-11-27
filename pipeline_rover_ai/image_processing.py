"""Image enhancement and pre-inference quality assessment for pipeline inspection."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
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


@dataclass
class ProcessingConfig:
    enable_enhancement: bool = True
    brightness_delta: int = 0
    contrast_alpha: float = 1.1
    gamma: float = 1.0
    enable_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_grid_size: int = 8
    denoise_strength: int = 3
    min_sharpness_laplacian: float = 35.0
    min_brightness: float = 28.0
    max_brightness: float = 230.0
    min_contrast_std: float = 14.0
    max_clipped_ratio: float = 0.25


@dataclass
class ImageQualityMetrics:
    sharpness_laplacian: float
    mean_brightness: float
    contrast_std: float
    clipped_ratio: float
    passed: bool
    issues: List[str]


class ImageProcessor:
    """Applies lighting normalization, denoising, and quality gating prior to inference."""

    def __init__(self, config: Optional[ProcessingConfig] = None) -> None:
        self.config = config or ProcessingConfig()

    def assess_quality(self, frame: object) -> ImageQualityMetrics:
        """Measure sharpness, exposure, contrast, and highlight/shadow clipping."""
        if np is not None and isinstance(frame, np.ndarray):
            return self._assess_numpy(frame)
        return self._assess_python_matrix(frame)

    def enhance(self, frame: object) -> object:
        """Enhance frame visibility under low-light, glare, or noisy field conditions."""
        if not self.config.enable_enhancement:
            return frame

        if np is not None and isinstance(frame, np.ndarray):
            return self._enhance_numpy(frame)
        return self._enhance_python_matrix(frame)

    def process_and_validate(self, frame: object) -> Tuple[object, ImageQualityMetrics]:
        """Enhance frame and evaluate resulting quality metrics."""
        enhanced = self.enhance(frame)
        metrics = self.assess_quality(enhanced)
        return enhanced, metrics

    def _assess_numpy(self, frame: "np.ndarray") -> ImageQualityMetrics:
        if frame.ndim == 3 and frame.shape[2] >= 3:
            if cv2 is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                gray = (0.114 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.299 * frame[:, :, 2]).astype(np.uint8)
        else:
            gray = frame.astype(np.uint8)

        mean_brightness = float(np.mean(gray))
        contrast_std = float(np.std(gray))
        clipped_ratio = float(np.mean((gray <= 5) | (gray >= 250)))

        if cv2 is not None:
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        else:
            # Finite-difference Laplacian approximation
            lap = (
                -4.0 * gray[1:-1, 1:-1].astype(np.float64)
                + gray[:-2, 1:-1]
                + gray[2:, 1:-1]
                + gray[1:-1, :-2]
                + gray[1:-1, 2:]
            )
            sharpness = float(np.var(lap)) if lap.size > 0 else 0.0

        return self._evaluate_metrics(sharpness, mean_brightness, contrast_std, clipped_ratio)

    def _enhance_numpy(self, frame: "np.ndarray") -> "np.ndarray":
        out = frame.copy()

        # 1. Brightness and linear contrast adjustment
        alpha = max(0.2, min(3.0, float(self.config.contrast_alpha)))
        beta = max(-100, min(100, int(self.config.brightness_delta)))
        if cv2 is not None:
            out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
        else:
            out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # 2. Gamma correction for dark crawlspaces or harsh specular reflections
        gamma = max(0.2, min(3.0, float(self.config.gamma)))
        if abs(gamma - 1.0) > 1e-3:
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
            out = table[out]

        # 3. CLAHE in LAB color space to recover weld & crack contrast without color shift
        if self.config.enable_clahe and cv2 is not None and out.ndim == 3:
            lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
            grid = max(2, int(self.config.clahe_grid_size))
            clahe = cv2.createCLAHE(
                clipLimit=max(0.5, float(self.config.clahe_clip_limit)),
                tileGridSize=(grid, grid),
            )
            l_eq = clahe.apply(l_chan)
            out = cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

        # 4. Edge-preserving denoising
        strength = int(self.config.denoise_strength)
        if strength > 0 and cv2 is not None:
            d = 5 if strength <= 5 else 7
            sigma = 15 + strength * 6
            out = cv2.bilateralFilter(out, d=d, sigmaColor=sigma, sigmaSpace=sigma)

        return out

    def _assess_python_matrix(self, frame: object) -> ImageQualityMetrics:
        """Pure-Python 2D/3D list image quality fallback for environments without NumPy."""
        if not isinstance(frame, list) or not frame:
            return ImageQualityMetrics(0.0, 0.0, 0.0, 1.0, False, ["Empty or invalid frame"])

        gray: List[List[float]] = []
        vals: List[float] = []
        clipped = 0
        for row in frame:
            g_row: List[float] = []
            for px in row:
                if isinstance(px, (list, tuple)) and len(px) >= 3:
                    lum = 0.114 * px[0] + 0.587 * px[1] + 0.299 * px[2]
                else:
                    lum = float(px)
                g_row.append(lum)
                vals.append(lum)
                if lum <= 5 or lum >= 250:
                    clipped += 1
            gray.append(g_row)

        n = len(vals)
        mean_b = sum(vals) / n
        var_b = sum((v - mean_b) ** 2 for v in vals) / n
        std_b = math.sqrt(var_b)
        clipped_ratio = clipped / n

        lap_vals: List[float] = []
        h = len(gray)
        w = len(gray[0]) if h else 0
        for r in range(1, h - 1):
            for c in range(1, w - 1):
                lap = (
                    -4.0 * gray[r][c]
                    + gray[r - 1][c]
                    + gray[r + 1][c]
                    + gray[r][c - 1]
                    + gray[r][c + 1]
                )
                lap_vals.append(lap)
        if lap_vals:
            lap_mean = sum(lap_vals) / len(lap_vals)
            sharpness = sum((v - lap_mean) ** 2 for v in lap_vals) / len(lap_vals)
        else:
            sharpness = 0.0

        return self._evaluate_metrics(sharpness, mean_b, std_b, clipped_ratio)

    def _enhance_python_matrix(self, frame: object) -> object:
        if not isinstance(frame, list):
            return frame
        alpha = max(0.2, min(3.0, float(self.config.contrast_alpha)))
        beta = max(-100, min(100, int(self.config.brightness_delta)))
        gamma = max(0.2, min(3.0, float(self.config.gamma)))
        inv_gamma = 1.0 / gamma

        enhanced = []
        for row in frame:
            new_row = []
            for px in row:
                if isinstance(px, (list, tuple)):
                    new_px = []
                    for ch in px:
                        v = max(0.0, min(255.0, ch * alpha + beta))
                        if abs(gamma - 1.0) > 1e-3:
                            v = ((v / 255.0) ** inv_gamma) * 255.0
                        new_px.append(int(round(max(0.0, min(255.0, v)))))
                    new_row.append(new_px)
                else:
                    v = max(0.0, min(255.0, float(px) * alpha + beta))
                    new_row.append(int(round(v)))
            enhanced.append(new_row)
        return enhanced

    def _evaluate_metrics(
        self,
        sharpness: float,
        mean_brightness: float,
        contrast_std: float,
        clipped_ratio: float,
    ) -> ImageQualityMetrics:
        issues: List[str] = []
        if sharpness < self.config.min_sharpness_laplacian:
            issues.append(
                f"Motion blur or out-of-focus frame (Laplacian={sharpness:.1f} < {self.config.min_sharpness_laplacian:.1f})"
            )
        if mean_brightness < self.config.min_brightness:
            issues.append(f"Underexposed frame (mean={mean_brightness:.1f} < {self.config.min_brightness:.1f})")
        elif mean_brightness > self.config.max_brightness:
            issues.append(f"Overexposed glare (mean={mean_brightness:.1f} > {self.config.max_brightness:.1f})")
        if contrast_std < self.config.min_contrast_std:
            issues.append(f"Low surface contrast (std={contrast_std:.1f} < {self.config.min_contrast_std:.1f})")
        if clipped_ratio > self.config.max_clipped_ratio:
            issues.append(f"Excessive clipping ({clipped_ratio * 100:.1f}% > {self.config.max_clipped_ratio * 100:.1f}%)")

        return ImageQualityMetrics(
            sharpness_laplacian=round(sharpness, 2),
            mean_brightness=round(mean_brightness, 2),
            contrast_std=round(contrast_std, 2),
            clipped_ratio=round(clipped_ratio, 4),
            passed=len(issues) == 0,
            issues=issues,
        )
