import type { CandidateDetection, DefectCategory, ProcessingSettings, QualityMetrics } from './types';

export function computePipeClockLocation(
  bbox: [number, number, number, number],
  width: number,
  height: number,
): { clockPosition: string; clockAngleDeg: number } {
  if (width <= 0 || height <= 0) {
    return { clockPosition: '12:00', clockAngleDeg: 0 };
  }
  const cx = (bbox[0] + bbox[2]) / 2;
  const cy = (bbox[1] + bbox[3]) / 2;
  const dx = cx - width / 2;
  const dy = height / 2 - cy;
  const angleDeg = ((Math.atan2(dx, dy) * 180) / Math.PI + 360) % 360;
  const halfHours = Math.round(angleDeg / 15) % 24;
  const hour = Math.floor(halfHours / 2) || 12;
  const minute = halfHours % 2 === 1 ? '30' : '00';
  return {
    clockPosition: `${hour}:${minute}`,
    clockAngleDeg: Number(angleDeg.toFixed(1)),
  };
}

export function computeIoU(
  a: [number, number, number, number],
  b: [number, number, number, number],
): number {
  const ix1 = Math.max(a[0], b[0]);
  const iy1 = Math.max(a[1], b[1]);
  const ix2 = Math.min(a[2], b[2]);
  const iy2 = Math.min(a[3], b[3]);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter === 0) return 0;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

export function enhanceImageData(
  source: ImageData,
  settings: ProcessingSettings,
): ImageData {
  const { width, height, data } = source;
  const out = new Uint8ClampedArray(data);

  if (settings.enableEnhancement) {
    // 1. Brightness, linear contrast, and gamma lookup table
    const alpha = Math.max(0.2, Math.min(3.0, settings.contrastAlpha));
    const beta = Math.max(-100, Math.min(100, settings.brightnessDelta));
    const gamma = Math.max(0.2, Math.min(3.0, settings.gamma));
    const invGamma = 1.0 / gamma;

    const lut = new Uint8ClampedArray(256);
    for (let i = 0; i < 256; i++) {
      const linear = Math.max(0, Math.min(255, i * alpha + beta));
      const corrected = Math.abs(gamma - 1) > 0.001 ? Math.pow(linear / 255, invGamma) * 255 : linear;
      lut[i] = Math.max(0, Math.min(255, Math.round(corrected)));
    }

    for (let i = 0; i < out.length; i += 4) {
      out[i] = lut[out[i]];
      out[i + 1] = lut[out[i + 1]];
      out[i + 2] = lut[out[i + 2]];
    }

    // 2. Local contrast stretching (CLAHE-style luminance normalization)
    if (settings.localContrastBoost) {
      let minL = 255;
      let maxL = 0;
      for (let i = 0; i < out.length; i += 4) {
        const lum = 0.299 * out[i] + 0.587 * out[i + 1] + 0.114 * out[i + 2];
        if (lum < minL) minL = lum;
        if (lum > maxL) maxL = lum;
      }
      const span = Math.max(24, maxL - minL);
      const scale = 235 / span;
      for (let i = 0; i < out.length; i += 4) {
        out[i] = Math.max(0, Math.min(255, Math.round((out[i] - minL * 0.45) * Math.min(1.35, scale))));
        out[i + 1] = Math.max(0, Math.min(255, Math.round((out[i + 1] - minL * 0.45) * Math.min(1.35, scale))));
        out[i + 2] = Math.max(0, Math.min(255, Math.round((out[i + 2] - minL * 0.45) * Math.min(1.35, scale))));
      }
    }

    // 3. Fast separable 3x3 smoothing passes for noise reduction
    const passes = Math.max(0, Math.min(3, Math.round(settings.denoisePasses)));
    for (let p = 0; p < passes; p++) {
      const srcCopy = new Uint8ClampedArray(out);
      for (let y = 1; y < height - 1; y++) {
        for (let x = 1; x < width - 1; x++) {
          const idx = (y * width + x) * 4;
          for (let c = 0; c < 3; c++) {
            const sum =
              srcCopy[idx - width * 4 - 4 + c] +
              srcCopy[idx - width * 4 + c] * 2 +
              srcCopy[idx - width * 4 + 4 + c] +
              srcCopy[idx - 4 + c] * 2 +
              srcCopy[idx + c] * 4 +
              srcCopy[idx + 4 + c] * 2 +
              srcCopy[idx + width * 4 - 4 + c] +
              srcCopy[idx + width * 4 + c] * 2 +
              srcCopy[idx + width * 4 + 4 + c];
            out[idx + c] = Math.round(sum / 16);
          }
        }
      }
    }
  }

  return new ImageData(out, width, height);
}

export function assessImageQuality(
  img: ImageData,
  settings: ProcessingSettings,
): QualityMetrics {
  const { width, height, data } = img;
  const totalPixels = width * height;
  const gray = new Float32Array(totalPixels);

  let sum = 0;
  let clipped = 0;
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
    gray[p] = lum;
    sum += lum;
    if (lum <= 5 || lum >= 250) clipped++;
  }

  const meanBrightness = sum / totalPixels;
  let sqDiff = 0;
  for (let p = 0; p < totalPixels; p++) {
    const d = gray[p] - meanBrightness;
    sqDiff += d * d;
  }
  const contrastStd = Math.sqrt(sqDiff / totalPixels);
  const clippedRatio = clipped / totalPixels;

  // Laplacian variance on subsampled interior pixels
  let lapSum = 0;
  let lapSq = 0;
  let lapCount = 0;
  for (let y = 1; y < height - 1; y += 2) {
    for (let x = 1; x < width - 1; x += 2) {
      const c = y * width + x;
      const lap = -4 * gray[c] + gray[c - width] + gray[c + width] + gray[c - 1] + gray[c + 1];
      lapSum += lap;
      lapSq += lap * lap;
      lapCount++;
    }
  }
  const lapMean = lapCount > 0 ? lapSum / lapCount : 0;
  const sharpnessLaplacian = lapCount > 0 ? Math.max(0, lapSq / lapCount - lapMean * lapMean) : 0;

  const issues: string[] = [];
  if (sharpnessLaplacian < settings.minSharpness) {
    issues.push(`Low sharpness (Laplacian ${sharpnessLaplacian.toFixed(1)} < ${settings.minSharpness})`);
  }
  if (meanBrightness < settings.minBrightness) {
    issues.push(`Underexposed (${meanBrightness.toFixed(1)} < ${settings.minBrightness})`);
  } else if (meanBrightness > settings.maxBrightness) {
    issues.push(`Overexposed glare (${meanBrightness.toFixed(1)} > ${settings.maxBrightness})`);
  }
  if (contrastStd < settings.minContrastStd) {
    issues.push(`Low contrast (${contrastStd.toFixed(1)} < ${settings.minContrastStd})`);
  }

  return {
    sharpnessLaplacian: Number(sharpnessLaplacian.toFixed(1)),
    meanBrightness: Number(meanBrightness.toFixed(1)),
    contrastStd: Number(contrastStd.toFixed(1)),
    clippedRatio: Number(clippedRatio.toFixed(3)),
    passed: issues.length === 0,
    issues,
  };
}

/**
 * Browser-side placeholder computer vision detector.
 * Runs tile-grid spectral/gradient analysis on real Canvas ImageData to flag
 * corrosion (iron-oxide hue clusters), cracks (sharp dark linear gradients),
 * and coating damage (high local edge-variance transitions) when trained YOLO
 * weights are not running on a local Python GPU/CPU node.
 */
export function runPlaceholderSurfaceDetector(
  img: ImageData,
  confidenceThreshold: number,
  reviewThreshold: number,
): CandidateDetection[] {
  const { width, height, data } = img;
  const cols = 16;
  const rows = 9;
  const tileW = Math.floor(width / cols);
  const tileH = Math.floor(height / rows);
  const minConf = Math.min(confidenceThreshold, reviewThreshold);

  interface TileStats {
    gx: number;
    gy: number;
    rustScore: number;
    crackScore: number;
    delamScore: number;
  }

  const grid: TileStats[][] = Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => ({ gx: 0, gy: 0, rustScore: 0, crackScore: 0, delamScore: 0 })),
  );

  for (let ty = 0; ty < rows; ty++) {
    for (let tx = 0; tx < cols; tx++) {
      const startX = tx * tileW;
      const startY = ty * tileH;
      let rustPx = 0;
      let darkSharpPx = 0;
      let highGradPx = 0;
      let sampleCount = 0;

      for (let y = startY + 1; y < Math.min(height - 1, startY + tileH - 1); y += 2) {
        for (let x = startX + 1; x < Math.min(width - 1, startX + tileW - 1); x += 2) {
          const idx = (y * width + x) * 4;
          const r = data[idx];
          const g = data[idx + 1];
          const b = data[idx + 2];
          const lum = 0.299 * r + 0.587 * g + 0.114 * b;

          // Iron-oxide orange/brown signature
          if (r > 95 && r > b * 1.65 && g >= 35 && g <= r * 0.82 && r - b > 42) {
            rustPx++;
          }

          // Directional luminance gradient for cracks & coating edges
          const idxRight = idx + 4;
          const idxDown = idx + width * 4;
          const lumR = 0.299 * data[idxRight] + 0.587 * data[idxRight + 1] + 0.114 * data[idxRight + 2];
          const lumD = 0.299 * data[idxDown] + 0.587 * data[idxDown + 1] + 0.114 * data[idxDown + 2];
          const grad = Math.abs(lum - lumR) + Math.abs(lum - lumD);

          if (grad > 44) {
            highGradPx++;
            if (lum < 82) darkSharpPx++;
          }
          sampleCount++;
        }
      }

      if (sampleCount > 0) {
        grid[ty][tx] = {
          gx: tx,
          gy: ty,
          rustScore: rustPx / sampleCount,
          crackScore: darkSharpPx / sampleCount,
          delamScore: highGradPx / sampleCount,
        };
      }
    }
  }

  // Flood-fill connected anomalous tiles per defect category
  const candidates: CandidateDetection[] = [];

  const extractRegions = (
    label: DefectCategory,
    scoreFn: (t: TileStats) => number,
    tileThreshold: number,
    minTiles: number,
    scaleFactor: number,
  ) => {
    const visited = Array.from({ length: rows }, () => Array<boolean>(cols).fill(false));
    for (let ty = 0; ty < rows; ty++) {
      for (let tx = 0; tx < cols; tx++) {
        if (visited[ty][tx] || scoreFn(grid[ty][tx]) < tileThreshold) continue;
        const queue: [number, number][] = [[tx, ty]];
        visited[ty][tx] = true;
        let minTx = tx;
        let maxTx = tx;
        let minTy = ty;
        let maxTy = ty;
        let peak = 0;
        let count = 0;

        while (queue.length > 0) {
          const [cx, cy] = queue.shift()!;
          const val = scoreFn(grid[cy][cx]);
          peak = Math.max(peak, val);
          count++;
          minTx = Math.min(minTx, cx);
          maxTx = Math.max(maxTx, cx);
          minTy = Math.min(minTy, cy);
          maxTy = Math.max(maxTy, cy);

          for (const [dx, dy] of [
            [1, 0],
            [-1, 0],
            [0, 1],
            [0, -1],
          ]) {
            const nx = cx + dx;
            const ny = cy + dy;
            if (nx >= 0 && nx < cols && ny >= 0 && ny < rows && !visited[ny][nx] && scoreFn(grid[ny][nx]) >= tileThreshold * 0.75) {
              visited[ny][nx] = true;
              queue.push([nx, ny]);
            }
          }
        }

        if (count >= minTiles) {
          const conf = Math.min(0.89, Math.max(0.28, 0.30 + peak * scaleFactor + Math.min(0.16, count * 0.015)));
          if (conf >= minConf) {
            const bbox: [number, number, number, number] = [
              Math.max(4, minTx * tileW),
              Math.max(4, minTy * tileH),
              Math.min(width - 4, (maxTx + 1) * tileW),
              Math.min(height - 4, (maxTy + 1) * tileH),
            ];
            const loc = computePipeClockLocation(bbox, width, height);
            candidates.push({
              label,
              confidence: Number(conf.toFixed(3)),
              bbox,
              needsReview: conf < confidenceThreshold,
              isPlaceholderModel: true,
              clockPosition: loc.clockPosition,
              clockAngleDeg: loc.clockAngleDeg,
            });
          }
        }
      }
    }
  };

  extractRegions('corrosion', (t) => t.rustScore, 0.14, 2, 1.35);
  extractRegions('crack', (t) => t.crackScore, 0.09, 2, 2.1);
  extractRegions('coating_damage', (t) => (t.rustScore < 0.1 ? t.delamScore : 0), 0.24, 3, 1.1);

  // Deduplicate overlapping boxes across classes, keeping top confidence
  candidates.sort((a, b) => b.confidence - a.confidence);
  const filtered: CandidateDetection[] = [];
  for (const cand of candidates) {
    if (!filtered.some((kept) => computeIoU(kept.bbox, cand.bbox) > 0.55)) {
      filtered.push(cand);
    }
  }
  return filtered.slice(0, 6);
}

export function analyzeThermalImageData(
  thermalImg: ImageData,
  minScaleC: number,
  maxScaleC: number,
  hotspotDeltaC: number,
  confidenceThreshold: number,
  reviewThreshold: number,
): {
  telemetry: { minTempC: number; maxTempC: number; ambientTempC: number; deltaTempC: number };
  detections: CandidateDetection[];
} {
  const { width, height, data } = thermalImg;
  const cols = 16;
  const rows = 9;
  const tileW = Math.floor(width / cols);
  const tileH = Math.floor(height / rows);
  const span = Math.max(1, maxScaleC - minScaleC);

  // Estimate per-pixel temperature from thermal luminance + warm-channel weighting
  const sampleTemps: number[] = [];
  const tileAvg = Array.from({ length: rows }, () => new Float32Array(cols));
  const tilePeak = Array.from({ length: rows }, () => new Float32Array(cols));

  let globalMin = Infinity;
  let globalMax = -Infinity;

  for (let ty = 0; ty < rows; ty++) {
    for (let tx = 0; tx < cols; tx++) {
      let sum = 0;
      let peak = -Infinity;
      let count = 0;
      const sx = tx * tileW;
      const sy = ty * tileH;
      for (let y = sy; y < Math.min(height, sy + tileH); y += 2) {
        for (let x = sx; x < Math.min(width, sx + tileW); x += 2) {
          const i = (y * width + x) * 4;
          const r = data[i];
          const g = data[i + 1];
          const b = data[i + 2];
          // Ironbow/Inferno thermal radiance proxy: bright yellow/white/orange => highest temp
          const intensity = Math.min(1, (0.52 * r + 0.36 * g + 0.12 * b) / 255);
          const tempC = minScaleC + intensity * span;
          sum += tempC;
          if (tempC > peak) peak = tempC;
          if (tempC < globalMin) globalMin = tempC;
          if (tempC > globalMax) globalMax = tempC;
          sampleTemps.push(tempC);
          count++;
        }
      }
      tileAvg[ty][tx] = count > 0 ? sum / count : minScaleC;
      tilePeak[ty][tx] = peak > -Infinity ? peak : minScaleC;
    }
  }

  sampleTemps.sort((a, b) => a - b);
  const ambientTempC = sampleTemps.length > 0 ? sampleTemps[Math.floor(sampleTemps.length * 0.5)] : minScaleC;
  const minTempC = globalMin < Infinity ? globalMin : minScaleC;
  const maxTempC = globalMax > -Infinity ? globalMax : minScaleC;
  const deltaTempC = Math.max(0, maxTempC - ambientTempC);

  const thresholdC = ambientTempC + hotspotDeltaC;
  const minConf = Math.min(confidenceThreshold, reviewThreshold);
  const visited = Array.from({ length: rows }, () => Array<boolean>(cols).fill(false));
  const detections: CandidateDetection[] = [];

  for (let ty = 0; ty < rows; ty++) {
    for (let tx = 0; tx < cols; tx++) {
      if (visited[ty][tx] || tilePeak[ty][tx] < thresholdC) continue;
      const queue: [number, number][] = [[tx, ty]];
      visited[ty][tx] = true;
      let minTx = tx;
      let maxTx = tx;
      let minTy = ty;
      let maxTy = ty;
      let regionPeak = tilePeak[ty][tx];
      let tiles = 0;

      while (queue.length > 0) {
        const [cx, cy] = queue.shift()!;
        tiles++;
        regionPeak = Math.max(regionPeak, tilePeak[cy][cx]);
        minTx = Math.min(minTx, cx);
        maxTx = Math.max(maxTx, cx);
        minTy = Math.min(minTy, cy);
        maxTy = Math.max(maxTy, cy);

        for (const [dx, dy] of [
          [1, 0],
          [-1, 0],
          [0, 1],
          [0, -1],
        ]) {
          const nx = cx + dx;
          const ny = cy + dy;
          if (nx >= 0 && nx < cols && ny >= 0 && ny < rows && !visited[ny][nx] && tilePeak[ny][nx] >= thresholdC - 1.5) {
            visited[ny][nx] = true;
            queue.push([nx, ny]);
          }
        }
      }

      if (tiles >= 2) {
        const excess = regionPeak - ambientTempC;
        const conf = Math.min(0.94, Math.max(0.32, 0.38 + (excess / Math.max(2, hotspotDeltaC)) * 0.25));
        if (conf >= minConf) {
          const bbox: [number, number, number, number] = [
            Math.max(4, minTx * tileW),
            Math.max(4, minTy * tileH),
            Math.min(width - 4, (maxTx + 1) * tileW),
            Math.min(height - 4, (maxTy + 1) * tileH),
          ];
          const loc = computePipeClockLocation(bbox, width, height);
          detections.push({
            label: 'thermal_hotspot',
            confidence: Number(conf.toFixed(3)),
            bbox,
            needsReview: conf < confidenceThreshold,
            isPlaceholderModel: true,
            modality: 'thermal',
            peakTempC: Number(regionPeak.toFixed(1)),
            clockPosition: loc.clockPosition,
            clockAngleDeg: loc.clockAngleDeg,
          });
        }
      }
    }
  }

  return {
    telemetry: {
      minTempC: Number(minTempC.toFixed(1)),
      maxTempC: Number(maxTempC.toFixed(1)),
      ambientTempC: Number(ambientTempC.toFixed(1)),
      deltaTempC: Number(deltaTempC.toFixed(1)),
    },
    detections: detections.slice(0, 4),
  };
}

export function blendRgbAndThermal(
  rgb: ImageData,
  thermal: ImageData,
  thermalAlpha: number,
): ImageData {
  const alpha = Math.max(0, Math.min(1, thermalAlpha));
  const inv = 1 - alpha;
  const out = new Uint8ClampedArray(rgb.data.length);
  for (let i = 0; i < out.length; i += 4) {
    out[i] = Math.round(rgb.data[i] * inv + thermal.data[i] * alpha);
    out[i + 1] = Math.round(rgb.data[i + 1] * inv + thermal.data[i + 1] * alpha);
    out[i + 2] = Math.round(rgb.data[i + 2] * inv + thermal.data[i + 2] * alpha);
    out[i + 3] = 255;
  }
  return new ImageData(out, rgb.width, rgb.height);
}

