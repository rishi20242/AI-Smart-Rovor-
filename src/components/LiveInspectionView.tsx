import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  Compass,
  Flame,
  MapPin,
  Pause,
  Play,
  ScanLine,
  SlidersHorizontal,
  Upload,
} from 'lucide-react';
import {
  analyzeThermalImageData,
  assessImageQuality,
  blendRgbAndThermal,
  computeIoU,
  enhanceImageData,
  runPlaceholderSurfaceDetector,
} from '../cvEngine';
import {
  REFERENCE_FRAMES,
  type CandidateDetection,
  type InspectionSession,
  type ProcessingSettings,
  type QualityMetrics,
  type RoverTelemetry,
  type SensorModality,
  type ThermalTelemetry,
} from '../types';

interface LiveInspectionViewProps {
  session: InspectionSession | null;
  roverTelemetry: RoverTelemetry;
  onSyncSession: () => Promise<void>;
  onFinalizeSession: () => Promise<void>;
  onRefreshTelemetry: () => Promise<void>;
}

interface RecentAlert {
  label: string;
  bbox: [number, number, number, number];
  timestampMs: number;
  positionM: number;
}

const DEFAULT_SETTINGS: ProcessingSettings = {
  enableEnhancement: true,
  brightnessDelta: 0,
  contrastAlpha: 1.08,
  gamma: 1.0,
  localContrastBoost: true,
  denoisePasses: 0,
  minSharpness: 28,
  minBrightness: 16,
  maxBrightness: 235,
  minContrastStd: 14,
};

export function LiveInspectionView({
  session,
  roverTelemetry,
  onSyncSession,
  onFinalizeSession,
  onRefreshTelemetry,
}: LiveInspectionViewProps) {
  const [sourceMode, setSourceMode] = useState<'reference' | 'webcam' | 'upload'>('reference');
  const [sensorModality, setSensorModality] = useState<SensorModality>('fusion');
  const [selectedRefId, setSelectedRefId] = useState<string>(REFERENCE_FRAMES[0].id);
  const [uploadedUrl, setUploadedUrl] = useState<string | null>(null);
  const [uploadedThermalUrl, setUploadedThermalUrl] = useState<string | null>(null);

  const [videoDevices, setVideoDevices] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [selectedThermalDeviceId, setSelectedThermalDeviceId] = useState<string>('');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [webcamActive, setWebcamActive] = useState(false);

  const [settings, setSettings] = useState<ProcessingSettings>(DEFAULT_SETTINGS);
  const [confThreshold, setConfThreshold] = useState(0.55);
  const [reviewThreshold, setReviewThreshold] = useState(0.32);
  const [thermalAlpha, setThermalAlpha] = useState(0.45);
  const [hotspotDeltaC, setHotspotDeltaC] = useState(11.0);
  const [autoMonitor, setAutoMonitor] = useState(false);

  const [quality, setQuality] = useState<QualityMetrics | null>(null);
  const [thermalTelemetry, setThermalTelemetry] = useState<ThermalTelemetry | null>(null);
  const [detections, setDetections] = useState<CandidateDetection[]>([]);
  const [lastLogNotice, setLastLogNotice] = useState<string>('Ready to inspect frames.');
  const [gpsStatus, setGpsStatus] = useState<string | null>(null);
  const [isEvaluating, setIsEvaluating] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rawCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const thermalCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const thermalVideoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const thermalStreamRef = useRef<MediaStream | null>(null);
  const frameCounterRef = useRef<number>(0);
  const recentAlertsRef = useRef<RecentAlert[]>([]);
  const progressRef = useRef({
    processed: 0,
    rejected: 0,
    suppressed: 0,
  });

  useEffect(() => {
    if (session) {
      progressRef.current = {
        processed: session.frames_processed || 0,
        rejected: session.frames_rejected_quality || 0,
        suppressed: session.duplicates_suppressed || 0,
      };
    }
  }, [session?.id]);

  const stopWebcam = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (thermalStreamRef.current) {
      thermalStreamRef.current.getTracks().forEach((t) => t.stop());
      thermalStreamRef.current = null;
    }
    setWebcamActive(false);
  }, []);

  const startWebcam = useCallback(
    async (rgbId?: string, thermalId?: string) => {
      setCameraError(null);
      stopWebcam();
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError('Browser camera access is unavailable in this environment. Use In-Pipe Reference Frames or Upload.');
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: rgbId ? { deviceId: { exact: rgbId } } : { width: 1280, height: 720 },
          audio: false,
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }

        if (thermalId && thermalId !== rgbId) {
          try {
            const tStream = await navigator.mediaDevices.getUserMedia({
              video: { deviceId: { exact: thermalId } },
              audio: false,
            });
            thermalStreamRef.current = tStream;
            if (thermalVideoRef.current) {
              thermalVideoRef.current.srcObject = tStream;
              await thermalVideoRef.current.play();
            }
          } catch {
            // Optional secondary UVC thermal camera unavailable; fallback handled gracefully
          }
        }

        setWebcamActive(true);
        const devices = await navigator.mediaDevices.enumerateDevices();
        setVideoDevices(devices.filter((d) => d.kind === 'videoinput'));
      } catch (err) {
        setCameraError(
          `Could not open USB/webcam (${(err as Error).message}). Use In-Pipe Reference Frames or Upload Image.`,
        );
      }
    },
    [stopWebcam],
  );

  useEffect(() => {
    if (sourceMode === 'webcam') {
      void startWebcam(selectedDeviceId || undefined, selectedThermalDeviceId || undefined);
    } else {
      stopWebcam();
    }
    return () => {
      stopWebcam();
    };
  }, [sourceMode, selectedDeviceId, selectedThermalDeviceId, startWebcam, stopWebcam]);

  const loadImageElement = (url: string) =>
    new Promise<HTMLImageElement | null>((resolve) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => resolve(img);
      img.onerror = () => resolve(null);
      img.src = url;
    });

  const drawSourcesToCanvases = useCallback(async (): Promise<{ hasRgb: boolean; hasThermal: boolean }> => {
    const canvas = canvasRef.current;
    const rawCanvas = rawCanvasRef.current;
    const tCanvas = thermalCanvasRef.current;
    if (!canvas || !rawCanvas || !tCanvas) return { hasRgb: false, hasThermal: false };

    const rawCtx = rawCanvas.getContext('2d', { willReadFrequently: true });
    const tCtx = tCanvas.getContext('2d', { willReadFrequently: true });
    if (!rawCtx || !tCtx) return { hasRgb: false, hasThermal: false };

    const targetW = 768;
    const targetH = 432;
    canvas.width = targetW;
    canvas.height = targetH;
    rawCanvas.width = targetW;
    rawCanvas.height = targetH;
    tCanvas.width = targetW;
    tCanvas.height = targetH;

    if (sourceMode === 'webcam') {
      const video = videoRef.current;
      const hasRgb = Boolean(video && video.readyState >= 2);
      if (hasRgb && video) {
        rawCtx.drawImage(video, 0, 0, targetW, targetH);
      }
      const tVideo = thermalVideoRef.current;
      let hasThermal = false;
      if (tVideo && tVideo.readyState >= 2) {
        tCtx.drawImage(tVideo, 0, 0, targetW, targetH);
        hasThermal = true;
      } else if (hasRgb && video) {
        // Derive synthetic pseudo-thermal map from live optical luminance only as visual fallback when no UVC thermal camera is connected
        tCtx.drawImage(video, 0, 0, targetW, targetH);
        const srcData = tCtx.getImageData(0, 0, targetW, targetH);
        const d = srcData.data;
        for (let i = 0; i < d.length; i += 4) {
          const lum = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
          d[i] = Math.min(255, Math.round(lum * 1.25));
          d[i + 1] = Math.max(0, Math.round((lum - 95) * 1.5));
          d[i + 2] = Math.max(20, Math.round(140 - Math.abs(lum - 90)));
        }
        tCtx.putImageData(srcData, 0, 0);
        hasThermal = true;
      }
      return { hasRgb, hasThermal };
    }

    const activeRef = REFERENCE_FRAMES.find((f) => f.id === selectedRefId) || REFERENCE_FRAMES[0];
    const rgbUrl = sourceMode === 'upload' ? uploadedUrl : activeRef.imageUrl;
    const thermalUrl = sourceMode === 'upload' ? (uploadedThermalUrl || uploadedUrl) : activeRef.thermalImageUrl;

    const [rgbEl, thermalEl] = await Promise.all([
      rgbUrl ? loadImageElement(rgbUrl) : Promise.resolve(null),
      thermalUrl ? loadImageElement(thermalUrl) : Promise.resolve(null),
    ]);

    if (rgbEl) rawCtx.drawImage(rgbEl, 0, 0, targetW, targetH);
    if (thermalEl) tCtx.drawImage(thermalEl, 0, 0, targetW, targetH);

    return { hasRgb: Boolean(rgbEl), hasThermal: Boolean(thermalEl) };
  }, [sourceMode, selectedRefId, uploadedUrl, uploadedThermalUrl]);

  const runInspectionCycle = useCallback(
    async (persistToDatabase: boolean) => {
      if (!canvasRef.current || !rawCanvasRef.current || !thermalCanvasRef.current) return;
      setIsEvaluating(true);
      try {
        const { hasRgb, hasThermal } = await drawSourcesToCanvases();
        if (!hasRgb && !hasThermal) {
          setIsEvaluating(false);
          return;
        }

        const ctx = canvasRef.current.getContext('2d', { willReadFrequently: true });
        const rawCtx = rawCanvasRef.current.getContext('2d', { willReadFrequently: true });
        const tCtx = thermalCanvasRef.current.getContext('2d', { willReadFrequently: true });
        if (!ctx || !rawCtx || !tCtx) return;

        const w = rawCanvasRef.current.width;
        const h = rawCanvasRef.current.height;
        const rawRgbImg = rawCtx.getImageData(0, 0, w, h);
        const processedRgbImg = enhanceImageData(rawRgbImg, settings);
        const thermalImg = tCtx.getImageData(0, 0, w, h);

        const qMetrics = assessImageQuality(
          sensorModality === 'thermal' ? thermalImg : processedRgbImg,
          settings,
        );
        setQuality(qMetrics);

        // Render active sensor modality onto display canvas
        if (sensorModality === 'thermal' && hasThermal) {
          ctx.putImageData(thermalImg, 0, 0);
        } else if (sensorModality === 'fusion' && hasRgb && hasThermal) {
          ctx.putImageData(blendRgbAndThermal(processedRgbImg, thermalImg, thermalAlpha), 0, 0);
        } else {
          ctx.putImageData(processedRgbImg, 0, 0);
        }

        frameCounterRef.current += 1;
        const fIdx = frameCounterRef.current;

        if (!qMetrics.passed && sensorModality !== 'thermal') {
          setDetections([]);
          setThermalTelemetry(null);
          if (persistToDatabase && session) {
            progressRef.current.processed += 1;
            progressRef.current.rejected += 1;
            setLastLogNotice(`Frame #${fIdx} rejected by quality gate: ${qMetrics.issues.join('; ')}`);
            await fetch(`/api/sessions/${session.id}/progress`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                frames_processed: progressRef.current.processed,
                frames_rejected_quality: progressRef.current.rejected,
                duplicates_suppressed: progressRef.current.suppressed,
                distance_covered_m: roverTelemetry.distanceTraveledM,
              }),
            });
            await onSyncSession();
          }
          return;
        }

        let combinedDetections: CandidateDetection[] = [];

        if (sensorModality === 'rgb' || sensorModality === 'fusion') {
          const rgbCands = runPlaceholderSurfaceDetector(processedRgbImg, confThreshold, reviewThreshold).map((d) => ({
            ...d,
            modality: 'rgb' as const,
          }));
          combinedDetections = combinedDetections.concat(rgbCands);
        }

        if ((sensorModality === 'thermal' || sensorModality === 'fusion') && hasThermal) {
          const thermalRes = analyzeThermalImageData(
            thermalImg,
            18.0,
            68.0,
            hotspotDeltaC,
            confThreshold,
            reviewThreshold,
          );
          setThermalTelemetry(thermalRes.telemetry);
          combinedDetections = combinedDetections.concat(thermalRes.detections);
        } else {
          setThermalTelemetry(null);
        }

        setDetections(combinedDetections);

        // Draw crisp bounding boxes for optical + thermal detections
        for (const det of combinedDetections) {
          const [x1, y1, x2, y2] = det.bbox;
          const isThermal = det.modality === 'thermal';
          const color = det.needsReview ? '#d97706' : isThermal ? '#ea580c' : '#dc2626';
          ctx.strokeStyle = color;
          ctx.lineWidth = 2;
          if (isThermal) ctx.setLineDash([6, 3]);
          else ctx.setLineDash([]);
          ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
          ctx.setLineDash([]);

          const tempSuffix = det.peakTempC !== undefined ? ` ${det.peakTempC.toFixed(1)}°C` : '';
          const labelText = `${det.label.replace('_', ' ')}${tempSuffix} @ ${det.clockPosition} ${Math.round(det.confidence * 100)}% ${
            det.needsReview ? '[REVIEW]' : '[ANOMALY]'
          }`;
          ctx.font = '600 11px "JetBrains Mono", monospace';
          const textWidth = ctx.measureText(labelText).width + 12;
          const labelY = Math.max(20, y1);
          ctx.fillStyle = 'rgba(15, 23, 42, 0.88)';
          ctx.fillRect(x1, labelY - 20, textWidth, 20);
          ctx.fillStyle = det.needsReview ? '#fbbf24' : isThermal ? '#fb923c' : '#f87171';
          ctx.fillText(labelText, x1 + 6, labelY - 6);
        }

        if (persistToDatabase && session) {
          progressRef.current.processed += 1;
          const nowMs = Date.now();
          const posM = roverTelemetry.positionM;

          const toSave: CandidateDetection[] = [];
          let suppressedHere = 0;

          for (const det of combinedDetections) {
            const isDup = recentAlertsRef.current.some((prev) => {
              if (prev.label !== det.label) return false;
              if (nowMs - prev.timestampMs > 4000) return false;
              const movedFar = Math.abs(posM - prev.positionM) >= 0.25;
              return !movedFar && computeIoU(prev.bbox, det.bbox) >= 0.5;
            });
            if (isDup) {
              suppressedHere += 1;
              progressRef.current.suppressed += 1;
            } else {
              toSave.push(det);
              recentAlertsRef.current.push({
                label: det.label,
                bbox: det.bbox,
                timestampMs: nowMs,
                positionM: posM,
              });
            }
          }

          recentAlertsRef.current = recentAlertsRef.current.filter((a) => nowMs - a.timestampMs <= 10000);

          if (toSave.length > 0) {
            const rawDataUrl =
              sensorModality === 'thermal'
                ? thermalCanvasRef.current.toDataURL('image/jpeg', 0.85)
                : rawCanvasRef.current.toDataURL('image/jpeg', 0.85);
            const annDataUrl = canvasRef.current.toDataURL('image/jpeg', 0.85);

            for (const det of toSave) {
              await fetch('/api/detections', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                  session_id: session.id,
                  frame_index: fIdx,
                  defect_category: det.label,
                  confidence: det.confidence,
                  bbox: det.bbox,
                  needs_review: det.needsReview,
                  is_placeholder_model: true,
                  position_m: roverTelemetry.positionM,
                  heading_deg: roverTelemetry.headingDeg,
                  clock_position: det.clockPosition,
                  clock_angle_deg: det.clockAngleDeg,
                  latitude: roverTelemetry.latitude,
                  longitude: roverTelemetry.longitude,
                  weld_joint: roverTelemetry.weldJointId,
                  sharpness_score: qMetrics.sharpnessLaplacian,
                  brightness_score: qMetrics.meanBrightness,
                  raw_data_url: rawDataUrl,
                  annotated_data_url: annDataUrl,
                }),
              });
            }
            setLastLogNotice(
              `Frame #${fIdx}: logged ${toSave.length} potential anomal${toSave.length === 1 ? 'y' : 'ies'}` +
                (suppressedHere > 0 ? ` (${suppressedHere} duplicate suppressed)` : '') +
                '.',
            );
          } else if (suppressedHere > 0) {
            setLastLogNotice(`Frame #${fIdx}: ${suppressedHere} duplicate alert(s) suppressed by agent cooldown.`);
          } else {
            setLastLogNotice(`Frame #${fIdx}: evaluated — no anomalies above threshold.`);
          }

          await fetch(`/api/sessions/${session.id}/progress`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              frames_processed: progressRef.current.processed,
              frames_rejected_quality: progressRef.current.rejected,
              duplicates_suppressed: progressRef.current.suppressed,
              distance_covered_m: roverTelemetry.distanceTraveledM,
            }),
          });
          await onSyncSession();
        }
      } finally {
        setIsEvaluating(false);
      }
    },
    [
      confThreshold,
      drawSourcesToCanvases,
      hotspotDeltaC,
      onSyncSession,
      reviewThreshold,
      roverTelemetry.distanceTraveledM,
      roverTelemetry.headingDeg,
      roverTelemetry.latitude,
      roverTelemetry.longitude,
      roverTelemetry.positionM,
      roverTelemetry.weldJointId,
      sensorModality,
      session,
      settings,
      thermalAlpha,
    ],
  );

  useEffect(() => {
    void runInspectionCycle(false);
  }, [
    sourceMode,
    sensorModality,
    selectedRefId,
    uploadedUrl,
    uploadedThermalUrl,
    settings,
    confThreshold,
    reviewThreshold,
    thermalAlpha,
    hotspotDeltaC,
    webcamActive,
  ]);

  useEffect(() => {
    if (sourceMode !== 'webcam' || !webcamActive) return;
    const streamTimer = window.setInterval(() => {
      void runInspectionCycle(false);
    }, 150);
    return () => window.clearInterval(streamTimer);
  }, [sourceMode, webcamActive, runInspectionCycle]);

  useEffect(() => {
    if (!autoMonitor) return;
    const timer = window.setInterval(() => {
      void runInspectionCycle(true);
    }, 1800);
    return () => window.clearInterval(timer);
  }, [autoMonitor, runInspectionCycle]);

  const handleFileUpload = (kind: 'rgb' | 'thermal') => (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    if (kind === 'rgb') setUploadedUrl(url);
    else setUploadedThermalUrl(url);
    setSourceMode('upload');
  };

  const activeRef = REFERENCE_FRAMES.find((f) => f.id === selectedRefId) || REFERENCE_FRAMES[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border border-amber-300 bg-amber-50/80 px-4 py-3 text-sm text-amber-950 rounded-lg">
        <div className="flex items-center gap-2.5">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-700" />
          <span>
            <strong>Dual-Sensor Browser CV Preview Active:</strong> Detections represent potential optical or thermal anomalies requiring engineering verification. Connect trained YOLO <code className="font-mono-tabular text-xs">.pt</code> weights and hardware UVC/FLIR sensors via <code className="font-mono-tabular text-xs">pipeline_rover_ai/</code>.
          </span>
        </div>
        <span className="font-mono-tabular text-xs text-amber-800 whitespace-nowrap">
          Modality: {sensorModality === 'fusion' ? 'RGB + Thermal IR' : sensorModality === 'thermal' ? 'Thermal IR' : 'RGB Optical'}
        </span>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <div className="xl:col-span-8 space-y-5">
          <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-200">
            <div className="flex flex-wrap items-center gap-2">
              <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                <button
                  type="button"
                  onClick={() => setSourceMode('reference')}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                    sourceMode === 'reference' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  In-Pipe Feeds
                </button>
                <button
                  type="button"
                  onClick={() => setSourceMode('webcam')}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                    sourceMode === 'webcam' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Live USB Camera
                </button>
                <label className="cursor-pointer px-2.5 py-1.5 text-xs font-medium rounded text-slate-600 hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 flex items-center gap-1">
                  <Upload className="h-3.5 w-3.5" />
                  <span>RGB</span>
                  <input type="file" accept="image/*" onChange={handleFileUpload('rgb')} className="sr-only" />
                </label>
                <label className="cursor-pointer px-2.5 py-1.5 text-xs font-medium rounded text-slate-600 hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 flex items-center gap-1">
                  <Flame className="h-3.5 w-3.5" />
                  <span>Thermal</span>
                  <input type="file" accept="image/*" onChange={handleFileUpload('thermal')} className="sr-only" />
                </label>
              </div>

              {/* Sensor Modality Switch */}
              <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                {([
                  ['fusion', 'RGB + Thermal'],
                  ['thermal', 'Thermal IR'],
                  ['rgb', 'RGB Only'],
                ] as const).map(([mod, label]) => (
                  <button
                    key={mod}
                    type="button"
                    onClick={() => setSensorModality(mod)}
                    className={`px-2.5 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                      sensorModality === mod ? 'bg-slate-900 text-white' : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setAutoMonitor((v) => !v)}
                disabled={!session || session.status === 'completed'}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 ${
                  autoMonitor
                    ? 'bg-amber-600 text-white border-amber-600 hover:bg-amber-700'
                    : 'bg-white text-slate-800 border-slate-300 hover:bg-slate-50'
                } disabled:opacity-50`}
              >
                {autoMonitor ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                <span>{autoMonitor ? 'Pause Agent' : 'Auto-Monitor'}</span>
              </button>
              <button
                type="button"
                onClick={() => void runInspectionCycle(true)}
                disabled={isEvaluating || !session || session.status === 'completed'}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium rounded-md bg-slate-900 text-white hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 disabled:opacity-50"
              >
                <ScanLine className="h-3.5 w-3.5" />
                <span>Inspect & Log Frame</span>
              </button>
            </div>
          </div>

          {sourceMode === 'reference' && (
            <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 bg-slate-50 border-b border-slate-200 text-xs">
              <div className="flex flex-wrap items-center gap-1.5">
                {REFERENCE_FRAMES.map((ref) => (
                  <button
                    key={ref.id}
                    type="button"
                    onClick={() => setSelectedRefId(ref.id)}
                    className={`px-2.5 py-1 rounded border text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                      selectedRefId === ref.id
                        ? 'bg-slate-900 text-white border-slate-900'
                        : 'bg-white text-slate-700 border-slate-200 hover:border-slate-300'
                    }`}
                  >
                    {ref.title}
                  </button>
                ))}
              </div>
              <span className="font-mono-tabular text-slate-500">{activeRef.segmentMarker}</span>
            </div>
          )}

          {sourceMode === 'webcam' && (
            <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 bg-slate-50 border-b border-slate-200 text-xs">
              <div className="flex items-center gap-2">
                <Camera className="h-3.5 w-3.5 text-slate-600" />
                <span className="font-medium text-slate-700">
                  {webcamActive ? 'USB Camera streaming' : 'Initializing browser camera...'}
                </span>
              </div>
              {videoDevices.length > 0 && (
                <div className="flex flex-wrap items-center gap-2">
                  <select
                    value={selectedDeviceId}
                    onChange={(e) => setSelectedDeviceId(e.target.value)}
                    className="border border-slate-300 rounded px-2 py-1 text-xs bg-white text-slate-800"
                  >
                    {videoDevices.map((d, idx) => (
                      <option key={d.deviceId || idx} value={d.deviceId}>
                        RGB: {d.label || `USB Camera ${idx + 1}`}
                      </option>
                    ))}
                  </select>
                  <select
                    value={selectedThermalDeviceId}
                    onChange={(e) => setSelectedThermalDeviceId(e.target.value)}
                    className="border border-slate-300 rounded px-2 py-1 text-xs bg-white text-slate-800"
                  >
                    <option value="">Thermal: Derived IR Fallback</option>
                    {videoDevices.map((d, idx) => (
                      <option key={`th-${d.deviceId || idx}`} value={d.deviceId}>
                        Thermal UVC: {d.label || `USB Camera ${idx + 1}`}
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>
          )}

          {cameraError && (
            <div className="px-4 py-2.5 bg-red-50 border-b border-red-200 text-xs text-red-800">
              {cameraError}
            </div>
          )}

          <div className="relative bg-slate-950 aspect-video w-full flex items-center justify-center">
            <video ref={videoRef} className="hidden" muted playsInline />
            <video ref={thermalVideoRef} className="hidden" muted playsInline />
            <canvas ref={rawCanvasRef} className="hidden" />
            <canvas ref={thermalCanvasRef} className="hidden" />
            <canvas ref={canvasRef} className="w-full h-full object-contain" />
          </div>

          <div className="px-4 py-3 border-t border-slate-200 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-600">
            <div className="flex flex-wrap items-center gap-2">
              {quality?.passed || sensorModality === 'thermal' ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0" />
              ) : (
                <AlertTriangle className="h-4 w-4 text-amber-600 shrink-0" />
              )}
              <span className="font-medium text-slate-800">
                Quality Gate: {quality?.passed || sensorModality === 'thermal' ? 'Passed' : 'Rejected'}
              </span>
              <span aria-hidden="true">·</span>
              <span className="font-mono-tabular">
                Sharpness {quality?.sharpnessLaplacian ?? '—'}
              </span>
              {thermalTelemetry && (
                <>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono-tabular text-orange-700 font-medium">
                    Peak {thermalTelemetry.maxTempC}°C / Ambient {thermalTelemetry.ambientTempC}°C (ΔT +{thermalTelemetry.deltaTempC}°C)
                  </span>
                </>
              )}
            </div>
            <span className="text-slate-500">{lastLogNotice}</span>
          </div>
          </div>

          {/* AI Defect Location & Pipe Bore Clock Map (directly under Quality Gate) */}
          <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Compass className="h-4 w-4 text-slate-600" />
                <h2 className="text-sm font-semibold text-slate-900">AI Defect Location & Bore Clock</h2>
              </div>
              <button
                type="button"
                onClick={() => {
                  if (!navigator.geolocation) {
                    setGpsStatus('Geolocation unavailable.');
                    return;
                  }
                  setGpsStatus('Acquiring GPS...');
                  navigator.geolocation.getCurrentPosition(
                    async (pos) => {
                      await fetch('/api/rover/location', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                          latitude: pos.coords.latitude,
                          longitude: pos.coords.longitude,
                        }),
                      });
                      setGpsStatus('GPS synced');
                      await onRefreshTelemetry();
                    },
                    (err) => setGpsStatus(`GPS denied: ${err.message}`),
                  );
                }}
                className="inline-flex items-center gap-1 text-xs font-medium text-slate-700 hover:text-slate-900 underline whitespace-nowrap"
              >
                <MapPin className="h-3.5 w-3.5" />
                <span>Sync GPS Fix</span>
              </button>
            </div>

            <div className="flex flex-col sm:flex-row sm:items-center gap-5 border-t border-slate-100 pt-3">
              <svg viewBox="0 0 120 120" className="w-24 h-24 shrink-0" aria-label="Pipe circumferential defect clock">
                <circle cx="60" cy="60" r="46" fill="#f8fafc" stroke="#cbd5e1" strokeWidth="2" />
                <circle cx="60" cy="60" r="24" fill="none" stroke="#e2e8f0" strokeWidth="1" strokeDasharray="3 3" />
                <text x="60" y="10" textAnchor="middle" fontSize="8" fill="#64748b" fontFamily="JetBrains Mono, monospace">12</text>
                <text x="113" y="63" textAnchor="middle" fontSize="8" fill="#64748b" fontFamily="JetBrains Mono, monospace">3</text>
                <text x="60" y="117" textAnchor="middle" fontSize="8" fill="#64748b" fontFamily="JetBrains Mono, monospace">6</text>
                <text x="7" y="63" textAnchor="middle" fontSize="8" fill="#64748b" fontFamily="JetBrains Mono, monospace">9</text>
                {detections.map((d, idx) => {
                  const rad = ((d.clockAngleDeg - 90) * Math.PI) / 180;
                  const px = 60 + 38 * Math.cos(rad);
                  const py = 60 + 38 * Math.sin(rad);
                  const fill = d.needsReview ? '#d97706' : d.modality === 'thermal' ? '#ea580c' : '#dc2626';
                  return (
                    <g key={`clk-${idx}`}>
                      <line x1="60" y1="60" x2={px} y2={py} stroke={fill} strokeWidth="1.5" strokeOpacity="0.6" />
                      <circle cx={px} cy={py} r="4.5" fill={fill} stroke="#ffffff" strokeWidth="1.2" />
                    </g>
                  );
                })}
              </svg>

              <dl className="flex-1 grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs">
                <div>
                  <dt className="text-slate-500">Distance Traveled</dt>
                  <dd className="font-mono-tabular font-semibold text-sm text-slate-900 mt-0.5">
                    {roverTelemetry.distanceTraveledM.toFixed(2)} m
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Axial Station</dt>
                  <dd className="font-mono-tabular font-medium text-sm text-slate-900 mt-0.5">
                    {roverTelemetry.positionM.toFixed(2)} m · {roverTelemetry.weldJointId}
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">Heading</dt>
                  <dd className="font-mono-tabular font-medium text-sm text-slate-900 mt-0.5">
                    {roverTelemetry.headingDeg.toFixed(1)}°
                  </dd>
                </div>
                <div>
                  <dt className="text-slate-500">GNSS</dt>
                  <dd className="font-mono-tabular font-medium text-sm text-slate-900 mt-0.5 truncate">
                    {roverTelemetry.latitude !== null && roverTelemetry.longitude !== null
                      ? `${roverTelemetry.latitude.toFixed(4)}, ${roverTelemetry.longitude.toFixed(4)}`
                      : 'Odometry Only'}
                  </dd>
                </div>
              </dl>
            </div>
            {gpsStatus && <p className="text-[11px] text-slate-500">{gpsStatus}</p>}
          </div>
        </div>

        {/* Right column: Thermal & Optical Controls + Findings */}
        <div className="xl:col-span-4 space-y-5">
          <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <SlidersHorizontal className="h-4 w-4 text-slate-600" />
                <h2 className="text-sm font-semibold text-slate-900">Sensor & Threshold Controls</h2>
              </div>
              <button
                type="button"
                onClick={() => {
                  setSettings(DEFAULT_SETTINGS);
                  setThermalAlpha(0.45);
                  setHotspotDeltaC(11.0);
                }}
                className="text-xs text-slate-600 hover:text-slate-900 underline"
              >
                Reset
              </button>
            </div>

            <div className="space-y-3 text-xs">
              {(sensorModality === 'fusion' || sensorModality === 'thermal') && (
                <div className="space-y-2.5 pb-3 border-b border-slate-100">
                  {sensorModality === 'fusion' && (
                    <div>
                      <div className="flex justify-between text-slate-700 mb-1">
                        <span>Thermal Fusion Blend</span>
                        <span className="font-mono-tabular">{Math.round(thermalAlpha * 100)}%</span>
                      </div>
                      <input
                        type="range"
                        min={0.1}
                        max={0.9}
                        step={0.05}
                        value={thermalAlpha}
                        onChange={(e) => setThermalAlpha(Number(e.target.value))}
                        className="w-full accent-slate-900"
                      />
                    </div>
                  )}
                  <div>
                    <div className="flex justify-between text-slate-700 mb-1">
                      <span>Thermal Hotspot ΔT Trigger</span>
                      <span className="font-mono-tabular">+{hotspotDeltaC.toFixed(1)} °C</span>
                    </div>
                    <input
                      type="range"
                      min={4}
                      max={25}
                      step={0.5}
                      value={hotspotDeltaC}
                      onChange={(e) => setHotspotDeltaC(Number(e.target.value))}
                      className="w-full accent-slate-900"
                    />
                  </div>
                </div>
              )}

              <label className="flex items-center justify-between gap-2 text-slate-700">
                <span>Enable Optical Preprocessing</span>
                <input
                  type="checkbox"
                  checked={settings.enableEnhancement}
                  onChange={(e) => setSettings((s) => ({ ...s, enableEnhancement: e.target.checked }))}
                  className="h-4 w-4 accent-slate-900"
                />
              </label>

              <div>
                <div className="flex justify-between text-slate-700 mb-1">
                  <span>Brightness Offset</span>
                  <span className="font-mono-tabular">{settings.brightnessDelta}</span>
                </div>
                <input
                  type="range"
                  min={-60}
                  max={60}
                  value={settings.brightnessDelta}
                  onChange={(e) => setSettings((s) => ({ ...s, brightnessDelta: Number(e.target.value) }))}
                  className="w-full accent-slate-900"
                />
              </div>

              <div>
                <div className="flex justify-between text-slate-700 mb-1">
                  <span>Contrast Gain (α)</span>
                  <span className="font-mono-tabular">{settings.contrastAlpha.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.6}
                  max={2.0}
                  step={0.05}
                  value={settings.contrastAlpha}
                  onChange={(e) => setSettings((s) => ({ ...s, contrastAlpha: Number(e.target.value) }))}
                  className="w-full accent-slate-900"
                />
              </div>

              <div className="flex items-center justify-between pt-1">
                <label className="flex items-center gap-2 text-slate-700">
                  <input
                    type="checkbox"
                    checked={settings.localContrastBoost}
                    onChange={(e) => setSettings((s) => ({ ...s, localContrastBoost: e.target.checked }))}
                    className="h-4 w-4 accent-slate-900"
                  />
                  <span>CLAHE Contrast Stretch</span>
                </label>
                <div className="flex items-center gap-2">
                  <span className="text-slate-600">Denoise</span>
                  <select
                    value={settings.denoisePasses}
                    onChange={(e) => setSettings((s) => ({ ...s, denoisePasses: Number(e.target.value) }))}
                    className="border border-slate-300 rounded px-1.5 py-0.5 bg-white font-mono-tabular"
                  >
                    <option value={0}>Off</option>
                    <option value={1}>1x</option>
                    <option value={2}>2x</option>
                  </select>
                </div>
              </div>

              <div className="border-t border-slate-100 pt-3 space-y-2.5">
                <div>
                  <div className="flex justify-between text-slate-700 mb-1">
                    <span>Anomaly Confidence Threshold</span>
                    <span className="font-mono-tabular">{Math.round(confThreshold * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0.2}
                    max={0.9}
                    step={0.05}
                    value={confThreshold}
                    onChange={(e) => {
                      const next = Number(e.target.value);
                      setConfThreshold(next);
                      if (reviewThreshold > next) setReviewThreshold(next);
                    }}
                    className="w-full accent-slate-900"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-slate-700 mb-1">
                    <span>Uncertain Review Floor</span>
                    <span className="font-mono-tabular">{Math.round(reviewThreshold * 100)}%</span>
                  </div>
                  <input
                    type="range"
                    min={0.15}
                    max={confThreshold}
                    step={0.05}
                    value={reviewThreshold}
                    onChange={(e) => setReviewThreshold(Number(e.target.value))}
                    className="w-full accent-slate-900"
                  />
                </div>
              </div>
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-900">Active Frame Candidates</h2>
              <span className="font-mono-tabular text-xs text-slate-500">
                {detections.length} detected
              </span>
            </div>

            {detections.length === 0 ? (
              <p className="text-xs text-slate-500 py-2">
                No optical or thermal anomalies detected above configured thresholds.
              </p>
            ) : (
              <div className="divide-y divide-slate-100">
                {detections.map((d, idx) => (
                  <div key={`${d.label}-${idx}`} className="py-2.5 flex items-center justify-between gap-2 text-xs">
                    <div>
                      <div className="font-medium text-slate-900 capitalize">
                        {d.label.replace('_', ' ')}
                        {d.peakTempC !== undefined ? ` · ${d.peakTempC.toFixed(1)}°C` : ''}
                      </div>
                      <div className="text-slate-500 font-mono-tabular">
                        {d.modality === 'thermal' ? 'Thermal IR' : 'Optical RGB'} · {d.clockPosition} ({d.clockAngleDeg}°) ·{' '}
                        {d.needsReview ? 'Needs Review' : 'Potential Anomaly'}
                      </div>
                    </div>
                    <span
                      className={`font-mono-tabular font-semibold ${
                        d.needsReview ? 'text-amber-700' : d.modality === 'thermal' ? 'text-orange-700' : 'text-red-700'
                      }`}
                    >
                      {(d.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            )}

            {session && session.status === 'active' && (
              <div className="pt-2 border-t border-slate-100 flex items-center justify-between gap-2">
                <span className="text-xs text-slate-500 font-mono-tabular">
                  Frames: {session.frames_processed} · Suppressed: {session.duplicates_suppressed}
                </span>
                <button
                  type="button"
                  onClick={() => void onFinalizeSession()}
                  className="px-3 py-1.5 text-xs font-medium rounded border border-slate-300 text-slate-800 hover:bg-slate-50 whitespace-nowrap shrink-0"
                >
                  Finalize Session
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
