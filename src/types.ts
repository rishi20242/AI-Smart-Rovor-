export type DefectCategory =
  | 'crack'
  | 'corrosion'
  | 'scratch'
  | 'coating_damage'
  | 'thermal_hotspot';
export type ReviewStatus = 'pending_review' | 'confirmed_defect' | 'false_positive' | 'inconclusive';
export type SensorModality = 'rgb' | 'thermal' | 'fusion';

export interface ThermalTelemetry {
  minTempC: number;
  maxTempC: number;
  ambientTempC: number;
  deltaTempC: number;
}

export interface ProcessingSettings {
  enableEnhancement: boolean;
  brightnessDelta: number;
  contrastAlpha: number;
  gamma: number;
  localContrastBoost: boolean;
  denoisePasses: number;
  minSharpness: number;
  minBrightness: number;
  maxBrightness: number;
  minContrastStd: number;
}

export interface QualityMetrics {
  sharpnessLaplacian: number;
  meanBrightness: number;
  contrastStd: number;
  clippedRatio: number;
  passed: boolean;
  issues: string[];
}

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface CandidateDetection {
  label: DefectCategory;
  confidence: number;
  bbox: [number, number, number, number];
  needsReview: boolean;
  isPlaceholderModel: boolean;
  modality?: 'rgb' | 'thermal';
  peakTempC?: number;
  clockPosition: string;
  clockAngleDeg: number;
}

export interface InspectionSession {
  id: number;
  pipeline_segment: string;
  operator_name: string;
  camera_source: string;
  model_name: string;
  is_placeholder_model: number;
  started_at: string;
  ended_at: string | null;
  status: 'active' | 'completed';
  frames_processed: number;
  frames_rejected_quality: number;
  duplicates_suppressed: number;
  distance_covered_m: number;
  summary_json: string | null;
}

export interface DetectionRecord {
  id: number;
  session_id: number;
  timestamp: string;
  frame_index: number;
  defect_category: DefectCategory;
  confidence: number;
  bbox_json: string;
  needs_review: number;
  review_status: ReviewStatus;
  reviewer_notes: string;
  is_placeholder_model: number;
  position_m: number | null;
  heading_deg: number | null;
  clock_position: string | null;
  clock_angle_deg: number | null;
  latitude: number | null;
  longitude: number | null;
  weld_joint: string | null;
  sharpness_score: number | null;
  brightness_score: number | null;
  raw_image_path: string | null;
  annotated_image_path: string | null;
}

export interface RoverTelemetry {
  connected: boolean;
  estopActive: boolean;
  positionM: number;
  distanceTraveledM: number;
  headingDeg: number;
  linearSpeedMps: number;
  angularSpeedRadps: number;
  batteryPct: number;
  latitude: number | null;
  longitude: number | null;
  weldJointId: string;
}

export interface ReferenceFeedFrame {
  id: string;
  title: string;
  segmentMarker: string;
  imageUrl: string;
  thermalImageUrl: string;
  notes: string;
}

export const REFERENCE_FRAMES: ReferenceFeedFrame[] = [
  {
    id: 'inpipe-corrosion',
    title: 'In-Pipe Corrosion & Pitting (6 o’clock)',
    segmentMarker: 'Internal Bore · 142.4 m',
    imageUrl: '/src/assets/images/inpipe_corrosion_camera_1795728143243.jpg',
    thermalImageUrl: '/src/assets/images/inpipe_thermal_corrosion_1795728311036.jpg',
    notes: 'Internal crawler rover camera view showing localized iron-oxide pitting and corresponding thermal wall-loss hotspot.',
  },
  {
    id: 'inpipe-crack',
    title: 'In-Pipe Weld-Adjacent Crack',
    segmentMarker: 'Internal Bore · 142.6 m',
    imageUrl: '/src/assets/images/inpipe_crack_camera_1795728142868.jpg',
    thermalImageUrl: '/src/assets/images/inpipe_thermal_crack_1795728311694.jpg',
    notes: 'Internal ring-lit rover camera and LWIR thermography capturing a longitudinal crack along a girth weld.',
  },
  {
    id: 'inpipe-coating',
    title: 'In-Pipe Coating Delamination',
    segmentMarker: 'Internal Bore · 148.9 m',
    imageUrl: '/src/assets/images/inpipe_coating_camera_1795728144110.jpg',
    thermalImageUrl: '/src/assets/images/inpipe_thermal_coating_1795728312339.jpg',
    notes: 'Internal crawler feed showing blistered protective epoxy lining and subsurface thermal conductivity patches.',
  },
  {
    id: 'inpipe-nominal',
    title: 'In-Pipe Nominal Bore & Weld',
    segmentMarker: 'Internal Bore · 154.0 m',
    imageUrl: '/src/assets/images/inpipe_nominal_camera_1795728144221.jpg',
    thermalImageUrl: '/src/assets/images/inpipe_thermal_nominal_1795728312871.jpg',
    notes: 'Internal baseline view of an intact epoxy-coated steel pipeline bore with uniform thermal gradient.',
  },
];
