import express from 'express';
import { execFile } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { promisify } from 'node:util';
import { createServer as createViteServer } from 'vite';

const execFileAsync = promisify(execFile);
const PORT = 3000;
const ROOT_DIR = process.cwd();
const PY_DIR = path.join(ROOT_DIR, 'pipeline_rover_ai');
const BRIDGE_SCRIPT = path.join(PY_DIR, 'web_bridge.py');
const RESULTS_DIR = path.join(PY_DIR, 'inspection_results');

interface RoverState {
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
  lastCommandAt: number;
}

const roverState: RoverState = {
  connected: true,
  estopActive: false,
  positionM: 142.4,
  distanceTraveledM: 0,
  headingDeg: 0,
  linearSpeedMps: 0,
  angularSpeedRadps: 0,
  batteryPct: 98.4,
  latitude: null,
  longitude: null,
  weldJointId: 'JNT-142',
  lastCommandAt: Date.now(),
};

function updateRoverOdometry(): void {
  const now = Date.now();
  const dt = Math.max(0, (now - roverState.lastCommandAt) / 1000);
  if (roverState.connected && !roverState.estopActive) {
    const isMoving = roverState.linearSpeedMps !== 0 || roverState.angularSpeedRadps !== 0;
    const activeDt = isMoving ? Math.min(dt, 3.0) : dt;
    const stepM = roverState.linearSpeedMps * activeDt;
    roverState.positionM = Number(Math.max(0, roverState.positionM + stepM).toFixed(3));
    roverState.distanceTraveledM = Number((roverState.distanceTraveledM + Math.abs(stepM)).toFixed(3));
    roverState.headingDeg = Number(
      ((roverState.headingDeg + roverState.angularSpeedRadps * 57.2958 * activeDt + 360) % 360).toFixed(1),
    );
    if (isMoving) {
      roverState.batteryPct = Number(Math.max(0, roverState.batteryPct - 0.02 * activeDt).toFixed(2));
    }
    // Watchdog auto-halt if idle > 3s while moving
    if (isMoving && dt > 3.0) {
      roverState.linearSpeedMps = 0;
      roverState.angularSpeedRadps = 0;
    }
  }
  roverState.lastCommandAt = now;
}

async function runBridge<T = unknown>(action: string, payload: Record<string, unknown> = {}): Promise<T> {
  return new Promise((resolve, reject) => {
    const child = execFile(
      'python3',
      [BRIDGE_SCRIPT, action],
      { cwd: ROOT_DIR, maxBuffer: 8 * 1024 * 1024 },
      (error, stdout, stderr) => {
        if (error) {
          reject(new Error(stderr || error.message));
          return;
        }
        try {
          resolve(JSON.parse(stdout || 'null') as T);
        } catch (parseErr) {
          reject(parseErr);
        }
      },
    );
    child.stdin?.write(JSON.stringify(payload));
    child.stdin?.end();
  });
}

function saveBase64Capture(sessionId: number, frameIndex: number, kind: 'raw' | 'annotated', dataUrl?: string): string | null {
  if (!dataUrl || typeof dataUrl !== 'string' || !dataUrl.startsWith('data:image/')) {
    return null;
  }
  const match = dataUrl.match(/^data:image\/(png|jpeg|jpg);base64,(.+)$/);
  if (!match) return null;
  const ext = match[1] === 'png' ? 'png' : 'jpg';
  const safeSession = Math.max(1, Math.floor(sessionId));
  const safeFrame = Math.max(0, Math.floor(frameIndex));
  const sessionDir = path.join(RESULTS_DIR, `session_${safeSession}`);
  fs.mkdirSync(sessionDir, { recursive: true });
  const filePath = path.join(sessionDir, `frame_${String(safeFrame).padStart(6, '0')}_${kind}.${ext}`);
  fs.writeFileSync(filePath, Buffer.from(match[2], 'base64'));
  return path.relative(PY_DIR, filePath);
}

async function startServer(): Promise<void> {
  fs.mkdirSync(RESULTS_DIR, { recursive: true });
  const app = express();
  app.use(express.json({ limit: '10mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true });
  });

  app.get('/api/sessions', async (_req, res) => {
    try {
      const sessions = await runBridge('list_sessions');
      res.json({ sessions });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/sessions', async (req, res) => {
    try {
      const session = await runBridge('create_session', {
        pipeline_segment: String(req.body?.pipeline_segment || 'SEG-API5L-014'),
        operator_name: String(req.body?.operator_name || 'Inspection Engineer'),
        camera_source: String(req.body?.camera_source || 'browser_console'),
        model_name: String(req.body?.model_name || 'placeholder_cv_heuristic'),
        is_placeholder_model: Boolean(req.body?.is_placeholder_model ?? true),
      });
      res.status(201).json({ session });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/sessions/:id/progress', async (req, res) => {
    try {
      const session = await runBridge('update_progress', {
        session_id: Number(req.params.id),
        frames_processed: Number(req.body?.frames_processed || 0),
        frames_rejected_quality: Number(req.body?.frames_rejected_quality || 0),
        duplicates_suppressed: Number(req.body?.duplicates_suppressed || 0),
        distance_covered_m: Number(req.body?.distance_covered_m || 0),
      });
      res.json({ session });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/sessions/:id/finalize', async (req, res) => {
    try {
      const summary = await runBridge('end_session', { session_id: Number(req.params.id) });
      res.json({ summary });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get('/api/sessions/:id/summary', async (req, res) => {
    try {
      const summary = await runBridge('session_summary', { session_id: Number(req.params.id) });
      res.json({ summary });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get('/api/detections', async (req, res) => {
    try {
      const detections = await runBridge('list_detections', {
        session_id: req.query.session_id ? Number(req.query.session_id) : null,
        review_status: typeof req.query.review_status === 'string' ? req.query.review_status : null,
        category: typeof req.query.category === 'string' ? req.query.category : null,
      });
      res.json({ detections });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/detections', async (req, res) => {
    try {
      const sessionId = Number(req.body?.session_id);
      const frameIndex = Number(req.body?.frame_index || 1);
      const rawPath = saveBase64Capture(sessionId, frameIndex, 'raw', req.body?.raw_data_url);
      const annPath = saveBase64Capture(sessionId, frameIndex, 'annotated', req.body?.annotated_data_url);

      const created = await runBridge<{ id: number }>('record_detection', {
        session_id: sessionId,
        frame_index: frameIndex,
        defect_category: String(req.body?.defect_category || 'crack'),
        confidence: Number(req.body?.confidence || 0.5),
        bbox: Array.isArray(req.body?.bbox) ? req.body.bbox : [0, 0, 0, 0],
        needs_review: Boolean(req.body?.needs_review),
        is_placeholder_model: Boolean(req.body?.is_placeholder_model ?? true),
        position_m: req.body?.position_m ?? null,
        heading_deg: req.body?.heading_deg ?? null,
        clock_position: req.body?.clock_position ?? null,
        clock_angle_deg: req.body?.clock_angle_deg ?? null,
        latitude: req.body?.latitude ?? null,
        longitude: req.body?.longitude ?? null,
        weld_joint: req.body?.weld_joint ?? null,
        sharpness_score: req.body?.sharpness_score ?? null,
        brightness_score: req.body?.brightness_score ?? null,
        raw_image_path: rawPath,
        annotated_image_path: annPath,
      });
      res.status(201).json(created);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/detections/:id/review', async (req, res) => {
    try {
      const result = await runBridge('review_detection', {
        detection_id: Number(req.params.id),
        review_status: String(req.body?.review_status || 'pending_review'),
        notes: String(req.body?.notes || ''),
      });
      res.json(result);
    } catch (err) {
      res.status(400).json({ error: (err as Error).message });
    }
  });

  app.get('/api/captures/:sessionDir/:filename', (req, res) => {
    const safeSessionDir = path.basename(req.params.sessionDir);
    const safeFile = path.basename(req.params.filename);
    const target = path.join(RESULTS_DIR, safeSessionDir, safeFile);
    if (!target.startsWith(RESULTS_DIR) || !fs.existsSync(target)) {
      res.status(404).json({ error: 'Capture not found' });
      return;
    }
    res.sendFile(target);
  });

  app.get('/api/sessions/:id/export/csv', async (req, res) => {
    try {
      const out = await runBridge<{ path: string }>('export_csv', { session_id: Number(req.params.id) });
      res.download(out.path, `pipeline_inspection_session_${Number(req.params.id)}.csv`);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get('/api/sessions/:id/export/pdf', async (req, res) => {
    try {
      const out = await runBridge<{ path: string }>('export_pdf', { session_id: Number(req.params.id) });
      res.download(out.path, `pipeline_inspection_session_${Number(req.params.id)}.pdf`);
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get('/api/rover/telemetry', (_req, res) => {
    updateRoverOdometry();
    res.json({ telemetry: { ...roverState } });
  });

  app.post('/api/rover/location', (req, res) => {
    updateRoverOdometry();
    if (typeof req.body?.positionM === 'number' && Number.isFinite(req.body.positionM)) {
      roverState.positionM = Number(Math.max(0, req.body.positionM).toFixed(3));
    }
    if (typeof req.body?.weldJointId === 'string' && req.body.weldJointId.trim()) {
      roverState.weldJointId = req.body.weldJointId.trim().slice(0, 32);
    }
    if (req.body?.latitude === null) {
      roverState.latitude = null;
    } else if (typeof req.body?.latitude === 'number' && Number.isFinite(req.body.latitude)) {
      roverState.latitude = Number(req.body.latitude.toFixed(6));
    }
    if (req.body?.longitude === null) {
      roverState.longitude = null;
    } else if (typeof req.body?.longitude === 'number' && Number.isFinite(req.body.longitude)) {
      roverState.longitude = Number(req.body.longitude.toFixed(6));
    }
    if (req.body?.resetTrip === true) {
      roverState.distanceTraveledM = 0;
    }
    res.json({ telemetry: { ...roverState } });
  });

  app.post('/api/rover/command', (req, res) => {
    updateRoverOdometry();
    const action = String(req.body?.action || 'stop');
    if (action === 'reset_trip') {
      roverState.distanceTraveledM = 0;
      res.json({ telemetry: { ...roverState }, accepted: true });
      return;
    }
    if (action === 'estop') {
      roverState.estopActive = true;
      roverState.linearSpeedMps = 0;
      roverState.angularSpeedRadps = 0;
      res.json({ telemetry: { ...roverState }, accepted: true });
      return;
    }
    if (action === 'clear_estop') {
      roverState.estopActive = false;
      res.json({ telemetry: { ...roverState }, accepted: true });
      return;
    }
    if (roverState.estopActive) {
      res.status(409).json({
        error: 'Emergency stop is active. Clear E-Stop before commanding motion.',
        telemetry: { ...roverState },
        accepted: false,
      });
      return;
    }
    if (action === 'forward') {
      roverState.linearSpeedMps = 0.25;
      roverState.angularSpeedRadps = 0;
    } else if (action === 'backward') {
      roverState.linearSpeedMps = -0.2;
      roverState.angularSpeedRadps = 0;
    } else if (action === 'left') {
      roverState.linearSpeedMps = 0;
      roverState.angularSpeedRadps = 0.45;
    } else if (action === 'right') {
      roverState.linearSpeedMps = 0;
      roverState.angularSpeedRadps = -0.45;
    } else {
      roverState.linearSpeedMps = 0;
      roverState.angularSpeedRadps = 0;
    }
    roverState.lastCommandAt = Date.now();
    res.json({ telemetry: { ...roverState }, accepted: true });
  });

  app.get('/api/project-files', (_req, res) => {
    const entries: { path: string; bytes: number; lines: number }[] = [];
    const walk = (dir: string) => {
      for (const item of fs.readdirSync(dir, { withFileTypes: true })) {
        if (item.name === '__pycache__' || item.name === 'inspection_results') continue;
        const full = path.join(dir, item.name);
        if (item.isDirectory()) {
          walk(full);
        } else {
          const content = fs.readFileSync(full, 'utf8');
          entries.push({
            path: path.relative(ROOT_DIR, full),
            bytes: Buffer.byteLength(content, 'utf8'),
            lines: content.split('\n').length,
          });
        }
      }
    };
    walk(PY_DIR);
    entries.sort((a, b) => a.path.localeCompare(b.path));
    res.json({ files: entries });
  });

  app.get('/api/project-files/content', (req, res) => {
    const rel = String(req.query.path || '');
    const target = path.resolve(ROOT_DIR, rel);
    if (!target.startsWith(PY_DIR) || !fs.existsSync(target) || fs.statSync(target).isDirectory()) {
      res.status(404).json({ error: 'File not found' });
      return;
    }
    res.json({ path: rel, content: fs.readFileSync(target, 'utf8') });
  });

  app.post('/api/tests/run', async (_req, res) => {
    try {
      const { stdout, stderr } = await execFileAsync(
        'python3',
        ['-m', 'unittest', 'discover', '-s', 'pipeline_rover_ai/tests', '-v'],
        { cwd: ROOT_DIR, timeout: 15000 },
      );
      res.json({ passed: true, output: `${stdout}\n${stderr}`.trim() });
    } catch (err) {
      const e = err as { stdout?: string; stderr?: string; message: string };
      res.status(200).json({ passed: false, output: `${e.stdout || ''}\n${e.stderr || e.message}`.trim() });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Pipeline Rover Vision AI server running at http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
