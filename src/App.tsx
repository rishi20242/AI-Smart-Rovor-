import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  Bot,
  ClipboardCheck,
  Code2,
  Cpu,
  Download,
  OctagonAlert,
  Plus,
} from 'lucide-react';
import { LiveInspectionView } from './components/LiveInspectionView';
import { ModelDevelopmentView } from './components/ModelDevelopmentView';
import { PythonPackageView } from './components/PythonPackageView';
import { ReviewQueueView } from './components/ReviewQueueView';
import { RoverControlView } from './components/RoverControlView';
import type { DetectionRecord, InspectionSession, RoverTelemetry } from './types';

type WorkspaceTab = 'live' | 'review' | 'rover' | 'model' | 'python';

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('live');
  const [sessions, setSessions] = useState<InspectionSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<number | null>(null);
  const [detections, setDetections] = useState<DetectionRecord[]>([]);
  const [telemetry, setTelemetry] = useState<RoverTelemetry>({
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
  });
  const [newSegmentInput, setNewSegmentInput] = useState('SEG-API5L-014');
  const [showNewSessionModal, setShowNewSessionModal] = useState(false);
  const [loading, setLoading] = useState(true);

  const activeSession = sessions.find((s) => s.id === activeSessionId) || sessions[0] || null;

  const refreshTelemetry = useCallback(async () => {
    try {
      const res = await fetch('/api/rover/telemetry');
      if (res.ok) {
        const data = await res.json();
        if (data.telemetry) setTelemetry(data.telemetry);
      }
    } catch {
      // ignore transient poll error
    }
  }, []);

  const syncSessionsAndDetections = useCallback(async () => {
    try {
      const sRes = await fetch('/api/sessions');
      if (!sRes.ok) return;
      const sData = await sRes.json();
      let list: InspectionSession[] = sData.sessions || [];

      if (list.length === 0) {
        const cRes = await fetch('/api/sessions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            pipeline_segment: 'SEG-API5L-014',
            operator_name: 'Inspection Engineer',
            camera_source: 'browser_console',
            model_name: 'placeholder_cv_heuristic',
            is_placeholder_model: true,
          }),
        });
        if (cRes.ok) {
          const created = await cRes.json();
          if (created.session) list = [created.session];
        }
      }

      setSessions(list);
      const targetId = activeSessionId && list.some((s) => s.id === activeSessionId)
        ? activeSessionId
        : list[0]?.id ?? null;
      if (targetId !== null) {
        setActiveSessionId(targetId);
        const dRes = await fetch(`/api/detections?session_id=${targetId}`);
        if (dRes.ok) {
          const dData = await dRes.json();
          setDetections(dData.detections || []);
        }
      }
    } finally {
      setLoading(false);
    }
  }, [activeSessionId]);

  useEffect(() => {
    void syncSessionsAndDetections();
    void refreshTelemetry();
    const timer = window.setInterval(() => {
      void refreshTelemetry();
    }, 1000);
    return () => window.clearInterval(timer);
  }, [syncSessionsAndDetections, refreshTelemetry]);

  const createNewSession = async (e: React.FormEvent) => {
    e.preventDefault();
    const res = await fetch('/api/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        pipeline_segment: newSegmentInput.trim() || 'SEG-API5L-014',
        operator_name: 'Inspection Engineer',
        camera_source: 'browser_console',
        model_name: 'placeholder_cv_heuristic',
        is_placeholder_model: true,
      }),
    });
    if (res.ok) {
      const data = await res.json();
      if (data.session?.id) {
        setActiveSessionId(data.session.id);
      }
      setShowNewSessionModal(false);
      await syncSessionsAndDetections();
    }
  };

  const finalizeActiveSession = async () => {
    if (!activeSession) return;
    await fetch(`/api/sessions/${activeSession.id}/finalize`, { method: 'POST' });
    await syncSessionsAndDetections();
  };

  const triggerQuickEstop = async () => {
    await fetch('/api/rover/command', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'estop' }),
    });
    await refreshTelemetry();
  };

  const pendingReviewCount = detections.filter((d) => d.review_status === 'pending_review').length;

  const navItems: { id: WorkspaceTab; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
    { id: 'live', label: 'Live Inspection', icon: Activity },
    { id: 'review', label: 'Review Queue', icon: ClipboardCheck },
    { id: 'rover', label: 'Rover & Safety', icon: Bot },
    { id: 'model', label: 'Model & Dataset', icon: Cpu },
    { id: 'python', label: 'Python Package', icon: Code2 },
  ];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col lg:flex-row">
      {/* Left Sidebar Navigation (260px) */}
      <aside className="w-full lg:w-[260px] lg:min-h-screen bg-white border-b lg:border-b-0 lg:border-r border-slate-200 flex flex-col justify-between shrink-0">
        <div>
          <div className="px-5 py-4 border-b border-slate-200">
            <h1 className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap">
              Pipeline Rover AI
            </h1>
            <p className="text-xs text-slate-500 mt-0.5">Surface Inspection Console</p>
          </div>

          <nav className="p-3 space-y-1">
            {navItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`w-full flex items-center justify-between gap-2 px-3 py-2 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                    isActive
                      ? 'bg-slate-900 text-white'
                      : 'text-slate-700 hover:bg-slate-100 hover:text-slate-900'
                  }`}
                >
                  <span className="flex items-center gap-2.5">
                    <Icon className="h-4 w-4 shrink-0" />
                    <span>{item.label}</span>
                  </span>
                  {item.id === 'review' && pendingReviewCount > 0 && (
                    <span
                      className={`font-mono-tabular text-[11px] ${
                        isActive ? 'text-amber-300' : 'text-amber-700'
                      }`}
                    >
                      {pendingReviewCount}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          {/* Session Selector & Metrics */}
          <div className="px-4 py-3 border-t border-slate-200 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-700">Inspection Session</span>
              <button
                type="button"
                onClick={() => setShowNewSessionModal(true)}
                className="inline-flex items-center gap-1 text-xs font-medium text-slate-700 hover:text-slate-900"
              >
                <Plus className="h-3.5 w-3.5" />
                <span>New</span>
              </button>
            </div>

            {sessions.length > 0 && (
              <select
                value={activeSession?.id ?? ''}
                onChange={(e) => setActiveSessionId(Number(e.target.value))}
                className="w-full border border-slate-300 rounded-md px-2.5 py-1.5 text-xs bg-white text-slate-900 font-mono-tabular"
              >
                {sessions.map((s) => (
                  <option key={s.id} value={s.id}>
                    #{s.id} · {s.pipeline_segment} ({s.status})
                  </option>
                ))}
              </select>
            )}

            {activeSession && (
              <dl className="space-y-1.5 text-xs pt-1">
                <div className="flex justify-between">
                  <dt className="text-slate-500">Total Detections</dt>
                  <dd className="font-mono-tabular font-medium text-slate-900">{detections.length}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-500">Pending Review</dt>
                  <dd className="font-mono-tabular font-medium text-amber-700">{pendingReviewCount}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-500">Frames Evaluated</dt>
                  <dd className="font-mono-tabular font-medium text-slate-900">{activeSession.frames_processed}</dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-500">Distance Traveled</dt>
                  <dd className="font-mono-tabular font-semibold text-slate-900">
                    {telemetry.distanceTraveledM.toFixed(2)} m
                  </dd>
                </div>
                <div className="flex justify-between">
                  <dt className="text-slate-500">Axial Station</dt>
                  <dd className="font-mono-tabular font-medium text-slate-700">{telemetry.positionM.toFixed(2)} m</dd>
                </div>
              </dl>
            )}
          </div>
        </div>

        {/* Independent Hardware-Priority E-Stop Footer Control */}
        <div className="p-4 border-t border-slate-200 space-y-2">
          <button
            type="button"
            onClick={() => void triggerQuickEstop()}
            className="w-full inline-flex items-center justify-center gap-2 px-3 py-2.5 rounded-md bg-red-600 text-white text-xs font-semibold hover:bg-red-700 transition-colors whitespace-nowrap"
          >
            <OctagonAlert className="h-4 w-4" />
            <span>{telemetry.estopActive ? 'E-STOP ACTIVE' : 'ROVER E-STOP'}</span>
          </button>
          <p className="text-[11px] text-slate-500 leading-tight">
            Rover motion is isolated from vision inference.
          </p>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar Contract: Breadcrumb on left, primary actions on right */}
        <header className="bg-white border-b border-slate-200 px-6 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-2 text-sm text-slate-600 min-w-0">
            <span className="font-medium text-slate-900 whitespace-nowrap">Pipeline Inspection</span>
            <span aria-hidden="true">/</span>
            <span className="font-mono-tabular truncate">
              {activeSession ? `${activeSession.pipeline_segment} (Session #${activeSession.id})` : 'Initializing...'}
            </span>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            {activeSession && (
              <a
                href={`/api/sessions/${activeSession.id}/export/pdf`}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium rounded-md border border-slate-300 bg-white text-slate-800 hover:bg-slate-50 whitespace-nowrap shrink-0"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Export PDF</span>
              </a>
            )}
            <button
              type="button"
              onClick={() => setShowNewSessionModal(true)}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium rounded-md bg-slate-900 text-white hover:bg-slate-800 whitespace-nowrap shrink-0"
            >
              <Plus className="h-3.5 w-3.5" />
              <span>New Session</span>
            </button>
          </div>
        </header>

        <main className="flex-1 p-6 max-w-[1440px] w-full mx-auto">
          {loading ? (
            <div className="bg-white border border-slate-200 rounded-lg p-8 text-sm text-slate-500">
              Loading inspection workspace...
            </div>
          ) : (
            <>
              {activeTab === 'live' && (
                <LiveInspectionView
                  session={activeSession}
                  roverTelemetry={telemetry}
                  onSyncSession={syncSessionsAndDetections}
                  onFinalizeSession={finalizeActiveSession}
                  onRefreshTelemetry={refreshTelemetry}
                />
              )}
              {activeTab === 'review' && (
                <ReviewQueueView
                  session={activeSession}
                  detections={detections}
                  onRefresh={syncSessionsAndDetections}
                />
              )}
              {activeTab === 'rover' && (
                <RoverControlView
                  telemetry={telemetry}
                  onRefreshTelemetry={refreshTelemetry}
                />
              )}
              {activeTab === 'model' && <ModelDevelopmentView />}
              {activeTab === 'python' && <PythonPackageView />}
            </>
          )}
        </main>
      </div>

      {/* Create New Inspection Session Modal */}
      {showNewSessionModal && (
        <div className="fixed inset-0 z-50 bg-slate-950/50 flex items-center justify-center p-4">
          <form
            onSubmit={createNewSession}
            className="bg-white border border-slate-200 rounded-lg max-w-md w-full p-5 space-y-4 shadow-lg"
          >
            <h2 className="text-base font-semibold text-slate-900">Start New Inspection Session</h2>
            <div className="space-y-1.5">
              <label className="block text-xs font-medium text-slate-700">Pipeline Segment ID</label>
              <input
                type="text"
                required
                value={newSegmentInput}
                onChange={(e) => setNewSegmentInput(e.target.value)}
                placeholder="e.g. SEG-API5L-022"
                className="w-full border border-slate-300 rounded-md px-3 py-2 text-sm font-mono-tabular text-slate-900"
              />
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setShowNewSessionModal(false)}
                className="px-3.5 py-2 text-xs font-medium rounded-md border border-slate-300 text-slate-700 hover:bg-slate-50"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="px-4 py-2 text-xs font-medium rounded-md bg-slate-900 text-white hover:bg-slate-800"
              >
                Create Session
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
