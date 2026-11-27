import React, { useState } from 'react';
import { Check, Download, FileSpreadsheet, HelpCircle, ImageOff, X } from 'lucide-react';
import type { DetectionRecord, InspectionSession, ReviewStatus } from '../types';

interface ReviewQueueViewProps {
  session: InspectionSession | null;
  detections: DetectionRecord[];
  onRefresh: () => Promise<void>;
}

const STATUS_LABEL: Record<ReviewStatus, string> = {
  pending_review: 'Pending Review',
  confirmed_defect: 'Confirmed Defect',
  false_positive: 'False Positive',
  inconclusive: 'Inconclusive',
};

export function ReviewQueueView({ session, detections, onRefresh }: ReviewQueueViewProps) {
  const [statusFilter, setStatusFilter] = useState<'all' | ReviewStatus>('all');
  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [notesDraft, setNotesDraft] = useState<string>('');
  const [savingId, setSavingId] = useState<number | null>(null);
  const [brokenImages, setBrokenImages] = useState<Record<number, boolean>>({});

  const filtered = detections.filter((d) => {
    if (statusFilter !== 'all' && d.review_status !== statusFilter) return false;
    if (categoryFilter !== 'all' && d.defect_category !== categoryFilter) return false;
    return true;
  });

  const selected = filtered.find((d) => d.id === selectedId) || filtered[0] || null;

  const submitReview = async (id: number, status: ReviewStatus) => {
    setSavingId(id);
    try {
      await fetch(`/api/detections/${id}/review`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ review_status: status, notes: notesDraft }),
      });
      setNotesDraft('');
      await onRefresh();
    } finally {
      setSavingId(null);
    }
  };

  const getCaptureUrl = (relPath: string | null) => {
    if (!relPath) return null;
    const parts = relPath.split('/');
    if (parts.length < 2) return null;
    return `/api/captures/${encodeURIComponent(parts[parts.length - 2])}/${encodeURIComponent(parts[parts.length - 1])}`;
  };

  return (
    <div className="space-y-5">
      {/* Filter & Export Bar */}
      <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
            {(['all', 'pending_review', 'confirmed_defect', 'false_positive', 'inconclusive'] as const).map((st) => (
              <button
                key={st}
                type="button"
                onClick={() => setStatusFilter(st)}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  statusFilter === st ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {st === 'all' ? 'All Statuses' : STATUS_LABEL[st]}
              </button>
            ))}
          </div>

          <select
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            className="border border-slate-300 rounded-md px-2.5 py-1.5 text-xs bg-white text-slate-800"
          >
            <option value="all">All Categories</option>
            <option value="crack">Crack</option>
            <option value="corrosion">Corrosion</option>
            <option value="scratch">Scratch</option>
            <option value="coating_damage">Coating Damage</option>
            <option value="thermal_hotspot">Thermal Hotspot</option>
          </select>
        </div>

        {session && (
          <div className="flex items-center gap-2">
            <a
              href={`/api/sessions/${session.id}/export/csv`}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-slate-300 bg-white text-slate-800 hover:bg-slate-50 whitespace-nowrap shrink-0"
            >
              <FileSpreadsheet className="h-3.5 w-3.5" />
              <span>Export CSV</span>
            </a>
            <a
              href={`/api/sessions/${session.id}/export/pdf`}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md bg-slate-900 text-white hover:bg-slate-800 whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Export PDF</span>
            </a>
          </div>
        )}
      </div>

      {filtered.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-lg p-10 text-center space-y-2">
          <p className="text-sm font-medium text-slate-900">No logged detections match the current filter.</p>
          <p className="text-xs text-slate-500">
            Capture and inspect frames in Live Inspection to populate the engineering review queue.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Table of saved detections */}
          <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                    <th className="py-2.5 px-3 font-medium">ID</th>
                    <th className="py-2.5 px-3 font-medium">Category</th>
                    <th className="py-2.5 px-3 font-medium text-right">Confidence</th>
                    <th className="py-2.5 px-3 font-medium text-right">Station / Clock</th>
                    <th className="py-2.5 px-3 font-medium">Review Status</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {filtered.map((det) => {
                    const isSelected = selected?.id === det.id;
                    const statusColor =
                      det.review_status === 'confirmed_defect'
                        ? 'text-red-700'
                        : det.review_status === 'false_positive'
                          ? 'text-slate-500'
                          : det.review_status === 'inconclusive'
                            ? 'text-amber-700'
                            : 'text-amber-800';
                    return (
                      <tr
                        key={det.id}
                        onClick={() => setSelectedId(det.id)}
                        className={`cursor-pointer transition-colors ${
                          isSelected ? 'bg-slate-100/90' : 'hover:bg-slate-50'
                        }`}
                      >
                        <td className="py-2.5 px-3 font-mono-tabular text-slate-700">#{det.id}</td>
                        <td className="py-2.5 px-3 font-medium text-slate-900 capitalize">
                          {det.defect_category.replace('_', ' ')}
                        </td>
                        <td className="py-2.5 px-3 font-mono-tabular text-right text-slate-800">
                          {(det.confidence * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 font-mono-tabular text-right text-slate-600">
                          {det.position_m !== null ? `${det.position_m.toFixed(2)} m` : '—'}
                          {det.clock_position ? ` · ${det.clock_position}` : ''}
                        </td>
                        <td className={`py-2.5 px-3 font-medium ${statusColor}`}>
                          {STATUS_LABEL[det.review_status]}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Detail & Engineering Review Panel */}
          {selected && (
            <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-4 space-y-4">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <h3 className="text-sm font-semibold text-slate-900 capitalize">
                    Finding #{selected.id} — {selected.defect_category.replace('_', ' ')}
                  </h3>
                  <p className="text-xs text-slate-500 font-mono-tabular mt-0.5">
                    {selected.timestamp.slice(0, 19).replace('T', ' ')} UTC · Frame #{selected.frame_index}
                  </p>
                </div>
                <span className="font-mono-tabular text-xs font-semibold text-slate-900">
                  {(selected.confidence * 100).toFixed(1)}%
                </span>
              </div>

              {/* Saved capture preview with resilient fallback */}
              {(() => {
                const imgUrl = getCaptureUrl(selected.annotated_image_path || selected.raw_image_path);
                if (!imgUrl || brokenImages[selected.id]) {
                  return (
                    <div className="aspect-video w-full bg-slate-100 border border-slate-200 rounded flex flex-col items-center justify-center text-slate-500 text-xs gap-1.5">
                      <ImageOff className="h-5 w-5" />
                      <span>Capture thumbnail unavailable</span>
                    </div>
                  );
                }
                return (
                  <img
                    src={imgUrl}
                    alt={`Inspection capture #${selected.id}`}
                    referrerPolicy="no-referrer"
                    onError={() => setBrokenImages((prev) => ({ ...prev, [selected.id]: true }))}
                    className="w-full aspect-video object-cover rounded border border-slate-200 bg-slate-950"
                  />
                );
              })()}

              <div className="grid grid-cols-2 gap-3 text-xs border-t border-slate-100 pt-3">
                <div>
                  <span className="text-slate-500 block">Axial & Clock Location</span>
                  <span className="font-mono-tabular text-slate-900">
                    {selected.position_m !== null ? `${selected.position_m.toFixed(2)} m` : '—'} ·{' '}
                    {selected.clock_position ? `${selected.clock_position} (${selected.clock_angle_deg ?? 0}°)` : '—'}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Weld Joint / GNSS</span>
                  <span className="font-mono-tabular text-slate-900">
                    {selected.weld_joint || '—'} ·{' '}
                    {selected.latitude !== null && selected.longitude !== null
                      ? `${selected.latitude.toFixed(4)}, ${selected.longitude.toFixed(4)}`
                      : 'Odometry only'}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Heading</span>
                  <span className="font-mono-tabular text-slate-900">
                    {selected.heading_deg !== null ? `${selected.heading_deg.toFixed(1)}°` : '—'}
                  </span>
                </div>
                <div>
                  <span className="text-slate-500 block">Frame Quality</span>
                  <span className="font-mono-tabular text-slate-900">
                    Sharp {selected.sharpness_score ?? '—'} / Lum {selected.brightness_score ?? '—'}
                  </span>
                </div>
              </div>

              <div className="space-y-2 border-t border-slate-100 pt-3">
                <label className="block text-xs font-medium text-slate-700">
                  Engineering Review Notes
                </label>
                <textarea
                  rows={2}
                  value={notesDraft}
                  onChange={(e) => setNotesDraft(e.target.value)}
                  placeholder={selected.reviewer_notes || 'Add inspection verification notes...'}
                  className="w-full border border-slate-300 rounded-md px-3 py-2 text-xs text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/20"
                />
                <div className="grid grid-cols-3 gap-2 pt-1">
                  <button
                    type="button"
                    disabled={savingId === selected.id}
                    onClick={() => void submitReview(selected.id, 'confirmed_defect')}
                    className="inline-flex items-center justify-center gap-1 px-2.5 py-2 text-xs font-medium rounded-md bg-red-600 text-white hover:bg-red-700 whitespace-nowrap shrink-0 disabled:opacity-50"
                  >
                    <Check className="h-3.5 w-3.5" />
                    <span>Confirm</span>
                  </button>
                  <button
                    type="button"
                    disabled={savingId === selected.id}
                    onClick={() => void submitReview(selected.id, 'false_positive')}
                    className="inline-flex items-center justify-center gap-1 px-2.5 py-2 text-xs font-medium rounded-md border border-slate-300 bg-white text-slate-800 hover:bg-slate-50 whitespace-nowrap shrink-0 disabled:opacity-50"
                  >
                    <X className="h-3.5 w-3.5" />
                    <span>False Pos.</span>
                  </button>
                  <button
                    type="button"
                    disabled={savingId === selected.id}
                    onClick={() => void submitReview(selected.id, 'inconclusive')}
                    className="inline-flex items-center justify-center gap-1 px-2.5 py-2 text-xs font-medium rounded-md border border-amber-300 bg-amber-50 text-amber-900 hover:bg-amber-100 whitespace-nowrap shrink-0 disabled:opacity-50"
                  >
                    <HelpCircle className="h-3.5 w-3.5" />
                    <span>Inconclusive</span>
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
