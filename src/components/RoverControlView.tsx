import React, { useState } from 'react';
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, OctagonAlert, RotateCcw, ShieldCheck, Square } from 'lucide-react';
import type { RoverTelemetry } from '../types';

interface RoverControlViewProps {
  telemetry: RoverTelemetry;
  onRefreshTelemetry: () => Promise<void>;
}

export function RoverControlView({ telemetry, onRefreshTelemetry }: RoverControlViewProps) {
  const [commandError, setCommandError] = useState<string | null>(null);
  const [sending, setSending] = useState(false);

  const sendCommand = async (
    action: 'forward' | 'backward' | 'left' | 'right' | 'stop' | 'estop' | 'clear_estop' | 'reset_trip',
  ) => {
    setSending(true);
    setCommandError(null);
    try {
      const res = await fetch('/api/rover/command', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action }),
      });
      const data = await res.json();
      if (!res.ok) {
        setCommandError(data.error || 'Command rejected');
      }
      await onRefreshTelemetry();
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2.5 text-sm text-slate-800">
          <ShieldCheck className="h-4 w-4 text-emerald-700 shrink-0" />
          <span>
            <strong>Safety Isolation:</strong> Rover motion control and hardware E-Stop are strictly decoupled from computer vision defect detection.
          </span>
        </div>
        <span className="font-mono-tabular text-xs text-slate-500">
          Watchdog: 3.0 s auto-halt · Mode: MockRoverInterface
        </span>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Manual Drive & E-Stop Console */}
        <div className="lg:col-span-6 bg-white border border-slate-200 rounded-lg p-5 space-y-5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Manual Rover Drive Controls</h2>
            <span
              className={`font-mono-tabular text-xs font-semibold ${
                telemetry.estopActive ? 'text-red-700' : 'text-emerald-700'
              }`}
            >
              {telemetry.estopActive ? 'E-STOP ENGAGED' : 'DRIVE READY'}
            </span>
          </div>

          <div className="flex flex-col sm:flex-row gap-3">
            <button
              type="button"
              onClick={() => void sendCommand('estop')}
              className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-3 rounded-md bg-red-600 text-white font-semibold text-sm hover:bg-red-700 transition-colors whitespace-nowrap"
            >
              <OctagonAlert className="h-4 w-4" />
              <span>EMERGENCY STOP</span>
            </button>
            <button
              type="button"
              disabled={!telemetry.estopActive || sending}
              onClick={() => void sendCommand('clear_estop')}
              className="inline-flex items-center justify-center gap-1.5 px-4 py-3 rounded-md border border-slate-300 bg-white text-slate-800 text-xs font-medium hover:bg-slate-50 disabled:opacity-40 whitespace-nowrap"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span>Clear E-Stop</span>
            </button>
          </div>

          {commandError && (
            <div className="px-3 py-2 rounded bg-red-50 border border-red-200 text-xs text-red-800">
              {commandError}
            </div>
          )}

          <div className="grid grid-cols-3 gap-2.5 max-w-xs mx-auto pt-2">
            <div />
            <button
              type="button"
              disabled={sending || telemetry.estopActive}
              onClick={() => void sendCommand('forward')}
              className="flex flex-col items-center justify-center gap-1 py-3 px-2 rounded-md border border-slate-300 bg-white hover:bg-slate-50 text-xs font-medium text-slate-800 disabled:opacity-40"
            >
              <ArrowUp className="h-4 w-4" />
              <span>Forward</span>
            </button>
            <div />

            <button
              type="button"
              disabled={sending || telemetry.estopActive}
              onClick={() => void sendCommand('left')}
              className="flex flex-col items-center justify-center gap-1 py-3 px-2 rounded-md border border-slate-300 bg-white hover:bg-slate-50 text-xs font-medium text-slate-800 disabled:opacity-40"
            >
              <ArrowLeft className="h-4 w-4" />
              <span>Turn Left</span>
            </button>
            <button
              type="button"
              disabled={sending}
              onClick={() => void sendCommand('stop')}
              className="flex flex-col items-center justify-center gap-1 py-3 px-2 rounded-md bg-slate-900 text-white hover:bg-slate-800 text-xs font-medium"
            >
              <Square className="h-4 w-4" />
              <span>Halt</span>
            </button>
            <button
              type="button"
              disabled={sending || telemetry.estopActive}
              onClick={() => void sendCommand('right')}
              className="flex flex-col items-center justify-center gap-1 py-3 px-2 rounded-md border border-slate-300 bg-white hover:bg-slate-50 text-xs font-medium text-slate-800 disabled:opacity-40"
            >
              <ArrowRight className="h-4 w-4" />
              <span>Turn Right</span>
            </button>

            <div />
            <button
              type="button"
              disabled={sending || telemetry.estopActive}
              onClick={() => void sendCommand('backward')}
              className="flex flex-col items-center justify-center gap-1 py-3 px-2 rounded-md border border-slate-300 bg-white hover:bg-slate-50 text-xs font-medium text-slate-800 disabled:opacity-40"
            >
              <ArrowDown className="h-4 w-4" />
              <span>Reverse</span>
            </button>
            <div />
          </div>
        </div>

        {/* Odometry, GPS & Telemetry Readout */}
        <div className="lg:col-span-6 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-sm font-semibold text-slate-900">Rover Odometry, Joint & GPS Location</h2>
            <button
              type="button"
              disabled={sending}
              onClick={() => void sendCommand('reset_trip')}
              className="text-xs font-medium text-slate-600 hover:text-slate-900 underline whitespace-nowrap"
            >
              Reset Trip Distance
            </button>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-4 border-t border-slate-100 pt-4">
            <div>
              <span className="text-xs text-slate-500 block">Distance Traveled</span>
              <span className="text-2xl font-semibold font-mono-tabular text-slate-900">
                {telemetry.distanceTraveledM.toFixed(2)} m
              </span>
            </div>
            <div>
              <span className="text-xs text-slate-500 block">Pipe Axial Station</span>
              <span className="text-2xl font-semibold font-mono-tabular text-slate-900">
                {telemetry.positionM.toFixed(2)} m
              </span>
            </div>
            <div>
              <span className="text-xs text-slate-500 block">Active Weld Joint</span>
              <span className="text-2xl font-semibold font-mono-tabular text-slate-900">
                {telemetry.weldJointId}
              </span>
            </div>
            <div>
              <span className="text-xs text-slate-500 block">Heading / Speed</span>
              <span className="text-base font-semibold font-mono-tabular text-slate-900">
                {telemetry.headingDeg.toFixed(1)}° · {telemetry.linearSpeedMps.toFixed(2)} m/s
              </span>
            </div>
            <div className="sm:col-span-2">
              <span className="text-xs text-slate-500 block">GNSS Coordinates</span>
              <span className="text-sm font-semibold font-mono-tabular text-slate-900">
                {telemetry.latitude !== null && telemetry.longitude !== null
                  ? `${telemetry.latitude.toFixed(5)}, ${telemetry.longitude.toFixed(5)}`
                  : 'Odometry Only'}
              </span>
            </div>
          </div>

          <div className="border-t border-slate-100 pt-4 flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs text-slate-600">
              Sync surface GNSS / browser geolocation or adjust joint reference:
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  if (!navigator.geolocation) {
                    setCommandError('Geolocation unavailable in this browser.');
                    return;
                  }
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
                      await onRefreshTelemetry();
                    },
                    (err) => setCommandError(`GPS fix denied: ${err.message}`),
                  );
                }}
                className="px-3 py-1.5 text-xs font-medium rounded bg-slate-900 text-white hover:bg-slate-800 whitespace-nowrap"
              >
                Sync GPS Fix
              </button>
            </div>
          </div>

          <div className="border-t border-slate-100 pt-4 text-xs text-slate-600 space-y-1.5">
            <p className="font-medium text-slate-800">Hardware Integration Boundary</p>
            <p>
              In field deployment, configure <code className="font-mono-tabular">rover.mode: serial</code> in{' '}
              <code className="font-mono-tabular">config.yaml</code> to bridge commands to the microcontroller via{' '}
              <code className="font-mono-tabular">SerialRoverInterface</code> (<code className="font-mono-tabular">VEL,lin,ang</code> and{' '}
              <code className="font-mono-tabular">ESTOP,1</code>).
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
