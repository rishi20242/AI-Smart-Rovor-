import React, { useEffect, useState } from 'react';
import { FileCode2, Play, CheckCircle2, XCircle } from 'lucide-react';

interface ProjectFileEntry {
  path: string;
  bytes: number;
  lines: number;
}

export function PythonPackageView() {
  const [files, setFiles] = useState<ProjectFileEntry[]>([]);
  const [selectedPath, setSelectedPath] = useState<string>('pipeline_rover_ai/README.md');
  const [content, setContent] = useState<string>('');
  const [testResult, setTestResult] = useState<{ passed: boolean; output: string } | null>(null);
  const [runningTests, setRunningTests] = useState(false);

  useEffect(() => {
    void (async () => {
      const res = await fetch('/api/project-files');
      if (res.ok) {
        const data = await res.json();
        setFiles(data.files || []);
      }
    })();
  }, []);

  useEffect(() => {
    if (!selectedPath) return;
    void (async () => {
      const res = await fetch(`/api/project-files/content?path=${encodeURIComponent(selectedPath)}`);
      if (res.ok) {
        const data = await res.json();
        setContent(data.content || '');
      }
    })();
  }, [selectedPath]);

  const runUnitTests = async () => {
    setRunningTests(true);
    try {
      const res = await fetch('/api/tests/run', { method: 'POST' });
      const data = await res.json();
      setTestResult(data);
    } finally {
      setRunningTests(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Python Package & Automated Verification (<code className="font-mono-tabular">pipeline_rover_ai/</code>)
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Run the live <code className="font-mono-tabular">unittest</code> suite or inspect the modular Python implementation.
          </p>
        </div>
        <button
          type="button"
          disabled={runningTests}
          onClick={() => void runUnitTests()}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium rounded-md bg-slate-900 text-white hover:bg-slate-800 whitespace-nowrap shrink-0 disabled:opacity-50"
        >
          <Play className="h-3.5 w-3.5" />
          <span>{runningTests ? 'Running Tests...' : 'Run Python Test Suite'}</span>
        </button>
      </div>

      {testResult && (
        <div
          className={`border rounded-lg p-4 space-y-2 ${
            testResult.passed ? 'bg-emerald-50/70 border-emerald-300' : 'bg-red-50 border-red-300'
          }`}
        >
          <div className="flex items-center gap-2 text-xs font-semibold">
            {testResult.passed ? (
              <CheckCircle2 className="h-4 w-4 text-emerald-700" />
            ) : (
              <XCircle className="h-4 w-4 text-red-700" />
            )}
            <span className={testResult.passed ? 'text-emerald-900' : 'text-red-900'}>
              {testResult.passed ? 'All Python unit tests passed' : 'Python unit test failure'}
            </span>
          </div>
          <pre className="text-[11px] font-mono-tabular bg-slate-950 text-slate-100 p-3 rounded overflow-x-auto max-h-56">
            {testResult.output}
          </pre>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-3.5 py-2.5 border-b border-slate-200 bg-slate-50 text-xs font-semibold text-slate-700">
            Package Modules ({files.length})
          </div>
          <div className="divide-y divide-slate-100 max-h-[540px] overflow-y-auto">
            {files.map((f) => (
              <button
                key={f.path}
                type="button"
                onClick={() => setSelectedPath(f.path)}
                className={`w-full text-left px-3.5 py-2 text-xs flex items-center justify-between gap-2 transition-colors ${
                  selectedPath === f.path ? 'bg-slate-900 text-white' : 'text-slate-700 hover:bg-slate-50'
                }`}
              >
                <span className="flex items-center gap-2 truncate font-mono-tabular">
                  <FileCode2 className="h-3.5 w-3.5 shrink-0 opacity-75" />
                  <span className="truncate">{f.path.replace('pipeline_rover_ai/', '')}</span>
                </span>
                <span className={`font-mono-tabular shrink-0 ${selectedPath === f.path ? 'text-slate-300' : 'text-slate-400'}`}>
                  {f.lines}L
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="lg:col-span-8 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-4 py-2.5 border-b border-slate-200 bg-slate-50 flex items-center justify-between text-xs">
            <span className="font-mono-tabular font-medium text-slate-800">{selectedPath}</span>
            <span className="font-mono-tabular text-slate-500">
              {content.split('\n').length} lines
            </span>
          </div>
          <pre className="p-4 text-[11.5px] leading-relaxed font-mono-tabular bg-slate-950 text-slate-100 overflow-x-auto max-h-[540px]">
            {content}
          </pre>
        </div>
      </div>
    </div>
  );
}
