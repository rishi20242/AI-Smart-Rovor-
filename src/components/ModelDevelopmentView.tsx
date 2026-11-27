import React, { useMemo, useState } from 'react';

export function ModelDevelopmentView() {
  const [tp, setTp] = useState(42);
  const [fp, setFp] = useState(6);
  const [fn, setFn] = useState(4);

  const metrics = useMemo(() => {
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return { precision, recall, f1 };
  }, [tp, fp, fn]);

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Dataset & Training Pipeline */}
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-5 space-y-5">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Dataset Collection, Labeling & Leakage-Free Training Pipeline
            </h2>
            <p className="text-xs text-slate-600 mt-1">
              Implemented in <code className="font-mono-tabular">pipeline_rover_ai/train_pipeline.py</code> and documented in{' '}
              <code className="font-mono-tabular">dataset/README.md</code>.
            </p>
          </div>

          <div className="space-y-4 border-t border-slate-100 pt-4 text-xs text-slate-700">
            <div>
              <h3 className="font-semibold text-slate-900 mb-1">01. Field Acquisition & Class Taxonomy</h3>
              <p>
                Capture 5–10 FPS uncompressed frames across diverse lighting (LED floodlight, shadow transitions, overcast daylight). Annotate 4 classes in YOLO format (<code className="font-mono-tabular">0: crack</code>, <code className="font-mono-tabular">1: corrosion</code>, <code className="font-mono-tabular">2: scratch</code>, <code className="font-mono-tabular">3: coating_damage</code>) plus 15–20% clean background weld negatives to suppress false positives.
              </p>
            </div>

            <div>
              <h3 className="font-semibold text-slate-900 mb-1">02. Preventing Spatial Data Leakage</h3>
              <p>
                Adjacent rover video frames share identical weld geometry and lighting. Random frame-level splits leak near-duplicate images from train into test and inflate mAP artificially. <code className="font-mono-tabular">split_dataset_by_group()</code> groups all frames by <code className="font-mono-tabular">segment_group_id</code> (pipe spool or inspection run) and asserts zero group overlap across train (70%), validation (15%), and held-out test (15%).
              </p>
            </div>

            <div>
              <h3 className="font-semibold text-slate-900 mb-1">03. Supplying Trained YOLO Weights</h3>
              <pre className="bg-slate-950 text-slate-100 p-3 rounded font-mono-tabular text-[11px] overflow-x-auto">
{`# Train Ultralytics YOLO and evaluate on held-out test split
python3 -c "from pipeline_rover_ai.train_pipeline import train_yolo_model; train_yolo_model('pipeline_rover_ai/dataset/data.yaml')"

# Copy best weights to configured detector path:
cp models/runs/pipeline_defect_detector/weights/best.pt pipeline_rover_ai/models/pipeline_yolo.pt`}
              </pre>
            </div>
          </div>
        </div>

        {/* Interactive FP/FN Evaluation Calculator + Model Limitations */}
        <div className="lg:col-span-5 space-y-5">
          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">False Positive / False Negative Tradeoff Evaluator</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Interactive calculator matching <code className="font-mono-tabular">evaluate_predictions()</code> in <code className="font-mono-tabular">train_pipeline.py</code>.
              </p>
            </div>

            <div className="grid grid-cols-3 gap-3 text-xs">
              <label className="block">
                <span className="text-slate-600 block mb-1">True Positives</span>
                <input
                  type="number"
                  min={0}
                  value={tp}
                  onChange={(e) => setTp(Math.max(0, Number(e.target.value)))}
                  className="w-full border border-slate-300 rounded px-2.5 py-1.5 font-mono-tabular text-slate-900"
                />
              </label>
              <label className="block">
                <span className="text-slate-600 block mb-1">False Positives</span>
                <input
                  type="number"
                  min={0}
                  value={fp}
                  onChange={(e) => setFp(Math.max(0, Number(e.target.value)))}
                  className="w-full border border-slate-300 rounded px-2.5 py-1.5 font-mono-tabular text-slate-900"
                />
              </label>
              <label className="block">
                <span className="text-slate-600 block mb-1">False Negatives</span>
                <input
                  type="number"
                  min={0}
                  value={fn}
                  onChange={(e) => setFn(Math.max(0, Number(e.target.value)))}
                  className="w-full border border-slate-300 rounded px-2.5 py-1.5 font-mono-tabular text-slate-900"
                />
              </label>
            </div>

            <div className="grid grid-cols-3 gap-3 border-t border-slate-100 pt-3">
              <div>
                <span className="text-xs text-slate-500 block">Precision</span>
                <span className="text-lg font-semibold font-mono-tabular text-slate-900">
                  {(metrics.precision * 100).toFixed(1)}%
                </span>
              </div>
              <div>
                <span className="text-xs text-slate-500 block">Recall</span>
                <span className="text-lg font-semibold font-mono-tabular text-slate-900">
                  {(metrics.recall * 100).toFixed(1)}%
                </span>
              </div>
              <div>
                <span className="text-xs text-slate-500 block">F1 Score</span>
                <span className="text-lg font-semibold font-mono-tabular text-slate-900">
                  {(metrics.f1 * 100).toFixed(1)}%
                </span>
              </div>
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-2.5 text-xs text-slate-700">
            <h2 className="text-sm font-semibold text-slate-900">Documented Model Limitations</h2>
            <ul className="list-disc pl-4 space-y-1.5">
              <li>Heavy crude residue, mud, or condensation can mask hairline cracks and elevate false negatives.</li>
              <li>Specular glare on wet coatings can trigger false-positive scratch candidates; use calibrated rover diffusers.</li>
              <li>Optical RGB vision detects surface anomalies only—wall thinning and subsurface stress cracking require ultrasonic/MFL NDT verification.</li>
              <li>Metric defect sizing requires camera intrinsic calibration and fixed rover standoff distance.</li>
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}
