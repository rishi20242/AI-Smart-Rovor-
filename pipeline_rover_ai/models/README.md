# Trained Model Weights Directory

Place your trained Ultralytics YOLO `.pt` weights here as:

```
models/pipeline_yolo.pt
```

Or update `detector.model_path` in `config.yaml` to point to a custom weights file.

## Placeholder Behavior
If `models/pipeline_yolo.pt` is absent, `detector.py` automatically activates a clearly marked OpenCV edge/color heuristic placeholder (`is_placeholder=True`) so the inspection pipeline can be verified end-to-end without fabricating YOLO accuracy.
