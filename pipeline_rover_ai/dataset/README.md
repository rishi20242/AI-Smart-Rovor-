# Dataset Collection & Labeling Guide

## 1. Field Acquisition Protocol
- Capture frames at 5–10 FPS under varied illumination (LED floodlight, overcast daylight, shadow transitions) across distinct pipe spools (`segment_group_id`).
- Record raw uncompressed or high-bitrate frames before applying CLAHE/gamma enhancement.
- Log the `segment_group_id` (pipe joint or inspection run ID) for every frame so `train_pipeline.py` can prevent data leakage across train/validation/test splits.

## 2. Class Taxonomy (YOLO Format)
| Class ID | Name | Visual Criteria |
| --- | --- | --- |
| 0 | `crack` | Sharp linear or branching fracture along base metal or heat-affected weld zone |
| 1 | `corrosion` | Localized rust scale, pitting clusters, or oxide discoloration |
| 2 | `scratch` | Mechanical gouge or directional abrasion interrupting outer coating |
| 3 | `coating_damage` | Blistering, peeling, or delaminated FBE/epoxy exposing bare substrate |

## 3. Labeling Instructions
1. Use CVAT, Label Studio, or Roboflow exporting YOLO v8/v11 `.txt` annotations (`class_id x_center y_center width height`, normalized `[0, 1]`).
2. Draw tight bounding boxes around the full defect extent, including crack tips.
3. Exclude specular glare, weld spatter, and harmless water streaks from defect boxes; include clean weld negatives in training (~15–20% background frames) to reduce false positives.
4. Run `split_dataset_by_group()` in `train_pipeline.py` before placing images into `images/train`, `images/val`, and `images/test`.
