"""AI model development pipeline: leakage-free splits, YOLO training, evaluation, and error analysis."""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

logger = logging.getLogger(__name__)

PIPELINE_CLASSES = ["crack", "corrosion", "scratch", "coating_damage"]


@dataclass
class SampleRecord:
    image_path: str
    label_path: str
    segment_group_id: str  # Pipe spool, weld ID, or inspection run ID to prevent spatial leakage


@dataclass
class EvaluationSummary:
    total_samples: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1_score: float
    per_class_metrics: Dict[str, Dict[str, float]]


def split_dataset_by_group(
    samples: Sequence[SampleRecord],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[SampleRecord]]:
    """Split samples into train/val/test without data leakage across pipeline segments.

    Adjacent frames from the same inspection video or pipe spool share lighting,
    background textures, and defect geometry. Grouping by `segment_group_id`
    ensures frames from the same pipe segment never appear in both train and test.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")

    grouped: Dict[str, List[SampleRecord]] = {}
    for sample in samples:
        grouped.setdefault(sample.segment_group_id, []).append(sample)

    group_ids = sorted(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    total = len(samples)
    train_target = total * train_ratio
    val_target = total * val_ratio

    splits: Dict[str, List[SampleRecord]] = {"train": [], "val": [], "test": []}
    for gid in group_ids:
        grp = grouped[gid]
        if len(splits["train"]) < train_target:
            splits["train"].extend(grp)
        elif len(splits["val"]) < val_target:
            splits["val"].extend(grp)
        else:
            splits["test"].extend(grp)

    # Guarantee zero group overlap across splits
    assert_no_group_leakage(splits)
    return splits


def assert_no_group_leakage(splits: Dict[str, Sequence[SampleRecord]]) -> None:
    """Verify no `segment_group_id` appears in more than one split."""
    train_groups = {s.segment_group_id for s in splits.get("train", [])}
    val_groups = {s.segment_group_id for s in splits.get("val", [])}
    test_groups = {s.segment_group_id for s in splits.get("test", [])}

    if train_groups & val_groups or train_groups & test_groups or val_groups & test_groups:
        raise AssertionError("Data leakage detected: segment_group_id overlaps across dataset splits.")


def evaluate_predictions(
    ground_truth_labels: Sequence[str],
    predicted_labels: Sequence[str],
    classes: Iterable[str] = PIPELINE_CLASSES,
) -> EvaluationSummary:
    """Compute TP, FP, FN, Precision, Recall, and F1 per defect class."""
    if len(ground_truth_labels) != len(predicted_labels):
        raise ValueError("Ground truth and predicted label lists must have identical length.")

    class_list = list(classes)
    per_class: Dict[str, Dict[str, float]] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for cls in class_list:
        tp = sum(1 for gt, pr in zip(ground_truth_labels, predicted_labels) if gt == cls and pr == cls)
        fp = sum(1 for gt, pr in zip(ground_truth_labels, predicted_labels) if gt != cls and pr == cls)
        fn = sum(1 for gt, pr in zip(ground_truth_labels, predicted_labels) if gt == cls and pr != cls)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        per_class[cls] = {
            "tp": float(tp),
            "fp": float(fp),
            "fn": float(fn),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn

    overall_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    overall_f1 = (
        (2 * overall_prec * overall_rec) / (overall_prec + overall_rec)
        if (overall_prec + overall_rec) > 0
        else 0.0
    )

    return EvaluationSummary(
        total_samples=len(ground_truth_labels),
        true_positives=total_tp,
        false_positives=total_fp,
        false_negatives=total_fn,
        precision=round(overall_prec, 4),
        recall=round(overall_rec, 4),
        f1_score=round(overall_f1, 4),
        per_class_metrics=per_class,
    )


def write_yolo_data_yaml(dataset_root: str, output_yaml: str = "dataset/data.yaml") -> str:
    """Write an Ultralytics YOLO dataset descriptor YAML."""
    os.makedirs(os.path.dirname(os.path.abspath(output_yaml)), exist_ok=True)
    abs_root = os.path.abspath(dataset_root)
    lines = [
        f"path: {abs_root}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(PIPELINE_CLASSES)}",
        "names:",
    ]
    for idx, name in enumerate(PIPELINE_CLASSES):
        lines.append(f"  {idx}: {name}")
    with open(output_yaml, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return output_yaml


def train_yolo_model(
    data_yaml: str = "dataset/data.yaml",
    base_weights: str = "yolov8n.pt",
    epochs: int = 80,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "models/runs",
) -> str:
    """Launch Ultralytics YOLO training and validate on held-out test split."""
    from ultralytics import YOLO  # type: ignore

    model = YOLO(base_weights)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name="pipeline_defect_detector",
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,
        degrees=10.0,
        flipud=0.0,
        fliplr=0.5,
    )
    val_metrics = model.val(data=data_yaml, split="test")
    logger.info("Test mAP50-95: %s", getattr(val_metrics, "box", None))
    return str(getattr(results, "save_dir", project))
