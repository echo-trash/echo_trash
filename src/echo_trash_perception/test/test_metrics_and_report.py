"""Unit tests for mask IoU metrics, threshold tuning, slicing, and report generation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from echo_trash_perception.evaluation.metrics import (
    compute_mask_iou_matrix,
    evaluate_records,
    slice_metrics,
    tune_thresholds,
)
from echo_trash_perception.evaluation.report_generator import generate_benchmark_report


def test_mask_iou_metrics_and_slicing():
    m_gt = np.zeros((1, 20, 20), dtype=bool)
    m_gt[0, 5:15, 5:15] = True
    m_pr = np.zeros((2, 20, 20), dtype=bool)
    m_pr[0, 5:15, 5:15] = True   # IoU = 1.0
    m_pr[1, 0:5, 0:5] = True     # IoU = 0.0 (FP)

    iou = compute_mask_iou_matrix(m_gt, m_pr)
    assert iou.shape == (1, 2)
    assert abs(float(iou[0, 0]) - 1.0) < 1e-6
    assert abs(float(iou[0, 1]) - 0.0) < 1e-6

    recs = [
        {
            "view_type": "topdown", "clutter_tier": "tier0_isolated", "bag_pose": "standing",
            "gt_cls": [0], "pred_cls": [0, 0], "pred_conf": [0.85, 0.20],
            "iou_matrix": iou.tolist(),
        },
        {
            "view_type": "scan", "clutter_tier": "tier3_empty", "bag_pose": "none",
            "gt_cls": [], "pred_cls": [0], "pred_conf": [0.15],
            "iou_matrix": [],
        },
    ]
    thrs, val_m = tune_thresholds(recs)
    assert thrs["trash_bag"] >= 0.25
    assert val_m["trash_bag"]["tp"] == 1
    assert val_m["trash_bag"]["fp"] == 0
    assert val_m["trash_bag"]["f1"] == 1.0

    sl = slice_metrics(recs, thrs)
    assert sl["by_view"]["topdown"]["f1"] == 1.0
    assert sl["by_tier"]["tier3_empty"]["fp"] == 0


def test_report_generator_outputs_markdown_csv_and_charts(tmp_path: Path):
    dummy = {
        "model_name": "yolov8n-seg",
        "dataset_version": "v1",
        "weights": "best.pt",
        "model_size_mb": 6.5,
        "peak_vram_mb": 320.0,
        "latency_median_ms": 5.2,
        "latency_p95_ms": 6.8,
        "fps": 192.3,
        "thresholds": {"trash_bag": 0.35},
        "test_metrics": {
            "trash_bag": {"precision": 0.90, "recall": 0.85, "f1": 0.874, "mean_iou": 0.82, "tp": 17, "fp": 2, "fn": 3},
        },
        "macro_f1": 0.85,
        "slices": {
            "by_view": {"scan": {"f1": 0.92}, "topdown": {"f1": 0.84}, "tilted": {"f1": 0.86}},
            "by_tier": {"tier0_isolated": {"f1": 0.95}, "tier3_empty": {"f1": 1.0, "fp": 0}},
            "by_pose": {"standing": {"f1": 0.90}, "fallen": {"f1": 0.80}},
        },
        "overlays": {},
    }
    jpath = tmp_path / "yolov8n.json"
    jpath.write_text(json.dumps(dummy), encoding="utf-8")

    md = generate_benchmark_report(
        result_jsons=[jpath],
        out_dir=tmp_path / "report",
        history_csv=tmp_path / "history.csv",
        dataset_version="v1",
    )
    assert md.is_file()
    assert (tmp_path / "history.csv").is_file()
    assert (tmp_path / "report/chart_viewpoint_f1.png").is_file()
    assert (tmp_path / "report/chart_tier_f1.png").is_file()
    assert (tmp_path / "report/chart_speed_accuracy.png").is_file()
