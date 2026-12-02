"""Evaluation metrics, benchmark runner, and presentation report generator."""
from .metrics import (
    compute_mask_iou_matrix,
    evaluate_records,
    slice_metrics,
    tune_thresholds,
)

__all__ = [
    "compute_mask_iou_matrix",
    "evaluate_records",
    "tune_thresholds",
    "slice_metrics",
]
