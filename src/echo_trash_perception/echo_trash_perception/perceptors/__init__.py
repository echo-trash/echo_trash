"""Segmentation perceptor interfaces and implementations (YOLO & RF-DETR)."""
from .base import BaseSegPerceptor, RawDetection, SegmentationResult
from .factory import create_perceptor
from .rfdetr_perceptor import RfDetrSegPerceptor
from .yolo_perceptor import YoloSegPerceptor

__all__ = [
    "BaseSegPerceptor",
    "RawDetection",
    "SegmentationResult",
    "YoloSegPerceptor",
    "RfDetrSegPerceptor",
    "create_perceptor",
]
