"""Abstract base class for 2D-to-3D instance segmentation perceptors."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class RawDetection:
    """Model-agnostic 2D instance segmentation prediction."""
    mask: np.ndarray                 # (H, W) bool
    conf: float
    class_id: int
    class_name: str
    bbox_xyxy: Tuple[int, int, int, int]


@dataclass
class SegmentationResult:
    """3D-lifted segmentation result for a single target instance."""
    mask: np.ndarray                 # (H, W) bool
    eroded_mask: np.ndarray          # (H, W) bool
    points_world: np.ndarray         # (N, 3) float64
    points_base: np.ndarray          # (N, 3) float64
    conf: float
    class_name: str
    centroid_world: np.ndarray       # (3,) float64
    centroid_base: np.ndarray        # (3,) float64


class BaseSegPerceptor(ABC):
    """Common interface for YOLO-Seg and RF-DETR-Seg perceptors."""

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        target_class_name: str = "trash_bag",
        device: str = "cuda",
    ) -> None:
        self.model_path = str(model_path)
        self.conf_threshold = float(conf_threshold)
        self.target_class_name = str(target_class_name)
        self.device = str(device)
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @abstractmethod
    def load(self) -> None:
        """Load model weights into memory."""

    @abstractmethod
    def predict_raw(self, rgb_u8: np.ndarray) -> List[RawDetection]:
        """Run 2D instance segmentation on an (H, W, 3) RGB uint8 image."""

    def filter_target(self, dets: List[RawDetection]) -> List[RawDetection]:
        """Return detections matching target_class_name above conf_threshold."""
        target = self.target_class_name.lower()
        return [
            d for d in dets
            if d.class_name.lower() == target and d.conf >= self.conf_threshold
        ]
