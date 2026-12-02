"""Unit tests for BaseSegPerceptor interface, filtering, and factory dispatch."""
from __future__ import annotations

import numpy as np

from echo_trash_perception.perceptors.base import BaseSegPerceptor, RawDetection
from echo_trash_perception.perceptors.factory import create_perceptor
from echo_trash_perception.perceptors.rfdetr_perceptor import (
    RfDetrSegPerceptor,
    infer_rfdetr_variant,
)
from echo_trash_perception.perceptors.yolo_perceptor import YoloSegPerceptor


class _MockPerceptor(BaseSegPerceptor):
    def load(self) -> None:
        self._loaded = True

    def predict_raw(self, rgb_u8: np.ndarray):
        h, w = rgb_u8.shape[:2]
        m1 = np.zeros((h, w), dtype=bool)
        m1[10:30, 10:30] = True
        m2 = np.zeros((h, w), dtype=bool)
        m2[40:60, 40:60] = True
        return [
            RawDetection(mask=m1, conf=0.95, class_id=2, class_name="parcel_box", bbox_xyxy=(10, 10, 30, 30)),
            RawDetection(mask=m2, conf=0.82, class_id=1, class_name="trash_bag", bbox_xyxy=(40, 40, 60, 60)),
            RawDetection(mask=m2, conf=0.10, class_id=1, class_name="trash_bag", bbox_xyxy=(40, 40, 60, 60)),
        ]


def test_filter_target_excludes_distractor_and_low_conf():
    p = _MockPerceptor("mock.pt", conf_threshold=0.25, target_class_name="trash_bag")
    p.load()
    assert p.is_loaded
    dets = p.predict_raw(np.zeros((80, 80, 3), dtype=np.uint8))
    filtered = p.filter_target(dets)
    assert len(filtered) == 1
    assert filtered[0].class_name == "trash_bag"
    assert filtered[0].conf == 0.82


def test_factory_dispatch_and_rfdetr_variant_detection():
    p_yolo = create_perceptor("yolov8n-seg.pt")
    assert isinstance(p_yolo, YoloSegPerceptor)

    p_detr_nano = create_perceptor("rf-detr-seg-nano.pth")
    assert isinstance(p_detr_nano, RfDetrSegPerceptor)
    assert p_detr_nano.variant == "nano"

    p_detr_explicit = create_perceptor("checkpoint_best_ema.pth", rfdetr_variant="nano")
    assert isinstance(p_detr_explicit, RfDetrSegPerceptor)
    assert p_detr_explicit.variant == "nano"
    assert infer_rfdetr_variant("rfdetr_seg_small_best.pth") == "small"
