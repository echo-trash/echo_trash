"""Ultralytics YOLO-Seg perceptor (YOLOv8n / YOLO11n / YOLO26n compatible)."""
from __future__ import annotations

from typing import List

import cv2
import numpy as np

from .base import BaseSegPerceptor, RawDetection


class YoloSegPerceptor(BaseSegPerceptor):
    """Adapter for Ultralytics YOLO instance segmentation checkpoints (.pt)."""

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        target_class_name: str = "trash_bag",
        device: str = "cuda",
        imgsz: int = 640,
    ) -> None:
        super().__init__(model_path, conf_threshold, target_class_name, device)
        self.imgsz = int(imgsz)
        self._model = None

    def load(self) -> None:
        if self._loaded:
            return
        from ultralytics import YOLO
        self._model = YOLO(self.model_path)
        self._loaded = True

    def predict_raw(self, rgb_u8: np.ndarray) -> List[RawDetection]:
        if not self._loaded:
            self.load()
        h, w = rgb_u8.shape[:2]
        bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        results = self._model.predict(
            bgr,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not results or results[0].masks is None or results[0].boxes is None:
            return []

        r0 = results[0]
        names = r0.names or {}
        masks_np = r0.masks.data.cpu().numpy()
        boxes_xyxy = r0.boxes.xyxy.cpu().numpy()
        confs = r0.boxes.conf.cpu().numpy()
        clss = r0.boxes.cls.cpu().numpy().astype(int)

        out: List[RawDetection] = []
        for i in range(len(confs)):
            m = masks_np[i]
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            mask_bool = m > 0.5
            x1, y1, x2, y2 = [int(round(v)) for v in boxes_xyxy[i]]
            cid = int(clss[i])
            cname = str(names.get(cid, f"cls_{cid}"))
            out.append(
                RawDetection(
                    mask=mask_bool,
                    conf=float(confs[i]),
                    class_id=cid,
                    class_name=cname,
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )
        return out
