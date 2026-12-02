"""RF-DETR-Seg perceptor supporting Nano / Small / Medium / Large checkpoints."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from .base import BaseSegPerceptor, RawDetection

DEFAULT_CLASS_NAMES: Dict[int, str] = {
    1: "trash_bag",
    2: "parcel_box",
    3: "fire_extinguisher",
    4: "bicycle",
}


def infer_rfdetr_variant(model_path: str, explicit_variant: Optional[str] = None) -> str:
    """Detect RF-DETR-Seg size variant from explicit arg, checkpoint args, or filename."""
    if explicit_variant:
        return explicit_variant.lower()
    low = Path(model_path).name.lower()
    for key in ("nano", "small", "medium", "large", "xlarge", "2xlarge"):
        if key in low:
            return key
    # Check checkpoint metadata if available
    try:
        import torch
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        args = ckpt.get("args", None)
        if args is not None:
            enc = str(getattr(args, "encoder", "") or (args.get("encoder", "") if isinstance(args, dict) else "")).lower()
            res = int(getattr(args, "resolution", 0) or (args.get("resolution", 0) if isinstance(args, dict) else 0))
            if res and res <= 360:
                return "nano"
            if res and res <= 400:
                return "small"
            if res and res <= 460:
                return "medium"
            if "small" in enc and res >= 480:
                return "large"
    except Exception:
        pass
    return "large"


class RfDetrSegPerceptor(BaseSegPerceptor):
    """Adapter for RF-DETR instance segmentation checkpoints (.pth/.pt)."""

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        target_class_name: str = "trash_bag",
        device: str = "cuda",
        variant: Optional[str] = None,
        class_names: Optional[Dict[int, str]] = None,
    ) -> None:
        super().__init__(model_path, conf_threshold, target_class_name, device)
        self.variant = infer_rfdetr_variant(model_path, variant)
        self.class_names = dict(class_names or DEFAULT_CLASS_NAMES)
        self._model = None

    def load(self) -> None:
        if self._loaded:
            return
        from rfdetr import (
            RFDETRSegLarge,
            RFDETRSegMedium,
            RFDETRSegNano,
            RFDETRSegSmall,
        )

        cls_map = {
            "nano": RFDETRSegNano,
            "small": RFDETRSegSmall,
            "medium": RFDETRSegMedium,
            "large": RFDETRSegLarge,
        }
        model_cls = cls_map.get(self.variant, RFDETRSegLarge)
        self._model = model_cls(pretrain_weights=self.model_path)
        self._loaded = True

    def predict_raw(self, rgb_u8: np.ndarray) -> List[RawDetection]:
        if not self._loaded:
            self.load()
        h, w = rgb_u8.shape[:2]
        pil_img = Image.fromarray(rgb_u8)
        pred = self._model.predict(pil_img, threshold=self.conf_threshold)

        if pred is None or len(pred) == 0 or getattr(pred, "mask", None) is None:
            return []

        raw_names = pred.data.get("class_name", None) if hasattr(pred, "data") and isinstance(pred.data, dict) else None
        out: List[RawDetection] = []
        for i in range(len(pred)):
            m = pred.mask[i]
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            else:
                m = m.astype(bool)
            x1, y1, x2, y2 = [int(round(v)) for v in pred.xyxy[i]]
            cid = int(pred.class_id[i]) if pred.class_id is not None else -1
            if raw_names is not None and i < len(raw_names):
                cname = str(raw_names[i])
            else:
                cname = self.class_names.get(cid, f"cls_{cid}")
            out.append(
                RawDetection(
                    mask=m,
                    conf=float(pred.confidence[i]),
                    class_id=cid,
                    class_name=cname,
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )
        return out
