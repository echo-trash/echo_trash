"""M2 어댑터: perception_rfdetr — BaseSegPerceptor를 상속하는 RF-DETR-Seg-L 구현체 + 팩토리."""

from __future__ import annotations

from typing import Any, List, Optional
import numpy as np

from .config import PerceptionConfig
from .perception_base import BaseSegPerceptor, RawDetection
from .perception_yolo import YoloSegPerceptor


class RfDetrSegPerceptor(BaseSegPerceptor):
    """RF-DETR-Seg-L 기반 M2 인식기 (BaseSegPerceptor 상속)."""

    def __init__(
        self,
        cfg: PerceptionConfig,
        weights_path: Optional[str] = None,
        target_class_name: str = "trash_bag",
        model_override: Optional[Any] = None,
    ) -> None:
        super().__init__(cfg=cfg, target_class_name=target_class_name)
        self.weights_path = str(weights_path or cfg.yolo_model_path)
        self._model = model_override

    def _detect_variant(self) -> str:
        low = self.weights_path.lower()
        for key in ("nano", "small", "medium", "large"):
            if key in low:
                return key
        try:
            import torch
            ckpt = torch.load(self.weights_path, map_location="cpu", weights_only=False)
            args = ckpt.get("args", None)
            res = int(getattr(args, "resolution", 0) or (args.get("resolution", 0) if isinstance(args, dict) else 0))
            if res and res <= 360:
                return "nano"
            if res and res <= 400:
                return "small"
            if res and res <= 460:
                return "medium"
        except Exception:
            pass
        return "large"

    def load(self) -> None:
        if self._model is not None:
            return
        from rfdetr import RFDETRSegLarge, RFDETRSegMedium, RFDETRSegNano, RFDETRSegSmall

        cls_map = {
            "nano": RFDETRSegNano,
            "small": RFDETRSegSmall,
            "medium": RFDETRSegMedium,
            "large": RFDETRSegLarge,
        }
        variant = self._detect_variant()
        self._model = cls_map[variant](pretrain_weights=self.weights_path)

    def predict_raw(self, rgb_u8: np.ndarray) -> List[RawDetection]:
        from PIL import Image

        self.load()
        pred = self._model.predict(Image.fromarray(rgb_u8), threshold=float(self.cfg.conf_threshold))
        if pred is None or pred.mask is None or len(pred.mask) == 0:
            return []

        raw_names = [str(n) for n in pred.data.get("class_name", [])]
        confs = np.asarray(pred.confidence, dtype=np.float64)
        xyxys = np.asarray(pred.xyxy, dtype=np.float64)
        masks_np = np.asarray(pred.mask)

        out: List[RawDetection] = []
        for i in range(len(masks_np)):
            cname = raw_names[i] if i < len(raw_names) else ""
            out.append(
                RawDetection(
                    mask=masks_np[i] > 0.5,
                    conf=float(confs[i]),
                    class_id=0,
                    class_name=cname,
                    bbox_xyxy=tuple(int(v) for v in xyxys[i].tolist()),
                )
            )
        return out


def create_perceptor(cfg: PerceptionConfig) -> Any:
    """모델 경로 확장자(.pth / rfdetr)에 따라 RF-DETR 또는 YOLO 인식기를 자동 생성."""
    p = str(cfg.yolo_model_path).lower()
    if p.endswith(".pth") or "rfdetr" in p or "rf-detr" in p:
        return RfDetrSegPerceptor(cfg)
    return YoloSegPerceptor(cfg)
