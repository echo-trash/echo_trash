"""Factory for creating YOLO-Seg or RF-DETR-Seg perceptors by weight path."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import BaseSegPerceptor
from .rfdetr_perceptor import RfDetrSegPerceptor
from .yolo_perceptor import YoloSegPerceptor


def create_perceptor(
    model_path: str,
    conf_threshold: float = 0.25,
    target_class_name: str = "trash_bag",
    device: str = "cuda",
    rfdetr_variant: Optional[str] = None,
) -> BaseSegPerceptor:
    """Dispatch perceptor implementation from checkpoint filename/extension."""
    p = Path(model_path)
    low = p.name.lower()
    if p.suffix.lower() == ".pth" or "rfdetr" in low or "rf-detr" in low or "detr" in low:
        return RfDetrSegPerceptor(
            model_path=str(p),
            conf_threshold=conf_threshold,
            target_class_name=target_class_name,
            device=device,
            variant=rfdetr_variant,
        )
    return YoloSegPerceptor(
        model_path=str(p),
        conf_threshold=conf_threshold,
        target_class_name=target_class_name,
        device=device,
    )
