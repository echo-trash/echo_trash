"""M2 세그멘테이션 인식기 추상 인터페이스 (`BaseSegPerceptor`).

- YOLO(`YoloSegPerceptor`), RF-DETR(`RfDetrSegPerceptor`), 추후 신규 모델 모두
  `load()`와 `predict_raw(rgb_u8)`만 구현하면 공통 후처리(`detect()`)를 그대로 상속받는다.
- 2D 시각화(`yolo_view.py`)는 `predict_raw()`를, 3D 파지(`nav_vision_bridge.py`, `yolo_detect.py`,
  추후 ROS 2 노드)는 `detect()`를 호출해 모델 교체 시 호출부 수정이 0줄이 되도록 분리한다.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

from .config import PerceptionConfig
from .perception_yolo import SegmentationResult, extract_segmentation_points
from .sensor_interface import SensorFrame
from .transforms import transform_points


@dataclass
class RawDetection:
    """모델 독립 2D 세그멘테이션 단일 검출 결과."""

    mask: np.ndarray                      # (H, W) bool
    conf: float                           # 신뢰도 [0, 1]
    class_id: int                         # 모델 내부 클래스 ID
    class_name: str                       # 클래스 이름 (예: "trash_bag", "parcel_box")
    bbox_xyxy: Tuple[int, int, int, int]  # (x1, y1, x2, y2)


class BaseSegPerceptor(ABC):
    """모든 M2 세그멘테이션 인식기의 추상 베이스 클래스."""

    def __init__(
        self,
        cfg: PerceptionConfig,
        target_class_name: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.target_class_name = target_class_name

    @abstractmethod
    def load(self) -> None:
        """모델 가중치 로드 (멱등성 보장)."""

    @abstractmethod
    def predict_raw(self, rgb_u8: np.ndarray) -> List[RawDetection]:
        """(H, W, 3) RGB uint8 이미지에서 모든 2D 검출 후보(RawDetection) 반환."""

    def detect(
        self,
        frame: SensorFrame,
        target_xy_world: Optional[Tuple[float, float]] = None,
        target_radius_m: float = 0.25,
    ) -> Optional[SegmentationResult]:
        """공통 3D 후처리: 클래스 필터 -> 배경 페널티 -> 침식/IQR -> 바닥 위 점군 검증 -> 근접 봉투 선택."""
        import cv2

        self.load()
        H, W = frame.rgb_u8.shape[:2]
        raw_dets = self.predict_raw(frame.rgb_u8)
        if not raw_dets:
            return None

        candidates = []
        for det in raw_dets:
            if self.target_class_name and det.class_name != self.target_class_name:
                continue
            if self.cfg.target_class_ids and det.class_id not in self.cfg.target_class_ids:
                continue
            area = float(np.sum(det.mask))
            bg_pen = 0.2 if area > (0.45 * H * W) else 1.0
            candidates.append((det.conf * bg_pen, det))
        candidates.sort(key=lambda x: x[0], reverse=True)

        first_ok, near_best = None, None
        for _, det in candidates:
            m_raw = det.mask
            if m_raw.shape != (H, W):
                m_raw = cv2.resize(m_raw.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
            seg = extract_segmentation_points(
                frame=frame,
                raw_mask=m_raw,
                cfg=self.cfg,
                conf=det.conf,
                class_id=det.class_id,
                bbox_xyxy=det.bbox_xyxy,
            )
            if seg is None or len(seg.pts_opt) < self.cfg.min_eroded_pixels:
                continue
            pts_w = transform_points(frame.T_world_cam_opt, seg.pts_opt)
            if int(np.sum(pts_w[:, 2] >= 0.05)) < self.cfg.min_eroded_pixels:
                continue
            if target_xy_world is None:
                return seg
            if first_ok is None:
                first_ok = seg
            d = float(np.linalg.norm(np.median(pts_w[:, :2], axis=0) - np.asarray(target_xy_world, dtype=np.float64)))
            if d <= target_radius_m and (near_best is None or d < near_best[0]):
                near_best = (d, seg)

        if near_best is not None:
            return near_best[1]
        return first_ok
