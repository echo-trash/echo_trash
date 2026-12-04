"""M2: perception_yolo — YOLO-Seg 추론, 적응형 마스크 침식, IQR 아웃라이어 제거 (Algo 1).

핵심 알고리즘 (파지_알고리즘_포함.md Algo 1):
1. YOLO-Seg로 대상 물체 마스크 검출 (타겟 클래스·신뢰도 필터링)
2. 적응형 침식(Adaptive Erosion):
   - k = clip(int(min(mask_w, mask_h) * 0.12), 3, 9) (홀수)
   - 침식 후 픽셀이 min_eroded_pixels(30px) 미만이면 침식 전 마스크로 폴백
3. 유효 깊이 필터링(0.52m < z < 4.0m) + Optical 3D 역투영 + 깊이 IQR 아웃라이어 제거
4. 침식 전/후 마스크 비교 오버레이 이미지 저장 유틸리티 제공
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

from .config import PerceptionConfig
from .sensor_interface import SensorFrame
from .transforms import backproject_depth_to_optical, transform_points


@dataclass
class SegmentationResult:
    """M2 출력 스키마: 정제된 마스크 및 Optical 프레임 유효 3D 점군."""

    raw_mask: np.ndarray          # (H, W) bool 원본 YOLO-Seg 마스크
    eroded_mask: np.ndarray       # (H, W) bool 적응형 침식 후 마스크
    valid_depth_mask: np.ndarray  # (H, W) bool 침식 + 유효 깊이 + IQR 통과 픽셀 마스크
    erode_kernel_px: int          # 실제 적용된 홀수 침식 커널 크기 (px)
    used_fallback: bool           # 침식 후 픽셀 부족으로 원본 마스크 폴백 여부
    pts_opt: np.ndarray           # (N, 3) float64 Optical 프레임 정제 3D 점군 (m)
    depth_min_m: float            # 유효 깊이 최솟값 (m)
    depth_p25_m: float            # 유효 깊이 하위 25% 백분위수 (물체 상단 대표 깊이, m)
    depth_median_m: float         # 유효 깊이 중앙값 (m)
    depth_max_m: float            # 유효 깊이 최댓값 (m)
    conf: float                   # YOLO 검출 신뢰도
    class_id: int                 # 검출 클래스 ID
    bbox_xyxy: Tuple[int, int, int, int]  # (x1, y1, x2, y2)


def adaptive_erode_mask(
    raw_mask: np.ndarray,
    cfg: PerceptionConfig,
) -> Tuple[np.ndarray, int, bool]:
    """물체 크기에 비례한 적응형 침식(k = clip(int(min(w,h)*0.12), 3, 9), 홀수) + 소실 폴백."""
    import cv2

    m = np.asarray(raw_mask, dtype=bool)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return m.copy(), 0, True

    mask_w = int(xs.max() - xs.min() + 1)
    mask_h = int(ys.max() - ys.min() + 1)
    k_raw = int(min(mask_w, mask_h) * cfg.erode_size_ratio)
    k = int(np.clip(k_raw, cfg.erode_kernel_min_px, cfg.erode_kernel_max_px))
    if k % 2 == 0:
        k = max(cfg.erode_kernel_min_px, k - 1)
        if k % 2 == 0:
            k += 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded = cv2.erode(m.astype(np.uint8), kernel, iterations=1) > 0
    if int(np.sum(eroded)) < cfg.min_eroded_pixels:
        return m.copy(), k, True
    return eroded, k, False


def filter_points_iqr(
    pts_opt: np.ndarray,
    us: np.ndarray,
    vs: np.ndarray,
    iqr_mult: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """깊이(Optical Z) 분포 기준 IQR 아웃라이어 제거로 바닥/배경 혼입 픽셀 차단."""
    if len(pts_opt) < 10:
        return pts_opt, us, vs
    z = pts_opt[:, 2]
    q1, q3 = np.percentile(z, [25.0, 75.0])
    iqr = max(float(q3 - q1), 1e-4)
    lo = q1 - iqr_mult * iqr
    hi = q3 + iqr_mult * iqr
    keep = (z >= lo) & (z <= hi)
    if int(np.sum(keep)) < 10:
        return pts_opt, us, vs
    return pts_opt[keep], us[keep], vs[keep]


def extract_segmentation_points(
    frame: SensorFrame,
    raw_mask: np.ndarray,
    cfg: PerceptionConfig,
    conf: float = 1.0,
    class_id: int = 0,
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None,
) -> Optional[SegmentationResult]:
    """바이너리 마스크 + Aligned Depth 프레임 -> 적응형 침식 + IQR 정제 3D 점군 추출."""
    raw_b = np.asarray(raw_mask, dtype=bool)
    ys, xs = np.nonzero(raw_b)
    if len(xs) == 0:
        return None
    if bbox_xyxy is None:
        bbox_xyxy = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))

    eroded, k_px, used_fb = adaptive_erode_mask(raw_b, cfg)
    cand_mask = eroded & frame.valid_mask
    pts_opt, us, vs = backproject_depth_to_optical(frame.depth_m, frame.K, cand_mask)
    if len(pts_opt) == 0:
        return None

    pts_opt, us, vs = filter_points_iqr(pts_opt, us, vs, iqr_mult=cfg.iqr_multiplier)
    valid_depth_mask = np.zeros_like(raw_b, dtype=bool)
    valid_depth_mask[vs, us] = True

    z = pts_opt[:, 2]
    return SegmentationResult(
        raw_mask=raw_b,
        eroded_mask=eroded,
        valid_depth_mask=valid_depth_mask,
        erode_kernel_px=k_px,
        used_fallback=used_fb,
        pts_opt=pts_opt,
        depth_min_m=float(np.min(z)),
        depth_p25_m=float(np.percentile(z, cfg.depth_percentile_low)),
        depth_median_m=float(np.median(z)),
        depth_max_m=float(np.max(z)),
        conf=float(conf),
        class_id=int(class_id),
        bbox_xyxy=bbox_xyxy,
    )


def save_mask_comparison_image(
    rgb_u8: np.ndarray,
    seg: SegmentationResult,
    save_path: str | Path,
) -> np.ndarray:
    """침식 전(빨강 테두리/영역) vs 침식 후 유효 깊이(초록) 비교 이미지 저장."""
    import cv2

    vis = rgb_u8.copy()
    # 침식으로 잘려나간 외곽 테두리(Depth Bleeding 위험 구역) = 빨강
    removed = seg.raw_mask & (~seg.eroded_mask)
    vis[removed] = (vis[removed].astype(np.float32) * 0.4 + np.array([255, 40, 40]) * 0.6).astype(np.uint8)
    # 침식 후 유효 깊이 픽셀 = 초록
    vis[seg.valid_depth_mask] = (
        vis[seg.valid_depth_mask].astype(np.float32) * 0.55 + np.array([40, 230, 80]) * 0.45
    ).astype(np.uint8)

    x1, y1, x2, y2 = seg.bbox_xyxy
    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 220, 0), 2)
    txt = (
        f"conf={seg.conf:.2f} k={seg.erode_kernel_px}px n={len(seg.pts_opt)} "
        f"z_p25={seg.depth_p25_m:.3f}m z_med={seg.depth_median_m:.3f}m"
    )
    cv2.putText(vis, txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    return vis


class YoloSegPerceptor:
    """YOLO-Seg 기반 M2 인식기."""

    def __init__(self, cfg: PerceptionConfig) -> None:
        self.cfg = cfg
        self._model = None

    def load(self) -> None:
        from ultralytics import YOLO

        if self._model is None:
            self._model = YOLO(self.cfg.yolo_model_path)

    def predict_raw(self, rgb_u8: np.ndarray):
        """BaseSegPerceptor 호환 2D 검출 리스트(RawDetection) 반환."""
        import cv2
        from .perception_base import RawDetection

        self.load()
        H, W = rgb_u8.shape[:2]
        bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        results = self._model.predict(bgr, conf=self.cfg.conf_threshold, verbose=False)
        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            return []
        res0 = results[0]
        masks_np = res0.masks.data.cpu().numpy()
        boxes = res0.boxes
        names = getattr(self._model, "names", {}) or {}
        out = []
        for i in range(len(masks_np)):
            cid = int(boxes.cls[i].item())
            m = masks_np[i]
            if m.shape != (H, W):
                m = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
            out.append(
                RawDetection(
                    mask=m > 0.5,
                    conf=float(boxes.conf[i].item()),
                    class_id=cid,
                    class_name=str(names.get(cid, str(cid))),
                    bbox_xyxy=tuple(int(v) for v in boxes.xyxy[i].cpu().numpy().tolist()),
                )
            )
        return out

    def detect(
        self,
        frame: SensorFrame,
        target_xy_world: Optional[Tuple[float, float]] = None,
        target_radius_m: float = 0.25,
    ) -> Optional[SegmentationResult]:
        """SensorFrame에서 대상 물체 검출 후 정제된 SegmentationResult 반환.

        target_xy_world (12-02 jhk 통합): 한 구역에 봉투가 여러 개일 때 미션이 고른 봉투 근처(월드 XY)를 우선.
          조건을 통과한 후보 중 점군 중심이 target 에서 target_radius_m 안이고 가장 가까운 것.
          그런 후보가 없으면 원래 규칙(신뢰도 순 첫 번째)으로 되돌아감. None 이면 원래 동작 그대로.
        """
        import cv2

        self.load()
        H, W = frame.rgb_u8.shape[:2]
        # Ultralytics는 BGR numpy 입력 기준
        bgr = cv2.cvtColor(frame.rgb_u8, cv2.COLOR_RGB2BGR)
        results = self._model.predict(bgr, conf=self.cfg.conf_threshold, verbose=False)
        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            return None

        res0 = results[0]
        masks_np = res0.masks.data.cpu().numpy()
        boxes = res0.boxes

        # 모든 후보를 신뢰도(conf) 우선으로 정렬한 뒤,
        # 1) D455 Min-Z(>0.52m) 유효 깊이 존재 (손가락 오탐 차단)
        # 2) 월드 바닥 위(z >= 0.05m) 3D 물체 점이 실제로 존재 (복도 바닥 타일 오탐 차단)
        # 두 조건을 만족하는 첫 번째 진짜 물체 타겟 선택
        candidates = []
        for i in range(len(masks_np)):
            cid = int(boxes.cls[i].item())
            conf = float(boxes.conf[i].item())
            if self.cfg.target_class_ids and cid not in self.cfg.target_class_ids:
                continue
            area = float(np.sum(masks_np[i] > 0.5))
            # 화면의 45% 이상을 덮는 거대 배경(바닥 타일) 오탐은 우선순위 하향
            bg_pen = 0.2 if area > (0.45 * H * W) else 1.0
            score = conf * bg_pen
            candidates.append((score, i, conf, cid))
        candidates.sort(key=lambda x: x[0], reverse=True)

        first_ok, near_best = None, None
        for _, idx, conf, cid in candidates:
            m_raw = masks_np[idx]
            if m_raw.shape != (H, W):
                m_raw = cv2.resize(m_raw.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
            raw_mask = m_raw > 0.5
            xyxy = tuple(int(v) for v in boxes.xyxy[idx].cpu().numpy().tolist())
            seg = extract_segmentation_points(
                frame=frame,
                raw_mask=raw_mask,
                cfg=self.cfg,
                conf=conf,
                class_id=cid,
                bbox_xyxy=xyxy,
            )
            if seg is None or len(seg.pts_opt) < self.cfg.min_eroded_pixels:
                continue
            pts_w = transform_points(frame.T_world_cam_opt, seg.pts_opt)
            above_floor = int(np.sum(pts_w[:, 2] >= 0.05))
            if above_floor < self.cfg.min_eroded_pixels:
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
