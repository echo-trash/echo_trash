"""RfDetrSegPerceptor 어댑터 단위 테스트 + 실제 RF-DETR-Seg-L 복도 이미지 추론 검증.

실행:
  1) Mock 단위 테스트 (시스템 python3 또는 venv 모두 가능):
     python3 src/part3_perception/vision_pick/tests/test_rfdetr_perceptor.py
  2) 실제 RF-DETR 가중치 추론 테스트 (RF-DETR .venv 사용):
     <rfdetr_venv>/bin/python src/part3_perception/vision_pick/tests/test_rfdetr_perceptor.py \
       --weights <checkpoint_best_ema.pth>
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.part3_perception.vision_pick.config import PerceptionConfig
from src.part3_perception.vision_pick.perception_rfdetr import (
    RfDetrSegPerceptor,
    create_perceptor,
)
from src.part3_perception.vision_pick.perception_yolo import YoloSegPerceptor
from src.part3_perception.vision_pick.sensor_interface import SensorFrame


@dataclass
class _FakeDetections:
    mask: np.ndarray
    confidence: np.ndarray
    xyxy: np.ndarray
    data: Dict[str, Any]


class _FakeRfDetrModel:
    """다중 클래스(parcel_box 고신뢰 오탐 + trash_bag 2개)를 반환하는 Mock RF-DETR."""

    def __init__(self, H: int = 240, W: int = 320) -> None:
        self.H, self.W = H, W

    def predict(self, _img: Any, threshold: float = 0.25) -> _FakeDetections:
        m_box = np.zeros((self.H, self.W), dtype=bool)
        m_box[80:160, 40:120] = True
        m_bag1 = np.zeros((self.H, self.W), dtype=bool)
        m_bag1[90:150, 140:200] = True
        m_bag2 = np.zeros((self.H, self.W), dtype=bool)
        m_bag2[90:150, 230:290] = True
        return _FakeDetections(
            mask=np.stack([m_box, m_bag1, m_bag2], axis=0),
            confidence=np.array([0.98, 0.88, 0.82], dtype=np.float64),
            xyxy=np.array([[40, 80, 120, 160], [140, 90, 200, 150], [230, 90, 290, 150]], dtype=np.float64),
            data={"class_name": ["parcel_box", "trash_bag", "trash_bag"]},
        )


def _make_mock_frame(H: int = 240, W: int = 320) -> SensorFrame:
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    depth = np.full((H, W), 1.2, dtype=np.float32)
    valid = np.ones((H, W), dtype=bool)
    K = np.array([[300.0, 0.0, W / 2.0], [0.0, 300.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # 카메라 높이 z=1.4m에서 수직 하향(+Z = [0, 0, -1]) -> depth 1.2m이면 월드 z = +0.20m (바닥 위)
    T_wc = np.eye(4, dtype=np.float64)
    T_wc[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    T_wc[:3, 3] = np.array([0.0, 0.0, 1.4])
    return SensorFrame(
        rgb_u8=rgb,
        depth_m=depth,
        valid_mask=valid,
        valid_ratio=1.0,
        K=K,
        T_world_cam_opt=T_wc,
        T_base_cam_opt=T_wc.copy(),
        T_world_base=np.eye(4, dtype=np.float64),
        timestamp_s=0.0,
    )


def run_unit_tests() -> None:
    print("=== [Test 1] Mock 단위 테스트 (클래스 필터링 · 다중 봉투 선택 · 팩토리 분기) ===")
    cfg = PerceptionConfig(conf_threshold=0.25)
    frame = _make_mock_frame()

    per = RfDetrSegPerceptor(cfg, model_override=_FakeRfDetrModel())

    # 1-1) parcel_box(conf=0.98)를 무시하고 trash_bag(conf=0.88)를 선택해야 함
    seg1 = per.detect(frame)
    assert seg1 is not None, "trash_bag detection failed"
    assert abs(seg1.conf - 0.88) < 1e-6, f"Expected trash_bag conf=0.88, got {seg1.conf}"
    assert seg1.bbox_xyxy == (140, 90, 200, 150), f"Unexpected bbox: {seg1.bbox_xyxy}"
    print(f"  [PASS] 타 클래스(parcel_box 0.98) 차단 -> trash_bag 선택: conf={seg1.conf:.2f}, bbox={seg1.bbox_xyxy}, pts={len(seg1.pts_opt)}")

    # 1-2) target_xy_world가 두 번째 봉투(u=260 -> x_cam=(260-160)*1.2/300 = +0.40m) 근처이면 2번 봉투 선택
    seg2 = per.detect(frame, target_xy_world=(0.40, 0.0), target_radius_m=0.25)
    assert seg2 is not None and abs(seg2.conf - 0.82) < 1e-6, f"Expected 2nd bag conf=0.82, got {seg2}"
    print(f"  [PASS] target_xy_world 근접 봉투 선택: conf={seg2.conf:.2f}, bbox={seg2.bbox_xyxy}, pts={len(seg2.pts_opt)}")

    # 1-3) create_perceptor 팩토리 분기 확인
    p_rf = create_perceptor(PerceptionConfig(yolo_model_path="/tmp/checkpoint_best_ema.pth"))
    p_yo = create_perceptor(PerceptionConfig(yolo_model_path="/tmp/echo_trash_yolov8n_seg_v6.pt"))
    assert isinstance(p_rf, RfDetrSegPerceptor) and isinstance(p_yo, YoloSegPerceptor)
    print("  [PASS] create_perceptor() 분기: .pth -> RfDetrSegPerceptor, .pt -> YoloSegPerceptor")


def _save_vis_overlay(
    rgb: np.ndarray,
    seg: Any,
    title: str,
    save_path: Path,
) -> None:
    """원본 RGB 위에 raw 마스크(노랑 외곽) + 침식 마스크(초록) + bbox + conf를 오버레이해 PNG 저장."""
    import cv2

    vis = rgb.copy()
    if seg is not None:
        # raw 마스크는 반투명 주황, 침식 후 최종 마스크는 반투명 초록
        raw_only = seg.raw_mask & (~seg.eroded_mask)
        vis[raw_only] = (vis[raw_only] * 0.45 + np.array([255, 165, 0]) * 0.55).astype(np.uint8)
        vis[seg.eroded_mask] = (vis[seg.eroded_mask] * 0.45 + np.array([0, 230, 80]) * 0.55).astype(np.uint8)
        x1, y1, x2, y2 = seg.bbox_xyxy
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 100), 2)
        label = f"trash_bag {seg.conf:.2f} (px={int(np.sum(seg.eroded_mask))})"
        cv2.putText(vis, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 2)
    else:
        cv2.putText(vis, "NOT DETECTED", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 50, 50), 2)
    cv2.putText(vis, title, (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def run_real_weights_test(weights_path: Path, vis_dir: Path) -> None:
    import cv2

    print(f"\n=== [Test 2] 실제 RF-DETR-Seg-L 가중치 복도 이미지 추론 & 시각화 ({weights_path.name}) ===")
    img_dir = REPO_ROOT / "assets/robot/mobile_manipulator/test_results/yolo"
    test_imgs = sorted(img_dir.glob("door*_rgb.png"))
    assert test_imgs, f"No door*_rgb.png found in {img_dir}"

    cfg = PerceptionConfig(yolo_model_path=str(weights_path), conf_threshold=0.25)
    per = RfDetrSegPerceptor(cfg)
    t_load0 = time.perf_counter()
    per.load()
    print(f"  - 모델 로드 시간: {(time.perf_counter() - t_load0)*1000:.1f} ms")

    for img_path in test_imgs:
        bgr = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        frame = _make_mock_frame(H=H, W=W)
        frame = SensorFrame(
            rgb_u8=rgb,
            depth_m=np.full((H, W), 1.2, dtype=np.float32),
            valid_mask=np.ones((H, W), dtype=bool),
            valid_ratio=1.0,
            K=np.array([[300.0, 0.0, W / 2.0], [0.0, 300.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64),
            T_world_cam_opt=frame.T_world_cam_opt,
            T_base_cam_opt=frame.T_base_cam_opt,
            T_world_base=frame.T_world_base,
            timestamp_s=0.0,
        )
        t0 = time.perf_counter()
        seg = per.detect(frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out_png = vis_dir / f"{img_path.stem}_rfdetr_vis.png"
        _save_vis_overlay(rgb, seg, f"RF-DETR-Seg-L | {img_path.name} | {dt_ms:.1f} ms", out_png)
        if seg is None:
            print(f"  - {img_path.name}: 미검출 ({dt_ms:.1f} ms) -> {out_png}")
        else:
            print(
                f"  - {img_path.name}: [DETECTED] conf={seg.conf:.3f}, bbox={seg.bbox_xyxy}, "
                f"raw_px={int(np.sum(seg.raw_mask))}, eroded_px={int(np.sum(seg.eroded_mask))}, "
                f"pts={len(seg.pts_opt)}, infer={dt_ms:.1f} ms -> {out_png}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="", help="Optional RF-DETR .pth weights for real inference test")
    ap.add_argument("--vis-dir", default=str(REPO_ROOT / "logs/rfdetr_unit_vis"), help="Directory to save visualization PNGs")
    args = ap.parse_args()

    run_unit_tests()
    if args.weights:
        run_real_weights_test(Path(args.weights), Path(args.vis_dir))


if __name__ == "__main__":
    main()
