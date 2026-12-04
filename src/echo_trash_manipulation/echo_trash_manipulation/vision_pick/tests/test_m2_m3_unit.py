"""M2(perception_yolo) & M3(grasp_pose_estimator) 순수 수학 단위 테스트."""

from __future__ import annotations

import numpy as np

from src.part3_perception.vision_pick.config import EstimatorConfig, PerceptionConfig
from src.part3_perception.vision_pick.grasp_pose_estimator import (
    build_topdown_2fgp20_rotation,
    circular_mean_pi_yaw,
    compute_world_xy_pca,
    estimate_grasp_single_frame,
    fuse_multiframe_estimates,
    normalize_pi_yaw,
)
from src.part3_perception.vision_pick.perception_yolo import (
    adaptive_erode_mask,
    extract_segmentation_points,
)
from src.part3_perception.vision_pick.sensor_interface import SensorFrame
from src.part3_perception.vision_pick.transforms import (
    intrinsics_from_usd_camera,
    usd_cam_pose_to_optical,
)


def test_adaptive_erosion_and_fallback() -> None:
    cfg = PerceptionConfig()
    # 1) 큰 마스크(100x80) -> min=80, 80*0.12=9.6 -> clip(9,3,9)=9
    big = np.zeros((200, 200), dtype=bool)
    big[60:140, 50:150] = True
    eroded, k, fb = adaptive_erode_mask(big, cfg)
    assert k == 9 and not fb
    assert int(eroded.sum()) < int(big.sum())

    # 2) 아주 작은 마스크(5x5=25px < 30px) -> 침식 후 폴백
    small = np.zeros((50, 50), dtype=bool)
    small[20:25, 20:25] = True
    eroded_s, k_s, fb_s = adaptive_erode_mask(small, cfg)
    assert k_s == 3 and fb_s
    assert np.array_equal(eroded_s, small)


def test_pca_yaw_and_circular_mean() -> None:
    # 장축 35 deg, 단축 -55 deg 인 타원 점군 생성
    rng = np.random.default_rng(42)
    major_deg = 35.0
    minor_deg = major_deg - 90.0  # -55 deg
    th = np.radians(major_deg)
    a = rng.uniform(-0.22, 0.22, size=800)
    b = rng.uniform(-0.10, 0.10, size=800)
    x = 0.78 + a * np.cos(th) - b * np.sin(th)
    y = -0.05 + a * np.sin(th) + b * np.cos(th)
    z = rng.uniform(0.10, 0.34, size=800)
    pts = np.stack([x, y, z], axis=-1)

    yaw, w_min, l_maj = compute_world_xy_pca(pts)
    err_deg = abs(np.degrees(normalize_pi_yaw(yaw - np.radians(minor_deg))))
    assert err_deg < 3.0, f"PCA yaw err too large: {err_deg:.2f} deg"
    assert 0.16 < w_min < 0.22
    assert 0.36 < l_maj < 0.46

    # pi-주기 경계(+88 deg, -89 deg) 원형 평균 -> -89.5 or +89.5 deg 근처
    y_mean = circular_mean_pi_yaw([np.radians(88.0), np.radians(-89.0), np.radians(89.5)])
    assert abs(abs(np.degrees(y_mean)) - 89.5) < 2.0

    # 2FGP20 Top-Down 회전 행렬 검증
    R = build_topdown_2fgp20_rotation(yaw)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)
    assert np.allclose(R[:, 0], [0.0, 0.0, -1.0], atol=1e-12)
    assert np.allclose(R[:, 1], [np.cos(yaw), np.sin(yaw), 0.0], atol=1e-12)


def test_end_to_end_synthetic_m2_m3() -> None:
    p_cfg = PerceptionConfig()
    e_cfg = EstimatorConfig()
    K = intrinsics_from_usd_camera(1.93, 3.896, 2.453, 640, 480)

    # 수직 하향 USD 카메라 z=0.90m, (x=0.78, y=0.0)
    T_w_usd = np.eye(4, dtype=np.float64)
    T_w_usd[:3, 0] = [0.0, 1.0, 0.0]
    T_w_usd[:3, 1] = [-1.0, 0.0, 0.0]
    T_w_usd[:3, 2] = [0.0, 0.0, 1.0]
    T_w_usd[:3, 3] = [0.78, 0.0, 0.90]
    T_w_opt = usd_cam_pose_to_optical(T_w_usd)

    # 화면 중앙 80x40 박스: 물체 상단 z_world=0.30 -> depth=0.60m, 테두리 2px은 바닥 depth=0.90m (bleeding)
    depth = np.full((480, 640), 0.90, dtype=np.float32)
    mask = np.zeros((480, 640), dtype=bool)
    mask[220:260, 280:360] = True
    depth[222:258, 282:358] = 0.60

    frame = SensorFrame(
        rgb_u8=np.zeros((480, 640, 3), dtype=np.uint8),
        depth_m=depth,
        valid_mask=(depth > 0.52) & (depth < 4.0),
        valid_ratio=1.0,
        K=K,
        T_world_cam_opt=T_w_opt,
        T_base_cam_opt=T_w_opt,
        T_world_base=np.eye(4, dtype=np.float64),
        timestamp_s=0.0,
    )

    seg = extract_segmentation_points(frame, mask, p_cfg)
    assert seg is not None
    assert abs(seg.depth_median_m - 0.60) < 1e-3, f"Depth bleeding not removed: {seg.depth_median_m}"

    T_w_arm = np.eye(4, dtype=np.float64)
    T_w_arm[2, 3] = 0.62
    est = estimate_grasp_single_frame(frame, seg, T_w_arm, e_cfg)
    assert est is not None
    assert np.linalg.norm(est.pos_world_m[:2] - np.array([0.78, 0.0])) < 0.01
    assert abs(est.z_surface_m - 0.30) < 0.01
    assert abs(est.pos_world_m[2] - (0.30 - e_cfg.d_insert_m)) < 0.01

    fused = fuse_multiframe_estimates([est] * 5, np.eye(4), T_w_arm, e_cfg)
    assert fused is not None and fused.is_stable


if __name__ == "__main__":
    test_adaptive_erosion_and_fallback()
    test_pca_yaw_and_circular_mean()
    test_end_to_end_synthetic_m2_m3()
    print("ALL M2/M3 unit tests PASSED")
