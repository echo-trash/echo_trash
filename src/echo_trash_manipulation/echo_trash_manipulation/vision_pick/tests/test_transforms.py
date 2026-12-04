"""transforms.py 단위 테스트 (쿼터니언 순서, USD<->Optical 축 부호, 역투영 정확도)."""

from __future__ import annotations

import numpy as np

from src.part3_perception.vision_pick.transforms import (
    R_USD_FROM_OPT,
    backproject_depth_to_optical,
    intrinsics_from_usd_camera,
    invert_se3,
    optical_cam_pose_to_usd,
    physx_pose7_xyzw_to_mat,
    pose_wxyz_to_mat,
    quat_wxyz_to_rotmat,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    rotmat_to_quat_wxyz,
    transform_points,
    usd_cam_pose_to_optical,
)


def test_quat_order_and_roundtrip() -> None:
    q_xyzw = np.array([0.1, -0.2, 0.3, 0.92736185], dtype=np.float64)
    q_wxyz = quat_xyzw_to_wxyz(q_xyzw)
    assert np.allclose(q_wxyz, [0.92736185, 0.1, -0.2, 0.3])
    assert np.allclose(quat_wxyz_to_xyzw(q_wxyz), q_xyzw)

    R = quat_wxyz_to_rotmat(q_wxyz)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)

    q_back = rotmat_to_quat_wxyz(R)
    assert np.allclose(q_back, q_wxyz / np.linalg.norm(q_wxyz), atol=1e-12)


def test_usd_optical_axis_convention() -> None:
    # USD 카메라가 월드 -Z(바닥)를 바라보고, 카메라 +X=월드 +Y, 카메라 +Y=월드 -X 라고 가정
    # 즉, 광축(USD -Z) = 월드 (0, 0, -1) => USD +Z = 월드 (0, 0, +1)
    # 따라서 Optical +Z = 월드 (0, 0, -1), Optical +Y = 월드 (+1, 0, 0) (아래쪽), Optical +X = 월드 (0, +1, 0)
    T_w_usd = np.eye(4, dtype=np.float64)
    T_w_usd[:3, 0] = [0.0, 1.0, 0.0]   # USD +X
    T_w_usd[:3, 1] = [-1.0, 0.0, 0.0]  # USD +Y (상단)
    T_w_usd[:3, 2] = [0.0, 0.0, 1.0]   # USD +Z (후방) -> -Z가 바닥(0, 0, -1)
    T_w_usd[:3, 3] = [0.5, 0.0, 1.0]   # 바닥 위 1.0m

    T_w_opt = usd_cam_pose_to_optical(T_w_usd)
    assert np.allclose(T_w_opt[:3, 2], [0.0, 0.0, -1.0], atol=1e-12)  # Optical +Z == 바닥 방향
    assert np.allclose(T_w_opt[:3, 1], [1.0, 0.0, 0.0], atol=1e-12)   # Optical +Y == 이미지 하단
    assert np.allclose(optical_cam_pose_to_usd(T_w_opt), T_w_usd, atol=1e-12)

    # 광축 중심 픽셀(cx, cy), depth=1.0m -> 월드 (0.5, 0.0, 0.0) 바닥 정확히 복원
    K = intrinsics_from_usd_camera(1.93, 3.896, 2.453, 640, 480)
    depth = np.zeros((480, 640), dtype=np.float32)
    depth[240, 320] = 1.0
    mask = depth > 0
    pts_opt, _, _ = backproject_depth_to_optical(depth, K, mask)
    pts_w = transform_points(T_w_opt, pts_opt)
    assert np.allclose(pts_w[0], [0.5, 0.0, 0.0], atol=1e-9)


def test_se3_inverse_and_physx_pose7() -> None:
    pose7 = np.array([1.2, -0.4, 0.62, 0.0, 0.0, np.sin(0.3), np.cos(0.3)], dtype=np.float64)
    T = physx_pose7_xyzw_to_mat(pose7)
    T_inv = invert_se3(T)
    assert np.allclose(T @ T_inv, np.eye(4), atol=1e-12)
    T2 = pose_wxyz_to_mat(pose7[:3], quat_xyzw_to_wxyz(pose7[3:7]))
    assert np.allclose(T, T2, atol=1e-12)


if __name__ == "__main__":
    test_quat_order_and_roundtrip()
    test_usd_optical_axis_convention()
    test_se3_inverse_and_physx_pose7()
    print("ALL transforms.py unit tests PASSED")
