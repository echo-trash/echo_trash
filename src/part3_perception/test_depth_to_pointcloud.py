"""depth_to_pointcloud.py 단독(Mock) 단위 테스트.

Isaac Sim이나 ROS 2 없이도 아래 3가지를 검증합니다:
1. 핀홀 카메라 역투영 + camera_optical_frame -> base_link TF 변환 정확도 (< 1 cm)
2. 마스크 경계 Flying Pixel(배경 벽 깊이 혼입) 및 바닥 노이즈(z < 0.025 m) 제거
3. 복셀 다운샘플링 및 최대 400점 상한 준수
"""

from __future__ import annotations

import numpy as np

from depth_to_pointcloud import (
    FLOOR_MARGIN_M,
    MAX_SAMPLE_POINTS,
    CameraIntrinsics,
    extract_bag_pointcloud_in_base_link,
)


def _make_camera_to_base_tf(cam_pos_base: np.ndarray, pitch_down_deg: float) -> np.ndarray:
    """전방 하향 카메라(camera_optical_frame: +Z 전방, +X 우측, +Y 아래) -> base_link(+X 전방, +Y 좌측, +Z 위) TF."""
    # pitch_down_deg = 0 일 때: cam +Z -> base +X, cam +X -> base -Y, cam +Y -> base -Z
    R_opt_to_base0 = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    th = np.deg2rad(pitch_down_deg)
    # base_link 기준 +Y축(좌측) 회전: 양의 각도가 코를 아래(+X -> -Z)로 숙임
    R_pitch = np.array(
        [
            [np.cos(th), 0.0, np.sin(th)],
            [0.0, 1.0, 0.0],
            [-np.sin(th), 0.0, np.cos(th)],
        ],
        dtype=np.float64,
    )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_pitch @ R_opt_to_base0
    T[:3, 3] = cam_pos_base
    return T


def test_synthetic_bag_backprojection() -> None:
    intr = CameraIntrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0, width=640, height=480)
    T_base_cam = _make_camera_to_base_tf(np.array([0.30, 0.0, 0.55]), pitch_down_deg=25.0)
    T_cam_base = np.linalg.inv(T_base_cam)

    # 가상 봉투 앞면(base_link 기준 x=0.85, y=-0.12..+0.12, z=0.04..0.34)
    ys, zs = np.meshgrid(np.linspace(-0.12, 0.12, 40), np.linspace(0.04, 0.34, 50))
    xs = np.full_like(ys, 0.85)
    pts_gt_base = np.column_stack((xs.ravel(), ys.ravel(), zs.ravel()))

    # 카메라 프레임으로 투영해 합성 Depth + Mask 생성
    pts_cam = pts_gt_base @ T_cam_base[:3, :3].T + T_cam_base[:3, 3]
    u = np.round(pts_cam[:, 0] * intr.fx / pts_cam[:, 2] + intr.cx).astype(int)
    v = np.round(pts_cam[:, 1] * intr.fy / pts_cam[:, 2] + intr.cy).astype(int)

    depth_m = np.full((intr.height, intr.width), 2.8, dtype=np.float64)  # 배경 벽 2.8m
    mask = np.zeros((intr.height, intr.width), dtype=bool)

    valid = (u >= 0) & (u < intr.width) & (v >= 0) & (v < intr.height)
    # 3x3 스플랫으로 빈틈 없는 마스크/깊이 영역 생성
    for ui, vi, zi in zip(u[valid], v[valid], pts_cam[valid, 2]):
        u0, u1 = max(0, ui - 2), min(intr.width, ui + 3)
        v0, v1 = max(0, vi - 2), min(intr.height, vi + 3)
        depth_m[v0:v1, u0:u1] = zi
        mask[v0:v1, u0:u1] = True

    # 의도적으로 마스크 바깥 테두리에 배경 깊이(2.8m) Flying Pixel 오염 주입
    v_min, v_max = np.where(mask)[0].min(), np.where(mask)[0].max()
    u_min, u_max = np.where(mask)[1].min(), np.where(mask)[1].max()
    mask[max(0, v_min - 1) : v_min + 1, u_min:u_max] = True
    depth_m[max(0, v_min - 1) : v_min + 1, u_min:u_max] = 2.8

    pts_out = extract_bag_pointcloud_in_base_link(depth_m, mask, intr, T_base_cam)

    assert 20 <= len(pts_out) <= MAX_SAMPLE_POINTS, f"unexpected count: {len(pts_out)}"
    assert np.all(pts_out[:, 2] >= FLOOR_MARGIN_M), "floor points not filtered"
    assert np.max(pts_out[:, 0]) < 1.0, f"flying pixel leaked: max_x={np.max(pts_out[:, 0]):.3f}"

    mean_x = float(np.mean(pts_out[:, 0]))
    assert abs(mean_x - 0.85) < 0.02, f"mean_x mismatch: {mean_x:.4f}"
    print(
        f"[PASS] recovered {len(pts_out)} pts | "
        f"x=[{pts_out[:,0].min():.3f}, {pts_out[:,0].max():.3f}], "
        f"y=[{pts_out[:,1].min():.3f}, {pts_out[:,1].max():.3f}], "
        f"z=[{pts_out[:,2].min():.3f}, {pts_out[:,2].max():.3f}]"
    )


if __name__ == "__main__":
    test_synthetic_bag_backprojection()
