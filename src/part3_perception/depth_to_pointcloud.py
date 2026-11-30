"""Part 3 (Perception) — RGB-D 마스크 역투영 및 base_link 3D 점군 추출 핵심 모듈.

- 순수 NumPy 구현(ROS 2 / Isaac Sim 의존성 없음)으로 오프라인 테스트, Isaac Sim 검증,
  ROS 2 노드(`sensor_msgs/PointCloud2` 발행)에서 동일하게 재사용합니다.
- 출력 규격은 Part 4 파지 플래너(`target_geometry.py`, `grasp_planner.py`)와 100% 일치합니다:
  AMR `base_link` 기준 `(N, 3)` float64 배열, 단위 미터(m), 바닥 제거(z > 0.025m), ≤ 400점.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# ============================================================
# 상단 설정 상수 (target_geometry.py 규격과 일치)
# ============================================================
MIN_DEPTH_M: float = 0.15        # 유효 최소 깊이 (m)
MAX_DEPTH_M: float = 3.50        # 유효 최대 깊이 (m)
FLOOR_MARGIN_M: float = 0.025    # 바닥면 노이즈 제거 마진 (m, base_link z=0 기준)
VOXEL_SIZE_M: float = 0.025      # 균일 복셀 다운샘플링 격자 크기 (m)
MAX_SAMPLE_POINTS: int = 400     # 파지 플래너 / PointCloud2 최대 점 개수
MASK_ERODE_PX: int = 2           # 마스크 경계 침식 픽셀 (배경 깊이 혼입 방지)
MAD_SIGMA_THRESH: float = 2.5    # 깊이 이상치(Flying Pixel) 제거 임계 배수


@dataclass(frozen=True)
class CameraIntrinsics:
    """핀홀 카메라 내부 파라미터 (ROS 2 sensor_msgs/CameraInfo 기준)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_camera_info_k(cls, k: Sequence[float], width: int, height: int) -> "CameraIntrinsics":
        """CameraInfo.k (길이 9 행우선 배열)에서 내부 파라미터를 생성합니다."""
        if len(k) != 9:
            raise ValueError(f"CameraInfo.k must have 9 elements, got {len(k)}")
        return cls(
            fx=float(k[0]),
            fy=float(k[4]),
            cx=float(k[2]),
            cy=float(k[5]),
            width=int(width),
            height=int(height),
        )


def erode_binary_mask(mask: np.ndarray, radius_px: int = MASK_ERODE_PX) -> np.ndarray:
    """순수 NumPy 기반 2D 이진 마스크 침식 (경계 배경 픽셀 혼입 억제)."""
    m = np.asarray(mask, dtype=bool)
    if radius_px <= 0 or m.size == 0:
        return m
    k = 2 * radius_px + 1
    if m.shape[0] < k or m.shape[1] < k:
        return m
    padded = np.pad(m, pad_width=radius_px, mode="constant", constant_values=False)
    out = np.ones_like(m, dtype=bool)
    h, w = m.shape
    for dy in range(k):
        for dx in range(k):
            out &= padded[dy : dy + h, dx : dx + w]
    # 침식 후 픽셀이 전부 사라지면(아주 작은 원거리 마스크) 원본 마스크 유지
    return out if np.any(out) else m


def backproject_mask_depth(
    depth_m: np.ndarray,
    mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    min_depth_m: float = MIN_DEPTH_M,
    max_depth_m: float = MAX_DEPTH_M,
    erode_px: int = MASK_ERODE_PX,
) -> np.ndarray:
    """2D 마스크 영역의 Depth 픽셀을 camera_optical_frame 3D 점군(N, 3)으로 역투영합니다.

    camera_optical_frame 규약: +X 오른쪽, +Y 아래쪽, +Z 카메라 정면(깊이).
    """
    depth = np.asarray(depth_m, dtype=np.float64)
    if depth.ndim != 2:
        raise ValueError(f"depth_m must be 2D (H, W), got shape {depth.shape}")
    if mask.shape != depth.shape:
        raise ValueError(f"mask shape {mask.shape} != depth shape {depth.shape}")

    eroded = erode_binary_mask(mask, radius_px=erode_px)
    valid = eroded & np.isfinite(depth) & (depth >= min_depth_m) & (depth <= max_depth_m)
    vs, us = np.nonzero(valid)
    if len(us) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    z = depth[vs, us]
    x = (us.astype(np.float64) - intrinsics.cx) * z / intrinsics.fx
    y = (vs.astype(np.float64) - intrinsics.cy) * z / intrinsics.fy
    return np.column_stack((x, y, z))


def filter_depth_outliers_mad(
    pts_cam: np.ndarray,
    sigma_thresh: float = MAD_SIGMA_THRESH,
) -> np.ndarray:
    """카메라 깊이(Z) 기준 MAD(중앙절대편차)로 경계 튀는 점(Flying Pixel)을 제거합니다."""
    if len(pts_cam) < 10:
        return pts_cam
    z = pts_cam[:, 2]
    med = float(np.median(z))
    mad = float(np.median(np.abs(z - med)))
    sigma = max(1.4826 * mad, 0.03)  # 최소 3 cm 허용 폭 보장
    keep = np.abs(z - med) <= (sigma_thresh * sigma)
    return pts_cam[keep]


def transform_points(pts: np.ndarray, T_target_source: np.ndarray) -> np.ndarray:
    """(N, 3) 점군에 4x4 동차변환 행렬(T_target_source)을 적용합니다."""
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    T = np.asarray(T_target_source, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"T_target_source must be (4, 4), got {T.shape}")
    return pts @ T[:3, :3].T + T[:3, 3]


def voxel_downsample(
    pts: np.ndarray,
    voxel_size_m: float = VOXEL_SIZE_M,
    max_points: int = MAX_SAMPLE_POINTS,
) -> np.ndarray:
    """3D 점군을 격자(voxel) 단위로 균일하게 다운샘플링합니다."""
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    vox_idx = np.floor(pts / voxel_size_m).astype(np.int64)
    _, unique_indices = np.unique(vox_idx, axis=0, return_index=True)
    sampled = pts[np.sort(unique_indices)]
    if len(sampled) > max_points:
        idx = np.linspace(0, len(sampled) - 1, max_points, dtype=int)
        sampled = sampled[idx]
    return sampled


TOPDOWN_ELEV_DEG: float = 55.0   # 이 각도 이상 위에서 내려다보면 수평 대칭 복원 자동 OFF


def complete_partial_cloud_by_view_symmetry(
    pts_base: np.ndarray,
    cam_pos_base: np.ndarray,
    topdown_elev_deg: float = TOPDOWN_ELEV_DEG,
) -> np.ndarray:
    """단일 카메라 앞면 부분 점군을 시선 각도와 실루엣 폭에 따라 대칭 복원합니다.

    1. 시선 내림각(elevation) >= 55° (Top-down): XY 윤곽이 이미 다 보이므로 수평 대칭 복원 OFF.
    2. 비스듬한 시점(< 55°):
       - 하단부(z 하위 45%) 실루엣 끝(s_far_low)을 사용해 윗면 뒤쪽 점이 기준면을 미는 현상 방지.
       - 근접 원근 가림(앞면 120°만 보임) 시 좌·우 가로 폭(w_lat)의 절반을 하한으로 사용해
         실제 전후 중심(s_mid)을 복원.
    """
    if len(pts_base) < 10:
        return pts_base

    cam_pos = np.asarray(cam_pos_base, dtype=np.float64)
    centroid = np.mean(pts_base, axis=0)
    vec = centroid - cam_pos
    horiz_dist = float(np.linalg.norm(vec[:2]))
    if horiz_dist < 1e-4:
        return pts_base

    # 카메라가 봉투를 내려다보는 각도 (deg)
    elev_deg = float(np.rad2deg(np.arctan2(abs(vec[2]), horiz_dist)))
    if elev_deg >= topdown_elev_deg:
        return pts_base

    u_view = vec[:2] / horiz_dist
    u_lat = np.array([-u_view[1], u_view[0]], dtype=np.float64)

    rel_xy = pts_base[:, :2] - cam_pos[:2]
    s = rel_xy @ u_view
    lat = rel_xy @ u_lat

    s_near = float(np.percentile(s, 5))
    z_min, z_max = float(np.min(pts_base[:, 2])), float(np.max(pts_base[:, 2]))
    height = z_max - z_min

    # 하단부(z 하위 45%) 실루엣 끝을 기준으로 삼아 윗면 뒤쪽 점의 영향 차단
    low_mask = pts_base[:, 2] <= (z_min + 0.45 * max(height, 0.05))
    s_low = s[low_mask] if np.sum(low_mask) >= 6 else s
    s_far_low = float(np.percentile(s_low, 95))

    if (float(np.percentile(s, 95)) - s_near) < 0.02:
        return pts_base

    # 서 있는 봉투(height >= 0.22m)는 근접 원근 가림으로 s_far가 짧아지므로 좌·우 폭의 절반을 반영
    w_lat = float(np.percentile(lat, 95) - np.percentile(lat, 5))
    if height >= 0.22:
        s_mid = max(s_far_low, s_near + 0.5 * min(w_lat, 0.28))
    else:
        s_mid = s_far_low

    pts_mirror = pts_base.copy()
    pts_mirror[:, :2] = pts_base[:, :2] + (2.0 * (s_mid - s))[:, None] * u_view[None, :]
    return np.vstack((pts_base, pts_mirror))


def extract_bag_pointcloud_in_base_link(
    depth_m: np.ndarray,
    mask: np.ndarray,
    intrinsics: CameraIntrinsics,
    T_base_cam: np.ndarray,
    *,
    min_depth_m: float = MIN_DEPTH_M,
    max_depth_m: float = MAX_DEPTH_M,
    erode_px: int = MASK_ERODE_PX,
    sigma_thresh: float = MAD_SIGMA_THRESH,
    floor_margin_m: float = FLOOR_MARGIN_M,
    voxel_size_m: float = VOXEL_SIZE_M,
    max_points: int = MAX_SAMPLE_POINTS,
    complete_back_symmetry: bool = True,
) -> np.ndarray:
    """Depth + Mask + CameraInfo + TF(T_base_cam) → base_link 기준 봉투 점군(N, 3) 추출."""
    pts_cam = backproject_mask_depth(
        depth_m=depth_m,
        mask=mask,
        intrinsics=intrinsics,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        erode_px=erode_px,
    )
    if len(pts_cam) == 0:
        return pts_cam

    pts_cam = filter_depth_outliers_mad(pts_cam, sigma_thresh=sigma_thresh)
    pts_base = transform_points(pts_cam, T_base_cam)

    # 바닥 노이즈 제거 (base_link z=0 이 지면)
    pts_base = pts_base[pts_base[:, 2] >= floor_margin_m]
    if complete_back_symmetry and len(pts_base) > 0:
        pts_base = complete_partial_cloud_by_view_symmetry(pts_base, T_base_cam[:3, 3])
    return voxel_downsample(pts_base, voxel_size_m=voxel_size_m, max_points=max_points)
