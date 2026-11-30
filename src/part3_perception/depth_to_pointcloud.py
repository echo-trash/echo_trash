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
UPRIGHT_PCA_Z_THRESH: float = 0.65   # cos(49.5°): 주축 수직 성분이 이 이상이면 서 있는 봉투로 간주해 원 피팅 적용
CIRCLE_MIN_RADIUS_M: float = 0.06
CIRCLE_MAX_RADIUS_M: float = 0.22
CIRCLE_MAX_RESIDUAL_M: float = 0.035
GROUND_OCCLUSION_Z_M: float = 0.085  # z_min이 이 값보다 높으면 아랫면 가림으로 간주해 바닥 접지 복원


def _fit_circle_2d_kasa(xy: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """2D 앞면 호(Arc) 점군에 최소제곱 원 피팅(Kåsa)을 수행해 (center_xy, radius, mean_residual) 반환."""
    if len(xy) < 8:
        return None
    x = xy[:, 0]
    y = xy[:, 1]
    A = np.column_stack((2.0 * x, 2.0 * y, np.ones_like(x)))
    b = x * x + y * y
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    r_sq = cx * cx + cy * cy + c
    if r_sq <= 1e-6:
        return None
    r = float(np.sqrt(r_sq))
    center = np.array([cx, cy], dtype=np.float64)
    dists = np.linalg.norm(xy - center[None, :], axis=1)
    residual = float(np.mean(np.abs(dists - r)))
    return center, r, residual


def extrude_ground_contact(
    pts_base: np.ndarray,
    floor_margin_m: float = FLOOR_MARGIN_M,
    z_occluded_thresh_m: float = GROUND_OCCLUSION_Z_M,
) -> np.ndarray:
    """수직 시점 등에서 봉투 아랫면이 가려져 공중에 떠 보일 때 바닥(z=floor_margin_m)까지 높이를 복원합니다."""
    if len(pts_base) < 6:
        return pts_base
    z_min = float(np.min(pts_base[:, 2]))
    if z_min <= z_occluded_thresh_m:
        return pts_base

    # 관측된 점 중 하단 40%의 XY 윤곽을 바닥까지 3개 높이 층으로 보간
    z_max = float(np.max(pts_base[:, 2]))
    ring = pts_base[pts_base[:, 2] <= z_min + 0.40 * max(z_max - z_min, 0.04)]
    if len(ring) < 6:
        ring = pts_base
    if len(ring) > 80:
        idx = np.linspace(0, len(ring) - 1, 80, dtype=int)
        ring = ring[idx]

    z_levels = np.linspace(floor_margin_m, z_min, 3, endpoint=False)
    extras = [pts_base]
    for zl in z_levels:
        layer = ring.copy()
        layer[:, 2] = zl
        extras.append(layer)
    return np.vstack(extras)


def complete_partial_cloud_by_view_symmetry(
    pts_base: np.ndarray,
    cam_pos_base: np.ndarray,
    topdown_elev_deg: float = TOPDOWN_ELEV_DEG,
) -> np.ndarray:
    """단일 카메라 앞면 부분 점군을 시선 각도·2D 원 피팅·바닥 접지 조건으로 보완합니다.

    1. 바닥 접지 보정: 수직 시점 등에서 z_min이 떠 있으면 바닥(z=0.025m)까지 높이 복원.
    2. 시선 내림각 >= 55° (Top-down): XY 윤곽이 이미 다 보이므로 수평 대칭 복원 OFF.
    3. 비스듬한 시점(< 55°):
       - 중간 높이 슬라이스에 2D 원 피팅(Kåsa)을 우선 적용해 근접 원근 가림(120° 호)에서도
         곡률로부터 진짜 중심(s_center)과 반지름을 역산.
       - 원 피팅이 물리 범위를 벗어나면 하단부 실루엣(s_far_low) + 좌·우 폭(w_lat) 폴백 사용.
    """
    if len(pts_base) < 10:
        return pts_base

    # 1. 아랫면 가림 시 바닥 접지 높이 복원
    pts_base = extrude_ground_contact(pts_base)

    cam_pos = np.asarray(cam_pos_base, dtype=np.float64)
    centroid = np.mean(pts_base, axis=0)
    vec = centroid - cam_pos
    horiz_dist = float(np.linalg.norm(vec[:2]))
    if horiz_dist < 1e-4:
        return pts_base

    # 2. 수직 시점(Top-down) 자동 분기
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

    if (float(np.percentile(s, 95)) - s_near) < 0.02:
        return pts_base

    # 3-A. 3D PCA 주축의 수직 성분(|vz|)으로 서 있는 봉투인지 판별 (크기 무관)
    centered = pts_base - centroid
    cov3 = (centered.T @ centered) / max(1, len(pts_base) - 1)
    _, eigvecs3 = np.linalg.eigh(cov3)
    major_z = abs(float(eigvecs3[2, 2]))

    s_mid: float | None = None
    if major_z >= UPRIGHT_PCA_Z_THRESH:
        # 서 있는 봉투: 중간 몸통 슬라이스(높이 25~65%) 2D 원 피팅 적용
        body_mask = (pts_base[:, 2] >= z_min + 0.25 * height) & (pts_base[:, 2] <= z_min + 0.65 * height)
        body_xy = pts_base[body_mask, :2] if np.sum(body_mask) >= 12 else pts_base[:, :2]
        fit = _fit_circle_2d_kasa(body_xy)
        if fit is not None:
            center_xy, radius, residual = fit
            s_center = float((center_xy - cam_pos[:2]) @ u_view)
            if (
                CIRCLE_MIN_RADIUS_M <= radius <= CIRCLE_MAX_RADIUS_M
                and residual <= CIRCLE_MAX_RESIDUAL_M
                and s_center > s_near + 0.03
            ):
                s_mid = s_center

    # 3-B. 누워있는 봉투(|vz| < 0.65) 또는 원 피팅 폴백: 하단부 실루엣 기준 대칭
    if s_mid is None:
        low_mask = pts_base[:, 2] <= (z_min + 0.45 * max(height, 0.05))
        s_low = s[low_mask] if np.sum(low_mask) >= 6 else s
        s_far_low = float(np.percentile(s_low, 95))
        if major_z >= UPRIGHT_PCA_Z_THRESH:
            w_lat = float(np.percentile(lat, 95) - np.percentile(lat, 5))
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


def _is_upright_pca(pts: np.ndarray, thresh: float = UPRIGHT_PCA_Z_THRESH) -> bool:
    """3D PCA 주축의 수직 성분(|vz|)으로 서 있는 봉투인지 판별."""
    if len(pts) < 10:
        return False
    centered = pts - np.mean(pts, axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return float(abs(vt[0, 2])) >= thresh


def fuse_multiview_pointclouds(
    clouds_base: Sequence[np.ndarray],
    *,
    cam_positions_base: Sequence[np.ndarray] | None = None,
    floor_margin_m: float = FLOOR_MARGIN_M,
    voxel_size_m: float = VOXEL_SIZE_M,
    max_points: int = MAX_SAMPLE_POINTS,
) -> np.ndarray:
    """여러 거리/시점에서 얻은 base_link(또는 odom) 기준 점군들을 하나로 누적·보완합니다.

    cam_positions_base가 주어지면(다중 시점 중 수평 + 고각 45~85° 조합),
    고각 시점이 관측한 상단부(z 상위 35%)의 정확한 XY 중심을 기준면으로 삼아
    하단 앞면 점들을 뒤쪽으로 대칭 보완해 32% 파지 슬라이스의 중심·폭을 복원합니다.
    """
    valid = [c for c in clouds_base if c is not None and len(c) > 0]
    if not valid:
        return np.zeros((0, 3), dtype=np.float64)
    merged = np.vstack(valid)
    merged = merged[merged[:, 2] >= floor_margin_m]
    # 다중 시점에서도 바닥 근처가 가려져 z_min이 떠 있으면 바닥(floor_margin_m)까지 접지 높이 복원
    merged = extrude_ground_contact(merged, floor_margin_m=floor_margin_m)

    if cam_positions_base is not None and len(cam_positions_base) >= 2 and len(merged) >= 20:
        z_min, z_max = float(np.min(merged[:, 2])), float(np.max(merged[:, 2]))
        height = z_max - z_min
        top_mask = merged[:, 2] >= (z_min + 0.65 * height)
        if np.sum(top_mask) >= 10:
            c_top_xy = np.mean(merged[top_mask, :2], axis=0)
            # 첫 번째(가장 수평에 가까운) 카메라 시선 방향 기준
            cam0_xy = np.asarray(cam_positions_base[0], dtype=np.float64)[:2]
            v_xy = c_top_xy - cam0_xy
            norm = float(np.linalg.norm(v_xy))
            if norm > 1e-4:
                u_view = v_xy / norm
                u_lat = np.array([-u_view[1], u_view[0]], dtype=np.float64)
                s_mid = float((c_top_xy - cam0_xy) @ u_view)

                # 서 있는 봉투(3D PCA 주축 |vz| >= 0.65)는 단면이 원형에 가까우므로,
                # 고각 카메라가 완전히 수직(85°)이 아니어도 좌우 폭(w_lat)의 절반으로 진짜 원 중심(s_geom)을 기하학적으로 보완
                # (5L/10L/20L 크기에 자동 비례하는 스케일 불변 보정)
                if _is_upright_pca(merged):
                    rel_all = merged[:, :2] - cam0_xy
                    s_all = rel_all @ u_view
                    lat_all = rel_all @ u_lat
                    mid_band = (merged[:, 2] >= z_min + 0.20 * height) & (merged[:, 2] <= z_min + 0.65 * height)
                    if np.sum(mid_band) >= 12:
                        s_near_m = float(np.percentile(s_all[mid_band], 5))
                        w_lat_m = float(np.percentile(lat_all[mid_band], 95) - np.percentile(lat_all[mid_band], 5))
                        s_geom = s_near_m + 0.5 * w_lat_m
                        s_mid = max(s_mid, s_geom)

                low_pts = merged[~top_mask]
                if len(low_pts) >= 6:
                    s_low = (low_pts[:, :2] - cam0_xy) @ u_view
                    # 앞면(s < s_mid)에 있는 점들을 중심(s_mid) 기준으로 뒤쪽 대칭 보완
                    front_low = low_pts[s_low < s_mid]
                    if len(front_low) >= 6:
                        s_fl = (front_low[:, :2] - cam0_xy) @ u_view
                        mirrored = front_low.copy()
                        mirrored[:, :2] = (
                            front_low[:, :2] + (2.0 * (s_mid - s_fl))[:, None] * u_view[None, :]
                        )
                        merged = np.vstack((merged, mirrored))

    return voxel_downsample(merged, voxel_size_m=voxel_size_m, max_points=max_points)
