"""M1 월드 모델 (관측 융합, 복셀 free/unknown 구분, 바닥 평면 RANSAC, 동적 감쇠).

- 기존 `depth_to_pointcloud.py`의 마스크 침식·MAD 이상치 필터를 재사용한다.
- 관측된 광선 경로를 레이캐스팅으로 FREE로 깎아 UNKNOWN과 FREE를 명확히 구분한다.
- 물체 레이어(`obj_state`)와 환경 레이어(`env_state`: 바닥, AMR 차체/스탠드)를 분리 유지한다.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# 기존 Part 3 전처리 함수 재사용
_PART3_DIR = Path(__file__).resolve().parents[1]
if str(_PART3_DIR) not in sys.path:
    sys.path.insert(0, str(_PART3_DIR))

from depth_to_pointcloud import erode_binary_mask, filter_depth_outliers_mad  # noqa: E402

from .config import GraspSystemConfig
from .types import (
    FloorPlane,
    HeightMap2D,
    Observation,
    VoxelState,
    WorldModelSnapshot,
)


def estimate_floor_plane_ransac(
    pts_base: np.ndarray,
    iters: int = 80,
    inlier_thresh_m: float = 0.015,
    rng: Optional[np.random.Generator] = None,
) -> FloorPlane:
    """마스크 밖 배경 점군에서 바닥 평면(수평에 가까운 평면)을 RANSAC으로 추정."""
    default_plane = FloorPlane(normal=np.array([0.0, 0.0, 1.0], dtype=float), d=0.0, inlier_count=0)
    if len(pts_base) < 20:
        return default_plane
    # 바닥 후보: z가 낮은 영역만 선별 (벽/상단 장애물 제외)
    low_pts = pts_base[pts_base[:, 2] < 0.15]
    if len(low_pts) < 15:
        return default_plane

    g = rng if rng is not None else np.random.default_rng(42)
    n_pts = len(low_pts)
    best_inliers = 0
    best_mask: Optional[np.ndarray] = None

    for _ in range(iters):
        idx = g.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = low_pts[idx[0]], low_pts[idx[1]], low_pts[idx[2]]
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        if norm < 1e-6:
            continue
        n = n / norm
        if n[2] < 0.0:
            n = -n
        # 바닥은 수평에서 ±15도 이내
        if n[2] < 0.96:
            continue
        d = -float(np.dot(n, p0))
        dist = np.abs(low_pts @ n + d)
        inliers = dist <= inlier_thresh_m
        cnt = int(np.sum(inliers))
        if cnt > best_inliers:
            best_inliers = cnt
            best_mask = inliers

    if best_mask is None or best_inliers < 10:
        return default_plane

    # 인라이어 SVD 최소제곱 정제
    inl = low_pts[best_mask]
    centroid = np.mean(inl, axis=0)
    _, _, vh = np.linalg.svd(inl - centroid, full_matrices=False)
    n_ref = vh[-1]
    if n_ref[2] < 0.0:
        n_ref = -n_ref
    if n_ref[2] < 0.95:
        return default_plane
    d_ref = -float(np.dot(n_ref, centroid))
    return FloorPlane(normal=n_ref.astype(float), d=d_ref, inlier_count=best_inliers)


class WorldModelBuilder:
    """M1 월드 모델: Observation 스트림을 복셀 점유 맵과 2D 높이맵으로 융합."""

    def __init__(self, cfg: GraspSystemConfig) -> None:
        self.cfg = cfg
        wcfg = cfg.world
        self.voxel_size = float(wcfg.voxel_size_m)
        self.origin = np.array(wcfg.bounds_min, dtype=float)
        bmax = np.array(wcfg.bounds_max, dtype=float)
        self.grid_shape = tuple(int(np.ceil((bmax[i] - self.origin[i]) / self.voxel_size)) for i in range(3))

        self.obj_state = np.full(self.grid_shape, VoxelState.UNKNOWN, dtype=np.int8)
        self.obj_hits = np.zeros(self.grid_shape, dtype=np.int32)
        self.obj_logodds = np.zeros(self.grid_shape, dtype=np.int16)
        self.obj_last_seen = np.full(self.grid_shape, -1.0, dtype=np.float64)
        self.env_state = np.full(self.grid_shape, VoxelState.UNKNOWN, dtype=np.int8)

        self.floor_plane = FloorPlane(normal=np.array([0.0, 0.0, 1.0], dtype=float), d=0.0, inlier_count=0)
        self._last_view_dir = np.array([1.0, 0.0, 0.0], dtype=float)
        self._num_frames = 0
        self._frame_clouds: List[np.ndarray] = []
        self._overlap_errors: List[float] = []
        self._last_ts = -1.0
        self._populate_static_env()

    def _populate_static_env(self) -> None:
        """AMR 차체 및 스탠드 정적 충돌 영역을 환경 레이어에 마킹."""
        self.env_state.fill(VoxelState.UNKNOWN)
        wcfg = self.cfg.world
        for bmin, bmax in (
            (wcfg.chassis_aabb_min, wcfg.chassis_aabb_max),
            (wcfg.stand_aabb_min, wcfg.stand_aabb_max),
            *[(lo, hi) for lo, hi in wcfg.obstacle_aabbs],
        ):
            i0 = self._world_to_idx(np.array([bmin], dtype=float))[0]
            i1 = self._world_to_idx(np.array([bmax], dtype=float))[0]
            i0 = np.clip(i0, 0, np.array(self.grid_shape) - 1)
            i1 = np.clip(i1, 0, np.array(self.grid_shape) - 1)
            self.env_state[i0[0] : i1[0] + 1, i0[1] : i1[1] + 1, i0[2] : i1[2] + 1] = VoxelState.OCCUPIED_ENV

    def reset_object_layer(self) -> None:
        """접촉 이벤트/물체 이동/AMR 이동 시 물체 레이어를 초기화."""
        self.obj_state.fill(VoxelState.UNKNOWN)
        self.obj_hits.fill(0)
        self.obj_logodds.fill(0)
        self.obj_last_seen.fill(-1.0)
        self._num_frames = 0
        self._frame_clouds.clear()
        self._overlap_errors.clear()

    def _world_to_idx(self, pts: np.ndarray) -> np.ndarray:
        return np.floor((pts - self.origin) / self.voxel_size).astype(np.int32)

    def _in_bounds(self, idx: np.ndarray) -> np.ndarray:
        return (
            (idx[:, 0] >= 0) & (idx[:, 0] < self.grid_shape[0])
            & (idx[:, 1] >= 0) & (idx[:, 1] < self.grid_shape[1])
            & (idx[:, 2] >= 0) & (idx[:, 2] < self.grid_shape[2])
        )

    def _idx_to_centers(self, idx: np.ndarray) -> np.ndarray:
        return self.origin + (idx.astype(np.float64) + 0.5) * self.voxel_size

    def _carve_free_rays(self, cam_pos: np.ndarray, endpoints: np.ndarray) -> Tuple[int, int]:
        """카메라 원점에서 관측 끝점 직전까지의 광선 경로를 FREE로 마킹.

        Returns:
            (carved_free_count, inconsistent_occupied_count)
        """
        if len(endpoints) == 0:
            return 0, 0
        vecs = endpoints - cam_pos
        dists = np.linalg.norm(vecs, axis=1)
        valid = dists > (2.0 * self.voxel_size)
        if not np.any(valid):
            return 0, 0
        vecs = vecs[valid]
        dists = dists[valid]
        # 끝점 2.2 복셀 앞까지만 샘플링해 물체 표면/경계 스침으로 인한 오탐 깎기 방지
        max_steps = max(2, int(np.ceil(float(np.max(dists)) / (self.voxel_size * 0.9))))
        ts = np.linspace(0.05, 1.0, max_steps, dtype=float)
        carved_mask = np.zeros(self.grid_shape, dtype=bool)

        stop_frac = np.clip((dists - 2.2 * self.voxel_size) / dists, 0.05, 0.95)
        for alpha in ts:
            active = alpha <= stop_frac
            if not np.any(active):
                continue
            pts = cam_pos + vecs[active] * alpha
            idx = self._world_to_idx(pts)
            ib = self._in_bounds(idx)
            if not np.any(ib):
                continue
            idx = idx[ib]
            carved_mask[idx[:, 0], idx[:, 1], idx[:, 2]] = True

        inconsistent_mask = carved_mask & (self.obj_state == VoxelState.OCCUPIED_OBJ)
        inconsistent = int(np.sum(inconsistent_mask))
        carved = int(np.sum(carved_mask))
        if carved > 0:
            # Log-Odds 감소: 미지(0)는 즉시 FREE(-2), 기존 점유(+3 이상)는 반복 관통 시에만 FREE로 전환
            self.obj_logodds[carved_mask] = np.maximum(self.obj_logodds[carved_mask] - 2, -6)
            now_free = carved_mask & (self.obj_logodds < 0)
            self.obj_state[now_free] = VoxelState.FREE
            self.obj_hits[now_free] = 0
        return carved, inconsistent

    def _decay_old_voxels(self, now_s: float) -> None:
        """오래된 물체 점유 복셀을 감쇠(decay)해 동적 변화에 적응."""
        ttl = self.cfg.world.decay_half_life_s
        if ttl <= 0.0:
            return
        occ = self.obj_state == VoxelState.OCCUPIED_OBJ
        stale = occ & (self.obj_last_seen >= 0.0) & ((now_s - self.obj_last_seen) > ttl)
        if np.any(stale):
            self.obj_state[stale] = VoxelState.UNKNOWN
            self.obj_hits[stale] = 0

    def _compute_overlap_error(self, new_pts: np.ndarray) -> float:
        """이전 프레임 점군들과의 최근접 점 거리 평균으로 다중 시점 겹침 오차 측정."""
        if not self._frame_clouds or len(new_pts) < 5:
            return 0.0
        prev_all = np.vstack(self._frame_clouds[-3:])
        # 속도 보장을 위해 최대 200점 서브샘플링
        sub_new = new_pts[np.linspace(0, len(new_pts) - 1, min(len(new_pts), 200), dtype=int)]
        sub_prev = prev_all[np.linspace(0, len(prev_all) - 1, min(len(prev_all), 400), dtype=int)]
        diff = sub_new[:, None, :] - sub_prev[None, :, :]
        dmin = np.sqrt(np.min(np.sum(diff * diff, axis=-1), axis=1))
        # 실제로 겹치는 영역(상위 아웃라이어 제외 하위 70%) 평균
        k = max(1, int(0.7 * len(dmin)))
        return float(np.mean(np.sort(dmin)[:k]))

    def update(self, obs: Observation) -> WorldModelSnapshot:
        """단일 Observation을 전처리·동기화 검증 후 월드 모델에 융합."""
        ccfg = self.cfg.camera
        wcfg = self.cfg.world

        # 1) 타임스탬프 동기화 검증 (이동 중 프레임-TF 번짐 방지)
        if obs.tf_timestamp_s is not None:
            dt_sync = abs(obs.timestamp_s - obs.tf_timestamp_s)
            if dt_sync > ccfg.max_tf_sync_dt_s:
                # 허용치 초과 프레임은 융합하지 않고 현재 스냅샷 반환
                return self.snapshot(obs.timestamp_s)

        self._decay_old_voxels(obs.timestamp_s)
        self._last_ts = obs.timestamp_s

        depth = np.asarray(obs.depth_m, dtype=np.float64)
        mask = np.asarray(obs.mask, dtype=bool)
        intr = obs.intrinsics
        R_bc = obs.T_base_cam[:3, :3]
        t_bc = obs.T_base_cam[:3, 3]

        # 2) 마스크 밖 픽셀로 바닥 평면 RANSAC 추정/갱신
        stride = max(1, wcfg.raycast_stride)
        bg_valid = (~mask) & np.isfinite(depth) & (depth >= ccfg.min_depth_m) & (depth <= ccfg.max_depth_m)
        bg_valid_sub = np.zeros_like(bg_valid)
        bg_valid_sub[::stride, ::stride] = bg_valid[::stride, ::stride]
        v_bg, u_bg = np.nonzero(bg_valid_sub)
        bg_pts_base = np.zeros((0, 3), dtype=float)
        if len(u_bg) > 0:
            z_bg = depth[v_bg, u_bg]
            x_bg = (u_bg - intr.cx) * z_bg / intr.fx
            y_bg = (v_bg - intr.cy) * z_bg / intr.fy
            bg_pts_base = np.column_stack([x_bg, y_bg, z_bg]) @ R_bc.T + t_bc
            plane = estimate_floor_plane_ransac(
                bg_pts_base,
                iters=wcfg.floor_ransac_iters,
                inlier_thresh_m=wcfg.floor_ransac_inlier_m,
            )
            if plane.inlier_count >= 15:
                self.floor_plane = plane

        # 3) 대상 마스크 전처리 (침식 -> 역투영 -> MAD 이상치 제거)
        eroded = erode_binary_mask(mask, radius_px=ccfg.mask_erode_px)
        obj_valid = eroded & np.isfinite(depth) & (depth >= ccfg.min_depth_m) & (depth <= ccfg.max_depth_m)
        v_ob, u_ob = np.nonzero(obj_valid)
        obj_pts_base = np.zeros((0, 3), dtype=float)
        if len(u_ob) > 0:
            z_ob = depth[v_ob, u_ob]
            x_ob = (u_ob - intr.cx) * z_ob / intr.fx
            y_ob = (v_ob - intr.cy) * z_ob / intr.fy
            pts_cam = np.column_stack([x_ob, y_ob, z_ob])
            pts_cam = filter_depth_outliers_mad(pts_cam, sigma_thresh=ccfg.mad_sigma_thresh)
            obj_pts_base = pts_cam @ R_bc.T + t_bc
            # 바닥 마진 위쪽만 물체로 유지
            h_above = self.floor_plane.signed_height(obj_pts_base)
            obj_pts_base = obj_pts_base[h_above >= wcfg.floor_margin_m]

        # 4) 레이캐스팅: 마스크 경계(팽창 2px) 바깥의 배경 광선 + 물체 광선만 FREE로 깎기
        #    (실루엣 경계 스침으로 기존 물체 껍질 복셀을 오탐 삭제하는 현상 방지)
        dilated_mask = ~erode_binary_mask(~mask, radius_px=max(2, ccfg.mask_erode_px))
        bg_ray_valid = (~dilated_mask) & np.isfinite(depth) & (depth >= ccfg.min_depth_m) & (depth <= ccfg.max_depth_m)
        bg_ray_sub = np.zeros_like(bg_ray_valid)
        bg_ray_sub[::stride, ::stride] = bg_ray_valid[::stride, ::stride]
        v_br, u_br = np.nonzero(bg_ray_sub)
        bg_ray_pts = np.zeros((0, 3), dtype=float)
        if len(u_br) > 0:
            z_br = depth[v_br, u_br]
            x_br = (u_br - intr.cx) * z_br / intr.fx
            y_br = (v_br - intr.cy) * z_br / intr.fy
            bg_ray_pts = np.column_stack([x_br, y_br, z_br]) @ R_bc.T + t_bc

        ray_targets = []
        if len(bg_ray_pts) > 0:
            ray_targets.append(bg_ray_pts)
        if len(obj_pts_base) > 0:
            ray_targets.append(obj_pts_base[::stride])
        all_rays = np.vstack(ray_targets) if ray_targets else np.zeros((0, 3), dtype=float)

        prev_occ_total = int(np.sum(self.obj_state == VoxelState.OCCUPIED_OBJ))
        _, inconsistent_cnt = self._carve_free_rays(t_bc, all_rays)

        # 관측 불일치가 크거나, 새 프레임 점군 중심이 직전 프레임 중심에서 8cm 이상 이동하면 즉시 물체 레이어 리셋
        ov_err_now = self._compute_overlap_error(obj_pts_base) if (self._frame_clouds and len(obj_pts_base) > 0) else 0.0
        center_shifted = False
        if self._frame_clouds and len(obj_pts_base) >= 5:
            prev_c = np.mean(self._frame_clouds[-1][:, :2], axis=0)
            new_c = np.mean(obj_pts_base[:, :2], axis=0)
            if float(np.linalg.norm(new_c - prev_c)) > 0.08:
                center_shifted = True
        if center_shifted or (
            prev_occ_total > 10
            and (inconsistent_cnt / max(1, prev_occ_total)) > wcfg.inconsistency_reset_ratio
            and ov_err_now > 3.0 * self.voxel_size
        ):
            self.reset_object_layer()
            self._carve_free_rays(t_bc, all_rays)

        # 5) 물체 점유 복셀 기록 및 겹침 오차 측정
        if len(obj_pts_base) > 0:
            if self._frame_clouds:
                self._overlap_errors.append(ov_err_now)
            self._frame_clouds.append(obj_pts_base)

            idx = self._world_to_idx(obj_pts_base)
            ib = self._in_bounds(idx)
            idx = idx[ib]
            if len(idx) > 0:
                u_idx = np.unique(idx, axis=0)
                self.obj_hits[u_idx[:, 0], u_idx[:, 1], u_idx[:, 2]] += 1
                self.obj_logodds[u_idx[:, 0], u_idx[:, 1], u_idx[:, 2]] = np.minimum(
                    self.obj_logodds[u_idx[:, 0], u_idx[:, 1], u_idx[:, 2]] + 4, 10
                )
                confirmed = (
                    (self.obj_hits[u_idx[:, 0], u_idx[:, 1], u_idx[:, 2]] >= wcfg.frame_consistency_min_hits)
                    & (self.obj_logodds[u_idx[:, 0], u_idx[:, 1], u_idx[:, 2]] > 0)
                )
                c_idx = u_idx[confirmed]
                self.obj_state[c_idx[:, 0], c_idx[:, 1], c_idx[:, 2]] = VoxelState.OCCUPIED_OBJ
                self.obj_last_seen[c_idx[:, 0], c_idx[:, 1], c_idx[:, 2]] = obs.timestamp_s

            # 마지막 카메라 시선 단위벡터 (cam -> obj 중심)
            vdir = np.mean(obj_pts_base, axis=0) - t_bc
            vn = float(np.linalg.norm(vdir))
            if vn > 1e-5:
                self._last_view_dir = vdir / vn

        self._num_frames += 1
        return self.snapshot(obs.timestamp_s)

    def _build_heightmap(self) -> HeightMap2D:
        """복셀 맵에서 바닥 기준 2D 높이맵 생성."""
        nx, ny, nz = self.grid_shape
        max_h = np.full((nx, ny), np.nan, dtype=np.float32)
        obs_cnt = np.zeros((nx, ny), dtype=np.int32)
        last_seen = np.full((nx, ny), -1.0, dtype=np.float64)
        cell_state = np.zeros((nx, ny), dtype=np.int8)  # 0=UNKNOWN, 1=FREE, 2=OCCUPIED_OBJ

        # FREE만 관측된 XY 셀 마킹
        any_free = np.any(self.obj_state == VoxelState.FREE, axis=2)
        cell_state[any_free] = 1

        occ_idx = np.argwhere(self.obj_state == VoxelState.OCCUPIED_OBJ)
        if len(occ_idx) > 0:
            centers = self._idx_to_centers(occ_idx)
            heights = self.floor_plane.signed_height(centers)
            for k in range(len(occ_idx)):
                ix, iy, iz = int(occ_idx[k, 0]), int(occ_idx[k, 1]), int(occ_idx[k, 2])
                h_val = float(heights[k])
                if np.isnan(max_h[ix, iy]) or h_val > max_h[ix, iy]:
                    max_h[ix, iy] = h_val
                obs_cnt[ix, iy] += int(self.obj_hits[ix, iy, iz])
                ts = float(self.obj_last_seen[ix, iy, iz])
                if ts > last_seen[ix, iy]:
                    last_seen[ix, iy] = ts
                cell_state[ix, iy] = 2

        return HeightMap2D(
            origin_xy=self.origin[:2].copy(),
            res_m=self.voxel_size,
            max_height=max_h,
            obs_count=obs_cnt,
            last_seen_s=last_seen,
            cell_state=cell_state,
        )

    def snapshot(self, timestamp_s: Optional[float] = None) -> WorldModelSnapshot:
        ts = self._last_ts if timestamp_s is None else timestamp_s
        occ_idx = np.argwhere(self.obj_state == VoxelState.OCCUPIED_OBJ)
        occ_pts = self._idx_to_centers(occ_idx) if len(occ_idx) > 0 else np.zeros((0, 3), dtype=float)
        mean_ov = float(np.mean(self._overlap_errors)) if self._overlap_errors else 0.0
        return WorldModelSnapshot(
            timestamp_s=ts,
            voxel_size_m=self.voxel_size,
            origin=self.origin.copy(),
            grid_shape=self.grid_shape,
            obj_state=self.obj_state.copy(),
            obj_last_seen=self.obj_last_seen.copy(),
            env_state=self.env_state.copy(),
            floor_plane=self.floor_plane,
            heightmap=self._build_heightmap(),
            last_view_dir_base=self._last_view_dir.copy(),
            obj_points_base=occ_pts,
            num_frames_fused=self._num_frames,
            mean_overlap_err_m=mean_ov,
        )
