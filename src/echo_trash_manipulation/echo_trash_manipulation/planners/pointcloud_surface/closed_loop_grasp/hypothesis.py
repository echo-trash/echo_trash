"""M2 물체 가설 추정기 (부분 관측 기반 높이, θ별 폭 구간 [w_lo, w_hi], 중심·공분산).

설계 원칙:
- 전체 3D 형태를 복원하지 않는다.
- 기존 대칭 보정은 확정값이 아니라 `w_hi`의 사전 지식(prior)으로만 사용한다.
- 새 관측마다 폭 구간은 교집합으로 좁히고, 중심은 공분산 역행렬(정보 필터)로 융합한다.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .config import GraspSystemConfig
from .types import ObjectHypothesis, WorldModelSnapshot


class ObjectHypothesisEstimator:
    """M2 추정기: WorldModelSnapshot 스트림 -> ObjectHypothesis."""

    def __init__(self, cfg: GraspSystemConfig) -> None:
        self.cfg = cfg
        self._prev_hyp: Optional[ObjectHypothesis] = None
        self._prev_frame_count: int = 0

    def reset(self) -> None:
        self._prev_hyp = None
        self._prev_frame_count = 0

    def estimate(self, wm: WorldModelSnapshot) -> Optional[ObjectHypothesis]:
        """현재 월드 모델 스냅샷으로부터 ObjectHypothesis 추정 및 이전 가설과 융합."""
        hcfg = self.cfg.hypothesis
        pts = wm.obj_points_base
        if len(pts) < 4:
            return None

        # 월드 모델이 리셋되었으면 내부 가설도 초기화
        if wm.num_frames_fused < self._prev_frame_count:
            self.reset()
        self._prev_frame_count = wm.num_frames_fused

        # 1) 높이: 관측된 최상단과 바닥 평면의 차이 (신뢰도 높음)
        heights = wm.floor_plane.signed_height(pts)
        height_m = max(0.03, float(np.max(heights)))

        # 2) 바닥 투영 실루엣 (2D)
        silhouette_xy = pts[:, :2].copy()
        obs_center_xy = np.mean(silhouette_xy, axis=0)

        # 카메라 수평 시선 단위벡터 (cam -> obj)
        v_xy = wm.last_view_dir_base[:2].astype(float)
        vn = float(np.linalg.norm(v_xy))
        view_dir_xy = v_xy / vn if vn > 1e-4 else np.array([1.0, 0.0], dtype=float)
        perp_dir_xy = np.array([-view_dir_xy[1], view_dir_xy[0]], dtype=float)

        # 실루엣의 시선 직교 폭 (카메라에서 양쪽 끝이 이미 보이는 폭)
        proj_perp = silhouette_xy @ perp_dir_xy
        sil_perp_width = float(np.max(proj_perp) - np.min(proj_perp)) + wm.voxel_size_m
        proj_view = silhouette_xy @ view_dir_xy
        sil_view_depth = float(np.max(proj_view) - np.min(proj_view)) + wm.voxel_size_m

        # 3) 닫는 방향 θ 격자별 폭 구간 [w_lo, w_hi] 추정
        thetas = np.linspace(0.0, np.pi, hcfg.theta_bins, endpoint=False)
        w_lo = np.zeros(hcfg.theta_bins, dtype=float)
        w_hi = np.zeros(hcfg.theta_bins, dtype=float)

        # 대칭 prior 상한: 시선 방향 미관측 뒷면을 감안한 상한 (정답이 아닌 prior)
        sym_prior_depth = max(sil_perp_width, 2.0 * sil_view_depth) * hcfg.symmetry_prior_weight

        # 물체 바운딩 박스 확장 영역 내 관측(FREE+OCC) 비율
        obs_ratio = self._compute_local_observed_ratio(wm, obs_center_xy, max(sil_perp_width, 0.25))

        for i, th in enumerate(thetas):
            u = np.array([np.cos(th), np.sin(th)], dtype=float)
            proj = silhouette_xy @ u
            p_min, p_max = float(np.min(proj)), float(np.max(proj))
            # 관측된 범위는 하한 w_lo (복셀 1칸 경계 오차 고려)
            obs_span = (p_max - p_min) + 0.5 * wm.voxel_size_m
            w_lo[i] = max(0.02, obs_span)

            # 각 방향의 양끝(+u, -u) 바로 바깥이 물체 몸통 높이에서 실제로 FREE인지 3D 복셀로 확인
            # (물체 위쪽 허공의 FREE 광선으로 뒷면이 비었다고 오인하는 문제 차단)
            z_check_lo = max(0.04, 0.20 * height_m)
            z_check_hi = max(z_check_lo + wm.voxel_size_m, 0.65 * height_m)
            end_plus = obs_center_xy + u * (0.5 * obs_span + 1.5 * wm.voxel_size_m)
            end_minus = obs_center_xy - u * (0.5 * obs_span + 1.5 * wm.voxel_size_m)
            free_plus = self._is_body_height_free(wm, end_plus, z_check_lo, z_check_hi)
            free_minus = self._is_body_height_free(wm, end_minus, z_check_lo, z_check_hi)
            n_unknown_ends = int(not free_plus) + int(not free_minus)

            align = abs(float(np.dot(u, view_dir_xy)))
            if n_unknown_ends == 0:
                # 양끝이 모두 FREE로 확인됨 -> 폭 상한이 관측 범위 + 마진으로 타이트하게 수렴
                prior_upper = obs_span
            else:
                # 한쪽 이상이 UNKNOWN(자기 가림) -> 대칭 prior + 미관측 끝점 비율로 보수적 상한 유지
                occ_w = max(0.35 * n_unknown_ends, align)
                prior_upper = (1.0 - occ_w) * obs_span + occ_w * max(obs_span, sym_prior_depth)

            w_hi[i] = min(hcfg.max_prior_width_m, max(w_lo[i] + 0.01, prior_upper + hcfg.w_hi_margin_m))

        # 4) 중심 및 비등방 공분산 (시선 방향 불확실성 반영)
        # 앞면 껍질만 볼 때 중심은 시선 방향으로 미관측 반두께만큼 안쪽에 있을 가능성이 높음
        est_missing_half = 0.25 * max(0.0, sym_prior_depth - sil_view_depth) * max(0.0, 1.0 - obs_ratio)
        center_obs = obs_center_xy + view_dir_xy * est_missing_half

        base_var = (max(wm.voxel_size_m, 0.02)) ** 2
        var_perp = base_var
        var_view = base_var * (hcfg.ray_uncertainty_scale ** 2) * max(1.0, 2.0 * (1.0 - 0.5 * obs_ratio))
        R_vp = np.column_stack([view_dir_xy, perp_dir_xy])
        cov_obs = R_vp @ np.diag([var_view, var_perp]) @ R_vp.T

        # 5) 이전 가설과 교집합/정보필터 갱신
        needs_more = False
        if self._prev_hyp is not None:
            # 폭 구간 교집합: w_lo는 증가, w_hi는 감소(단 w_hi >= w_lo + 0.01 보장)
            w_lo_fused = np.maximum(self._prev_hyp.width_lo_m, w_lo)
            w_hi_fused = np.minimum(self._prev_hyp.width_hi_m, w_hi)
            # 교집합이 역전되면(새 관측이 이전 상한보다 넓음) 관측값 우선으로 재확장
            inv_mask = w_hi_fused < (w_lo_fused + 0.01)
            w_hi_fused = np.where(inv_mask, np.maximum(w_hi, w_lo_fused + 0.02), w_hi_fused)

            # 정보 필터(공분산 가중 평균)로 중심 융합
            inv_prev = np.linalg.inv(self._prev_hyp.center_cov_xy + 1e-6 * np.eye(2))
            inv_cur = np.linalg.inv(cov_obs + 1e-6 * np.eye(2))
            cov_fused = np.linalg.inv(inv_prev + inv_cur)
            center_fused = cov_fused @ (inv_prev @ self._prev_hyp.center_xy + inv_cur @ center_obs)

            prev_span = float(np.mean(self._prev_hyp.width_hi_m - self._prev_hyp.width_lo_m))
            cur_span = float(np.mean(w_hi_fused - w_lo_fused))
            reduced = prev_span - cur_span
            if cur_span > hcfg.uncertainty_trigger_width_m and reduced < hcfg.min_width_reduction_m:
                needs_more = True

            w_lo, w_hi = w_lo_fused, w_hi_fused
            center_xy, cov_xy = center_fused, cov_fused
        else:
            center_xy, cov_xy = center_obs, cov_obs
            if float(np.mean(w_hi - w_lo)) > hcfg.uncertainty_trigger_width_m or obs_ratio < hcfg.min_observed_ratio:
                needs_more = True

        # 중심 위치에서의 바닥 z 좌표 (ax + by + cz + d = 0 -> z = -(ax + by + d)/c)
        n = wm.floor_plane.normal
        floor_z = float(-(n[0] * center_xy[0] + n[1] * center_xy[1] + wm.floor_plane.d) / max(1e-6, n[2]))

        dir_unc = np.maximum(0.0, w_hi - w_lo)
        hyp = ObjectHypothesis(
            timestamp_s=wm.timestamp_s,
            silhouette_xy=silhouette_xy,
            center_xy=center_xy,
            center_cov_xy=cov_xy,
            height_m=height_m,
            floor_z_m=floor_z,
            thetas_rad=thetas,
            width_lo_m=w_lo,
            width_hi_m=w_hi,
            observed_ratio=obs_ratio,
            dir_uncertainty=dir_unc,
            needs_more_observation=needs_more,
            stiffness_class="unknown",
        )
        self._prev_hyp = hyp
        return hyp

    @staticmethod
    def _is_body_height_free(wm: WorldModelSnapshot, xy: np.ndarray, z_lo: float, z_hi: float) -> bool:
        """물체 몸통 높이 구간 [z_lo, z_hi]의 3D 복셀 과반이 FREE인지 확인."""
        ix = int(np.floor((xy[0] - wm.origin[0]) / wm.voxel_size_m))
        iy = int(np.floor((xy[1] - wm.origin[1]) / wm.voxel_size_m))
        if not (0 <= ix < wm.grid_shape[0] and 0 <= iy < wm.grid_shape[1]):
            return False
        iz0 = max(0, int(np.floor((z_lo - wm.origin[2]) / wm.voxel_size_m)))
        iz1 = min(wm.grid_shape[2] - 1, int(np.floor((z_hi - wm.origin[2]) / wm.voxel_size_m)))
        if iz1 < iz0:
            return False
        col = wm.obj_state[ix, iy, iz0 : iz1 + 1]
        return float(np.mean(col == 1)) >= 0.6

    @staticmethod
    def _compute_local_observed_ratio(wm: WorldModelSnapshot, center_xy: np.ndarray, span_m: float) -> float:
        """물체 주변 로컬 2D 영역에서 UNKNOWN이 아닌(FREE 또는 OCC) 셀 비율 계산."""
        hm = wm.heightmap
        rad = max(0.20, span_m * 0.9)
        lo_i = np.floor((center_xy - rad - hm.origin_xy) / hm.res_m).astype(int)
        hi_i = np.ceil((center_xy + rad - hm.origin_xy) / hm.res_m).astype(int)
        lo_i = np.clip(lo_i, 0, np.array(hm.cell_state.shape) - 1)
        hi_i = np.clip(hi_i, 0, np.array(hm.cell_state.shape) - 1)
        patch = hm.cell_state[lo_i[0] : hi_i[0] + 1, lo_i[1] : hi_i[1] + 1]
        if patch.size == 0:
            return 0.0
        return float(np.mean(patch > 0))
