"""M4 평가기 (충돌 2구간 분리 + 불확실성 K-샘플 강건 점수 + 설명 가능한 탈락 사유).

- 접근 구간(T_pre -> T_grasp 직전): 물체 점유 복셀·바닥·AMR 차체/스탠드 충돌 하드 탈락.
- 닫힘 구간(T_grasp 닫힘 스윕): 물체 접촉은 정상 허용, 바닥·차체/스탠드 충돌만 하드 탈락.
- 미지 영역(UNKNOWN): 하드 탈락이 아닌 소프트 비용(접근 경로에 더 무거운 벌점).
- 불확실성 강건성: [w_lo, w_hi]와 center_cov_xy에서 K번 샘플링 -> mean - beta * std.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import GraspSystemConfig
from .types import (
    Grasp,
    GraspType,
    ObjectHypothesis,
    ScoredGrasp,
    VoxelState,
    WorldModelSnapshot,
)


def _sample_box_points(bmin: np.ndarray, bmax: np.ndarray, n: int = 3) -> np.ndarray:
    xs = np.linspace(bmin[0], bmax[0], n)
    ys = np.linspace(bmin[1], bmax[1], n)
    zs = np.linspace(bmin[2], bmax[2], n)
    grid = np.array(np.meshgrid(xs, ys, zs)).reshape(3, -1).T
    return grid


def _aabb_min_clearance(pts: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> float:
    """점군과 AABB 사이의 최소 부호 거리(내부면 음수)."""
    dx = np.maximum(0.0, np.maximum(bmin[0] - pts[:, 0], pts[:, 0] - bmax[0]))
    dy = np.maximum(0.0, np.maximum(bmin[1] - pts[:, 1], pts[:, 1] - bmax[1]))
    dz = np.maximum(0.0, np.maximum(bmin[2] - pts[:, 2], pts[:, 2] - bmax[2]))
    out = np.sqrt(dx * dx + dy * dy + dz * dz)
    inside = (
        (pts[:, 0] >= bmin[0]) & (pts[:, 0] <= bmax[0])
        & (pts[:, 1] >= bmin[1]) & (pts[:, 1] <= bmax[1])
        & (pts[:, 2] >= bmin[2]) & (pts[:, 2] <= bmax[2])
    )
    if np.any(inside):
        pen = -np.minimum(
            np.minimum(pts[:, 0] - bmin[0], bmax[0] - pts[:, 0]),
            np.minimum(
                np.minimum(pts[:, 1] - bmin[1], bmax[1] - pts[:, 1]),
                np.minimum(pts[:, 2] - bmin[2], bmax[2] - pts[:, 2]),
            ),
        )
        return float(np.min(np.where(inside, pen, out)))
    return float(np.min(out))


class GraspEvaluator:
    """M4 충돌 및 불확실성 강건 점수 평가기."""

    def __init__(self, cfg: GraspSystemConfig) -> None:
        self.cfg = cfg
        g = cfg.gripper
        w = cfg.world
        # 그리퍼 Housing / Finger 로컬 템플릿 점군 (미리 생성)
        self._housing_pts = _sample_box_points(np.array(g.housing_obb_min), np.array(g.housing_obb_max), n=3)
        self._finger_min = np.array(g.finger_obb_min, dtype=float)
        self._finger_max = np.array(g.finger_obb_max, dtype=float)
        self._tcp_in_housing = np.array(g.tcp_in_housing, dtype=float)

        # 패드 안쪽 파지 유효 볼륨(물체가 들어와야 하는 영역) 샘플 점
        self._inner_vol_min = np.array([g.tcp_in_housing[0] - 0.5 * g.pad_inner_depth_m, -0.5 * g.max_open_width_m, -0.05])
        self._inner_vol_max = np.array([g.tcp_in_housing[0] + 0.5 * g.pad_inner_depth_m, +0.5 * g.max_open_width_m, +0.05])

        self._chassis_min = np.array(w.chassis_aabb_min, dtype=float)
        self._chassis_max = np.array(w.chassis_aabb_max, dtype=float)
        self._stand_min = np.array(w.stand_aabb_min, dtype=float)
        self._stand_max = np.array(w.stand_aabb_max, dtype=float)

    def _finger_pts_for_slide(self, slide_m: float) -> np.ndarray:
        """양 손가락(좌/우 패드 분리) 로컬 템플릿 점군 생성 — 가운데 빈 공간은 비워둠."""
        s = float(np.clip(slide_m, 0.0, self.cfg.gripper.max_finger_slide_m))
        y_outer = self._finger_max[1] - s
        y_inner = max(0.005, y_outer - self.cfg.gripper.pad_width_m)
        left = _sample_box_points(
            np.array([self._finger_min[0], y_inner, self._finger_min[2]]),
            np.array([self._finger_max[0], y_outer, self._finger_max[2]]),
            n=3,
        )
        right = _sample_box_points(
            np.array([self._finger_min[0], -y_outer, self._finger_min[2]]),
            np.array([self._finger_max[0], -y_inner, self._finger_max[2]]),
            n=3,
        )
        return np.vstack([left, right])

    def _query_voxel_states(self, pts_base: np.ndarray, wm: WorldModelSnapshot) -> np.ndarray:
        idx = np.floor((pts_base - wm.origin) / wm.voxel_size_m).astype(np.int32)
        ib = (
            (idx[:, 0] >= 0) & (idx[:, 0] < wm.grid_shape[0])
            & (idx[:, 1] >= 0) & (idx[:, 1] < wm.grid_shape[1])
            & (idx[:, 2] >= 0) & (idx[:, 2] < wm.grid_shape[2])
        )
        out = np.full(len(pts_base), VoxelState.UNKNOWN, dtype=np.int8)
        if np.any(ib):
            v = idx[ib]
            out[ib] = wm.obj_state[v[:, 0], v[:, 1], v[:, 2]]
        return out

    def _check_static_clearance(self, pts_base: np.ndarray, wm: WorldModelSnapshot, floor_req_m: float) -> Optional[str]:
        """바닥 평면 및 AMR 차체/스탠드 충돌 검사."""
        h = wm.floor_plane.signed_height(pts_base)
        if float(np.min(h)) < floor_req_m:
            return "floor_collision"
        c_ch = _aabb_min_clearance(pts_base, self._chassis_min, self._chassis_max)
        c_st = _aabb_min_clearance(pts_base, self._stand_min, self._stand_max)
        if min(c_ch, c_st) < self.cfg.evaluator.body_clearance_min_m:
            return "chassis_collision"
        return None

    def _count_object_in_grasp_volume(self, grasp: Grasp, wm: WorldModelSnapshot) -> int:
        """패드 사이 파지 유효 영역 안에 실제 물체 점유 복셀이 있는지 확인 (허공 파지 차단)."""
        if len(wm.obj_points_base) == 0:
            return 0
        R = grasp.T_grasp_base[:3, :3]
        p = grasp.T_grasp_base[:3, 3]
        local = (wm.obj_points_base - p) @ R
        half_y = 0.5 * grasp.pre_open_width_m
        inside = (
            (local[:, 0] >= self._inner_vol_min[0]) & (local[:, 0] <= self._inner_vol_max[0])
            & (np.abs(local[:, 1]) <= half_y)
            & (local[:, 2] >= self._inner_vol_min[2]) & (local[:, 2] <= self._inner_vol_max[2])
        )
        return int(np.sum(inside))

    def evaluate_one(
        self,
        grasp: Grasp,
        wm: WorldModelSnapshot,
        hyp: ObjectHypothesis,
        rng: np.random.Generator,
        reachability_score_fn: Optional[Callable[[Grasp], float]] = None,
    ) -> ScoredGrasp:
        """단일 후보에 대해 하드 제약(2구간 충돌/폭/허공)과 K-샘플 소프트 점수 계산."""
        ecfg = self.cfg.evaluator
        gcfg = self.cfg.gripper
        ccfg = self.cfg.candidate

        # 0) 폭 하드 제약 (감싸기 유형)
        th_idx = int(np.argmin(np.abs(hyp.thetas_rad - (grasp.closing_theta_rad % np.pi))))
        w_lo = float(hyp.width_lo_m[th_idx])
        w_hi = float(hyp.width_hi_m[th_idx])
        if grasp.grasp_type == GraspType.ENVELOPE and gcfg.max_open_width_m < (w_hi + ccfg.width_hard_margin_m):
            return ScoredGrasp(grasp=grasp, hard_reject_reason="width_exceeds_open")

        # 1) 접근 구간 충돌 검사 (T_pre -> T_grasp 직전: 바닥/차체/물체 모두 금지)
        R = grasp.T_grasp_base[:3, :3]
        p_pre = grasp.T_pre_base[:3, 3]
        p_g = grasp.T_grasp_base[:3, 3]
        finger_open_pts = self._finger_pts_for_slide(grasp.pre_slide_m)
        tool_open_pts = np.vstack([self._housing_pts, finger_open_pts])

        unknown_approach_ratios = []
        for s in (0.0, 0.35, 0.70):
            p_s = p_pre + (p_g - p_pre) * s
            pts_w = (tool_open_pts @ R.T) + p_s
            floor_req = ccfg.floor_clearance_pre_m * (1.0 - s) + ccfg.floor_clearance_grasp_m * s
            static_err = self._check_static_clearance(pts_w, wm, floor_req)
            if static_err is not None:
                return ScoredGrasp(grasp=grasp, hard_reject_reason=f"approach_{static_err}")
            states = self._query_voxel_states(pts_w, wm)
            if np.any(states == VoxelState.OCCUPIED_OBJ):
                return ScoredGrasp(grasp=grasp, hard_reject_reason="approach_obj_collision")
            unknown_approach_ratios.append(float(np.mean(states == VoxelState.UNKNOWN)))

        # 2) 닫힘 구간 충돌 검사 (T_grasp에서 닫힘 스윕: 물체 접촉 허용, 바닥/차체만 금지)
        unknown_close_ratios = []
        for frac in (0.0, 0.5, 1.0):
            sl = grasp.pre_slide_m + frac * (gcfg.max_finger_slide_m - grasp.pre_slide_m)
            f_pts = self._finger_pts_for_slide(sl)
            pts_w = (np.vstack([self._housing_pts, f_pts]) @ R.T) + p_g
            static_err = self._check_static_clearance(pts_w, wm, ccfg.floor_clearance_grasp_m)
            if static_err is not None:
                return ScoredGrasp(grasp=grasp, hard_reject_reason=f"close_{static_err}")
            states = self._query_voxel_states(pts_w, wm)
            unknown_close_ratios.append(float(np.mean(states == VoxelState.UNKNOWN)))

        # 3) 허공 파지 검사 (패드 안쪽 물체 점유 복셀 존재 여부)
        obj_in_vol = self._count_object_in_grasp_volume(grasp, wm)
        if obj_in_vol == 0:
            return ScoredGrasp(grasp=grasp, hard_reject_reason="empty_grasp_volume")

        # 4) K-샘플 불확실성 강건 소프트 점수
        K = max(1, ecfg.uncertainty_samples_k)
        cov_reg = hyp.center_cov_xy + 1e-6 * np.eye(2)
        try:
            c_samples = rng.multivariate_normal(hyp.center_xy, cov_reg, size=K)
        except np.linalg.LinAlgError:
            c_samples = np.tile(hyp.center_xy, (K, 1))
        w_samples = rng.uniform(w_lo, max(w_lo + 1e-4, w_hi), size=K)

        # 감싸기 깊이 비율 (중간 높이 이하까지 감쌀수록 높음, 0~1)
        wrap_ratio = float(np.clip(1.0 - grasp.entry_depth_frac, 0.1, 1.0)) if grasp.grasp_type == GraspType.ENVELOPE else 0.35
        approach_ease = float(np.clip(-grasp.approach_dir[2], 0.0, 1.0))
        obs_conf = float(np.clip(hyp.observed_ratio, 0.0, 1.0))
        manip = float(reachability_score_fn(grasp)) if reachability_score_fn is not None else 0.5
        unk_app = float(np.mean(unknown_approach_ratios))
        unk_cls = float(np.mean(unknown_close_ratios))
        type_pen = ecfg.pinch_type_penalty if grasp.grasp_type == GraspType.PINCH else 0.0

        sample_scores = np.zeros(K, dtype=float)
        center_align_vals = np.zeros(K, dtype=float)
        for k in range(K):
            dist_c = float(np.linalg.norm(grasp.tcp_grasp_base[:2] - c_samples[k]))
            c_align = float(np.exp(-((dist_c / 0.12) ** 2)))
            center_align_vals[k] = c_align
            # 샘플 폭이 사전 개구보다 크면 강한 감점, 반대로 좁은 축(폭 여유가 큰 방향)일수록 강한 가점
            w_pen = 0.0 if (grasp.grasp_type == GraspType.PINCH or w_samples[k] <= grasp.pre_open_width_m) else -2.0
            w_margin_bonus = (
                2.5 * max(0.0, gcfg.max_open_width_m - w_samples[k])
                if grasp.grasp_type == GraspType.ENVELOPE
                else 0.0
            )
            sample_scores[k] = (
                ecfg.w_wrap_ratio * wrap_ratio
                + ecfg.w_center_align * c_align
                + ecfg.w_obs_confidence * obs_conf
                + ecfg.w_approach_ease * approach_ease
                + ecfg.w_manipulability * manip
                + w_margin_bonus
                - ecfg.w_unknown_approach_pen * unk_app
                - ecfg.w_unknown_close_pen * unk_cls
                - type_pen
                + w_pen
            )

        mean_s = float(np.mean(sample_scores))
        std_s = float(np.std(sample_scores))
        worst_s = float(np.min(sample_scores))
        total = mean_s - ecfg.risk_aversion_beta * std_s

        breakdown: Dict[str, float] = {
            "wrap_ratio": round(ecfg.w_wrap_ratio * wrap_ratio, 4),
            "center_align": round(ecfg.w_center_align * float(np.mean(center_align_vals)), 4),
            "obs_confidence": round(ecfg.w_obs_confidence * obs_conf, 4),
            "approach_ease": round(ecfg.w_approach_ease * approach_ease, 4),
            "manipulability": round(ecfg.w_manipulability * manip, 4),
            "unknown_approach_pen": round(-ecfg.w_unknown_approach_pen * unk_app, 4),
            "unknown_close_pen": round(-ecfg.w_unknown_close_pen * unk_cls, 4),
            "type_penalty": round(-type_pen, 4),
            "uncertainty_std_pen": round(-ecfg.risk_aversion_beta * std_s, 4),
        }
        return ScoredGrasp(
            grasp=grasp,
            hard_reject_reason=None,
            score_breakdown=breakdown,
            total_score=total,
            uncertainty_mean=mean_s,
            uncertainty_std=std_s,
            uncertainty_worst=worst_s,
        )

    def evaluate_batch(
        self,
        grasps: List[Grasp],
        wm: WorldModelSnapshot,
        hyp: ObjectHypothesis,
        reachability_score_fn: Optional[Callable[[Grasp], float]] = None,
        seed: int = 42,
    ) -> List[ScoredGrasp]:
        """후보 리스트 일괄 평가 후 총점 내림차순(통과 후보 우선) 정렬 반환."""
        rng = np.random.default_rng(seed)
        results = [self.evaluate_one(g, wm, hyp, rng, reachability_score_fn) for g in grasps]
        results.sort(key=lambda s: (s.hard_reject_reason is None, s.total_score), reverse=True)
        return results
