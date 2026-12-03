"""M5 운동학 검증 (M0609+AMR 기구학, 오프라인 Reachability Map, 허용 오차 IK, 경로 연속성, AMR 가상 베이스 재평가).

- `M0609AnalyticBackend`: Isaac Sim 없이 오프라인 검증 가능한 순수 NumPy M0609 + 2FGP20 기구학.
- `UsdChainKinematicsBackend`: Isaac Sim USD 조인트 체인을 그대로 감싸는 어댑터 (`pick_place_bags.py` 호환).
- `ReachabilityMap`: 오프라인 사전 계산 및 고속 조회 (`.npz` 저장/로드 지원).
- `KinematicsVerifier`: 허용 오차 IK, 대칭 쌍 선택, pre->grasp 직선 연속성 + 팔 링크 차체 충돌 검사,
  IK 부족 시 AMR 가상 베이스 위치 재평가(`BaseAlignRequest`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import GraspSystemConfig
from .evaluator import _aabb_min_clearance
from .interfaces import KinematicsBackend
from .types import BaseAlignRequest, Grasp, ScoredGrasp


def _axis_rot4(axis: str, angle: float) -> np.ndarray:
    c, s = float(np.cos(angle)), float(np.sin(angle))
    R = np.eye(4, dtype=float)
    if axis == "X":
        R[1, 1], R[1, 2], R[2, 1], R[2, 2] = c, -s, s, c
    elif axis == "Y":
        R[0, 0], R[0, 2], R[2, 0], R[2, 2] = c, s, -s, c
    else:
        R[0, 0], R[0, 1], R[1, 0], R[1, 1] = c, -s, s, c
    return R


def _trans4(x: float, y: float, z: float) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[0, 3], T[1, 3], T[2, 3] = x, y, z
    return T


def _rotvec_fast(Re: np.ndarray) -> np.ndarray:
    """순수 NumPy 3x3 회전행렬 -> 회전벡터 (axis * angle)."""
    tr = float(np.clip((Re[0, 0] + Re[1, 1] + Re[2, 2] - 1.0) * 0.5, -1.0, 1.0))
    th = float(np.arccos(tr))
    if th < 1e-6:
        return np.zeros(3, dtype=float)
    s = float(np.sin(th))
    if abs(s) < 1e-5:
        # 180도 근방 특이 처리
        diag = np.maximum(0.0, 0.5 * (np.diag(Re) + 1.0))
        axis = np.sqrt(diag)
        if Re[2, 1] - Re[1, 2] < 0:
            axis[0] = -axis[0]
        if Re[0, 2] - Re[2, 0] < 0:
            axis[1] = -axis[1]
        if Re[1, 0] - Re[0, 1] < 0:
            axis[2] = -axis[2]
        an = float(np.linalg.norm(axis))
        return (th / max(1e-8, an)) * axis
    return (th / (2.0 * s)) * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]], dtype=float)


class M0609AnalyticBackend(KinematicsBackend):
    """Doosan M0609 (리치 0.90m) + Ranger Mini 스탠드 + 2FGP20 Housing 순수 NumPy 기구학 백엔드.

    - 오프라인 테스트, Reachability Map 구축, ROS 2 경량 노드에서 Isaac Sim 없이 실행 가능.
    - 링크 치수는 Doosan M0609 공식 규격(d1=0.135, a2=0.411, a3=0.368, d6=0.121m)과
      `grasp_planner.py`의 스탠드 높이(z=0.67m)를 반영.
    """

    def __init__(self, cfg: GraspSystemConfig, T_base_arm: Optional[np.ndarray] = None) -> None:
        self.cfg = cfg
        # 스탠드 상판 위 M0609 베이스 위치 (grasp_planner.py STAND_AABB_MAX z=0.67m)
        if T_base_arm is None:
            self._T_base_arm = _trans4(0.0, 0.0, 0.670)
        else:
            self._T_base_arm = T_base_arm.copy()

        # M0609 표준 기구학 링크 체인 (J0, J1_inv, axis)
        # Housing +X가 tool0 +Z(접근 방향)와 일치하도록 고정 회전 포함
        R_tool_housing = np.eye(4, dtype=float)
        # tool0 +Z -> Housing +X, tool0 +Y -> Housing +Y, tool0 -X -> Housing +Z
        R_tool_housing[:3, :3] = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)

        self._chain: List[Tuple[np.ndarray, np.ndarray, Optional[str]]] = [
            (_trans4(0.0, 0.0, 0.135), np.eye(4), "Z"),          # joint_1 (yaw)
            (_trans4(0.0, 0.0, 0.0), np.eye(4), "Y"),            # joint_2 (shoulder pitch)
            (_trans4(0.0, 0.0, 0.411), np.eye(4), "Y"),          # joint_3 (elbow pitch)
            (_trans4(0.0, 0.0, 0.368), np.eye(4), "Z"),          # joint_4 (forearm roll)
            (_trans4(0.0, 0.0, 0.0), np.eye(4), "Y"),            # joint_5 (wrist pitch)
            (_trans4(0.0, 0.0, 0.121), np.eye(4), "Z"),          # joint_6 (wrist roll)
            (R_tool_housing, np.eye(4), None),                   # tool0 -> Housing
        ]
        self._lo = np.radians([-360.0, -95.0, -135.0, -360.0, -135.0, -360.0])
        self._hi = np.radians([+360.0, +95.0, +135.0, +360.0, +135.0, +360.0])

    @property
    def joint_limits(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._lo, self._hi

    @property
    def T_base_arm(self) -> np.ndarray:
        return self._T_base_arm

    def fk(self, q: np.ndarray) -> List[np.ndarray]:
        T = self._T_base_arm.copy()
        out = [T.copy()]
        ji = 0
        for J0, J1i, ax in self._chain:
            if ax is not None:
                T = T @ J0 @ _axis_rot4(ax, float(q[ji])) @ J1i
                ji += 1
            else:
                T = T @ J0 @ J1i
            out.append(T.copy())
        return out

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        ax_idx = {"X": 0, "Y": 1, "Z": 2}
        T = self._T_base_arm.copy()
        j_pos = []
        j_ax = []
        ji = 0
        for J0, J1i, ax in self._chain:
            if ax is not None:
                Tj = T @ J0
                j_pos.append(Tj[:3, 3].copy())
                j_ax.append(Tj[:3, ax_idx[ax]].copy())
                T = Tj @ _axis_rot4(ax, float(q[ji])) @ J1i
                ji += 1
            else:
                T = T @ J0 @ J1i
        p_ee = T[:3, 3]
        J = np.empty((6, 6), dtype=float)
        for k in range(6):
            J[:3, k] = np.cross(j_ax[k], p_ee - j_pos[k])
            J[3:, k] = j_ax[k]
        return J

    def ik(
        self,
        T_housing_base: np.ndarray,
        q_seed: np.ndarray,
        iters: int = 70,
    ) -> Tuple[np.ndarray, bool, float]:
        kcfg = self.cfg.kinematics
        q = np.clip(q_seed.astype(float).copy(), self._lo, self._hi)
        p_goal = T_housing_base[:3, 3]
        R_goal = T_housing_base[:3, :3]
        damp = kcfg.ik_damping * np.eye(6, dtype=float)

        for _ in range(iters):
            Ts = self.fk(q)
            T_ee = Ts[-1]
            ep = p_goal - T_ee[:3, 3]
            ang = _rotvec_fast(R_goal @ T_ee[:3, :3].T)
            p_err = float(np.linalg.norm(ep))
            r_err = float(np.linalg.norm(ang))
            if p_err <= kcfg.ik_pos_tol_m and r_err <= kcfg.ik_rot_tol_rad:
                return q, True, p_err

            J = self.jacobian(q)
            # 회전 가중치 0.3 적용 (기존 pick_place_bags.py와 동일 스케일)
            Jw = J.copy()
            Jw[3:, :] *= 0.3
            e = np.concatenate([ep, 0.3 * ang])
            dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + damp, e)
            q = np.clip(q + dq, self._lo, self._hi)

        T_end = self.fk(q)[-1]
        p_err = float(np.linalg.norm(p_goal - T_end[:3, 3]))
        return q, False, p_err


class UsdChainKinematicsBackend(KinematicsBackend):
    """Isaac Sim USD에서 추출한 `links_seq` / `fk_fn` / `ik_fn`을 감싸는 어댑터."""

    def __init__(
        self,
        T_base_arm: np.ndarray,
        joint_lo: np.ndarray,
        joint_hi: np.ndarray,
        fk_fn: Callable[[np.ndarray, np.ndarray], List[np.ndarray]],
        ik_fn: Callable[[np.ndarray, np.ndarray, np.ndarray, int], Tuple[np.ndarray, bool, np.ndarray]],
    ) -> None:
        self._T_base_arm = T_base_arm.copy()
        self._lo = joint_lo.copy()
        self._hi = joint_hi.copy()
        self._fk_fn = fk_fn
        self._ik_fn = ik_fn

    @property
    def joint_limits(self) -> Tuple[np.ndarray, np.ndarray]:
        return self._lo, self._hi

    @property
    def T_base_arm(self) -> np.ndarray:
        return self._T_base_arm

    def fk(self, q: np.ndarray) -> List[np.ndarray]:
        return self._fk_fn(self._T_base_arm, q)

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        eps = 1e-4
        T0 = self.fk(q)[-1]
        p0, R0 = T0[:3, 3], T0[:3, :3]
        J = np.empty((6, 6), dtype=float)
        for k in range(6):
            qp = q.copy()
            qp[k] += eps
            Tp = self.fk(qp)[-1]
            J[:3, k] = (Tp[:3, 3] - p0) / eps
            J[3:, k] = _rotvec_fast(Tp[:3, :3] @ R0.T) / eps
        return J

    def ik(
        self,
        T_housing_base: np.ndarray,
        q_seed: np.ndarray,
        iters: int = 70,
    ) -> Tuple[np.ndarray, bool, float]:
        q_sol, ok, err = self._ik_fn(self._T_base_arm, T_housing_base, q_seed, iters)
        return q_sol, bool(ok), float(np.linalg.norm(err[:3]))


def compute_manipulability(J: np.ndarray) -> float:
    """요시카와 조작성 지수 sqrt(det(J J^T)) (0에 가까울수록 특이점)."""
    JJt = J @ J.T
    det = max(0.0, float(np.linalg.det(JJt)))
    return float(np.sqrt(det))


class ReachabilityMap:
    """오프라인 사전 계산 Reachability Map (base_link 위치 x 접근 기울기 -> 조작성 점수)."""

    def __init__(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        zs: np.ndarray,
        tilts_deg: np.ndarray,
        scores: np.ndarray,
    ) -> None:
        self.xs = xs
        self.ys = ys
        self.zs = zs
        self.tilts_deg = tilts_deg
        self.scores = scores  # (nx, ny, nz, nt), 0.0이면 도달 불가

    @classmethod
    def build(cls, backend: KinematicsBackend, cfg: GraspSystemConfig) -> "ReachabilityMap":
        """오프라인 샘플링으로 Reachability Map 구축."""
        kcfg = cfg.kinematics
        gcfg = cfg.gripper
        tcp_in_h = np.array(gcfg.tcp_in_housing, dtype=float)

        xs = np.arange(kcfg.rmap_x_range[0], kcfg.rmap_x_range[1] + 1e-6, kcfg.rmap_pos_step_m)
        ys = np.arange(kcfg.rmap_y_range[0], kcfg.rmap_y_range[1] + 1e-6, kcfg.rmap_pos_step_m)
        zs = np.arange(kcfg.rmap_z_range[0], kcfg.rmap_z_range[1] + 1e-6, kcfg.rmap_pos_step_m)
        tilts = np.array(kcfg.rmap_tilt_bins_deg, dtype=float)
        scores = np.zeros((len(xs), len(ys), len(zs), len(tilts)), dtype=np.float32)

        chassis_min = np.array(cfg.world.chassis_aabb_min, dtype=float)
        chassis_max = np.array(cfg.world.chassis_aabb_max, dtype=float)
        stand_min = np.array(cfg.world.stand_aabb_min, dtype=float)
        stand_max = np.array(cfg.world.stand_aabb_max, dtype=float)

        q_base_seed = np.radians([0.0, 45.0, 90.0, 0.0, 45.0, 0.0])

        for ix, x in enumerate(xs):
            for iy, y in enumerate(ys):
                yaw = float(np.arctan2(y, x))
                out_xy = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=float)
                y_ax = np.array([-np.sin(yaw), np.cos(yaw), 0.0], dtype=float)
                for iz, z in enumerate(zs):
                    tcp = np.array([x, y, z], dtype=float)
                    for it, t_deg in enumerate(tilts):
                        tr = float(np.radians(t_deg))
                        ax = out_xy * np.sin(tr) + np.array([0.0, 0.0, -np.cos(tr)])
                        z_ax = np.cross(ax, y_ax)
                        T_h = np.eye(4, dtype=float)
                        T_h[:3, :3] = np.column_stack([ax, y_ax, z_ax])
                        T_h[:3, 3] = tcp - T_h[:3, :3] @ tcp_in_h

                        q0 = q_base_seed.copy()
                        q0[0] = yaw
                        q_sol, ok, _ = backend.ik(T_h, q0, iters=40)
                        if not ok:
                            continue
                        # 팔 링크 차체 충돌 체크
                        Ts = backend.fk(q_sol)
                        if _arm_links_clearance(Ts, chassis_min, chassis_max, stand_min, stand_max) < cfg.evaluator.body_clearance_min_m:
                            continue
                        manip = compute_manipulability(backend.jacobian(q_sol))
                        scores[ix, iy, iz, it] = float(np.clip(manip / 0.15, 0.05, 1.0))
        return cls(xs, ys, zs, tilts, scores)

    def query(self, tcp_base: np.ndarray, approach_dir: np.ndarray) -> float:
        """온라인 <0.1ms 조회: 도달 불가 시 0.0, 가능 시 (0, 1] 조작성 점수."""
        if not (
            self.xs[0] <= tcp_base[0] <= self.xs[-1]
            and self.ys[0] <= tcp_base[1] <= self.ys[-1]
            and self.zs[0] <= tcp_base[2] <= self.zs[-1]
        ):
            return 0.0
        ix = int(np.argmin(np.abs(self.xs - tcp_base[0])))
        iy = int(np.argmin(np.abs(self.ys - tcp_base[1])))
        iz = int(np.argmin(np.abs(self.zs - tcp_base[2])))
        tilt_deg = float(np.degrees(np.arccos(np.clip(-approach_dir[2], -1.0, 1.0))))
        it = int(np.argmin(np.abs(self.tilts_deg - tilt_deg)))
        return float(self.scores[ix, iy, iz, it])

    def save(self, path: Path) -> None:
        np.savez_compressed(path, xs=self.xs, ys=self.ys, zs=self.zs, tilts_deg=self.tilts_deg, scores=self.scores)

    @classmethod
    def load(cls, path: Path) -> "ReachabilityMap":
        d = np.load(path)
        return cls(d["xs"], d["ys"], d["zs"], d["tilts_deg"], d["scores"])


def _arm_links_clearance(
    Ts: List[np.ndarray],
    chassis_min: np.ndarray,
    chassis_max: np.ndarray,
    stand_min: np.ndarray,
    stand_max: np.ndarray,
    obstacles: Optional[List] = None,
) -> float:
    """팔 링크(link_2 ~ Housing) 선분 샘플 점들의 차체·스탠드·장애물 최소 이격 거리(m)."""
    seg_pts = []
    n = len(Ts)
    # 인덱스 2(shoulder) ~ 끝(Housing)까지 선분 샘플링
    for i in range(2, n - 1):
        p0, p1 = Ts[i][:3, 3], Ts[i + 1][:3, 3]
        for a in (0.33, 0.67, 1.0):
            seg_pts.append(p0 + (p1 - p0) * a)
    if not seg_pts:
        return 1.0
    pts = np.array(seg_pts, dtype=float)
    c_ch = _aabb_min_clearance(pts, chassis_min, chassis_max)
    # 근위 링크는 스탠드 위에 장착되므로 원위 링크(인덱스 3 이후)만 스탠드 충돌 검사
    pts_distal = pts[3:] if len(pts) > 3 else pts
    c_st = _aabb_min_clearance(pts_distal, stand_min, stand_max)
    c_ob = min((_aabb_min_clearance(pts, np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)) for lo, hi in (obstacles or [])), default=1.0)
    return float(min(c_ch, c_st, c_ob))


class KinematicsVerifier:
    """M5 운동학 검증기: Reachability 필터 -> 허용 오차 IK -> 경로 연속성 -> AMR 가상 베이스 재평가."""

    def __init__(
        self,
        backend: KinematicsBackend,
        cfg: GraspSystemConfig,
        rmap: Optional[ReachabilityMap] = None,
    ) -> None:
        self.backend = backend
        self.cfg = cfg
        self.rmap = rmap if rmap is not None else ReachabilityMap.build(backend, cfg)
        self._chassis_min = np.array(cfg.world.chassis_aabb_min, dtype=float)
        self._chassis_max = np.array(cfg.world.chassis_aabb_max, dtype=float)
        self._stand_min = np.array(cfg.world.stand_aabb_min, dtype=float)
        self._stand_max = np.array(cfg.world.stand_aabb_max, dtype=float)
        self._prev_q_sol: Optional[np.ndarray] = None

    def reachability_score(self, grasp: Grasp) -> float:
        return self.rmap.query(grasp.tcp_grasp_base, grasp.approach_dir)

    def _build_seeds(self, T_grasp: np.ndarray, q_current: np.ndarray) -> List[np.ndarray]:
        yaw = float(np.arctan2(T_grasp[1, 3], T_grasp[0, 3]))
        seeds = [q_current.copy()]
        if self._prev_q_sol is not None:
            seeds.append(self._prev_q_sol.copy())
        # USD 실제 M0609 팔꿈치 위쪽 안전 자세(grasp_planner.py 검증 시드) + 오프라인 Analytic 시드 병행
        for s_deg in (
            [0.0, -25.0, 115.0, 0.0, 105.0, -180.0],
            [0.0, 75.0, 95.0, 0.0, -55.0, -180.0],
            [0.0, 55.0, 110.0, 0.0, -65.0, -180.0],
            [0.0, 45.0, 90.0, 0.0, 45.0, 0.0],
            [0.0, 30.0, 105.0, 0.0, 45.0, 0.0],
        ):
            s = np.radians(s_deg)
            s[0] = yaw
            seeds.append(s)
        return seeds

    def _perturbed_poses(self, grasp: Grasp) -> List[np.ndarray]:
        """허용 오차(접근 축 회전 roll, 기울기 tilt) 내에서 IK 탐색용 포즈 변형 생성."""
        T0 = grasp.T_grasp_base
        tol = grasp.tolerance
        poses = [T0]
        # 접근 축(+X) 회전(roll) ±tol, Y축 기울기(tilt) ±tol
        deltas = [
            ("X", +tol.roll_rad),
            ("X", -tol.roll_rad),
            ("Y", +tol.tilt_rad),
            ("Y", -tol.tilt_rad),
        ]
        for ax, ang in deltas[: max(0, self.cfg.kinematics.tol_ik_samples - 1)]:
            T_p = T0.copy()
            T_p[:3, :3] = T0[:3, :3] @ _axis_rot4(ax, ang)[:3, :3]
            poses.append(T_p)
        return poses

    def verify_one(self, scored: ScoredGrasp, q_current: np.ndarray) -> ScoredGrasp:
        """단일 M4 통과 후보에 대해 허용 오차 IK + 직선 경로 연속성 + 차체 충돌 검증."""
        if scored.hard_reject_reason is not None:
            scored.ik_feasible = False
            scored.kinematics_reject_reason = scored.hard_reject_reason
            return scored

        kcfg = self.cfg.kinematics
        g = scored.grasp
        lo, hi = self.backend.joint_limits

        # 1) 허용 오차 IK: 여러 변형 포즈 × 시드 중 조작성 + 관절 한계 여유가 가장 큰 해 선택
        best_q_g: Optional[np.ndarray] = None
        best_T_g: Optional[np.ndarray] = None
        best_manip = -1.0
        best_quality = -1e9

        for T_try in self._perturbed_poses(g):
            for seed in self._build_seeds(T_try, q_current):
                q_sol, ok, _ = self.backend.ik(T_try, seed, iters=kcfg.ik_iters)
                if not ok:
                    continue
                if abs(float(np.degrees(q_sol[4]))) < kcfg.wrist_singularity_deg:
                    continue
                Ts = self.backend.fk(q_sol)
                if _arm_links_clearance(Ts, self._chassis_min, self._chassis_max, self._stand_min, self._stand_max, self.cfg.world.obstacle_aabbs) < self.cfg.evaluator.body_clearance_min_m:
                    continue
                manip = compute_manipulability(self.backend.jacobian(q_sol))
                if manip < kcfg.min_manipulability:
                    continue
                # 관절 한계 여유 점수
                limit_margin = float(np.min(np.minimum(q_sol - lo, hi - q_sol)))
                qual = manip + 0.1 * min(limit_margin, 1.0)
                if qual > best_quality:
                    best_quality = qual
                    best_manip = manip
                    best_q_g = q_sol
                    best_T_g = T_try
                    break  # 이 포즈 변형에서 유효 해 발견 시 다음 변형으로

        if best_q_g is None or best_T_g is None:
            scored.ik_feasible = False
            scored.kinematics_reject_reason = "ik_or_body_collision"
            return scored

        # 2) pre-grasp -> grasp 직선 구간 연속성 + 전신 차체 충돌 검증
        T_pre = best_T_g.copy()
        T_pre[:3, 3] = best_T_g[:3, 3] - g.approach_dir * self.cfg.candidate.pre_standoff_m
        q_pre, ok_p, _ = self.backend.ik(T_pre, best_q_g, iters=kcfg.ik_iters)
        if not ok_p:
            scored.ik_feasible = False
            scored.kinematics_reject_reason = "pregrasp_ik_failed"
            return scored

        q_path = [q_pre]
        q_prev = q_pre
        steps = max(2, kcfg.path_steps)
        for s in np.linspace(1.0 / steps, 1.0, steps):
            T_s = T_pre.copy()
            T_s[:3, 3] = T_pre[:3, 3] + (best_T_g[:3, 3] - T_pre[:3, 3]) * float(s)
            if s < 1.0 - 1e-6:
                q_s, ok_s, _ = self.backend.ik(T_s, q_prev, iters=max(25, kcfg.ik_iters // 2))
                if not ok_s:
                    scored.ik_feasible = False
                    scored.kinematics_reject_reason = "path_ik_failed"
                    return scored
            else:
                q_s = best_q_g
            # 관절 연속성(뒤집힘/급점프 방지)
            max_jump = float(np.max(np.abs(np.degrees(q_s - q_prev))))
            if max_jump > kcfg.max_joint_jump_deg:
                scored.ik_feasible = False
                scored.kinematics_reject_reason = "path_joint_flip"
                return scored
            Ts_s = self.backend.fk(q_s)
            if _arm_links_clearance(Ts_s, self._chassis_min, self._chassis_max, self._stand_min, self._stand_max, self.cfg.world.obstacle_aabbs) < self.cfg.evaluator.body_clearance_min_m:
                scored.ik_feasible = False
                scored.kinematics_reject_reason = "path_chassis_collision"
                return scored
            q_path.append(q_s)
            q_prev = q_s

        scored.ik_feasible = True
        scored.q_pre = q_pre
        scored.q_grasp = best_q_g
        scored.q_path = q_path
        scored.manipulability = best_manip
        scored.kinematics_reject_reason = None
        return scored

    def verify_batch(
        self,
        scored_list: List[ScoredGrasp],
        q_current: np.ndarray,
        max_verify: int = 24,
    ) -> List[ScoredGrasp]:
        """상위 M4 통과 후보 검증 (Reachability Map 사전 필터링 + 대칭 동치 그룹 중복 해소)."""
        # M4 통과 후보만 대상으로 Reachability 우선 정렬
        valid_m4 = [s for s in scored_list if s.hard_reject_reason is None]
        valid_m4.sort(
            key=lambda s: (self.reachability_score(s.grasp) > 0.0, s.total_score + 0.5 * self.reachability_score(s.grasp)),
            reverse=True,
        )

        def _rank(sc: ScoredGrasp) -> float:
            # 현재 관절(q_current) 대비 불필요한 회전(특히 joint_6 180° 뒤집힘) 억제
            travel = float(np.linalg.norm(sc.q_pre - q_current)) if sc.q_pre is not None else 0.0
            j6_turn = abs(float(sc.q_pre[5] - q_current[5])) if sc.q_pre is not None else 0.0
            return sc.total_score + 0.2 * sc.manipulability - 0.15 * travel - 0.20 * j6_turn

        best_by_sym: Dict[int, ScoredGrasp] = {}
        verified: List[ScoredGrasp] = []
        for s in valid_m4[:max_verify]:
            res = self.verify_one(s, q_current)
            verified.append(res)
            if res.ik_feasible:
                gid = res.grasp.symmetry_group_id
                if gid not in best_by_sym or _rank(res) > _rank(best_by_sym[gid]):
                    best_by_sym[gid] = res

        feasible = sorted(best_by_sym.values(), key=_rank, reverse=True)
        if feasible and feasible[0].q_grasp is not None:
            self._prev_q_sol = feasible[0].q_grasp.copy()
        infeasible = [s for s in verified if not s.ik_feasible]
        return feasible + infeasible

    def suggest_base_alignment(
        self,
        scored_cands: List[ScoredGrasp],
        obj_center_xy: np.ndarray,
    ) -> Optional[BaseAlignRequest]:
        """IK 통과 후보가 부족할 때 가상 베이스 위치들에서 Reachability를 재평가해 최적 AMR 이동 제안."""
        kcfg = self.cfg.kinematics
        feasible_now = [s for s in scored_cands if s.ik_feasible]
        if (
            len(feasible_now) >= kcfg.base_align_min_ik_candidates
            and feasible_now[0].total_score >= kcfg.base_align_min_score
        ):
            return None

        # 가상 베이스 이동 후보 생성: 현재 물체를 optimal_amr_dist_m 정면에 두는 위치 + 주변 격자
        dist_now = float(np.linalg.norm(obj_center_xy))
        u_to_obj = obj_center_xy / max(1e-4, dist_now)
        yaw_to_obj = float(np.arctan2(obj_center_xy[1], obj_center_xy[0]))

        # 이상적 이동량 (현재 base_link 기준)
        ideal_dx = float((dist_now - kcfg.optimal_amr_dist_m) * u_to_obj[0])
        ideal_dy = float((dist_now - kcfg.optimal_amr_dist_m) * u_to_obj[1])
        virtual_bases = [
            (ideal_dx, ideal_dy, yaw_to_obj),
            (ideal_dx - 0.08, ideal_dy, yaw_to_obj),
            (ideal_dx + 0.08, ideal_dy, yaw_to_obj),
            (ideal_dx, ideal_dy + 0.12, yaw_to_obj),
            (ideal_dx, ideal_dy - 0.12, yaw_to_obj),
        ]

        # M4 통과 후보(또는 전체 후보 상위)의 TCP를 가상 베이스 좌표계로 변환해 Reachability Map 평가
        ref_cands = [s for s in scored_cands if s.hard_reject_reason is None][:16]
        if not ref_cands:
            ref_cands = scored_cands[:12]

        best_req: Optional[BaseAlignRequest] = None
        best_val = -1.0

        for dx, dy, dyaw in virtual_bases:
            c, s = float(np.cos(-dyaw)), float(np.sin(-dyaw))
            R_inv = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            shift = np.array([dx, dy, 0.0], dtype=float)

            pass_cnt = 0
            sum_score = 0.0
            for sc in ref_cands:
                tcp_v = R_inv @ (sc.grasp.tcp_grasp_base - shift)
                ax_v = R_inv @ sc.grasp.approach_dir
                rscore = self.rmap.query(tcp_v, ax_v)
                if rscore > 0.0:
                    pass_cnt += 1
                    sum_score += rscore
            if pass_cnt == 0 and ref_cands:
                # 최소한 물체 중심 자체가 Reachability 스윗스팟에 들어오는지 확인
                obj_v = R_inv @ (np.array([obj_center_xy[0], obj_center_xy[1], 0.15]) - shift)
                rscore_c = self.rmap.query(obj_v, np.array([0.3, 0.0, -0.95]))
                if rscore_c > 0.0:
                    pass_cnt = 1
                    sum_score = rscore_c

            val = pass_cnt + 0.5 * sum_score
            if val > best_val:
                best_val = val
                reason = "too_close" if dist_now < 0.55 else ("too_far" if dist_now > 0.90 else "ik_constrained")
                best_req = BaseAlignRequest(
                    delta_base_xy=(round(dx, 3), round(dy, 3)),
                    delta_yaw_rad=round(dyaw, 4),
                    expected_ik_pass_count=pass_cnt,
                    expected_best_score=round(sum_score / max(1, pass_cnt), 3),
                    reason=reason,
                )
        return best_req
