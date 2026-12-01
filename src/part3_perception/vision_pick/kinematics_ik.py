"""M0609C 해석적 기하 야코비안 DLS IK 및 전신·상판·바닥·D455 충돌 검사기 (M4/M5 공용).

특징:
- 최신 origin/jhk `mobile_manipulator_m0609c.usd` 실측 조인트 체인 내장 (오프라인 단위 테스트에서도 Isaac Sim과 0.0mm 동일 FK/IK)
- 최단각 래핑(joint_4/joint_6)으로 358° 헛돌기 자기충돌 방지
- Algo 4 충돌 모델: AMR 차체 + 2-박스 상판 + 바닥 + 2FGP20(Housing/Finger) + 손목 D455(124x26x29mm) OBB + 팔 링크 선분
- 1~2cm 간격 카테시안 수직 선형 보간 IK (`plan_cartesian_linear_ik`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .config import MotionConfig, RobotGeometryConfig
from .transforms import invert_se3, pose_wxyz_to_mat


# 최신 origin/jhk mobile_manipulator_m0609c.usd 실측 조인트 체인 (Model/base_link -> Tool_2FGP20/Housing)
M0609C_DEFAULT_CHAIN = [
    {"parent": "Model/base_link", "child": "Model/link_1", "p0": [0.0, 0.0, 0.10000000149011612], "q0_wxyz": [1.0, 0.0, 0.0, 0.0], "p1": [0.0, 0.0, 0.0], "q1_wxyz": [1.0, 0.0, 0.0, 0.0], "axis": "Z", "lo_deg": -360.0, "hi_deg": 360.0},
    {"parent": "Model/link_1", "child": "Model/link_2", "p0": [0.0, 0.006200000178068876, 0.0], "q0_wxyz": [0.49989816546440125, -0.5001018047332764, -0.4999999701976776, -0.4999999701976776], "p1": [0.0, 0.0, 0.0], "q1_wxyz": [1.0, 0.0, 0.0, 0.0], "axis": "Z", "lo_deg": -95.0, "hi_deg": 95.0},
    {"parent": "Model/link_2", "child": "Model/link_3", "p0": [0.41100001335144043, 0.0, 0.0], "q0_wxyz": [0.7070347666740417, 0.0, 0.0, 0.7071787714958191], "p1": [0.0, 0.0, 0.0], "q1_wxyz": [1.0, 0.0, 0.0, 0.0], "axis": "Z", "lo_deg": -150.0, "hi_deg": 150.0},
    {"parent": "Model/link_3", "child": "Model/link_4", "p0": [0.0, -0.36800000071525574, 0.0], "q0_wxyz": [0.7070347666740417, 0.7071787714958191, 0.0, 0.0], "p1": [0.0, 0.0, 0.0], "q1_wxyz": [1.0, 0.0, 0.0, 0.0], "axis": "Z", "lo_deg": -360.0, "hi_deg": 360.0},
    {"parent": "Model/link_4", "child": "Model/link_5", "p0": [0.0, 0.0, 0.0], "q0_wxyz": [0.7070347666740417, -0.7071787714958191, 0.0, 0.0], "p1": [0.0, 0.0, 0.0], "q1_wxyz": [1.0, 0.0, 0.0, 0.0], "axis": "Z", "lo_deg": -135.0, "hi_deg": 135.0},
    {"parent": "Model/link_5", "child": "Model/link_6", "p0": [0.0, -0.12099999934434891, 0.0], "q0_wxyz": [0.7070347666740417, 0.7071787714958191, 0.0, 0.0], "p1": [0.0, 0.0, 0.0], "q1_wxyz": [1.0, 0.0, 0.0, 0.0], "axis": "Z", "lo_deg": -360.0, "hi_deg": 360.0},
    {"parent": "Model/link_6", "child": "Model/tool0", "p0": [0.0, 0.0, 0.0], "q0_wxyz": [-3.0908619663705394e-08, 0.7071067690849304, 3.0908619663705394e-08, 0.7071067690849304], "p1": [0.0, 0.0, 0.0], "q1_wxyz": [1.0, 0.0, 0.0, 0.0], "axis": None, "lo_deg": None, "hi_deg": None},
    {"parent": "Model/tool0", "child": "Tool_2FGP20/Housing", "p0": [0.0, 0.0, 0.0], "q0_wxyz": [1.0, 0.0, 0.0, 0.0], "p1": [0.0, 0.0, 0.0], "q1_wxyz": [1.0, 0.0, 0.0, 0.0], "axis": None, "lo_deg": None, "hi_deg": None},
]

_AX_IDX = {"X": 0, "Y": 1, "Z": 2}


def _axis_rot(ax: str, q: float) -> np.ndarray:
    c, s = float(np.cos(q)), float(np.sin(q))
    T = np.eye(4, dtype=np.float64)
    if ax == "X":
        T[1:3, 1:3] = [[c, -s], [s, c]]
    elif ax == "Y":
        T[0, 0], T[0, 2], T[2, 0], T[2, 2] = c, s, -s, c
    else:
        T[0:2, 0:2] = [[c, -s], [s, c]]
    return T


def _rotvec_from_rotmat(R: np.ndarray) -> np.ndarray:
    tr = float(np.clip((R[0, 0] + R[1, 1] + R[2, 2] - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(tr))
    if theta < 1e-6:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    s = np.sin(theta)
    if abs(s) < 1e-6:
        return np.zeros(3, dtype=np.float64)
    return (theta / (2.0 * s)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)


def unwrap_shortest_joints(q_sol: np.ndarray, q_ref: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """joint_1, joint_4, joint_6 등의 +-360° 관절을 q_ref와 가장 가까운 등가각으로 래핑해 358° 헛돌기 방지."""
    q = q_sol.copy()
    for i in (0, 3, 5):
        cand = q[i]
        best = cand
        best_d = abs(cand - q_ref[i])
        for k in (-1, 1):
            c2 = cand + k * 2.0 * np.pi
            if lo[i] <= c2 <= hi[i] and abs(c2 - q_ref[i]) < best_d:
                best = c2
                best_d = abs(c2 - q_ref[i])
        q[i] = best
    return q


class M0609Kinematics:
    """M0609C + 2FGP20 해석적 기하 야코비안 FK/IK 솔버."""

    def __init__(self, robot_cfg: RobotGeometryConfig, chain_spec: Optional[List[Dict]] = None) -> None:
        self.robot_cfg = robot_cfg
        self.tcp_in_housing = np.array(robot_cfg.tcp_in_housing_m, dtype=np.float64)
        spec = chain_spec if chain_spec is not None else M0609C_DEFAULT_CHAIN

        self._links = []
        lo_list, hi_list = [], []
        for item in spec:
            J0 = pose_wxyz_to_mat(np.array(item["p0"]), np.array(item["q0_wxyz"]))
            J1i = invert_se3(pose_wxyz_to_mat(np.array(item["p1"]), np.array(item["q1_wxyz"])))
            ax = item["axis"]
            self._links.append((J0, J1i, ax))
            if ax is not None:
                lo_list.append(np.radians(float(item["lo_deg"])))
                hi_list.append(np.radians(float(item["hi_deg"])))
        self.lo = np.array(lo_list, dtype=np.float64)
        self.hi = np.array(hi_list, dtype=np.float64)

    def tcp_to_housing_pose(self, T_frame_tcp: np.ndarray) -> np.ndarray:
        """목표 TCP 포즈(회전=Housing, 위치=TCP) -> Housing 원점 포즈 변환."""
        T_h = np.asarray(T_frame_tcp, dtype=np.float64).copy()
        T_h[:3, 3] = T_h[:3, 3] - T_h[:3, :3] @ self.tcp_in_housing
        return T_h

    def fk_links(self, T_frame_arm0: np.ndarray, q: np.ndarray) -> List[np.ndarray]:
        """모든 체인 링크 포즈 반환: [base_link_0, link_1..6, tool0, Housing]."""
        T = np.asarray(T_frame_arm0, dtype=np.float64).copy()
        Ts = [T.copy()]
        ji = 0
        for J0, J1i, ax in self._links:
            if ax is not None:
                T = T @ J0 @ _axis_rot(ax, float(q[ji])) @ J1i
                ji += 1
            else:
                T = T @ J0 @ J1i
            Ts.append(T.copy())
        return Ts

    def solve_ik_housing(
        self,
        T_frame_arm0: np.ndarray,
        T_goal_housing: np.ndarray,
        q_seed: np.ndarray,
        iters: int = 80,
        pos_tol_m: float = 0.002,
        rot_tol_rad: float = 0.015,
    ) -> Tuple[np.ndarray, bool, float, float]:
        """Housing 포즈 목표에 대한 DLS IK 풀이 -> (q_sol, ok, pos_err_m, rot_err_rad)."""
        q = np.clip(np.asarray(q_seed, dtype=np.float64).copy(), self.lo, self.hi)
        p_goal = T_goal_housing[:3, 3]
        R_goal = T_goal_housing[:3, :3]
        eye6 = 1e-3 * np.eye(6, dtype=np.float64)

        for _ in range(iters):
            T = T_frame_arm0.copy()
            j_pos, j_ax = [], []
            ji = 0
            for J0, J1i, ax in self._links:
                if ax is not None:
                    Tj = T @ J0
                    j_pos.append(Tj[:3, 3])
                    j_ax.append(Tj[:3, _AX_IDX[ax]])
                    T = Tj @ _axis_rot(ax, float(q[ji])) @ J1i
                    ji += 1
                else:
                    T = T @ J0 @ J1i
            p_ee = T[:3, 3]
            ep = p_goal - p_ee
            ang = _rotvec_from_rotmat(R_goal @ T[:3, :3].T)
            p_err = float(np.linalg.norm(ep))
            r_err = float(np.linalg.norm(ang))
            if p_err <= pos_tol_m and r_err <= rot_tol_rad:
                return q, True, p_err, r_err

            ew = 0.35 * ang
            Jm = np.empty((6, 6), dtype=np.float64)
            for k in range(6):
                ax_k = j_ax[k]
                Jm[:3, k] = np.cross(ax_k, p_ee - j_pos[k])
                Jm[3:, k] = 0.35 * ax_k
            e = np.concatenate([ep, ew])
            dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + eye6, e)
            q = np.clip(q + dq, self.lo, self.hi)

        T_end = self.fk_links(T_frame_arm0, q)[-1]
        p_err = float(np.linalg.norm(p_goal - T_end[:3, 3]))
        r_err = float(np.linalg.norm(_rotvec_from_rotmat(R_goal @ T_end[:3, :3].T)))
        return q, (p_err <= pos_tol_m and r_err <= rot_tol_rad), p_err, r_err

    def solve_ik_tcp_multiseed(
        self,
        T_base_arm0: np.ndarray,
        T_base_tcp: np.ndarray,
        q_ref: np.ndarray,
        col_checker: Optional["CollisionChecker"] = None,
        min_floor_z_m: float = 0.005,
        iters: int = 80,
    ) -> Tuple[Optional[np.ndarray], float]:
        """다중 시드로 TCP IK 풀이 + 충돌 검사 통과하는 최단 이동 해 반환 -> (q_sol or None, clearance_m)."""
        T_goal_h = self.tcp_to_housing_pose(T_base_tcp)
        p_tcp = T_base_tcp[:3, 3]
        yaw_est = float(np.arctan2(p_tcp[1], p_tcp[0]))

        # 기본 시드(팔꿈치 상향 안전 자세들) + 현재 관절 시드
        base_seeds = [
            q_ref.copy(),
            np.radians([np.degrees(yaw_est), 35.0, 95.0, 0.0, 50.0, -180.0]),
            np.radians([np.degrees(yaw_est), 55.0, 75.0, 0.0, 50.0, -180.0]),
            np.radians([np.degrees(yaw_est), 20.0, 110.0, 0.0, 50.0, -180.0]),
            np.radians([np.degrees(yaw_est), 45.0, 85.0, 0.0, 50.0, 0.0]),
        ]

        best_q: Optional[np.ndarray] = None
        best_cost = 1e9
        best_clr = -1.0
        best_rejected_clr = -1e9
        ik_converged_any = False

        for sd in base_seeds:
            q_sol, ok, _, _ = self.solve_ik_housing(T_base_arm0, T_goal_h, sd, iters=iters)
            if not ok:
                continue
            ik_converged_any = True
            q_sol = unwrap_shortest_joints(q_sol, q_ref, self.lo, self.hi)
            if col_checker is not None:
                Ts = self.fk_links(T_base_arm0, q_sol)
                clr, ok_c = col_checker.check_full_arm_clearance(Ts, min_floor_z_m=min_floor_z_m)
                if not ok_c:
                    best_rejected_clr = max(best_rejected_clr, clr)
                    continue
            else:
                clr = 0.10

            cost = float(np.linalg.norm(q_sol - q_ref)) - 0.5 * min(clr, 0.10)
            if cost < best_cost:
                best_cost = cost
                best_q = q_sol
                best_clr = clr

        if best_q is None:
            # IK는 수렴했으나 충돌로 탈락한 경우 실제 최선 이격(음수 또는 <0.015m) 반환, IK 자체가 안 풀리면 -9.99m
            return None, (best_rejected_clr if ik_converged_any else -9.99)
        return best_q, best_clr


def _sample_box(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    mid = 0.5 * (lo + hi)
    pts = []
    for x in (lo[0], mid[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                pts.append([x, y, z])
    return np.array(pts, dtype=np.float64)


def _aabb_signed_clearance(pts: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
    dx = np.maximum(0.0, np.maximum(bmin[0] - pts[:, 0], pts[:, 0] - bmax[0]))
    dy = np.maximum(0.0, np.maximum(bmin[1] - pts[:, 1], pts[:, 1] - bmax[1]))
    dz = np.maximum(0.0, np.maximum(bmin[2] - pts[:, 2], pts[:, 2] - bmax[2]))
    out_d = np.sqrt(dx * dx + dy * dy + dz * dz)
    inside = (
        (pts[:, 0] >= bmin[0]) & (pts[:, 0] <= bmax[0]) &
        (pts[:, 1] >= bmin[1]) & (pts[:, 1] <= bmax[1]) &
        (pts[:, 2] >= bmin[2]) & (pts[:, 2] <= bmax[2])
    )
    if np.any(inside):
        pen = -np.minimum(
            np.minimum(pts[:, 0] - bmin[0], bmax[0] - pts[:, 0]),
            np.minimum(
                np.minimum(pts[:, 1] - bmin[1], bmax[1] - pts[:, 1]),
                np.minimum(pts[:, 2] - bmin[2], bmax[2] - pts[:, 2]),
            ),
        )
        return np.where(inside, pen, out_d)
    return out_d


class CollisionChecker:
    """Algo 4-1: AMR 본체, 2-박스 상판, 바닥, 2FGP20 + 손목 D455(124x26x29mm) 충돌 검사기."""

    def __init__(self, robot_cfg: RobotGeometryConfig) -> None:
        self.cfg = robot_cfg
        self.chassis_min = np.array(robot_cfg.chassis_aabb_min, dtype=np.float64)
        self.chassis_max = np.array(robot_cfg.chassis_aabb_max, dtype=np.float64)
        self.stand1_min = np.array(robot_cfg.stand_box1_min, dtype=np.float64)
        self.stand1_max = np.array(robot_cfg.stand_box1_max, dtype=np.float64)
        self.stand2_min = np.array(robot_cfg.stand_box2_min, dtype=np.float64)
        self.stand2_max = np.array(robot_cfg.stand_box2_max, dtype=np.float64)

        # 공구(Housing + Finger) + 손목 D455 하우징(124x26x29mm + 마운트) 로컬 샘플 점
        self.tool_pts_local = np.vstack([
            _sample_box(np.array(robot_cfg.housing_obb_min), np.array(robot_cfg.housing_obb_max)),
            _sample_box(np.array(robot_cfg.finger_obb_min), np.array(robot_cfg.finger_obb_max)),
            _sample_box(np.array(robot_cfg.d455_obb_min), np.array(robot_cfg.d455_obb_max)),
        ])

    def body_clearance_of_points(self, pts_base: np.ndarray) -> float:
        c0 = _aabb_signed_clearance(pts_base, self.chassis_min, self.chassis_max)
        c1 = _aabb_signed_clearance(pts_base, self.stand1_min, self.stand1_max)
        c2 = _aabb_signed_clearance(pts_base, self.stand2_min, self.stand2_max)
        return float(np.min(np.minimum(c0, np.minimum(c1, c2))))

    def check_full_arm_clearance(
        self,
        Ts_arm_in_base: List[np.ndarray],
        min_floor_z_m: float = 0.005,
    ) -> Tuple[float, bool]:
        """팔 링크(link_2~Housing) + 공구/D455 OBB의 차체·상판·바닥 이격 검사 -> (min_clearance_m, ok)."""
        T_housing = Ts_arm_in_base[-1]
        tool_pts_base = (self.tool_pts_local @ T_housing[:3, :3].T) + T_housing[:3, 3]

        # 1) 바닥 충돌 검사 (공구·D455 최저점 >= min_floor_z_m)
        min_z = float(np.min(tool_pts_base[:, 2]))
        floor_clr = min_z - float(min_floor_z_m)
        if floor_clr < 0.0:
            return floor_clr, False

        # 2) 공구·D455 <-> 차체·상판 이격
        c_tool = self.body_clearance_of_points(tool_pts_base)
        if c_tool < self.cfg.min_body_clearance_m:
            return c_tool, False

        # 3) 팔 링크 선분 샘플(link_2~Housing) <-> 차체·상판 이격
        seg_pts = []
        for i0, i1 in ((2, 3), (3, 4), (4, 5), (5, 6), (6, 8)):
            p0, p1 = Ts_arm_in_base[i0][:3, 3], Ts_arm_in_base[i1][:3, 3]
            for a in (0.25, 0.5, 0.75, 1.0):
                seg_pts.append(p0 + (p1 - p0) * a)
        seg_arr = np.array(seg_pts, dtype=np.float64)
        c_ch = float(np.min(_aabb_signed_clearance(seg_arr, self.chassis_min, self.chassis_max)))
        # link_4 이후 원위 링크만 상판 박스와 검사 (link_2/3 하단은 스탠드 상판과 연결)
        distal = seg_arr[4:]
        c_st = float(np.min(np.minimum(
            _aabb_signed_clearance(distal, self.stand1_min, self.stand1_max),
            _aabb_signed_clearance(distal, self.stand2_min, self.stand2_max),
        )))
        min_clr = min(c_tool, c_ch, c_st)
        return min_clr, (min_clr >= self.cfg.min_body_clearance_m)


def plan_cartesian_linear_ik(
    T_base_arm0: np.ndarray,
    T_base_tcp_start: np.ndarray,
    T_base_tcp_end: np.ndarray,
    q_start: np.ndarray,
    kin: M0609Kinematics,
    col_checker: CollisionChecker,
    step_m: float = 0.015,
    min_floor_z_m: float = 0.005,
) -> Tuple[Optional[List[np.ndarray]], float]:
    """Algo 4-3: 1~2cm 간격 수직 선형 카테시안 웨이포인트 IK + 전 구간 충돌 검사."""
    dist = float(np.linalg.norm(T_base_tcp_end[:3, 3] - T_base_tcp_start[:3, 3]))
    n_steps = max(2, int(np.ceil(dist / max(step_m, 0.005))))
    q_path: List[np.ndarray] = [q_start.copy()]
    q_prev = q_start.copy()
    min_clr = 1e9

    for k in range(1, n_steps + 1):
        alpha = float(k) / float(n_steps)
        T_wp = T_base_tcp_start.copy()
        T_wp[:3, 3] = T_base_tcp_start[:3, 3] + alpha * (T_base_tcp_end[:3, 3] - T_base_tcp_start[:3, 3])
        T_h = kin.tcp_to_housing_pose(T_wp)
        q_k, ok, _, _ = kin.solve_ik_housing(T_base_arm0, T_h, q_prev, iters=60)
        if not ok:
            return None, -1.0
        q_k = unwrap_shortest_joints(q_k, q_prev, kin.lo, kin.hi)
        # 급격한 관절 점프 방지 (연속 1.5cm 이동에서 관절 점프 > 35° 차단)
        if float(np.max(np.abs(q_k - q_prev))) > np.radians(35.0):
            return None, -1.0
        Ts = kin.fk_links(T_base_arm0, q_k)
        clr, ok_c = col_checker.check_full_arm_clearance(Ts, min_floor_z_m=min_floor_z_m)
        if not ok_c:
            return None, clr
        min_clr = min(min_clr, clr)
        q_path.append(q_k)
        q_prev = q_k

    return q_path, min_clr
