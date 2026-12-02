"""M5: motion_controller — 충돌 회피 경로 계획, 수직 선형 보간, 그리퍼 접촉력/폭 판별 (Algo 4).

핵심 알고리즘 (파지_알고리즘_포함.md Algo 4):
1. 충돌 회피 계획 (`plan_pick_trajectory`):
   - AMR 본체 + 2-박스 상판 + 바닥 + 손목 D455(124x26x29mm) 충돌 모델 검사
   - PRE_GRASP(+0.14m) -> DESCEND(1.5cm 간격 수직 선형 보간) -> LIFT(+0.30m 수직 선형 보간)
2. 파지 성공 판별 (`evaluate_grasp_success`):
   - 그리퍼 닫힘 후 속도 0 수렴 시:
     * 그리퍼 슬라이드가 완전 닫힘 한계(허공 파지)에 도달하지 않았거나
     * 접촉력이 grasp_success_force_n(20N) 이상이면 파지 성공으로 판정
3. 베이스 포즈 동기화 및 안전 복귀 (`plan_safe_retreat`):
   - 매 이동 후 `T_world_base`, `T_base_arm0` 동기화
   - 실패 시 즉시 현재 위치에서 수직 +0.15m 상승 -> HOME 복귀
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .config import MotionConfig, RobotGeometryConfig
from .grasp_pose_estimator import build_pitched_2fgp20_rotation
from .kinematics_ik import CollisionChecker, M0609Kinematics, plan_cartesian_linear_ik


@dataclass
class PickPlan:
    """M5 경로 계획 출력 스키마."""

    ok: bool
    reason: str
    q_pre: Optional[np.ndarray] = None                # (6,) rad PRE_GRASP 관절각
    q_descend_path: Optional[List[np.ndarray]] = None # PRE_GRASP -> DESCEND 선형 웨이포인트
    q_grasp: Optional[np.ndarray] = None              # (6,) rad 최종 파지 관절각
    q_lift_path: Optional[List[np.ndarray]] = None    # DESCEND -> LIFT 선형 웨이포인트
    min_clearance_m: float = -1.0                     # 전체 경로 최소 차체/상판/D455 이격 거리 (m)
    max_lateral_dev_m: float = 0.0                    # 하강 보간 중 목표 경로 편차 최댓값 (m)
    used_pitch_deg: float = 90.0                      # 실제 채택된 접근각 (90°=수직 Top-Down)
    used_strategy: str = "vertical_pca"               # "vertical_pca" | "pitched_pca" | "pitched_horiz"
    T_base_grasp: Optional[np.ndarray] = None         # 채택된 최종 파지 TCP 포즈 (base_link 기준)
    T_base_pre: Optional[np.ndarray] = None           # 채택된 PRE_GRASP TCP 포즈 (base_link 기준)
    candidate_log: List[Dict[str, Any]] = field(default_factory=list)  # 각 후보 시도·탈락 사유·이격거리·시간 로그


def _plan_single_pose_trajectory(
    T_base_grasp: np.ndarray,
    T_base_arm0: np.ndarray,
    q_current: np.ndarray,
    kin: M0609Kinematics,
    col_checker: CollisionChecker,
    motion_cfg: MotionConfig,
    used_pitch_deg: float = 90.0,
    used_strategy: str = "vertical_pca",
) -> PickPlan:
    """단일 목표 포즈(T_base_grasp)에 대한 PRE_GRASP -> DESCEND -> LIFT 충돌 회피 경로 계획."""
    T_base_grasp = np.asarray(T_base_grasp, dtype=np.float64).copy()
    # 접근축(+X) 반대 방향으로 pre_grasp_offset_z_m 만큼 후퇴 (수직 90°일 때는 기존 +Z와 동일)
    ax = T_base_grasp[:3, 0]
    ax_norm = float(np.linalg.norm(ax))
    u_ax = (ax / ax_norm) if ax_norm > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
    T_base_pre = T_base_grasp.copy()
    T_base_pre[:3, 3] = T_base_grasp[:3, 3] - u_ax * float(motion_cfg.pre_grasp_offset_z_m)

    T_base_lift = T_base_grasp.copy()
    T_base_lift[2, 3] += float(motion_cfg.lift_offset_z_m)

    # 1) PRE_GRASP 다중 시드 충돌 회피 IK
    q_pre, clr_pre = kin.solve_ik_tcp_multiseed(
        T_base_arm0, T_base_pre, q_current, col_checker=col_checker, min_floor_z_m=0.02, iters=80
    )
    if q_pre is None:
        why = "pre_grasp_ik_unconverged" if clr_pre < -5.0 else f"pre_grasp_collision(clr={clr_pre*100:.2f}cm)"
        return PickPlan(ok=False, reason=why, min_clearance_m=clr_pre, used_pitch_deg=used_pitch_deg, used_strategy=used_strategy)

    # 2) PRE_GRASP -> DESCEND 선형 보간 IK
    q_desc_path, clr_desc = plan_cartesian_linear_ik(
        T_base_arm0, T_base_pre, T_base_grasp, q_pre, kin, col_checker,
        step_m=motion_cfg.cartesian_step_m, min_floor_z_m=0.005,
    )
    if q_desc_path is None:
        return PickPlan(
            ok=False, reason="descend_linear_ik_or_collision_failed",
            min_clearance_m=clr_desc, used_pitch_deg=used_pitch_deg, used_strategy=used_strategy,
        )
    q_grasp = q_desc_path[-1].copy()

    # 3) DESCEND -> LIFT 수직 선형 보간 IK (+ 리치 초과 시 높이·몸쪽 당김 폴백)
    lift_step = max(motion_cfg.cartesian_step_m * 2.0, 0.025)
    q_lift_path, clr_lift = plan_cartesian_linear_ik(
        T_base_arm0, T_base_grasp, T_base_lift, q_grasp, kin, col_checker,
        step_m=lift_step, min_floor_z_m=0.005,
    )
    if q_lift_path is None:
        xy_norm = float(np.linalg.norm(T_base_grasp[:2, 3]))
        u_rad = (T_base_grasp[:2, 3] / xy_norm) if xy_norm > 1e-4 else np.array([1.0, 0.0])
        for dz_try, pull_in in (
            (0.22, 0.0), (0.18, 0.0), (0.14, 0.0),
            (0.24, 0.08), (0.22, 0.14), (0.18, 0.12), (0.14, 0.18),
        ):
            T_lift_fb = T_base_grasp.copy()
            T_lift_fb[:2, 3] -= u_rad * pull_in
            T_lift_fb[2, 3] += dz_try
            q_lift_path, clr_lift = plan_cartesian_linear_ik(
                T_base_arm0, T_base_grasp, T_lift_fb, q_grasp, kin, col_checker,
                step_m=lift_step, min_floor_z_m=0.005,
            )
            if q_lift_path is not None:
                break
    if q_lift_path is None:
        return PickPlan(
            ok=False, reason="lift_linear_ik_or_collision_failed",
            min_clearance_m=clr_lift, used_pitch_deg=used_pitch_deg, used_strategy=used_strategy,
        )

    # 하강 경로 편차 검증 (수직이면 XY 편차, 경사면 직선 경로로부터의 수직 편차)
    p0 = T_base_pre[:3, 3]
    p1 = T_base_grasp[:3, 3]
    seg = p1 - p0
    seg_len = max(float(np.linalg.norm(seg)), 1e-6)
    seg_u = seg / seg_len
    max_lat = 0.0
    for q_wp in q_desc_path:
        T_h = kin.fk_links(T_base_arm0, q_wp)[-1]
        p_tcp = T_h[:3, 3] + T_h[:3, :3] @ kin.tcp_in_housing
        rel = p_tcp - p0
        perp = rel - float(np.dot(rel, seg_u)) * seg_u
        max_lat = max(max_lat, float(np.linalg.norm(perp)))

    return PickPlan(
        ok=True,
        reason="ok",
        q_pre=q_pre,
        q_descend_path=q_desc_path,
        q_grasp=q_grasp,
        q_lift_path=q_lift_path,
        min_clearance_m=min(clr_pre, clr_desc, clr_lift),
        max_lateral_dev_m=max_lat,
        used_pitch_deg=used_pitch_deg,
        used_strategy=used_strategy,
        T_base_grasp=T_base_grasp,
        T_base_pre=T_base_pre,
    )


def plan_pick_trajectory(
    T_base_tcp: np.ndarray,
    T_base_arm0: np.ndarray,
    q_current: np.ndarray,
    kin: M0609Kinematics,
    col_checker: CollisionChecker,
    motion_cfg: MotionConfig,
) -> PickPlan:
    """Algo 4: PRE_GRASP -> DESCEND -> LIFT 전신 충돌 회피 계획.

    - approach_mode == "vertical_only": 기존 수직 Top-Down(90°) 단일 계획
    - approach_mode in ("pitch_fallback", "pitch_rescan"):
      3단계 계층형 완화 (Stage 1 수직 90° -> Stage 2 거리 연동 Pitch + PCA yaw -> Stage 3 수평 손가락 perp_out + Pitch)
    """
    T_base_tcp = np.asarray(T_base_tcp, dtype=np.float64)
    cand_log: List[Dict[str, Any]] = []
    if motion_cfg.approach_mode == "vertical_only":
        t0 = time.perf_counter()
        p = _plan_single_pose_trajectory(
            T_base_tcp, T_base_arm0, q_current, kin, col_checker, motion_cfg,
            used_pitch_deg=90.0, used_strategy="vertical_pca",
        )
        cand_log.append({
            "strategy": "vertical_pca", "pitch_deg": 90.0, "ok": p.ok,
            "reason": p.reason, "clr_cm": round(p.min_clearance_m * 100.0, 2),
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        })
        p.candidate_log = cand_log
        return p

    pos = T_base_tcp[:3, 3]
    v_xy = np.array([pos[0] - T_base_arm0[0, 3], pos[1] - T_base_arm0[1, 3], 0.0], dtype=np.float64)
    r_arm = float(np.linalg.norm(v_xy))
    out_dir = (v_xy / r_arm) if r_arm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    # PCA 닫힘축(XY 투영)과 수평 손가락 닫힘축(perp_out) 준비
    u_pca = np.array([T_base_tcp[0, 1], T_base_tcp[1, 1], 0.0], dtype=np.float64)
    if float(np.linalg.norm(u_pca)) < 1e-4:
        u_pca = np.array([-out_dir[1], out_dir[0], 0.0], dtype=np.float64)
    u_horiz = np.array([-out_dir[1], out_dir[0], 0.0], dtype=np.float64)

    pitch_seq = (
        motion_cfg.pitch_candidates_near_deg
        if r_arm <= float(motion_cfg.pitch_far_thresh_m)
        else motion_cfg.pitch_candidates_far_deg
    )

    last_fail: Optional[PickPlan] = None
    # Stage 1 & 2: 수직(90°) 또는 거리 연동 Pitch + PCA 닫힘축 유지
    for pitch_deg in pitch_seq:
        if pitch_deg >= 89.5:
            T_cand = T_base_tcp.copy()
            strat = "vertical_pca"
        else:
            pr = np.radians(float(pitch_deg))
            ax = out_dir * float(np.cos(pr)) + np.array([0.0, 0.0, -float(np.sin(pr))], dtype=np.float64)
            R_cand = build_pitched_2fgp20_rotation(ax, u_pca)
            if R_cand is None:
                continue
            T_cand = np.eye(4, dtype=np.float64)
            T_cand[:3, :3] = R_cand
            T_cand[:3, 3] = pos
            strat = "pitched_pca"
        t0 = time.perf_counter()
        plan = _plan_single_pose_trajectory(
            T_cand, T_base_arm0, q_current, kin, col_checker, motion_cfg,
            used_pitch_deg=float(pitch_deg), used_strategy=strat,
        )
        cand_log.append({
            "strategy": strat, "pitch_deg": float(pitch_deg), "ok": plan.ok,
            "reason": plan.reason, "clr_cm": round(plan.min_clearance_m * 100.0, 2),
            "ms": round((time.perf_counter() - t0) * 1000.0, 1),
        })
        if plan.ok:
            plan.candidate_log = cand_log
            return plan
        last_fail = plan

    # Stage 3: 수평 손가락(perp_out) + 경사 Pitch 폴백 (낮은 봉투·바닥 충돌 구제)
    if motion_cfg.enable_horiz_finger_fallback:
        for pitch_deg in (72.0, 62.0, 52.0, 44.0):
            pr = np.radians(float(pitch_deg))
            ax = out_dir * float(np.cos(pr)) + np.array([0.0, 0.0, -float(np.sin(pr))], dtype=np.float64)
            R_cand = build_pitched_2fgp20_rotation(ax, u_horiz)
            if R_cand is None:
                continue
            T_cand = np.eye(4, dtype=np.float64)
            T_cand[:3, :3] = R_cand
            T_cand[:3, 3] = pos
            t0 = time.perf_counter()
            plan = _plan_single_pose_trajectory(
                T_cand, T_base_arm0, q_current, kin, col_checker, motion_cfg,
                used_pitch_deg=float(pitch_deg), used_strategy="pitched_horiz",
            )
            cand_log.append({
                "strategy": "pitched_horiz", "pitch_deg": float(pitch_deg), "ok": plan.ok,
                "reason": plan.reason, "clr_cm": round(plan.min_clearance_m * 100.0, 2),
                "ms": round((time.perf_counter() - t0) * 1000.0, 1),
            })
            if plan.ok:
                plan.candidate_log = cand_log
                return plan
            last_fail = plan

    out = last_fail if last_fail is not None else PickPlan(ok=False, reason="all_pitch_candidates_failed")
    out.candidate_log = cand_log
    return out


def plan_rescan_view_pose(
    T_base_grasp: np.ndarray,
    T_base_arm0: np.ndarray,
    q_current: np.ndarray,
    kin: M0609Kinematics,
    col_checker: CollisionChecker,
    motion_cfg: MotionConfig,
) -> Optional[np.ndarray]:
    """Track A 재스캔용 경사 관측 자세 IK 탐색 (접근축 -ax 방향으로 Min-Z 이상 후퇴)."""
    ax = T_base_grasp[:3, 0]
    an = float(np.linalg.norm(ax))
    u_ax = (ax / an) if an > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
    base_st = float(motion_cfg.rescan_standoff_m)
    for st_m in (base_st, base_st - 0.04, base_st - 0.08, base_st + 0.04):
        if st_m < 0.22:
            continue
        T_view = T_base_grasp.copy()
        T_view[:3, 3] = T_base_grasp[:3, 3] - u_ax * st_m
        q_view, _ = kin.solve_ik_tcp_multiseed(
            T_base_arm0, T_view, q_current, col_checker=col_checker, min_floor_z_m=0.05, iters=70
        )
        if q_view is not None:
            return q_view
    return None


def evaluate_grasp_success(
    slide_positions_m: np.ndarray,
    pad_forces_n: np.ndarray,
    motion_cfg: MotionConfig,
    slide_cmd_m: Optional[np.ndarray] = None,
) -> Tuple[bool, str]:
    """Algo 4-3: 그리퍼 닫힘 완료 시 폭 + 접촉력 + 위치 막힘(pos_stall, FEM 연체 대응) 기반 판별.

    2FGP20 슬라이드 규약:
    - 열림 = 0.0 m, 완전 닫힘 = +-0.13 m (`gripper_slide_closed_m = 0.128 m`)
    - 완전 닫힘(>= 0.128 - eps)이면서 접촉력이 낮으면 허공 파지 실패로 간주
    - GPU FEM 연체는 RigidContactView 접촉력이 0으로 보고될 수 있으므로,
      중간 폭에서 명령(slide_cmd_m)보다 실제 슬라이드가 막혀 멈춘 경우(pos_stall)도 파지 성공으로 인정
    """
    slides = np.abs(np.asarray(slide_positions_m, dtype=np.float64).reshape(2))
    forces = np.asarray(pad_forces_n, dtype=np.float64).reshape(2)
    avg_slide = float(np.mean(slides))
    min_force = float(np.min(forces))
    max_force = float(np.max(forces))

    # 1) 양쪽 패드 접촉력이 충분하면 확실한 파지 성공 (강체)
    if min_force >= motion_cfg.grasp_success_force_n:
        return True, f"force_ok (min={min_force:.1f}N, slide={avg_slide:.3f}m)"

    # 2) 완전 닫힘(허공 파지) 체크
    if avg_slide >= (motion_cfg.gripper_slide_closed_m - motion_cfg.gripper_width_eps_m):
        return False, f"empty_grasp_fully_closed (slide={avg_slide:.3f}m, max_f={max_force:.1f}N)"

    # 3) 중간 폭에서 멈추고 일정 접촉력(>=5N)이 걸려 있으면 성공
    if avg_slide > motion_cfg.gripper_width_eps_m and max_force >= 5.0:
        return True, f"width_and_contact_ok (slide={avg_slide:.3f}m, max_f={max_force:.1f}N)"

    # 4) FEM 연체 대응 (pos_stall): 중간 폭에서 명령보다 실제 슬라이드가 >=8mm 막혀 정지한 경우
    if slide_cmd_m is not None and avg_slide > motion_cfg.gripper_width_eps_m:
        cmds = np.abs(np.asarray(slide_cmd_m, dtype=np.float64).reshape(2))
        stall_m = float(np.mean(cmds - slides))
        if stall_m >= 0.008:
            return True, f"pos_stall_soft_ok (slide={avg_slide:.3f}m, stall={stall_m*1000:.1f}mm)"

    return False, f"insufficient_grasp (slide={avg_slide:.3f}m, forces={forces.round(1).tolist()}N)"


def plan_safe_retreat(
    T_base_arm0: np.ndarray,
    q_current: np.ndarray,
    kin: M0609Kinematics,
    col_checker: CollisionChecker,
    motion_cfg: MotionConfig,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Algo 5: 실패 시 현재 위치에서 즉시 수직 +0.15m 상승 경로 + HOME 관절각 반환."""
    T_h_cur = kin.fk_links(T_base_arm0, q_current)[-1]
    T_tcp_cur = T_h_cur.copy()
    T_tcp_cur[:3, 3] = T_h_cur[:3, 3] + T_h_cur[:3, :3] @ kin.tcp_in_housing

    T_tcp_up = T_tcp_cur.copy()
    T_tcp_up[2, 3] += float(motion_cfg.retreat_offset_z_m)

    q_up_path, _ = plan_cartesian_linear_ik(
        T_base_arm0, T_tcp_cur, T_tcp_up, q_current, kin, col_checker,
        step_m=0.03, min_floor_z_m=0.005,
    )
    if q_up_path is None:
        q_up_path = [q_current.copy()]
    q_home = np.radians(motion_cfg.home_joints_deg)
    return q_up_path, q_home
