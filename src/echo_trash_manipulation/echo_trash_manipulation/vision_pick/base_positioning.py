"""M4: base_positioning — 높이 단차 도넛 반경 산출, 3-포즈 IK 사전 검증, cmd_vel 제어 (Algo 3).

핵심 알고리즘 (파지_알고리즘_포함.md Algo 3):
1. 유효 작업 도넛 반경 [r_min, r_max]:
   - r_min = r_deck_edge + d_deck_margin
   - r_max = sqrt(max(0, R_eff^2 - (H - z_g - L_ee)^2)) * alpha_margin
   - r_opt = r_min + ratio * (r_max - r_min)
2. 목표 AMR 포즈 산출:
   - u = normalize(p_amr_xy - p_obj_xy), p_arm_target_xy = p_obj_xy + r_opt * u
   - T_base_arm 오프셋 역보정 및 물체 정면 Heading theta_amr = atan2(y_obj - y_amr, x_obj - x_amr)
3. IK 사전 도달성 검증 (Feasibility Check):
   - 산출된 정차 포즈에서 OBSERVE_REFINE / PRE_GRASP / DESCEND 모두 IK + 충돌 검사 통과 검증
   - 실패 시 반경 r ∈ [r_min, r_max], 방위각 theta ± delta 후보 샘플링으로 최소 이동 해 선택
4. cmd_vel P-제어기 (`compute_cmd_vel`):
   - ROS 2 `/arm_robot/cmd_vel` 규격 (linear.x, angular.z) 출력
   - 완료 조건: 수평 오차 < 0.03m, 헤딩 오차 < 3°, 속도 정지
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from .config import BasePositioningConfig, MotionConfig, RobotGeometryConfig
from .grasp_pose_estimator import build_topdown_2fgp20_rotation
from .kinematics_ik import CollisionChecker, M0609Kinematics, plan_cartesian_linear_ik
from .transforms import invert_se3


@dataclass
class BaseGoal:
    """M4 출력 스키마: AMR 목표 정차 포즈 및 3-포즈 IK 사전 검증 결과."""

    amr_world_xy: np.ndarray        # (2,) float64 목표 AMR base_link 월드 XY (m)
    amr_world_yaw_rad: float        # 목표 AMR 월드 Yaw (rad)
    expected_arm_dist_m: float      # 정차 후 arm_base ~ 물체 수평 거리 (m)
    r_min_m: float                  # 유효 내반경 (m)
    r_max_m: float                  # 유효 외반경 (m)
    r_opt_m: float                  # 기본 최적 반경 (m)
    ik_reachable: bool              # OBSERVE_REFINE + PRE_GRASP + DESCEND 모두 IK 통과 여부
    min_clearance_m: float          # 사전 검증 시 최소 차체/상판/D455 이격 거리 (m)
    move_dist_m: float              # 현재 AMR 위치로부터 이동 거리 (m)
    reason: str                     # 상태 설명 ("ok", "sampled_fallback", "no_feasible_pose")


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def compute_effective_annulus(
    z_grasp_m: float,
    robot_cfg: RobotGeometryConfig,
    base_cfg: BasePositioningConfig,
) -> Tuple[float, float, float]:
    """Algo 3-1: 높이 단차(H)를 고려한 바닥 유효 작업 도넛 반경 (r_min, r_max, r_opt) 산출."""
    r_min = float(base_cfg.r_deck_edge_m + base_cfg.d_deck_margin_m)
    H = float(robot_cfg.arm_base_z_m)
    L_ee = float(robot_cfg.tcp_in_housing_m[0])
    R_eff = float(base_cfg.arm_eff_reach_m)
    dz = H - float(z_grasp_m) - L_ee
    r_max_raw = float(np.sqrt(max(0.0, R_eff * R_eff - dz * dz))) * float(base_cfg.alpha_margin)
    r_max = max(r_min + 0.05, r_max_raw)
    r_opt = r_min + float(base_cfg.target_reach_ratio) * (r_max - r_min)
    return r_min, r_max, r_opt


def _make_base_transform(xy: np.ndarray, yaw_rad: float) -> np.ndarray:
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1], T[0, 3] = c, -s, float(xy[0])
    T[1, 0], T[1, 1], T[1, 3] = s, c, float(xy[1])
    return T


def _check_three_pose_feasibility(
    amr_xy: np.ndarray,
    amr_yaw: float,
    obj_world_pos: np.ndarray,
    yaw_world_rad: float,
    T_base_arm0: np.ndarray,
    kin: M0609Kinematics,
    col_checker: CollisionChecker,
    motion_cfg: MotionConfig,
) -> Tuple[bool, float]:
    """Algo 3-3: 후보 AMR 정차 포즈에서 OBSERVE_REFINE / PRE_GRASP / DESCEND 모두 IK + 충돌 통과 검증."""
    T_world_base = _make_base_transform(amr_xy, amr_yaw)
    T_base_world = invert_se3(T_world_base)

    # 1) OBSERVE_REFINE 자세 비충돌 검증
    q_obs = np.radians(motion_cfg.observe_joints_deg)
    Ts_obs = kin.fk_links(T_base_arm0, q_obs)
    clr_obs, ok_obs = col_checker.check_full_arm_clearance(Ts_obs, min_floor_z_m=0.02)
    if not ok_obs:
        return False, clr_obs

    # 2) PRE_GRASP 포즈 IK + 충돌 검증
    R_w = build_topdown_2fgp20_rotation(yaw_world_rad)
    T_w_grasp = np.eye(4, dtype=np.float64)
    T_w_grasp[:3, :3] = R_w
    T_w_grasp[:3, 3] = obj_world_pos

    T_w_pre = T_w_grasp.copy()
    T_w_pre[2, 3] += float(motion_cfg.pre_grasp_offset_z_m)

    T_base_pre = T_base_world @ T_w_pre
    T_base_grasp = T_base_world @ T_w_grasp

    q_pre, clr_pre = kin.solve_ik_tcp_multiseed(
        T_base_arm0, T_base_pre, q_obs, col_checker=col_checker, min_floor_z_m=0.02, iters=70
    )
    if q_pre is None:
        return False, -1.0

    # 3) PRE_GRASP -> DESCEND 수직 보간 경로 전 구간 IK + 충돌 검증
    q_path, clr_desc = plan_cartesian_linear_ik(
        T_base_arm0, T_base_pre, T_base_grasp, q_pre, kin, col_checker,
        step_m=max(motion_cfg.cartesian_step_m, 0.02), min_floor_z_m=0.005,
    )
    if q_path is None:
        return False, clr_desc

    return True, min(clr_obs, clr_pre, clr_desc)


def plan_amr_base_goal(
    obj_world_pos: np.ndarray,
    yaw_world_rad: float,
    cur_amr_xy: np.ndarray,
    T_base_arm0: np.ndarray,
    kin: M0609Kinematics,
    col_checker: CollisionChecker,
    robot_cfg: RobotGeometryConfig,
    base_cfg: BasePositioningConfig,
    motion_cfg: MotionConfig,
) -> BaseGoal:
    """Algo 3-2 & 3-3: 최적 AMR 정차 포즈 산출 + 3-포즈 IK 사전 검증 및 실패 시 반경/방위각 탐색."""
    obj_pos = np.asarray(obj_world_pos, dtype=np.float64).reshape(3)
    obj_xy = obj_pos[:2]
    cur_xy = np.asarray(cur_amr_xy, dtype=np.float64).reshape(2)

    r_min, r_max, r_opt = compute_effective_annulus(obj_pos[2], robot_cfg, base_cfg)

    # 현재 AMR 위치 -> 물체 반대 방향 단위 벡터 u
    vec = cur_xy - obj_xy
    dn = float(np.linalg.norm(vec))
    u0 = vec / dn if dn > 1e-4 else np.array([-1.0, 0.0], dtype=np.float64)
    base_angle = float(np.arctan2(u0[1], u0[0]))

    arm_off_xy = T_base_arm0[:2, 3]

    def _candidate_amr_pose(r_val: float, ang_offset_rad: float) -> Tuple[np.ndarray, float]:
        ang = base_angle + ang_offset_rad
        u = np.array([np.cos(ang), np.sin(ang)], dtype=np.float64)
        p_arm_xy = obj_xy + r_val * u
        # 물체를 정면(+X)으로 바라보는 AMR 헤딩
        theta_amr = float(np.arctan2(obj_xy[1] - p_arm_xy[1], obj_xy[0] - p_arm_xy[0]))
        c, s = float(np.cos(theta_amr)), float(np.sin(theta_amr))
        R2 = np.array([[c, -s], [s, c]], dtype=np.float64)
        # arm_base_world = amr_world + R2 @ arm_off_xy  =>  amr_world = arm_base_world - R2 @ arm_off_xy
        p_amr_xy = p_arm_xy - R2 @ arm_off_xy
        return p_amr_xy, theta_amr

    # 1순위: 기본 최적 반경 r_opt, 현재 방향(offset=0)
    amr_xy0, yaw0 = _candidate_amr_pose(r_opt, 0.0)
    ok0, clr0 = _check_three_pose_feasibility(
        amr_xy0, yaw0, obj_pos, yaw_world_rad, T_base_arm0, kin, col_checker, motion_cfg
    )
    if ok0:
        return BaseGoal(
            amr_world_xy=amr_xy0,
            amr_world_yaw_rad=yaw0,
            expected_arm_dist_m=r_opt,
            r_min_m=r_min,
            r_max_m=r_max,
            r_opt_m=r_opt,
            ik_reachable=True,
            min_clearance_m=clr0,
            move_dist_m=float(np.linalg.norm(amr_xy0 - cur_xy)),
            reason="ok",
        )

    # 2순위: 반경 r ∈ [r_min, r_max] & 방위각 theta ± delta 샘플링 (최소 이동 거리 우선)
    r_cands = np.linspace(r_min + 0.02, r_max - 0.02, 5)
    ang_cands = np.radians([0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0])
    cand_list = []
    for rv in r_cands:
        for da in ang_cands:
            xy_c, yaw_c = _candidate_amr_pose(float(rv), float(da))
            cand_list.append((float(np.linalg.norm(xy_c - cur_xy)), float(rv), xy_c, yaw_c))
    cand_list.sort(key=lambda x: x[0])

    for move_d, rv, xy_c, yaw_c in cand_list:
        ok_c, clr_c = _check_three_pose_feasibility(
            xy_c, yaw_c, obj_pos, yaw_world_rad, T_base_arm0, kin, col_checker, motion_cfg
        )
        if ok_c:
            return BaseGoal(
                amr_world_xy=xy_c,
                amr_world_yaw_rad=yaw_c,
                expected_arm_dist_m=rv,
                r_min_m=r_min,
                r_max_m=r_max,
                r_opt_m=r_opt,
                ik_reachable=True,
                min_clearance_m=clr_c,
                move_dist_m=move_d,
                reason="sampled_fallback",
            )

    return BaseGoal(
        amr_world_xy=amr_xy0,
        amr_world_yaw_rad=yaw0,
        expected_arm_dist_m=r_opt,
        r_min_m=r_min,
        r_max_m=r_max,
        r_opt_m=r_opt,
        ik_reachable=False,
        min_clearance_m=-1.0,
        move_dist_m=float(np.linalg.norm(amr_xy0 - cur_xy)),
        reason="no_feasible_pose",
    )


def compute_cmd_vel(
    cur_xy: np.ndarray,
    cur_yaw_rad: float,
    goal_xy: np.ndarray,
    goal_yaw_rad: float,
    cfg: BasePositioningConfig,
) -> Tuple[float, float, bool]:
    """3단계 정밀 cmd_vel P-제어기 (회전 -> 직진 -> 최종 헤딩 정렬) -> (linear_x m/s, angular_z rad/s, reached)."""
    diff = np.asarray(goal_xy, dtype=np.float64) - np.asarray(cur_xy, dtype=np.float64)
    dist = float(np.linalg.norm(diff))
    yaw_err_final = _wrap_angle(goal_yaw_rad - cur_yaw_rad)

    if dist <= cfg.pos_tolerance_m and abs(yaw_err_final) <= cfg.yaw_tolerance_rad:
        return 0.0, 0.0, True

    # 위치 도달 후 최종 헤딩만 정밀 정렬
    if dist <= cfg.pos_tolerance_m:
        wz = float(np.clip(1.6 * yaw_err_final, -cfg.max_angular_vel_rad_s, cfg.max_angular_vel_rad_s))
        return 0.0, wz, False

    # 목표점 방향 계산 (후진 필요 시 소거리면 후진 허용, 아니면 회전 후 전진)
    heading_to_goal = float(np.arctan2(diff[1], diff[0]))
    err_fwd = _wrap_angle(heading_to_goal - cur_yaw_rad)
    err_bwd = _wrap_angle(heading_to_goal + np.pi - cur_yaw_rad)

    if abs(err_bwd) < abs(err_fwd) and dist < 0.45:
        # 45cm 이내 미세 후진 백오프는 제자리 180° 회전 대신 부드럽게 후진
        if abs(err_bwd) > np.radians(20.0):
            wz = float(np.clip(1.5 * err_bwd, -cfg.max_angular_vel_rad_s, cfg.max_angular_vel_rad_s))
            return 0.0, wz, False
        vx = -float(np.clip(0.8 * dist, 0.04, cfg.max_linear_vel_m_s))
        wz = float(np.clip(1.2 * err_bwd, -cfg.max_angular_vel_rad_s, cfg.max_angular_vel_rad_s))
        return vx, wz, False

    if abs(err_fwd) > np.radians(18.0):
        wz = float(np.clip(1.5 * err_fwd, -cfg.max_angular_vel_rad_s, cfg.max_angular_vel_rad_s))
        return 0.0, wz, False

    vx = float(np.clip(0.8 * dist, 0.04, cfg.max_linear_vel_m_s))
    wz = float(np.clip(1.2 * err_fwd, -cfg.max_angular_vel_rad_s, cfg.max_angular_vel_rad_s))
    return vx, wz, False
