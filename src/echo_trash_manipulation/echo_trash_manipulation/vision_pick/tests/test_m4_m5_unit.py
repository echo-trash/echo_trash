"""M4(base_positioning) & M5(motion_controller) 단위 테스트 (파지_알고리즘_포함.md Phase 1 기준).

검증 항목:
- M4: 임의 바닥 좌표 5곳(너무 가까운 경우 포함)에 대해 산출된 AMR 정차 위치에서
      OBSERVE_REFINE / PRE_GRASP / DESCEND 모두 IK + 충돌 검사 통과 검증
- M4(cmd_vel): 2D 운동학 루프에서 compute_cmd_vel()이 <0.03m, <3°로 수렴하는지 검증
- M5: 고정 목표점으로 PRE_GRASP -> DESCEND(1.5cm 수직 보간) -> LIFT 계획 시
      상판·차체·바닥·D455 비충돌(clearance >= 0.015m) & 수직 편차 < 2mm 검증
- M5(Grasp 판별): 접촉력 충분 / 중간 폭+접촉 / 허공 완전 닫힘(실패) 판별 검증
"""

from __future__ import annotations

import numpy as np

from src.part3_perception.vision_pick.base_positioning import (
    compute_cmd_vel,
    compute_effective_annulus,
    plan_amr_base_goal,
)
from src.part3_perception.vision_pick.config import VisionPickConfig
from src.part3_perception.vision_pick.grasp_pose_estimator import build_topdown_2fgp20_rotation
from src.part3_perception.vision_pick.kinematics_ik import CollisionChecker, M0609Kinematics
from src.part3_perception.vision_pick.motion_controller import (
    evaluate_grasp_success,
    plan_pick_trajectory,
    plan_safe_retreat,
)


def _default_T_base_arm0(cfg: VisionPickConfig) -> np.ndarray:
    """최신 origin/jhk Arm AMR의 base_link -> base_link_0 고정 변환 (x=-0.015, y=0, z=0.620)."""
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [-0.015, 0.0, cfg.robot.arm_base_z_m]
    return T


def test_m4_five_floor_targets() -> None:
    cfg = VisionPickConfig()
    kin = M0609Kinematics(cfg.robot)
    col = CollisionChecker(cfg.robot)
    T_ba = _default_T_base_arm0(cfg)

    r_min, r_max, r_opt = compute_effective_annulus(0.17, cfg.robot, cfg.base_pos)
    print(f"[M4] 유효 도넛 반경: r_min={r_min:.3f}m, r_max={r_max:.3f}m, r_opt={r_opt:.3f}m")
    assert 0.55 <= r_min < r_opt < r_max <= 0.95

    test_targets = [
        ("원거리 우측", np.array([1.80, 0.55, 0.17]), np.radians(20.0)),
        ("초근접(백오프 필요)", np.array([0.42, 0.05, 0.16]), np.radians(-30.0)),
        ("후방 좌측", np.array([-0.85, 1.20, 0.18]), np.radians(45.0)),
        ("원거리 우하단", np.array([2.40, -1.10, 0.15]), np.radians(-60.0)),
        ("정면 근거리", np.array([0.75, 0.25, 0.17]), np.radians(0.0)),
    ]

    cur_amr_xy = np.array([0.0, 0.0], dtype=np.float64)
    for label, pos_w, yaw_w in test_targets:
        goal = plan_amr_base_goal(
            pos_w, yaw_w, cur_amr_xy, T_ba, kin, col, cfg.robot, cfg.base_pos, cfg.motion
        )
        print(
            f"  [M4 {label:14s}] reachable={goal.ik_reachable} reason={goal.reason:16s} "
            f"goal_xy={np.round(goal.amr_world_xy, 3).tolist()} yaw={np.degrees(goal.amr_world_yaw_rad):6.1f}° "
            f"dist={goal.expected_arm_dist_m:.3f}m clr={goal.min_clearance_m*100:.1f}cm"
        )
        assert goal.ik_reachable, f"M4 IK failed for {label}"
        assert goal.min_clearance_m >= cfg.robot.min_body_clearance_m


def test_m4_cmd_vel_convergence() -> None:
    cfg = VisionPickConfig()
    xy = np.array([0.0, 0.0], dtype=np.float64)
    yaw = 0.0
    goal_xy = np.array([0.65, -0.35], dtype=np.float64)
    goal_yaw = np.radians(-28.0)

    dt = 0.05
    reached = False
    for _ in range(int(cfg.base_pos.approach_timeout_s / dt)):
        vx, wz, done = compute_cmd_vel(xy, yaw, goal_xy, goal_yaw, cfg.base_pos)
        if done:
            reached = True
            break
        xy = xy + np.array([vx * np.cos(yaw), vx * np.sin(yaw)]) * dt
        yaw = float((yaw + wz * dt + np.pi) % (2.0 * np.pi) - np.pi)

    pos_err = float(np.linalg.norm(goal_xy - xy))
    yaw_err = float(abs(np.degrees((goal_yaw - yaw + np.pi) % (2.0 * np.pi) - np.pi)))
    print(f"[M4 cmd_vel] reached={reached}, pos_err={pos_err*100:.2f}cm (<3cm), yaw_err={yaw_err:.2f}° (<3°)")
    assert reached and pos_err <= cfg.base_pos.pos_tolerance_m and yaw_err <= 3.0


def test_m5_trajectory_collision_and_grasp_eval() -> None:
    cfg = VisionPickConfig()
    kin = M0609Kinematics(cfg.robot)
    col = CollisionChecker(cfg.robot)
    T_ba = _default_T_base_arm0(cfg)
    q_obs = np.radians(cfg.motion.observe_joints_deg)

    # 고정 목표점 (base_link 기준 x=0.73m, y=0.0m, z=0.17m, yaw=25°)
    T_base_tcp = np.eye(4, dtype=np.float64)
    T_base_tcp[:3, :3] = build_topdown_2fgp20_rotation(np.radians(25.0))
    T_base_tcp[:3, 3] = [0.73, 0.0, 0.17]

    plan = plan_pick_trajectory(T_base_tcp, T_ba, q_obs, kin, col, cfg.motion)
    print(
        f"[M5 Plan] ok={plan.ok} reason={plan.reason} "
        f"desc_wps={len(plan.q_descend_path) if plan.q_descend_path else 0} "
        f"lift_wps={len(plan.q_lift_path) if plan.q_lift_path else 0} "
        f"min_clr={plan.min_clearance_m*100:.2f}cm max_lat_dev={plan.max_lateral_dev_m*1000:.2f}mm"
    )
    assert plan.ok
    assert plan.min_clearance_m >= cfg.robot.min_body_clearance_m
    assert plan.max_lateral_dev_m < 0.003  # 3mm 미만 직선 수직 하강

    # 안전 복귀 경로 확인
    q_up, q_home = plan_safe_retreat(T_ba, plan.q_grasp, kin, col, cfg.motion)
    assert len(q_up) >= 2 and q_home.shape == (6,)

    # 파지 성공/허공 파지 판별 테스트
    ok1, r1 = evaluate_grasp_success(np.array([0.075, -0.075]), np.array([78.0, 82.0]), cfg.motion)
    ok2, r2 = evaluate_grasp_success(np.array([0.128, -0.128]), np.array([0.2, 0.1]), cfg.motion)
    ok3, r3 = evaluate_grasp_success(np.array([0.065, -0.065]), np.array([12.0, 8.0]), cfg.motion)
    print(f"[M5 GraspEval] 정상={ok1}({r1}) | 허공={ok2}({r2}) | 중간폭={ok3}({r3})")
    assert ok1 is True and ok2 is False and ok3 is True


if __name__ == "__main__":
    test_m4_five_floor_targets()
    test_m4_cmd_vel_convergence()
    test_m5_trajectory_collision_and_grasp_eval()
    print("\nALL M4/M5 unit tests PASSED")
