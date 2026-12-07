"""Layer 1 오프라인 단위테스트: echo_trash_manipulation (2D PCA · DLS IK · 충돌 · 도넛 재배치)."""
import numpy as np

from echo_trash_manipulation.vision_pick.base_positioning import (
    compute_effective_annulus,
    plan_amr_base_goal,
)
from echo_trash_manipulation.vision_pick.config import VisionPickConfig
from echo_trash_manipulation.vision_pick.grasp_pose_estimator import (
    build_topdown_2fgp20_rotation,
    circular_mean_pi_yaw,
    compute_world_xy_pca,
)
from echo_trash_manipulation.vision_pick.kinematics_ik import (
    CollisionChecker,
    M0609Kinematics,
)
from echo_trash_manipulation.vision_pick.motion_controller import (
    evaluate_grasp_success,
    plan_pick_trajectory,
)


def test_2d_pca_and_circular_mean():
    rng = np.random.default_rng(0)
    # Elongated rectangle along X (width along Y = 0.14m, length along X = 0.28m)
    xs = rng.uniform(-0.14, 0.14, 500)
    ys = rng.uniform(-0.07, 0.07, 500)
    zs = np.full(500, 0.20)
    pts = np.column_stack([xs, ys, zs])
    yaw, w_minor, l_major = compute_world_xy_pca(pts)
    assert abs(abs(np.degrees(yaw)) - 90.0) < 5.0
    assert 0.11 < w_minor < 0.16
    assert 0.23 < l_major < 0.30

    # 180-deg symmetry boundary wrap check: -88, +89, +87 -> near +-89 deg
    y_circ = circular_mean_pi_yaw([np.radians(-88.0), np.radians(89.0), np.radians(87.0)])
    assert abs(abs(np.degrees(y_circ)) - 89.3) < 1.5


def test_dls_ik_collision_and_pick_plan():
    cfg = VisionPickConfig()
    kin = M0609Kinematics(cfg.robot)
    col = CollisionChecker(cfg.robot)
    T_ba = np.eye(4, dtype=np.float64)
    T_ba[2, 3] = cfg.robot.arm_base_z_m
    q_obs = np.radians(cfg.motion.observe_joints_deg)

    T_grasp = np.eye(4, dtype=np.float64)
    T_grasp[:3, :3] = build_topdown_2fgp20_rotation(np.radians(20.0))
    T_grasp[:3, 3] = [0.69, 0.0, 0.14]

    plan = plan_pick_trajectory(T_grasp, T_ba, q_obs, kin, col, cfg.motion)
    assert plan.ok, f"Expected valid vertical plan at 0.69m, got: {plan.reason}"
    assert plan.min_clearance_m >= cfg.robot.min_body_clearance_m
    assert len(plan.q_descend_path) >= 5
    assert len(plan.q_lift_path) >= 5


def test_annulus_and_reposition_goal():
    cfg = VisionPickConfig()
    kin = M0609Kinematics(cfg.robot)
    col = CollisionChecker(cfg.robot)
    T_ba = np.eye(4, dtype=np.float64)
    T_ba[2, 3] = cfg.robot.arm_base_z_m

    r_min, r_max, r_opt = compute_effective_annulus(0.14, cfg.robot, cfg.base_pos)
    assert r_min < r_opt < r_max

    goal = plan_amr_base_goal(
        np.array([0.54, 0.0, 0.14]), np.radians(15.0),
        np.array([0.0, 0.0]), T_ba, kin, col, cfg.robot, cfg.base_pos, cfg.motion,
    )
    assert goal is not None
    assert goal.move_dist_m > 0.05


def test_grasp_success_evaluation():
    cfg = VisionPickConfig()
    ok, _ = evaluate_grasp_success(np.array([0.055, -0.055]), np.array([85.0, 82.0]), cfg.motion)
    assert ok is True
    ok_air, _ = evaluate_grasp_success(np.array([0.126, -0.126]), np.array([0.0, 0.0]), cfg.motion)
    assert ok_air is False
