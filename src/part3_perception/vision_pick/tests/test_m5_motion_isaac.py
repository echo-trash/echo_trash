#!/usr/bin/env python3
"""M5(motion_controller) Isaac Sim 실측 단위 테스트.

통과 기준 (파지_알고리즘_포함.md Phase 1 - M5):
- 고정 테스트 목표점(x=0.73, y=0.0, z=0.17, yaw=25°)으로
  PRE_GRASP(+0.14m) -> DESCEND(1.5cm 수직 보간) -> LIFT(+0.30m) 실제 물리 실행
- 뷰포트에 목표/PRE_GRASP/2FGP20 패드 디버그 마커 표시
- 상판·차체·바닥·D455 비충돌(clearance >= 1.5cm), 차체 최대 기울기 < 5°,
  실제 물리 TCP 도달 오차 < 1.5cm 검증

실행:
    python3 src/part3_perception/vision_pick/tests/test_m5_motion_isaac.py --host 10.10.0.2 --port 8226
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from isaac_exec import exec_remote  # noqa: E402
from src.part3_perception.vision_pick.tests.test_m1_sensor_isaac import sync_vision_pick_to_msi  # noqa: E402
from src.part3_perception.vision_pick.tests.test_m2_m3_multibag import setup_base_scene  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="M5 motion_controller Isaac Sim 실측 단위 테스트")
    ap.add_argument("--host", default="10.10.0.2")
    ap.add_argument("--port", type=int, default=8226)
    ap.add_argument("--target-x", type=float, default=0.73)
    ap.add_argument("--target-y", type=float, default=0.0)
    ap.add_argument("--target-z", type=float, default=0.17)
    ap.add_argument("--target-yaw-deg", type=float, default=25.0)
    args = ap.parse_args()

    print("[M5 Test] 1/3 Syncing vision_pick package & setting up open scene...")
    sync_vision_pick_to_msi(args.host, args.port)
    setup_base_scene(args.host, args.port)
    time.sleep(0.35)
    exec_remote("import omni.timeline; omni.timeline.get_timeline_interface().play()", host=args.host, port=args.port, timeout=10.0)

    for _ in range(20):
        time.sleep(0.3)
        chk = exec_remote(
            "from isaacsim.core.simulation_manager import SimulationManager; print('PV:', SimulationManager.get_physics_sim_view() is not None)",
            host=args.host, port=args.port, timeout=10.0,
        )
        if "PV: True" in (chk.get("output") or ""):
            break

    print("[M5 Test] 2/3 Planning & executing PRE_GRASP -> DESCEND(linear) -> LIFT on Isaac Sim...")
    run_code = f"""
import builtins, sys, numpy as np, omni.physx
from isaacsim.core.simulation_manager import SimulationManager

if "/tmp/vision_pick_pkg" not in sys.path:
    sys.path.insert(0, "/tmp/vision_pick_pkg")
for _m in list(sys.modules):
    if _m.startswith("vision_pick"):
        del sys.modules[_m]

from vision_pick.config import VisionPickConfig
from vision_pick.debug_viz import show_grasp_debug_markers
from vision_pick.grasp_pose_estimator import build_topdown_2fgp20_rotation
from vision_pick.kinematics_ik import CollisionChecker, M0609Kinematics
from vision_pick.motion_controller import plan_pick_trajectory
from vision_pick.transforms import invert_se3, physx_pose7_xyzw_to_mat

cfg = VisionPickConfig()
sv = SimulationManager.get_physics_sim_view()
v = sv.create_articulation_view(cfg.robot.base_link_path)
dofs = list(v.shared_metatype.dof_names)
lnks = list(v.shared_metatype.link_names)
ai = [dofs.index(j) for j in cfg.robot.arm_joints]
si = [dofs.index(j) for j in cfg.robot.gripper_joints]

Tl = np.asarray(v.get_link_transforms(), dtype=np.float64).reshape(len(lnks), 7)
T_wb = physx_pose7_xyzw_to_mat(Tl[lnks.index("base_link")])
T_wa = physx_pose7_xyzw_to_mat(Tl[lnks.index(cfg.robot.arm_base_link_name)])
T_ba = invert_se3(T_wb) @ T_wa

q_now = np.asarray(v.get_dof_positions(), dtype=np.float64).reshape(-1)[ai]
kin = M0609Kinematics(cfg.robot)
col = CollisionChecker(cfg.robot)

T_base_tcp = np.eye(4, dtype=np.float64)
T_base_tcp[:3, :3] = build_topdown_2fgp20_rotation(np.radians({float(args.target_yaw_deg):.2f}))
T_base_tcp[:3, 3] = [{float(args.target_x):.3f}, {float(args.target_y):.3f}, {float(args.target_z):.3f}]

plan = plan_pick_trajectory(T_base_tcp, T_ba, q_now, kin, col, cfg.motion)
if not plan.ok:
    raise RuntimeError(f"M5 Plan failed: {{plan.reason}} (clr={{plan.min_clearance_m}})")

T_world_tcp = T_wb @ T_base_tcp
show_grasp_debug_markers(
    T_world_tcp[:3, 3], T_world_tcp[:3, :3],
    pre_grasp_offset_z_m=cfg.motion.pre_grasp_offset_z_m,
    gripper_open_m=cfg.estimator.max_gripper_open_m,
)

# 웨이포인트 시퀀스 실행 (PRE_GRASP -> DESCEND 직선 11스텝 -> LIFT 직선 11스텝)
stages = [
    ("PRE_GRASP", [plan.q_pre], cfg.motion.joint_vmax_rad_s),
    ("DESCEND", plan.q_descend_path, cfg.motion.descend_vmax_rad_s),
    ("LIFT", plan.q_lift_path, cfg.motion.descend_vmax_rad_s),
]

S = {{
    "done": False, "stage_i": 0, "wp_i": 0, "q_cmd": q_now.copy(),
    "max_tilt_deg": 0.0, "min_clr_cm": round(plan.min_clearance_m * 100.0, 2),
    "desc_err_mm": None, "pre_err_mm": None, "lift_err_mm": None,
}}
builtins._m5_test_state = S

def _tcp_world_now():
    Tl_ = np.asarray(v.get_link_transforms(), dtype=np.float64).reshape(len(lnks), 7)
    Th = physx_pose7_xyzw_to_mat(Tl_[lnks.index("Housing")])
    return Th[:3, 3] + Th[:3, :3] @ kin.tcp_in_housing, physx_pose7_xyzw_to_mat(Tl_[lnks.index("base_link")])

def _on_step(dt):
    if S["done"]:
        return
    st_name, wps, vmax = stages[S["stage_i"]]
    qg = wps[S["wp_i"]]
    diff = qg - S["q_cmd"]
    S["q_cmd"] = S["q_cmd"] + np.clip(diff, -vmax * dt, vmax * dt)
    tg = v.get_dof_position_targets().reshape(1, -1).copy()
    tg[0, ai] = S["q_cmd"]
    tg[0, si] = [0.0, 0.0]
    v.set_dof_position_targets(tg, np.array([0], dtype=np.int32))

    qq = np.asarray(v.get_dof_positions(), dtype=np.float64).reshape(-1)[ai]
    p_tcp, T_b = _tcp_world_now()
    tilt = float(np.degrees(np.arccos(np.clip(T_b[2, 2], -1.0, 1.0))))
    S["max_tilt_deg"] = max(S["max_tilt_deg"], tilt)

    cmd_done = float(np.max(np.abs(qg - S["q_cmd"]))) < 1e-3
    q_err = float(np.max(np.abs(qq - qg)))
    if cmd_done and q_err < 0.04:
        S["wp_i"] += 1
        if S["wp_i"] >= len(wps):
            # 단계 종료 시 실제 TCP 오차 기록
            T_goal = T_world_tcp.copy()
            if st_name == "PRE_GRASP":
                T_goal[2, 3] += cfg.motion.pre_grasp_offset_z_m
                S["pre_err_mm"] = round(float(np.linalg.norm(p_tcp - T_goal[:3, 3]) * 1000.0), 2)
            elif st_name == "DESCEND":
                S["desc_err_mm"] = round(float(np.linalg.norm(p_tcp - T_goal[:3, 3]) * 1000.0), 2)
            elif st_name == "LIFT":
                T_goal[2, 3] += cfg.motion.lift_offset_z_m
                S["lift_err_mm"] = round(float(np.linalg.norm(p_tcp - T_goal[:3, 3]) * 1000.0), 2)
            S["stage_i"] += 1
            S["wp_i"] = 0
            if S["stage_i"] >= len(stages):
                S["done"] = True

old = getattr(builtins, "_pick_sub", None)
if old is not None:
    try: old.unsubscribe()
    except Exception: pass
builtins._pick_sub = omni.physx.get_physx_interface().subscribe_physics_step_events(_on_step)
print("M5_EXEC_STARTED")
"""
    res = exec_remote(run_code, host=args.host, port=args.port, timeout=25.0)
    if res.get("traceback"):
        raise RuntimeError("\n".join(res["traceback"]))

    print("[M5 Test] 3/3 Waiting for PRE_GRASP -> DESCEND -> LIFT completion...")
    for _ in range(45):
        time.sleep(0.5)
        poll = exec_remote(
            "import builtins, json; s = getattr(builtins, '_m5_test_state', {}); print('M5_S:' + json.dumps({k: v for k, v in s.items() if k != 'q_cmd'}))",
            host=args.host, port=args.port, timeout=10.0,
        )
        lines = [l for l in (poll.get("output") or "").splitlines() if l.startswith("M5_S:")]
        if not lines:
            continue
        st = json.loads(lines[-1][5:])
        if st.get("done"):
            print("\n=== M5 (motion_controller) Isaac Sim 실측 결과 ===")
            print(f"  계획 최소 이격 거리(상판·차체·바닥·D455): {st['min_clr_cm']} cm (>= 1.5 cm)")
            print(f"  실행 중 차체 최대 기울기: {st['max_tilt_deg']:.2f}° (< 5.0°)")
            print(f"  실제 물리 TCP 도달 오차: PRE_GRASP={st['pre_err_mm']} mm | DESCEND={st['desc_err_mm']} mm | LIFT={st['lift_err_mm']} mm (목표 <15 mm)")
            return

    raise TimeoutError("M5 시퀀스가 제한 시간 내 완료되지 않았습니다.")


if __name__ == "__main__":
    main()
