"""로봇팔 검증: 정지 상태 6축 동작, FK/IK (이동한 차체 위에서 base pose 갱신), 그리퍼 열기/닫기,
팔 동작 중 차체 안정성, AMR↔팔 개별 제어.

    source scripts/isaac_sim_env.sh <DOMAIN_ID>
    isaac_python assets/robot/mobile_manipulator/test_arm.py            # headless
    isaac_python assets/robot/mobile_manipulator/test_arm.py --search-fold   # 접힘 자세 FK 탐색만
결과: test_results/test_arm.json
"""

import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
parser = argparse.ArgumentParser()
parser.add_argument("--gui", action="store_true")
parser.add_argument("--search-fold", action="store_true", help="Lula FK 격자 탐색으로 접힘 자세 후보만 출력")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": not args.gui})
import mm_scene  # noqa: E402

mm_scene.enable_required_extensions()
simulation_app.update()

import numpy as np  # noqa: E402

import mm_config as C  # noqa: E402
from arm_control import ArmController, ArmKinematics  # noqa: E402

FOLD_FRAMES = ["link_3", "link_4", "link_5", "link_6", "gripper_body", "gripper_center",
               "left_inner_finger", "right_inner_finger"]


def search_fold(kin):
    """팔 base 기준 모든 링크 프레임이 상판 위 0.12m 이상, 차체 폭/길이 안, 낮고 짧은 자세를 점수순 출력"""
    x_lo = -0.39 - C.STAND.center_xy[0] + 0.06   # 차체 뒤끝(-0.39) 안쪽
    x_hi = C.BODY_FRONT_X - C.STAND.center_xy[0]
    res = []
    for j2, j3, j5 in itertools.product(range(-60, 61, 5), range(90, 151, 5), range(-120, 121, 15)):
        q = np.radians([0, j2, j3, 0, j5, 0])
        P = np.array([kin.fk(q, f)[0] for f in FOLD_FRAMES])
        if P[:, 2].min() < 0.12 or P[:, 0].min() < x_lo or P[:, 0].max() > x_hi or np.abs(P[:, 1]).max() > 0.24:
            continue
        res.append((P[:, 2].max() + 0.5 * np.abs(P[:, 0]).max(), (0, j2, j3, 0, j5, 0), P[:, 2].min(), P[:, 2].max()))
    res.sort()
    for r in res[:10]:
        print(f"score {r[0]:.3f} q_deg {r[1]} z[{r[2]:.3f},{r[3]:.3f}]")


if args.search_fold:
    search_fold(ArmKinematics())
    simulation_app.close()
    sys.exit(0)

import rclpy  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleRigidPrim  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

from drive_control import BaseMotionMonitor, RosDriveCommander  # noqa: E402
from mm_scene import Recorder, quat_angle, quat_mul, quat_to_rpy, rotate  # noqa: E402

rec = Recorder("test_arm")
world = World(stage_units_in_meters=1.0, physics_dt=C.PHYSICS_DT, rendering_dt=C.RENDERING_DT)
task = mm_scene.MobileManipulatorTask()
world.add_task(task)
world.reset()
robot = task.robot
dt = C.RENDERING_DT
rclpy.init()
node = rclpy.create_node("mm_test_arm")
drive = RosDriveCommander(node)
monitor = BaseMotionMonitor()
kin = ArmKinematics()
ctrl = ArmController("arm", task.arm_indices(), robot.gripper, kin, dt=dt)
arm_path = f"{task.robot_path}/{C.ARM.prim_name}"
link6 = SingleRigidPrim(f"{arm_path}/link_6", name="link6_probe")
link6.initialize()
# gripper_center 는 link_6 의 자식 Xform → link_6 물리 자세 + USD 로컬 오프셋으로 계산
stage = world.stage
tcp_local = UsdGeom.Xformable(stage.GetPrimAtPath(f"{arm_path}/link_6/{C.ARM.tcp_frame}")).GetLocalTransformation()
tcp_off = np.array(tcp_local.ExtractTranslation())
tcp_qoff = Gf.Quatd(tcp_local.ExtractRotationQuat())
tcp_qoff = np.array([tcp_qoff.GetReal(), *tcp_qoff.GetImaginary()])
finger_idx = robot.get_dof_index(C.ARM.gripper_joints[0])
mimic_names = ["left_inner_knuckle_joint", "left_outer_knuckle_joint", "right_inner_knuckle_joint",
               "right_inner_finger_joint", "left_inner_finger_joint"]
mimic_idx = [robot.get_dof_index(n) for n in mimic_names]


def sim_tcp():
    p, q = link6.get_world_pose()
    return p + rotate(q, tcp_off), quat_mul(q, tcp_qoff)


def step(n=1, log=None):
    for _ in range(n):
        drive.publish()
        world.step(render=True)
        rclpy.spin_once(node, timeout_sec=0.0)
        obs = task.get_observations()
        monitor.update(obs["base_lin_vel"], obs["base_ang_vel"], dt, cmd_active=drive.active)
        # 매 프레임 팔 base 자세 갱신 (AMR 위에 있으므로 고정 base 가정 금지)
        kin.set_base_pose(*obs["arm_base_pose"])
        for a in ctrl.forward(obs["arm_q"], monitor.stationary):
            robot.apply_action(a)
        if log is not None:
            log.append(obs)
    return task.get_observations()


MOVE_DRIFTS = []


def wait_stationary(log=None, timeout_s=5.0):
    t = 0.0
    while not monitor.stationary and t < timeout_s:
        step(1, log)
        t += dt
    return monitor.stationary


def move_until_done(timeout_s=8.0, log=None):
    t = 0.0
    p_start = task.get_observations()["base_pose"][0].copy()
    q_start = task.get_observations()["arm_q"].copy()
    try:
        return _move_until_done(timeout_s, log, t)
    finally:
        o = task.get_observations()
        MOVE_DRIFTS.append(np.linalg.norm(o['base_pose'][0][:2] - p_start[:2]))
        print(f"[MOVE] dq_max {np.degrees(np.max(np.abs(o['arm_q'] - q_start))):6.1f} deg  차체 밀림 {np.linalg.norm(o['base_pose'][0][:2] - p_start[:2])*1000:5.1f} mm  status {ctrl.status}", flush=True)


def _move_until_done(timeout_s, log, t):
    while t < timeout_s:
        step(1, log)
        t += dt
        if ctrl.status == "reached":
            return True, t
        if ctrl.status in ("interlock_fold", "folded_by_interlock"):
            print("[INFO] 인터록 발동:", ctrl.last_reject, f"lin {monitor.lin_speed:.3f} ang {monitor.ang_speed:.3f}", flush=True)
            wait_stationary(log)   # 다음 단계가 연쇄로 거부되지 않도록 정지 판정 복귀까지 대기
            return False, t
    return False, t


g = robot.get_articulation_controller().get_gains()
j1 = robot.get_dof_index(C.ARM.arm_joints[0])
rec.add("joint_1 게인 override 적용 확인", "INFO", f"kp {g[0][j1]:.3g}, kd {g[1][j1]:.3g} (설정 {C.ARM_GAIN_OVERRIDES or '원본 유지'})")
obs = step(int(1.5 / dt))
rec.add("차체 정지 판정 (팔 동작 허용)", monitor.stationary, f"선속도 {monitor.lin_speed:.4f} m/s, 각속도 {monitor.ang_speed:.4f} rad/s")
base0 = obs["base_pose"]

# ---------------------------------------------------------------------------
# 4. 정지 상태 6축 개별 동작 (홈 자세 기준 각 관절 ±25도)
# ---------------------------------------------------------------------------
arm_log = []
ok = ctrl.request_joints(np.radians(C.ARM_HOME_DEG), monitor.stationary)
reached, t = move_until_done(log=arm_log)
q_now = task.get_observations()["arm_q"]
rec.add("접힘 → 홈 자세", bool(ok and reached), f"{t:.2f}s, 오차 {np.degrees(np.max(np.abs(q_now - np.radians(C.ARM_HOME_DEG)))):.2f} deg")
home = np.radians(C.ARM_HOME_DEG)
for i, jn in enumerate(C.ARM.arm_joints):
    errs = []
    for delta in (25.0, -25.0):
        goal = home.copy()
        goal[i] += np.radians(delta)
        ctrl.request_joints(goal, monitor.stationary)
        r, t = move_until_done(log=arm_log)
        q_now = task.get_observations()["arm_q"]
        others = np.delete(np.abs(q_now - goal), i).max()
        errs.append((r, t, np.degrees(abs(q_now[i] - goal[i])), np.degrees(others)))
    ctrl.request_joints(home, monitor.stationary)
    move_until_done(log=arm_log)
    rec.add(f"4. 관절 {jn} ±25deg", all(e[0] for e in errs),
            "; ".join(f"{'+' if k == 0 else '-'}: {e[1]:.2f}s, 목표오차 {e[2]:.2f}deg, 타관절 최대 {e[3]:.2f}deg" for k, e in enumerate(errs)))

# ---------------------------------------------------------------------------
# FK 검증 (Lula FK vs 시뮬레이터 링크 자세) — 움직이는 base pose 갱신 포함
# ---------------------------------------------------------------------------
obs = step(10)
p_fk, q_fk = kin.fk(obs["arm_q"])
p_sim, q_sim = sim_tcp()
fk_err = np.linalg.norm(p_fk - p_sim)
rec.add("FK (Lula) vs 시뮬 TCP", bool(fk_err < 0.005 and quat_angle(q_fk, q_sim) < np.radians(1.0)),
        f"위치 오차 {fk_err*1000:.2f} mm, 자세 오차 {np.degrees(quat_angle(q_fk, q_sim)):.2f} deg, TCP {np.round(p_sim, 3)}")


def ik_reach(name, p_b, q_b, tol=0.01, max_jump=C.IK_MAX_JUMP, refine=1):
    """목표는 차체(base_link) 기준으로 받는다. 요청 시점의 base pose 로 월드 목표를 만들고,
    도달 후 차체가 밀렸으면 갱신된 base pose 로 IK 를 다시 풀어 보정(refine 회)한다."""
    log = []
    for it in range(1 + refine):
        p_w, q_w = base_to_world(task.get_observations()["base_pose"], p_b, q_b)
        cur = task.get_observations()["arm_q"]
        mj = max_jump if it == 0 else C.IK_MAX_JUMP
        if not ctrl.request_pose(p_w, q_w, cur, monitor.stationary, max_jump=mj):
            rec.add(name, False, f"{it}회차: {ctrl.last_reject}")
            return False
        reached, t = move_until_done(log=arm_log)
        step(30, arm_log)
        p_sim, q_sim = sim_tcp()
        p_now, q_now = base_to_world(task.get_observations()["base_pose"], p_b, q_b)
        e_base = np.linalg.norm(p_sim - p_now)            # 현재 차체 기준 목표와의 오차
        e_world = np.linalg.norm(p_sim - p_w)             # 요청 시점 월드 목표와의 오차 (차체 밀림 포함)
        ea = np.degrees(quat_angle(q_sim, q_now))
        log.append(f"[{it}] 차체기준 {e_base*1000:.1f}mm / 월드 {e_world*1000:.1f}mm / 자세 {ea:.2f}deg / {t:.2f}s")
        if not reached:
            break
    good = bool(reached and e_base < tol and ea < 3.0)
    rec.add(name, good, f"base 기준 목표 {np.round(p_b, 3)}, 도달(월드) {np.round(p_sim, 3)}; " + "; ".join(log))
    return good


def base_to_world(base_pose, p_b, q_b):
    bp, bq = base_pose
    return bp + rotate(bq, p_b), quat_mul(bq, q_b)


# 홈 TCP 자세(하향)를 base 기준으로 저장 → 차체가 회전해도 같은 상대 자세로 목표 생성
base_now = task.get_observations()["base_pose"]
p_home, q_home = kin.fk(home)
q_down_b = quat_mul(np.array([base_now[1][0], *(-np.asarray(base_now[1][1:]))]), q_home)
p_home_b = rotate(np.array([base_now[1][0], *(-np.asarray(base_now[1][1:]))]), p_home - base_now[0])
ik_reach("IK 홈 TCP 기준 전방 +10cm / 하방 -10cm", p_home_b + np.array([0.10, 0.0, -0.10]), q_down_b)
ik_reach("IK 측면 목표 (base 기준 x0.35 y0.30 z0.85)", np.array([0.35, 0.30, 0.85]), q_down_b, max_jump=None)
# 바닥 봉투 프리그립 높이 (차체 전방 0.55m, 바닥 위 0.15m) — 도달성 확인
ik_reach("IK 바닥 프리그립 (base 기준 x0.55 z0.15)", np.array([0.55, 0.0, 0.15]), q_down_b, tol=0.01, max_jump=None)

# ---------------------------------------------------------------------------
# 5. 그리퍼 열기/닫기 + mimic 추종
# ---------------------------------------------------------------------------
ctrl.request_joints(home, monitor.stationary)
move_until_done(log=arm_log)
ctrl.request_gripper("close")
step(int(1.5 / dt), arm_log)
q = task.get_observations()["joint_positions"]
closed_f, closed_m = q[finger_idx], q[mimic_idx]
ctrl.request_gripper("open")
step(int(1.5 / dt), arm_log)
q = task.get_observations()["joint_positions"]
open_f, open_m = q[finger_idx], q[mimic_idx]
rec.add("5. 그리퍼 닫기", bool(abs(closed_f - C.ARM.gripper_closed[0]) < 0.1),
        f"finger_joint {np.degrees(closed_f):.1f} deg (명령 {np.degrees(C.ARM.gripper_closed[0]):.1f}), mimic {np.round(np.degrees(closed_m), 1).tolist()}")
rec.add("5. 그리퍼 열기", bool(abs(open_f - C.ARM.gripper_open[0]) < 0.05),
        f"finger_joint {np.degrees(open_f):.1f} deg, mimic {np.round(np.degrees(open_m), 1).tolist()}")
rec.add("Mimic joint 추종", bool(np.max(np.abs(closed_m)) > 0.3 and np.max(np.abs(open_m)) < 0.1),
        "닫힘 시 mimic 관절 각도가 함께 변하고 열림 시 0 근처로 복귀하는지")

# 팔 동작 동안 차체가 밀리거나 기울지 않았는지 (개별 제어 + 질량/무게중심 영향)
bd = max(np.linalg.norm(o["base_pose"][0][:2] - base0[0][:2]) for o in arm_log)
rp = max(np.degrees(np.abs(quat_to_rpy(o["base_pose"][1])[:2])).max() for o in arm_log)
md = max(MOVE_DRIFTS)
rec.add("팔 동작 중 차체 안정 (동작 1회당 밀림 <15mm, 기울기 <2deg)", bool(md < 0.015 and rp < 2.0),
        f"동작 1회 최대 밀림 {md*1000:.1f} mm, 전체 누적 {bd*1000:.1f} mm (동작 {len(MOVE_DRIFTS)}회), 최대 roll/pitch {rp:.2f} deg")

# ---------------------------------------------------------------------------
# 9. AMR 과 팔 개별 제어: 팔 접기 → 주행(전진+회전) → 정지 → 새 base pose 에서 IK
# ---------------------------------------------------------------------------
ctrl.request_joints(ctrl.fold, monitor.stationary)
r, _ = move_until_done(log=arm_log)
drive_log = []
drive.set(0.3, 0.0, 0.4)
step(int(2.5 / dt), drive_log)
rejected = not ctrl.request_joints(home, monitor.stationary)
drive.stop()
step(int(2.0 / dt), drive_log)
fold_dev = max(np.degrees(np.max(np.abs(o["arm_q"] - ctrl.fold))) for o in drive_log)
moved = np.linalg.norm(drive_log[-1]["base_pose"][0][:2] - drive_log[0]["base_pose"][0][:2])
yaw = np.degrees(quat_to_rpy(drive_log[-1]["base_pose"][1])[2] - quat_to_rpy(drive_log[0]["base_pose"][1])[2])
rec.add("9. 주행 중 팔 접힘 유지 + 팔 명령 거부", bool(r and rejected and fold_dev < 5.0),
        f"차체 이동 {moved:.2f} m / yaw {yaw:.1f} deg, 팔 편차 {fold_dev:.2f} deg, 거부 사유: {ctrl.last_reject}")
step(int(1.0 / dt))
base_new = task.get_observations()["base_pose"]
ctrl.request_joints(home, monitor.stationary)
move_until_done()
# 보정 없이(refine=0) 1회 IK 로 바로 맞는지 → 주행 후 팔 base pose 갱신이 올바른지 확인
ik_reach("9. 이동·회전한 차체에서 base 기준 IK (base pose 갱신, 보정 없음)",
         p_home_b + np.array([0.10, 0.05, -0.10]), q_down_b, refine=0)
ctrl.request_joints(ctrl.fold, monitor.stationary)
r, t = move_until_done()
rec.add("접힘 자세 복귀", bool(r), f"{t:.2f}s")

n_fail = rec.save()
node.destroy_node()
rclpy.shutdown()
simulation_app.close()
sys.exit(1 if n_fail else 0)
