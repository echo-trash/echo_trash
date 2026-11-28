"""주행 검증: Play 안정성, 전진/후진/좌우/회전/정지, 받침대·팔 동반 이동, odom, Stop→Play 초기화.

    source scripts/isaac_sim_env.sh <DOMAIN_ID>
    isaac_python assets/robot/mobile_manipulator/test_drive.py            # headless
    isaac_python assets/robot/mobile_manipulator/test_drive.py --gui

cmd_vel 은 이 스크립트 안의 rclpy 노드가 실제 ROS 2 토픽(/arm_robot/cmd_vel)으로 발행 →
USD 안 Ranger 원본 그래프가 구독 → 바퀴 관절 물리 구동. (set_world_pose 순간이동 없음)
결과: test_results/test_drive.json
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
parser = argparse.ArgumentParser()
parser.add_argument("--gui", action="store_true")
parser.add_argument("--speed", type=float, default=0.3, help="직선 속도 (m/s)")
parser.add_argument("--yaw-rate", type=float, default=0.5, help="회전 속도 (rad/s)")
parser.add_argument("--duration", type=float, default=3.0, help="각 동작 시간 (s)")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": not args.gui})
import mm_scene  # noqa: E402

mm_scene.enable_required_extensions()
simulation_app.update()

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import rclpy  # noqa: E402
from isaacsim.core.api import World  # noqa: E402

import mm_config as C  # noqa: E402
from arm_control import ArmController, ArmKinematics  # noqa: E402
from drive_control import BaseMotionMonitor, RosDriveCommander  # noqa: E402
from mm_scene import Recorder, quat_angle, quat_to_rpy, relative_pose, rotate, quat_conj  # noqa: E402

rec = Recorder("test_drive")
world = World(stage_units_in_meters=1.0, physics_dt=C.PHYSICS_DT, rendering_dt=C.RENDERING_DT)
task = mm_scene.MobileManipulatorTask()
world.add_task(task)
world.reset()

rclpy.init()
node = rclpy.create_node("mm_test_drive")
drive = RosDriveCommander(node)
monitor = BaseMotionMonitor()
kin = ArmKinematics()
arm_ctrl = ArmController("arm", task.arm_indices(), task.robot.gripper, kin, dt=C.RENDERING_DT)
robot = task.robot
dt = C.RENDERING_DT  # world.step() 1회 = 렌더 프레임 1개 (물리 2스텝)


def step(n=1, log=None):
    for _ in range(n):
        drive.publish()
        world.step(render=True)
        rclpy.spin_once(node, timeout_sec=0.0)
        obs = task.get_observations()
        monitor.update(obs["base_lin_vel"], obs["base_ang_vel"], dt, cmd_active=drive.active)
        for a in arm_ctrl.forward(obs["arm_q"], monitor.stationary):
            robot.apply_action(a)
        if log is not None:
            log.append(obs)
    return task.get_observations()


def rigid_check(log, ref_mount, ref_arm):
    """주행 중 base_link 기준 받침대/팔 base 상대자세가 변하지 않는지 (함께 움직이는지)"""
    dp, da = 0.0, 0.0
    for o in log:
        for ref, key in ((ref_mount, "mount_pose"), (ref_arm, "arm_base_pose")):
            p, q = relative_pose(o["base_pose"], o[key])
            dp = max(dp, float(np.linalg.norm(p - ref[0])))
            da = max(da, quat_angle(q, ref[1]))
    return dp, da


# ---------------------------------------------------------------------------
# 1. Play 직후 안정성 (날아가거나 전복되지 않는지)
# ---------------------------------------------------------------------------
obs0 = task.get_observations()
z0 = obs0["base_pose"][0][2]
settle = []
obs = step(int(3.0 / dt), settle)
zs = np.array([o["base_pose"][0][2] for o in settle])
rp = np.array([np.degrees(np.abs(quat_to_rpy(o["base_pose"][1])[:2])) for o in settle])
xy_drift = np.linalg.norm(obs["base_pose"][0][:2] - obs0["base_pose"][0][:2])
rec.add("1. Play 안정성 (3s 정지)", bool(np.ptp(zs) < 0.03 and rp.max() < 3.0 and xy_drift < 0.02),
        f"z 범위 {zs.min():.4f}~{zs.max():.4f} m (초기 {z0:.4f}), 최대 roll/pitch {rp.max():.2f} deg, 수평 drift {xy_drift*1000:.1f} mm")
ref_mount = relative_pose(obs["base_pose"], obs["mount_pose"])
ref_arm = relative_pose(obs["base_pose"], obs["arm_base_pose"])
exp_arm = np.array([C.STAND.center_xy[0], C.STAND.center_xy[1], C.STAND.top_z + C.ARM.mount_z_offset])
rec.add("받침대 위 팔 장착 위치", bool(np.linalg.norm(ref_arm[0] - exp_arm) < 0.005),
        f"base_link→arm base = {np.round(ref_arm[0], 4)} (설계 {np.round(exp_arm, 4)})")
rec.add("ROS odom 수신", drive.odom_count > 0, f"/{C.ROS_NAMESPACE}/{C.TOPIC_ODOM} {drive.odom_count}개")
fold_err = np.degrees(np.max(np.abs(obs["arm_q"] - np.radians(C.ARM_FOLD_DEG))))
rec.add("정지 시 팔 접힘 자세 유지", bool(fold_err < 2.0), f"최대 관절 오차 {fold_err:.2f} deg")

# ---------------------------------------------------------------------------
# 2. 전진 / 후진 / 좌 / 우 / 회전 / 정지
# ---------------------------------------------------------------------------
v, w, T = args.speed, args.yaw_rate, args.duration
moves = [
    ("전진", (v, 0, 0)), ("후진", (-v, 0, 0)), ("좌측 이동", (0, v, 0)), ("우측 이동", (0, -v, 0)),
    ("제자리 회전 CCW", (0, 0, w)), ("제자리 회전 CW", (0, 0, -w)), ("대각 이동", (v * 0.7, v * 0.7, 0)),
]
all_logs = []
for name, (vx, vy, wz) in moves:
    start = task.get_observations()
    od0 = drive.odom_pose()
    log = []
    drive.set(vx, vy, wz)
    step(int(T / dt), log)
    drive.stop()
    end = step(int(2.0 / dt), log)       # 정지 명령 후 2s
    all_logs += log
    p_rel = rotate(quat_conj(start["base_pose"][1]), end["base_pose"][0] - start["base_pose"][0])
    yaw = quat_to_rpy(end["base_pose"][1])[2] - quat_to_rpy(start["base_pose"][1])[2]
    yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
    rp_max = max(np.degrees(np.abs(quat_to_rpy(o["base_pose"][1])[:2])).max() for o in log)
    speed_end = float(np.linalg.norm(end["base_lin_vel"][:2]))
    if wz == 0:
        exp = np.array([vx, vy]) * T
        dist = np.linalg.norm(p_rel[:2])
        cosang = float(np.dot(p_rel[:2], exp) / (dist * np.linalg.norm(exp) + 1e-9))
        ok = cosang > 0.95 and dist > 0.5 * np.linalg.norm(exp) and abs(np.degrees(yaw)) < 5
        detail = f"이동 {np.round(p_rel[:2], 3)} m (명령 {np.round(exp, 2)}), 방향 cos {cosang:.3f}, yaw 변화 {np.degrees(yaw):.1f} deg"
    else:
        exp = wz * T
        ok = np.sign(yaw) == np.sign(exp) and abs(yaw) > 0.5 * abs(exp) and np.linalg.norm(p_rel[:2]) < 0.10
        detail = f"yaw 변화 {np.degrees(yaw):.1f} deg (명령 {np.degrees(exp):.0f}), 위치 변화 {np.linalg.norm(p_rel[:2])*100:.1f} cm"
    ok = ok and speed_end < 0.02 and rp_max < 5.0
    detail += f", 정지 후 속도 {speed_end:.3f} m/s, 최대 roll/pitch {rp_max:.2f} deg"
    od1 = drive.odom_pose()
    if od0 is not None and od1 is not None:
        gt = np.linalg.norm(end["base_pose"][0][:2] - start["base_pose"][0][:2])
        detail += f", odom 이동 {np.linalg.norm(od1[0] - od0[0]):.3f} m (실제 {gt:.3f} m)"
    rec.add(f"2. {name}", bool(ok), detail)

# ---------------------------------------------------------------------------
# 3. 받침대 / 팔이 차체와 함께 움직이는지 + 주행 중 팔 접힘 유지
# ---------------------------------------------------------------------------
dp, da = rigid_check(all_logs, ref_mount, ref_arm)
rec.add("3. 주행 중 받침대·팔 base 상대자세 고정", bool(dp < 0.003 and da < np.radians(0.5)),
        f"최대 위치 변화 {dp*1000:.2f} mm, 최대 각도 변화 {np.degrees(da):.3f} deg")
fold_dev = max(np.degrees(np.max(np.abs(o["arm_q"] - np.radians(C.ARM_FOLD_DEG)))) for o in all_logs)
rec.add("주행 중 팔 접힘 자세 유지", bool(fold_dev < 5.0), f"주행 중 최대 관절 편차 {fold_dev:.2f} deg")
base_moved = np.linalg.norm(all_logs[-1]["base_pose"][0][:2] - all_logs[0]["base_pose"][0][:2])
arm_moved = np.linalg.norm(all_logs[-1]["arm_base_pose"][0][:2] - all_logs[0]["arm_base_pose"][0][:2])
rec.add("차체 이동 시 팔 base 동반 이동", bool(abs(base_moved - arm_moved) < 0.05 and base_moved > 0.1),
        f"테스트 전체 차체 순이동 {base_moved:.3f} m, 팔 base 순이동 {arm_moved:.3f} m")

# 인터록: 이동 중 팔 동작 요청 거부
drive.set(v, 0, 0)
step(int(1.0 / dt))
accepted = arm_ctrl.request_joints(np.radians(C.ARM_HOME_DEG), monitor.stationary)
drive.stop()
step(int(2.0 / dt))
rec.add("주행 중 팔 동작 요청 거부 (인터록)", not accepted, arm_ctrl.last_reject or "요청이 수락됨")

# ---------------------------------------------------------------------------
# 4. Stop → Play 초기화
# ---------------------------------------------------------------------------
pre = task.get_observations()["base_pose"][0]
tl = omni.timeline.get_timeline_interface()
tl.stop()
for _ in range(10):
    simulation_app.update()
tl.play()
simulation_app.update()
world.reset()            # L7 방식: Stop 후 첫 Play 에서 world.reset() → task.post_reset()
arm_ctrl.reset()
monitor.reset()
drive.stop()
after = step(int(2.0 / dt))
back = np.linalg.norm(after["base_pose"][0][:2] - obs0["base_pose"][0][:2])
fold_err = np.degrees(np.max(np.abs(after["arm_q"] - np.radians(C.ARM_FOLD_DEG))))
rp = np.degrees(np.abs(quat_to_rpy(after["base_pose"][1])[:2])).max()
rec.add("10. Stop→Play 초기 위치 복귀", bool(back < 0.02 and fold_err < 2.0 and rp < 3.0),
        f"Stop 전 위치 {np.round(pre[:2], 3)} → 재시작 후 {np.round(after['base_pose'][0][:2], 3)} (초기 {np.round(obs0['base_pose'][0][:2], 3)}), 팔 오차 {fold_err:.2f} deg")
start = task.get_observations()
drive.set(v, 0, 0)
step(int(T / dt))
drive.stop()
end = step(int(2.0 / dt))
d = rotate(quat_conj(start["base_pose"][1]), end["base_pose"][0] - start["base_pose"][0])
rec.add("Stop→Play 후 재주행 (조향 ScriptNode 재초기화)", bool(d[0] > 0.5 * v * T), f"전진 {d[0]:.3f} m")

n_fail = rec.save()
node.destroy_node()
rclpy.shutdown()
simulation_app.close()
sys.exit(1 if n_fail else 0)
