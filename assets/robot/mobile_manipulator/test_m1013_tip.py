"""M1013 + 2FGP20 장착 Arm AMR 넘어짐(기울어짐) 시험 — 바닥의 상자를 실제로 집어 들고 움직일 때 차체가 기우는지

실행 (먼저 ECHO_ARM=m1013 으로 빌드):
  ECHO_ARM=m1013 isaac_python assets/robot/mobile_manipulator/build_robot.py
  isaac_python assets/robot/mobile_manipulator/test_m1013_tip.py [--payload-kg 5]

방법:
- 팔 자세는 관절 각도로 지정 (M1013 용 Lula IK 설정이 아직 없음). 목표 위치는 '관절값 순간 설정 → 그리퍼 중심 측정'
  을 반복하는 수치 풀이로 구함 (j2, j3 를 풀고 j5 = 숙임각 - j2 - j3 로 그리퍼 방향 유지, 탐색 결과 확인)
- 상자는 실제 강체 (DynamicCuboid). 그리퍼 손가락 마찰로 집는다 (붙이기/텔레포트 없음)
- 팔은 관절 속도 제한(mm_config.ARM_MAX_JOINT_SPEED)으로 부드럽게 이동, 차체는 바닥 위 실제 물리 + 정지 브레이크
- 매 스텝: 차체 roll/pitch, 바퀴 들림(바퀴 중심 높이 변화), 전체 무게중심이 바퀴 지지 사각형 안에 남는 여유 기록

결과: test_results/test_m1013_tip.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ["ECHO_ARM"] = "m1013"
parser = argparse.ArgumentParser()
parser.add_argument("--payload-kg", type=float, default=5.0)   # 종량제 봉투 기준 (팀 결정 5 kg)
parser.add_argument("--box-size", type=float, default=0.12)
parser.add_argument("--gui", action="store_true")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": not args.gui})
sys.path.insert(0, str(Path(__file__).resolve().parent))

import carb  # noqa: E402
import numpy as np  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

for ext in ("isaacsim.ros2.bridge", "isaacsim.sensors.rtx", "isaacsim.core.nodes", "omni.graph.scriptnode"):
    enable_extension(ext)
carb.settings.get_settings().set("/app/omni.graph.scriptnode/opt_in", True)   # 브레이크 등 ScriptNode 실행 허용
simulation_app.update()

from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.materials import PhysicsMaterial  # noqa: E402
from isaacsim.core.api.objects import DynamicCuboid  # noqa: E402
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim  # noqa: E402
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402
from isaacsim.core.utils.rotations import quat_to_euler_angles, quat_to_rot_matrix  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402

import mm_config as C  # noqa: E402

ROBOT = "/World/mm_m1013"
ARM = f"{ROBOT}/{C.ARM.prim_name}"
GRIP_CENTER_IN_HOUSING = np.array([0.30, 0.0, 0.0])   # 손가락 끝 구간(0.25~0.35 m) 중앙, 하우징 +X = 접근 방향
FINGER_INNER_HALF_GAP = 0.1407                         # 열림 상태 손가락 안쪽 면 (하우징 Y, CAD 측정)
G = 9.81
LIFT_TOL_M = 0.005          # 바퀴 중심이 이만큼 뜨면 '바퀴 들림'
TILT_TOL_DEG = 2.0
COM_MARGIN_MIN_M = 0.05     # 정적 무게중심 여유 하한 (가감속·노면 여유)

ITEMS = []


def rec(item, ok, detail=""):
    status = "PASS" if ok is True else ("FAIL" if ok is False else str(ok))
    ITEMS.append({"item": item, "status": status, "detail": detail})
    print(f"[{status}] {item} :: {detail}", flush=True)


world = World(stage_units_in_meters=1.0, physics_dt=C.PHYSICS_DT, rendering_dt=C.RENDERING_DT)
world.scene.add_default_ground_plane()
add_reference_to_stage(str(C.OUTPUT_USD), ROBOT)
robot = world.scene.add(SingleArticulation(ROBOT, name="mm"))
housing = SingleRigidPrim(f"{ARM}/M1013/Tool_2FGP20/Housing", name="housing")
arm_base = SingleRigidPrim(f"{ARM}/{C.ARM.base_link}", name="arm_base")
base = SingleRigidPrim(f"{ROBOT}/{C.BASE_LINK}", name="base")
wheels = {n: SingleRigidPrim(f"{ROBOT}/{n}_link", name=n) for n in ("fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel")}
world.reset()
for p in [housing, arm_base, base] + list(wheels.values()):
    p.initialize()

IDX = [robot.get_dof_index(n) for n in C.ARM.arm_joints]
FIN = [robot.get_dof_index(n) for n in C.ARM.gripper_joints]
dt = C.PHYSICS_DT


def grip_state():
    p, o = housing.get_world_pose()
    Rm = quat_to_rot_matrix(o)
    return p + Rm @ GRIP_CENTER_IN_HOUSING, Rm


# ---------------------------------------------------------------------------
# 1. 자세 풀이: 관절값 순간 설정 → 그리퍼 중심 측정 (차체는 정지 상태, 풀이 후 world.reset 으로 원상복구)
# ---------------------------------------------------------------------------
AIR = np.array([0.0, 0.0, 5.0])     # 자세 풀이 중에는 로봇을 공중에 둔다 (팔이 바닥·상자에 부딪혀 결과가 틀어지는 것 방지)


def set_arm_instant(deg):
    robot.set_world_pose(position=AIR, orientation=np.array([1.0, 0.0, 0.0, 0.0]))
    robot.set_linear_velocity(np.zeros(3)); robot.set_angular_velocity(np.zeros(3))
    q = robot.get_joint_positions().copy()
    q[IDX] = np.radians(deg)
    robot.set_joint_positions(q)
    robot.set_joint_velocities(np.zeros_like(q))
    world.step(render=False)
    c, Rm = grip_state()
    b, _ = arm_base.get_world_pose()
    return c - b, Rm


def solve(j1_deg, reach, z_rel, pitch_deg, guess=(30.0, 90.0)):
    """팔 base 기준 수평거리 reach, 높이 z_rel 에 그리퍼 중심, 숙임각 pitch_deg (90 = 아래로)"""
    yaw = np.radians(j1_deg)

    def err(v):
        r, _ = set_arm_instant([j1_deg, v[0], v[1], 0.0, pitch_deg - v[0] - v[1], 0.0])
        return np.array([r[0] * np.cos(yaw) + r[1] * np.sin(yaw) - reach, r[2] - z_rel])

    # 거친 격자 탐색으로 시작점 (뉴턴법만 쓰면 엉뚱한 자세에 갇힘)
    best = None
    for a2 in range(-30, 95, 10):
        for a3 in range(0, 160, 10):
            e = np.linalg.norm(err((a2, a3)))
            if best is None or e < best[0]:
                best = (e, (a2, a3))
    x = np.array(best[1], dtype=float)
    for _ in range(25):
        f = err
        e = f(x)
        if np.linalg.norm(e) < 2e-3:
            break
        J = np.zeros((2, 2))
        for k in range(2):
            d = np.zeros(2); d[k] = 0.5
            J[:, k] = (f(x + d) - e) / 0.5
        x = x - np.clip(np.linalg.lstsq(J, e, rcond=None)[0], -15, 15)
    deg = [j1_deg, x[0], x[1], 0.0, pitch_deg - x[0] - x[1], 0.0]
    r, Rm = set_arm_instant(deg)
    return [float(round(v, 2)) for v in deg], r, float(np.linalg.norm(e))


ab0, _ = arm_base.get_world_pose()            # 바닥에 선 상태의 팔 base (상자 위치 계산용)
h = args.box_size
PICK_REACH = (C.BODY_FRONT_X + 0.40) - ab0[0]        # 범퍼 앞 0.40 m 바닥의 상자
POSES = {}
POSES["fold"] = [0.0, -20.0, 140.0, 0.0, -30.0, 0.0]  # 팔을 위로 접고 그리퍼 하향 (주행 자세 후보)
POSES["pick"], r_pick, e1 = solve(0.0, PICK_REACH, h / 2 - ab0[2], 90.0)
POSES["pick_above"], _, e2 = solve(0.0, PICK_REACH, h / 2 - ab0[2] + 0.25, 90.0, guess=POSES["pick"][1:3])
# Tray AMR 바구니 위 (옆에 나란히 선 Tray, 바구니 윗면 0.83 m + 여유 → 그리퍼 중심 높이 약 1.0 m)
POSES["drop_side"], _, e3 = solve(90.0, 0.75, 1.0 - ab0[2], 90.0, guess=(20.0, 80.0))
# 최악 조건 (시나리오 밖, 참고): 들고 있는 채로 팔을 정면/옆으로 수평 최대로 뻗기
POSES["stretch_front"] = [0.0, 80.0, 10.0, 0.0, -90.0, 0.0]
POSES["stretch_side"] = [90.0, 80.0, 10.0, 0.0, -90.0, 0.0]
for k in POSES:
    r, _ = set_arm_instant(POSES[k])
    rec(f"자세 {k}", "INFO", f"관절 {POSES[k]} deg → 그리퍼 중심 (팔 base 기준) {np.round(r, 3).tolist()} m")
rec("자세 풀이 오차", bool(max(e1, e2, e3) < 0.01), f"pick {e1:.4f}, pick_above {e2:.4f}, drop_side {e3:.4f} m")

# 원상복구 후 접힘 자세로 시작
world.reset()
for p in [housing, arm_base, base] + list(wheels.values()):
    p.initialize()
q0 = robot.get_joint_positions().copy()
q0[IDX] = np.radians(POSES["fold"])
q0[FIN] = 0.0
robot.set_joint_positions(q0)


def command(q):
    robot.apply_action(ArticulationAction(joint_positions=q))


# 무게중심 계산용 물리 뷰 (링크 질량·COM·자세 → 전체 무게중심)
sv = SimulationManager.get_physics_sim_view()
av = sv.create_articulation_view(f"{ROBOT}/{C.BASE_LINK}")
masses = av.get_masses().reshape(av.count, av.max_links)[0]
coms_local = av.get_coms().reshape(av.count, av.max_links, 7)[0]

names = list(av.shared_metatype.link_names)
_T = av.get_link_transforms().reshape(av.count, av.max_links, 7)[0]
for i, n in enumerate(names):
    if masses[i] > 0.5:
        _Rm = quat_to_rot_matrix(np.array([_T[i, 6], _T[i, 3], _T[i, 4], _T[i, 5]]))
        print(f"[MASS] {n:28s} {masses[i]:7.2f} kg  COM world {np.round(_T[i, :3] + _Rm @ coms_local[i, :3], 3).tolist()}", flush=True)
box = None
LOG = []


def com_world(held):
    T = av.get_link_transforms().reshape(av.count, av.max_links, 7)[0]
    tot, acc = 0.0, np.zeros(3)
    for i in range(av.max_links):
        Rm = quat_to_rot_matrix(np.array([T[i, 6], T[i, 3], T[i, 4], T[i, 5]]))   # xyzw → wxyz
        acc += masses[i] * (T[i, :3] + Rm @ coms_local[i, :3])
        tot += masses[i]
    if box is not None:
        bp, _ = box.get_world_pose()
        acc += args.payload_kg * bp
        tot += args.payload_kg
    return acc / tot


wz0 = None


def sample(phase):
    global wz0
    bp, bo = base.get_world_pose()
    rpy = np.degrees(quat_to_euler_angles(bo))
    wz = {n: float(w.get_world_pose()[0][2]) for n, w in wheels.items()}
    if wz0 is None:
        wz0 = dict(wz)
    lift = max(wz[n] - wz0[n] for n in wz)
    # 무게중심을 차체 좌표로 → 바퀴 지지 사각형까지 최소 거리
    Rb = quat_to_rot_matrix(bo)
    c = Rb.T @ (com_world(box is not None) - bp)
    xs = [v[0] for v in C.WHEEL_POSITIONS.values()]
    ys = [v[1] for v in C.WHEEL_POSITIONS.values()]
    margin = min(c[0] - min(xs), max(xs) - c[0], c[1] - min(ys), max(ys) - c[1])
    LOG.append({"phase": phase, "roll": float(rpy[0]), "pitch": float(rpy[1]), "lift": float(lift),
                "lift_each": {n: round(1000 * (wz[n] - wz0[n]), 1) for n in wz}, "t": len(LOG) * dt,
                "margin": float(margin), "com": c.tolist(), "base_xy": bp[:2].tolist()})


def step(n, phase):
    for _ in range(n):
        world.step(render=False)
        sample(phase)


FINGER_TGT = np.zeros(2)   # 마지막 그리퍼 명령 (이동 중에도 유지해야 조이는 힘이 남음)


def move_to(deg, phase, fingers=None):
    """관절 속도 제한으로 목표까지 (가장 오래 걸리는 관절 기준 동기 이동, 시작·끝 부드럽게)"""
    q_start = robot.get_joint_positions().copy()
    q_goal = q_start.copy()
    q_goal[IDX] = np.radians(deg)
    if fingers is not None:
        q_goal[FIN] = fingers
    dq = np.abs(q_goal[IDX] - q_start[IDX])
    T = max(0.5, float(np.max(dq / np.array(C.ARM_MAX_JOINT_SPEED))) * 1.5)
    n = int(T / dt)
    for k in range(1, n + 1):
        s = k / n
        s = s * s * (3 - 2 * s)                       # smoothstep (가감속)
        q = q_start + (q_goal - q_start) * s
        if fingers is None:
            q[FIN] = FINGER_TGT        # 현재 손가락 위치가 아니라 명령값 유지 (현재 위치로 두면 조임 힘 0 → 상자 미끄러짐)
        command(q)
        world.step(render=False)
        sample(phase)
    step(int(1.0 / dt), phase + "_hold")             # 도착 후 1 s 정지 (흔들림 포함)
    qa = np.degrees(robot.get_joint_positions()[IDX])
    gc, _ = grip_state()
    print(f"[TRACK] {phase}: 목표 {np.round(deg, 1).tolist()} / 실제 {np.round(qa, 1).tolist()} / 그리퍼 중심 {np.round(gc, 3).tolist()}", flush=True)


def grip(close, phase):
    q = robot.get_joint_positions().copy()
    tgt_q = q.copy()
    tgt_q[FIN] = [0.10, -0.10] if close else [0.0, 0.0]
    FINGER_TGT[:] = tgt_q[FIN]
    command(tgt_q)
    step(int(1.0 / dt), phase)


# ---------------------------------------------------------------------------
# 2. 시나리오: 접힘 → 상자 위 → 내려가기 → 집기 → 들기 → (최악 조건 뻗기) → Tray 위로 → 놓기 → 접힘
# ---------------------------------------------------------------------------
command(q0)
step(int(2.0 / dt), "settle")                         # 착지 + 브레이크 걸림

c_pick = ab0 + np.array([PICK_REACH, 0.0, 0.0])
mat = PhysicsMaterial("/World/PhysicsMaterials/box", static_friction=0.9, dynamic_friction=0.8, restitution=0.0)
box = world.scene.add(DynamicCuboid("/World/box", name="box", position=np.array([c_pick[0], c_pick[1], h / 2]),
                                    size=h, mass=args.payload_kg, color=np.array([0.8, 0.4, 0.1]),
                                    physics_material=mat))
box_held = box
box = None                                            # 들기 전에는 무게중심 계산에 안 넣음 (바닥이 받침)
step(int(0.5 / dt), "box_settle")
bx0, _ = box_held.get_world_pose()
rec("상자 배치", "INFO", f"{args.payload_kg} kg, {h} m 정육면체, 위치 {np.round(bx0, 3).tolist()} (범퍼 앞 0.40 m)")

move_to(POSES["pick_above"], "to_pick_above")
move_to(POSES["pick"], "descend")
gc, _ = grip_state()
rec("하강 후 그리퍼 중심 ↔ 상자 중심", bool(np.linalg.norm(gc - box_held.get_world_pose()[0]) < 0.03),
    f"{np.linalg.norm(gc - box_held.get_world_pose()[0]):.3f} m")
grip(True, "grip")
_fn = SingleRigidPrim(f"{ARM}/M1013/Tool_2FGP20/FingerNegative", name="fn"); _fn.initialize()
_fp = SingleRigidPrim(f"{ARM}/M1013/Tool_2FGP20/FingerPositive", name="fp"); _fp.initialize()
print(f"[GRIP] 손가락 관절 {np.round(robot.get_joint_positions()[FIN], 4).tolist()} / 목표 {FINGER_TGT.tolist()} / "
      f"상자 {np.round(box_held.get_world_pose()[0], 3).tolist()} / 손가락- {np.round(_fn.get_world_pose()[0], 3).tolist()} "
      f"손가락+ {np.round(_fp.get_world_pose()[0], 3).tolist()}", flush=True)
box = box_held                                        # 이제부터 상자 질량 포함 (실제로 들렸는지는 아래에서 확인)
move_to(POSES["pick_above"], "lift")
bz = box_held.get_world_pose()[0][2]
held = bool(bz > h / 2 + 0.15)
rec("상자 들어 올림 (마찰 파지)", held, f"상자 중심 높이 {bz:.3f} m (바닥 {h / 2:.3f} m)")
if not held:
    box = None
for k in ("stretch_front", "stretch_side", "drop_side"):
    move_to(POSES[k], k)
grip(False, "release")
box = None
move_to(POSES["fold"], "to_fold")

# ---------------------------------------------------------------------------
# 3. 결과
# ---------------------------------------------------------------------------
phases = []
for p in LOG:
    if not phases or phases[-1] != p["phase"].replace("_hold", ""):
        phases.append(p["phase"].replace("_hold", ""))
summary = {}
for ph in phases:
    rows = [p for p in LOG if p["phase"].replace("_hold", "") == ph]
    s = {"max_tilt_deg": max(max(abs(p["roll"]), abs(p["pitch"])) for p in rows),
         "max_wheel_lift_mm": 1000 * max(p["lift"] for p in rows),
         "min_com_margin_m": min(p["margin"] for p in rows),
         "base_slide_mm": 1000 * float(np.linalg.norm(np.array(rows[-1]["base_xy"]) - np.array(LOG[0]["base_xy"])))}
    summary[ph] = s
    scenario = not ph.startswith("stretch")
    ok = s["max_wheel_lift_mm"] < 1000 * LIFT_TOL_M and s["max_tilt_deg"] < TILT_TOL_DEG
    rec(f"{'' if scenario else '[최악 조건] '}{ph}", ok if scenario else ("INFO" if ok else "WARN"),
        f"최대 기울기 {s['max_tilt_deg']:.2f}°, 바퀴 들림 {s['max_wheel_lift_mm']:.1f} mm, "
        f"무게중심 여유 {s['min_com_margin_m'] * 100:.1f} cm, 차체 밀림 {s['base_slide_mm']:.1f} mm")
scn = [summary[p] for p in summary if not p.startswith("stretch")]
rec("시나리오 동작 중 무게중심 여유", bool(min(s["min_com_margin_m"] for s in scn) > COM_MARGIN_MIN_M),
    f"최소 {min(s['min_com_margin_m'] for s in scn) * 100:.1f} cm (기준 {COM_MARGIN_MIN_M * 100:.0f} cm, "
    f"정지 시 넘어짐 가속도 ≈ {G * min(s['min_com_margin_m'] for s in scn) / 0.66:.2f} m/s²)")

res = Path(__file__).resolve().parent / "test_results" / "test_m1013_tip.json"
res.parent.mkdir(exist_ok=True)
res.write_text(json.dumps({"payload_kg": args.payload_kg, "poses_deg": POSES, "summary": summary, "items": ITEMS,
                           "timeline": LOG[::12]},
                          indent=2, ensure_ascii=False), encoding="utf-8")
n_fail = sum(1 for i in ITEMS if i["status"] == "FAIL")
print(f"[RESULT] {res}\n[SUMMARY] test_m1013_tip: FAIL {n_fail} / {len(ITEMS)}", flush=True)
simulation_app.close()
