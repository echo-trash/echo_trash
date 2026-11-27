"""Tray AMR 무게 센서 검증: 영점, 봉투 1~4개 측정, 만재(3개) 판단, 적재 감지 토픽, 주행 중/후 측정, 재시작 시 영점 유지, 제거 후 0 kg.

    source scripts/isaac_sim_env.sh <DOMAIN_ID>
    isaac_python assets/robot/tray_amr/test_weight.py           # headless
    isaac_python assets/robot/tray_amr/test_weight.py --gui     # 화면 보면서

씬: 바닥 + tray_amr.usd + 팀 봉투 에셋(trashbag_tier1_sdf.usd, 질량만 5 kg 으로 덮어씀)을 바구니 위에서 떨어뜨림.
측정값은 USD 안의 WeightSensor 노드 출력과 ROS 토픽(/tray_robot/bin_weight, bin_full, /echo_trash/tray_item_added) 둘 다 확인.
결과: test_results/test_weight.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
parser = argparse.ArgumentParser()
parser.add_argument("--gui", action="store_true")
parser.add_argument("--tol", type=float, default=0.3, help="무게 허용 오차 (kg)")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": not args.gui})
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

for ext in ("isaacsim.ros2.bridge", "isaacsim.sensors.rtx", "isaacsim.core.nodes", "omni.graph.scriptnode"):
    enable_extension(ext)
simulation_app.update()

import numpy as np  # noqa: E402
import omni.graph.core as og  # noqa: E402
import rclpy  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleRigidPrim  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage  # noqa: E402
from pxr import Gf, UsdGeom, UsdPhysics  # noqa: E402
from std_msgs.msg import Bool, Float32  # noqa: E402

import tray_config as C  # noqa: E402

ROBOT = f"/World/{C.ROBOT_ROOT_NAME}"
NODE = f"{ROBOT}/ROS_Sensors/WeightSensor"
ITEMS = []


def rec(item, ok, detail=""):
    status = "PASS" if ok is True else ("FAIL" if ok is False else str(ok))
    ITEMS.append({"item": item, "status": status, "detail": detail})
    print(f"[{status}] {item} :: {detail}", flush=True)


world = World(stage_units_in_meters=1.0, physics_dt=C.PHYSICS_DT, rendering_dt=C.RENDERING_DT)
world.scene.add_default_ground_plane()
add_reference_to_stage(usd_path=str(C.OUTPUT_USD), prim_path=ROBOT)
basket_body = SingleRigidPrim(f"{ROBOT}/{C.BASKET_ROOT_NAME}", name="basket_body")
base_body = SingleRigidPrim(f"{ROBOT}/{C.BASE_LINK}", name="base_body")
world.reset()
basket_body.initialize()
base_body.initialize()

rclpy.init()
node = rclpy.create_node("tray_test_weight")
ros = {"w": None, "full": None, "added": 0, "n_w": 0}
node.create_subscription(Float32, f"/{C.ROS_NAMESPACE}/{C.TOPIC_BIN_WEIGHT}",
                         lambda m: ros.update(w=m.data, n_w=ros["n_w"] + 1), 10)
node.create_subscription(Bool, f"/{C.ROS_NAMESPACE}/{C.TOPIC_BIN_FULL}", lambda m: ros.update(full=m.data), 10)
node.create_subscription(Bool, C.TOPIC_ITEM_ADDED, lambda m: ros.update(added=ros["added"] + (1 if m.data else 0)), 10)
cmd_pub = node.create_publisher(Twist, f"/{C.ROS_NAMESPACE}/{C.TOPIC_CMD_VEL}", 10)
cmd = [0.0, 0.0, 0.0]
dt = C.RENDERING_DT


def out(name):
    return og.Controller.attribute(f"{NODE}.outputs:{name}").get()


def step(seconds, samples=None):
    for _ in range(int(seconds / dt)):
        m = Twist(); m.linear.x, m.linear.y, m.angular.z = cmd
        cmd_pub.publish(m)
        world.step(render=True)
        rclpy.spin_once(node, timeout_sec=0.0)
        if samples is not None:
            samples.append((out("weightKg"), out("rawLoadN"), out("stable")))


def measure(settle=3.0, window=1.0):
    """정착 대기 후 window 동안 평균/변동"""
    step(settle)
    s = []
    step(window, s)
    w = np.array([x[0] for x in s]); f = np.array([x[1] for x in s])
    return float(w.mean()), float(np.ptp(w)), float(f.mean()), bool(s[-1][2])


# 바구니 안쪽 바닥 기준 봉투 2x2 배치 (내부 0.68 x 0.48 m, 봉투 0.235 x 0.206 m)
bx, by, bz = C.BAG_SIZE
slots = [(sx * 0.17, sy * 0.12) for sx in (1, -1) for sy in (1, -1)]
bags = []


def basket_floor():
    p, _ = basket_body.get_world_pose()
    return np.array(p) + np.array([0, 0, C.BASKET.wall])


def add_bag(i):
    f = basket_floor()
    x, y = slots[i % 4]
    z = f[2] + 0.03 + 0.30 * (i // 4)              # 봉투 원점 = 바닥면 → 바구니 바닥 3 cm 위에서 놓기 (4개 넘으면 위층)
    path = f"/World/bag_{i}"
    add_reference_to_stage(usd_path=str(C.BAG_USD), prim_path=path)
    prim = get_current_stage().GetPrimAtPath(path)
    UsdPhysics.MassAPI(prim).GetMassAttr().Set(C.BAG_MASS)      # 이 씬에서만 5 kg (에셋 원본은 1.2 kg 그대로)
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(f[0] + x, f[1] + y, z))
    bag = world.scene.add(SingleRigidPrim(path, name=f"bag_{i}"))
    bags.append(bag)
    return bag


def bags_inside():
    """봉투 중심이 바구니 내부(바닥 위, 벽 안)에 있는지"""
    f = basket_floor()
    ix, iy, _ = C.BASKET.inner
    res = []
    for b in bags:
        p, _ = b.get_world_pose()
        d = np.array(p) - f
        res.append(bool(abs(d[0]) < ix / 2 and abs(d[1]) < iy / 2 and d[2] > -0.02))   # 원점이 봉투 바닥 → 바구니 바닥에 닿으면 약 0
    return res


g = C.GRAVITY
tol = args.tol
# ---------------------------------------------------------------------------
# 1. 빈 바구니: 관절 반력 부호/크기 확인 + 영점 0 kg
# ---------------------------------------------------------------------------
w0, ptp0, f0, st0 = measure(settle=3.0)
exp_f = C.TARE_MASS_KG * g
rec("1. 측정 관절 반력 (빈 바구니 + 측정판)", bool(abs(f0 - exp_f) < 0.05 * exp_f),
    f"수직 반력 {f0:.2f} N = {f0 / g:.3f} kg (이론 {C.TARE_MASS_KG} kg = {exp_f:.2f} N). 음수면 forceSign 반대")
rec("1. 빈 바구니 0 kg (영점)", bool(abs(w0) < tol), f"{w0:.3f} kg, 변동폭 {ptp0:.3f} kg, 안정 {st0}")
rec("1. ROS bin_weight 발행", ros["n_w"] > 0, f"{ros['n_w']}개 수신, 마지막 {ros['w']}")
rec("1. 빈 상태 bin_full False", ros["full"] is False, f"bin_full={ros['full']}")
added0 = ros["added"]

# ---------------------------------------------------------------------------
# 2. 봉투 1~4개: 5/10/15/20 kg, 만재는 3개(15 kg)부터, 적재 감지 토픽 1회씩
# ---------------------------------------------------------------------------
for k in range(1, 5):
    add_bag(k - 1)
    wk, ptpk, fk, stk = measure(settle=3.0)
    exp = k * C.BAG_MASS
    rec(f"2. 봉투 {k}개 = {exp:.0f} kg", bool(abs(wk - exp) < tol), f"측정 {wk:.3f} kg (오차 {wk - exp:+.3f}), 변동폭 {ptpk:.3f}, 안정 {stk}")
    exp_full = exp >= C.FULL_THRESHOLD_KG
    rec(f"2. 봉투 {k}개 만재 = {exp_full}", bool(ros["full"] == exp_full and out("full") == exp_full),
        f"ROS bin_full={ros['full']}, 노드 full={out('full')} (기준 {C.FULL_THRESHOLD_KG} kg)")
    rec(f"2. 봉투 {k}개 적재 감지 토픽", ros["added"] - added0 == k, f"tray_item_added 누적 {ros['added'] - added0}회 (기대 {k})")
inside = bags_inside()
rec("2. 봉투 4개 모두 바구니 안 (관통/이탈 없음)", all(inside), f"{inside}")
tops = [float(b.get_world_pose()[0][2] + bz - basket_floor()[2]) for b in bags]   # 원점이 바닥이라 + 높이
rec("2. 봉투 윗면이 바구니 높이 이내", bool(max(tops) <= C.BASKET.inner[2] + 1e-3),
    f"봉투 윗면 최대 {max(tops):.3f} m / 바구니 내부 높이 {C.BASKET.inner[2]:.3f} m")
rec("2. 센서 범위 초과 없음", not bool(out("overRange")), f"전체 하중 {out('rawLoadN') / g:.2f} kg / 범위 {C.SENSOR.range_max_kg} kg")

# ---------------------------------------------------------------------------
# 3. 적재 상태 주행 (전진 0.3 m/s 3 s → 정지) : 주행 중 변동, 정지 후 복귀, 봉투 이탈 없음
# ---------------------------------------------------------------------------
p0, _ = base_body.get_world_pose()
cmd[:] = [0.3, 0.0, 0.0]
drive = []
step(3.0, drive)
cmd[:] = [0.0, 0.0, 0.0]
p1, _ = base_body.get_world_pose()
wd = np.array([x[0] for x in drive])
d3 = float(np.linalg.norm(np.array(p1[:2]) - np.array(p0[:2])))
blocked = og.Controller.attribute(f"{ROBOT}/steering_wheel_controller/load_interlock.outputs:blocked").get() \
    if C.LOAD_INTERLOCK_ENABLED else None
if C.LOAD_INTERLOCK_ENABLED:
    # 만재(20 kg) 상태 → 적재 한도 인터록이 cmd_vel 을 막아야 함 (1차 정책: 한도 넘으면 정지)
    rec("3. 만재 상태 주행 명령 차단 (적재 한도 인터록)", bool(d3 < 0.05 and blocked), f"cmd_vel 0.3 m/s 3 s → 이동 {d3:.3f} m, blocked={blocked}")
else:
    rec("3. 적재 주행 (실제 바퀴 구동)", bool(d3 > 0.5), f"이동 {d3:.3f} m")
rec("3. 명령 중 측정 변동 (참고)", "INFO", f"{wd.min():.2f} ~ {wd.max():.2f} kg")
wa, ptpa, _, sta = measure(settle=3.0)
rec("3. 정지 후 측정 복귀 (20 kg)", bool(abs(wa - 20.0) < tol), f"{wa:.3f} kg, 안정 {sta}")
rec("3. 주행 후 봉투 이탈 없음", all(bags_inside()), f"{bags_inside()}")

# ---------------------------------------------------------------------------
# 4. 쓰레기가 든 채 Stop → Play : 자동 영점 안 함 (0 kg 으로 바뀌면 FAIL)
# ---------------------------------------------------------------------------
added_before = ros["added"]
world.reset()          # 로봇·봉투가 처음 놓인 자세로 돌아가고 물리 재시작 (봉투는 다시 바구니로 떨어짐)
basket_body.initialize(); base_body.initialize()
wr, _, _, _ = measure(settle=4.0)
rec("4. 적재 상태로 재시작 → 영점 유지", bool(abs(wr - 20.0) < tol), f"재시작 후 {wr:.3f} kg (0 이면 잘못된 자동 영점)")
rec("4. 재시작 후 기존 적재를 '새 적재'로 세지 않음", ros["added"] == added_before, f"재시작 후 추가 발행 {ros['added'] - added_before}회")

# ---------------------------------------------------------------------------
# 5. 봉투 하차 → 0 kg 복귀, 만재 해제
#    재생 중 prim 삭제는 금지: Isaac 공유 물리 뷰가 깨져 Ranger 원본 주행 노드(articulation_controller)가
#    복구되지 못함 → 로봇이 멈춤 (WORKLOG 5번). 대신 봉투를 맵 밖 보관 위치로 옮긴다 (봉투만 이동, 로봇은 실제 물리)
# ---------------------------------------------------------------------------
for i, bg in enumerate(bags):
    bg.set_world_pose(position=np.array(C.BAG_STORAGE_XY + (0.0,)) + np.array([0.0, 0.5 * i, 0.0]))
    bg.set_linear_velocity(np.zeros(3)); bg.set_angular_velocity(np.zeros(3))
we, _, _, _ = measure(settle=3.0)
rec("5. 봉투 제거 후 0 kg 복귀", bool(abs(we) < tol), f"{we:.3f} kg")
rec("5. 제거 후 bin_full False", ros["full"] is False and out("full") is False, f"ROS {ros['full']}, 노드 {out('full')}")

# ---------------------------------------------------------------------------
# 6. 하차 뒤 주행 (1차 프로토타입: 집하장 도착 → 봉투 하차 → 복귀) + 정지하면 브레이크가 다시 걸리는지
# ---------------------------------------------------------------------------
p0, _ = base_body.get_world_pose()
cmd[:] = [0.3, 0.0, 0.0]
step(3.0)
cmd[:] = [0.0, 0.0, 0.0]
step(1.0)
p1, _ = base_body.get_world_pose()
d6 = float(np.linalg.norm(np.array(p1[:2]) - np.array(p0[:2])))
rec("6. 봉투 하차 후 주행 가능 (인터록 해제)", bool(d6 > 0.5), f"이동 {d6:.3f} m")
brake = og.Controller.attribute(f"{ROBOT}/steering_wheel_controller/wheel_brake.outputs:brakeEngaged").get()
rec("6. 정지 후 바퀴 브레이크 걸림", bool(brake), f"brakeEngaged={brake} (False 면 브레이크 노드가 동작 안 함, WORKLOG 5번)")

n_fail = sum(1 for i in ITEMS if i["status"] == "FAIL")
res = C.ASSET_DIR / "test_results" / "test_weight.json"
res.parent.mkdir(exist_ok=True)
res.write_text(json.dumps(ITEMS, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print(f"[RESULT] {res}\n[SUMMARY] test_weight: FAIL {n_fail} / {len(ITEMS)}", flush=True)
node.destroy_node()
rclpy.shutdown()
simulation_app.close()
