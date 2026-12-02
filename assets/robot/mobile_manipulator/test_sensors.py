"""센서/ROS 검증: LiDAR 장애물 감지·기둥 사각지대, 전방 RGB/Depth/PointCloud/CameraInfo, TF/tf_static, clock, joint_states.

    source scripts/isaac_sim_env.sh <DOMAIN_ID>
    isaac_python assets/robot/mobile_manipulator/test_sensors.py            # headless
    isaac_python assets/robot/mobile_manipulator/test_sensors.py --hold 60  # 검증 후 60s 계속 발행 (다른 터미널 ros2 CLI 확인용)

씬: 6x6m 벽 + 라이다 기준 반경 1.5m 기둥형 장애물 8개 + 카메라 앞 낮은 상자(라이다 평면 아래).
결과: test_results/test_sensors.json
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
parser = argparse.ArgumentParser()
parser.add_argument("--gui", action="store_true")
parser.add_argument("--hold", type=float, default=0.0, help="검증 후 계속 실행할 시간 (s)")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": not args.gui})
import mm_scene  # noqa: E402

mm_scene.enable_required_extensions()
simulation_app.update()

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.objects import FixedCuboid  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from rosgraph_msgs.msg import Clock  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan, PointCloud2  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

import mm_config as C  # noqa: E402
from mm_scene import Recorder, quat_mul, rotate  # noqa: E402

rec = Recorder("test_sensors")
LIDAR_XY = np.array(C.ARM_LIDAR_XY)                 # 로봇이 원점에 있으므로 라이다 월드 xy (11-28 앞 범퍼로 이동)
OBST_R = 1.5
OBST_ANGLES_DEG = [0, 30, 90, 150, 180, 225, 270, 330]   # 225 는 뒤-오른쪽 기둥 방향 (사각지대 예상)
OBST_SIZE = 0.20
LOW_BOX = dict(center=(0.95, 0.40, 0.05), size=(0.30, 0.30, 0.10))   # 라이다 평면(0.37m) 아래 → 카메라만 감지


def build_scene(scene):
    for k, (x, y, sx, sy) in enumerate([(3, 0, 0.1, 6), (-3, 0, 0.1, 6), (0, 3, 6, 0.1), (0, -3, 6, 0.1)]):
        scene.add(FixedCuboid(f"/World/Walls/wall_{k}", name=f"wall_{k}", position=np.array([x, y, 0.5]),
                              scale=np.array([sx, sy, 1.0]), color=np.array([0.7, 0.7, 0.7])))
    for a in OBST_ANGLES_DEG:
        p = LIDAR_XY + OBST_R * np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
        scene.add(FixedCuboid(f"/World/Obstacles/post_{a}", name=f"post_{a}", position=np.array([p[0], p[1], 0.3]),
                              scale=np.array([OBST_SIZE, OBST_SIZE, 0.6]), color=np.array([0.9, 0.3, 0.2])))
    scene.add(FixedCuboid("/World/Obstacles/low_box", name="low_box", position=np.array(LOW_BOX["center"]),
                          scale=np.array(LOW_BOX["size"]), color=np.array([0.2, 0.5, 0.9])))


world = World(stage_units_in_meters=1.0, physics_dt=C.PHYSICS_DT, rendering_dt=C.RENDERING_DT)
task = mm_scene.MobileManipulatorTask(extra_scene=build_scene)
world.add_task(task)
world.reset()

rclpy.init()
node = rclpy.create_node("mm_test_sensors")
ns = f"/{C.ROS_NAMESPACE}"
cam = f"/{C.FRONT_CAM_NS}"
got = {}
stamps = {}
edges = {}   # TF 는 메시지를 버리지 않고 edge 를 누적 (발행자가 여럿이라 최근 N개만 보면 누락됨)


def keep(name):
    def cb(msg):
        if name in ("tf", "tf_static"):
            for t in msg.transforms:
                edges[(t.header.frame_id, t.child_frame_id)] = (name, t)
        got.setdefault(name, []).append(msg)
        if len(got[name]) > 30:
            got[name].pop(0)
        stamps.setdefault(name, []).append(time.time())
    return cb


subs = [
    (LaserScan, f"{ns}/{C.TOPIC_SCAN}", "scan", qos_profile_sensor_data),
    (Image, f"{cam}/{C.TOPIC_CAM_RGB}", "rgb", qos_profile_sensor_data),
    (Image, f"{cam}/{C.TOPIC_CAM_DEPTH}", "depth", qos_profile_sensor_data),
    (PointCloud2, f"{cam}/{C.TOPIC_CAM_POINTS}", "points", qos_profile_sensor_data),
    (CameraInfo, f"{cam}/{C.TOPIC_CAM_INFO}", "camera_info", qos_profile_sensor_data),
    (TFMessage, "/tf", "tf", 50), (TFMessage, "/tf_static", "tf_static", 50),
    (Clock, C.TOPIC_CLOCK, "clock", qos_profile_sensor_data),
    (JointState, f"{ns}/{C.TOPIC_JOINT_STATES}", "joint_states", 10),
    (Odometry, f"{ns}/{C.TOPIC_ODOM}", "odom", 10),
]
for typ, topic, name, qos in subs:
    node.create_subscription(typ, topic, keep(name), qos)

t0 = time.time()
sim_steps = 0
while sim_steps < int(6.0 / C.RENDERING_DT):          # 6s 시뮬 (RTX 센서 워밍업 포함)
    world.step(render=True)
    rclpy.spin_once(node, timeout_sec=0.0)
    sim_steps += 1
wall = time.time() - t0

# ---------------------------------------------------------------------------
# 7/8. 토픽 수신 + 주기
# ---------------------------------------------------------------------------
for typ, topic, name, _ in subs:
    n = len(stamps.get(name, []))
    hz = (n - 1) / (stamps[name][-1] - stamps[name][0]) if n > 2 else 0.0
    rec.add(f"토픽 수신 {topic}", n > 0, f"{typ.__name__}, {n}개 수신, 약 {hz:.1f} Hz (wall-clock, 실시간 비율 {6.0/wall:.2f})")

# ---------------------------------------------------------------------------
# 6. LiDAR
# ---------------------------------------------------------------------------
scan = got["scan"][-1] if "scan" in got else None
blind_info = {}
if scan is not None:
    r = np.array(scan.ranges, dtype=float)
    ang = scan.angle_min + np.arange(len(r)) * scan.angle_increment
    valid = np.isfinite(r) & (r >= scan.range_min) & (r <= scan.range_max)
    (Path(C.ASSET_DIR) / "test_results").mkdir(exist_ok=True)
    np.save(Path(C.ASSET_DIR) / "test_results" / "last_scan.npy", np.stack([ang, r]))   # 사각지대 분석용 원본
    rec.add("LaserScan 형식", scan.header.frame_id == C.FRAME_LIDAR and abs((scan.angle_max - scan.angle_min) - 2 * np.pi) < np.radians(3),
            f"frame_id={scan.header.frame_id}, angle [{np.degrees(scan.angle_min):.1f}, {np.degrees(scan.angle_max):.1f}] deg, "
            f"inc {np.degrees(scan.angle_increment):.3f} deg, {len(r)} beams, range [{scan.range_min:.2f}, {scan.range_max:.1f}] m")
    exp_face = OBST_R - OBST_SIZE / 2
    for a in OBST_ANGLES_DEG:
        a_r = np.radians(a)
        d = np.abs((ang - a_r + np.pi) % (2 * np.pi) - np.pi)
        sel = valid & (d < np.radians(3))
        meas = r[sel].min() if sel.any() else np.nan
        in_shadow = a == 225
        ok = (abs(meas - exp_face) < 0.08) if not in_shadow else (not np.isfinite(meas) or abs(meas - exp_face) > 0.08)
        rec.add(f"6. LiDAR 장애물 {a}deg" + (" (기둥 사각지대 예상)" if in_shadow else ""), bool(ok),
                f"측정 {meas:.3f} m (예상 {exp_face:.2f} m)" + (" → 기둥에 가려 미감지 = 예상대로" if in_shadow and ok else ""))
    # 사각지대: 벽(최소 2.9m 이상 떨어짐)·장애물이 없는 방향인데 유효 반사가 없는 빔
    blind = ~valid
    # 연속 구간으로 묶기
    sectors = []
    i = 0
    n = len(blind)
    while i < n:
        if blind[i]:
            j = i
            while j + 1 < n and blind[j + 1]:
                j += 1
            sectors.append((np.degrees(ang[i]), np.degrees(ang[j])))
            i = j + 1
        else:
            i += 1
    # 기하 예측: 기둥 4개 (라이다 기준 ±0.16m), 단면 0.03m
    pred = []
    hx = C.STAND.plate_size_xy[0] / 2 - C.STAND.pillar_section[0] / 2
    hy = C.STAND.plate_size_xy[1] / 2 - C.STAND.pillar_section[1] / 2
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        cx, cy = sx * hx, sy * hy
        cs = [(cx + dx, cy + dy) for dx in (-0.015, 0.015) for dy in (-0.015, 0.015)]
        angs = [np.degrees(np.arctan2(y, x)) for x, y in cs]
        pred.append((min(angs), max(angs)))
    total_blind = float(blind.sum() * np.degrees(scan.angle_increment))
    total_pred = sum(b - a for a, b in pred)
    blind_info = {"measured_sectors_deg": [(round(a, 1), round(b, 1)) for a, b in sectors],
                  "predicted_pillar_sectors_deg": [(round(a, 1), round(b, 1)) for a, b in pred]}
    rec.add("6. LiDAR 기둥 사각지대", bool(abs(total_blind - total_pred) < 10 and len(sectors) <= 8),
            f"측정 {total_blind:.1f} deg / 예측 {total_pred:.1f} deg; 측정 구간 {blind_info['measured_sectors_deg']}; "
            f"예측(기둥) {blind_info['predicted_pillar_sectors_deg']}")
    # 차체/상판 간섭: 스캔 평면이 차체 위(0.33/0.346m)와 상판 아래(0.66m) 사이 → 기둥 외 반사가 1m 안에 없어야
    near = valid & (r < 1.0)
    rec.add("6. 차체·상판에 의한 감지 방해 없음", not near.any(),
            f"1m 이내 유효 반사 {int(near.sum())}개 (기둥 반사는 near range {C.LIDAR_MIN_RANGE_M} m 로 제거)")
    low_angle = np.degrees(np.arctan2(LOW_BOX["center"][1] - LIDAR_XY[1], LOW_BOX["center"][0] - LIDAR_XY[0]))
    d = np.abs((ang - np.radians(low_angle) + np.pi) % (2 * np.pi) - np.pi)
    sel = valid & (d < np.radians(5))
    rec.add("LiDAR 는 낮은 상자(높이 0.1m) 미감지 (평면 아래)", "INFO",
            f"{low_angle:.0f}deg 방향 최소 거리 {r[sel].min() if sel.any() else float('nan'):.2f} m → 카메라로 보완 필요")
else:
    rec.add("6. LiDAR", False, "scan 미수신")

# ---------------------------------------------------------------------------
# 7. 카메라: RGB / Depth / PointCloud / CameraInfo
# ---------------------------------------------------------------------------
cam_pitch = np.radians(C.FRONT_CAM_PITCH_DEG)
w, h = C.FRONT_CAM_RESOLUTION
if "rgb" in got:
    im = got["rgb"][-1]
    a = np.frombuffer(im.data, dtype=np.uint8)
    rec.add("7. RGB 영상", im.width == w and im.height == h and a.std() > 5,
            f"{im.width}x{im.height} {im.encoding}, frame {im.header.frame_id}, 픽셀 표준편차 {a.std():.1f}")
if "depth" in got:
    im = got["depth"][-1]
    d = np.frombuffer(im.data, dtype=np.float32).reshape(im.height, im.width)
    c = d[im.height // 2 - 2: im.height // 2 + 3, im.width // 2 - 2: im.width // 2 + 3]
    exp_c = C.FRONT_CAM_XYZ[2] / np.sin(cam_pitch)     # 광축이 바닥에 닿는 거리
    fin = np.isfinite(d) & (d > 0)
    rec.add("7. Depth 영상", im.encoding == "32FC1" and abs(float(np.nanmedian(c)) - exp_c) < 0.05,
            f"{im.width}x{im.height} {im.encoding}, 유효 픽셀 {fin.mean()*100:.0f}%, 중앙 depth {np.nanmedian(c):.3f} m "
            f"(바닥 기하 예상 {exp_c:.3f} m)")
if "camera_info" in got:
    ci = got["camera_info"][-1]
    fx = ci.k[0]
    exp_fx = (w / 2) / np.tan(np.radians(C.FRONT_CAM_HFOV_DEG) / 2)
    rec.add("7. CameraInfo", abs(fx - exp_fx) / exp_fx < 0.02 and ci.header.frame_id == C.FRAME_FRONT_CAM_OPTICAL,
            f"fx {fx:.1f} (예상 {exp_fx:.1f}), fy {ci.k[4]:.1f}, cx {ci.k[2]:.1f}, cy {ci.k[5]:.1f}, frame {ci.header.frame_id}")
if "points" in got:
    pc = got["points"][-1]
    off = {f.name: f.offset for f in pc.fields}
    raw = np.frombuffer(pc.data, dtype=np.uint8).reshape(-1, pc.point_step)
    P = np.stack([raw[:, off[k]:off[k] + 4].copy().view(np.float32)[:, 0] for k in ("x", "y", "z")], 1)
    P = P[np.all(np.isfinite(P), 1)]
    # optical → base_link (설계값으로 변환): optical 축 = link 축 회전, link = pitch 회전
    q_pitch = np.array([np.cos(cam_pitch / 2), 0, np.sin(cam_pitch / 2), 0])
    # optical(x 오른쪽, y 아래, z 앞) → link(x 앞, y 왼쪽, z 위)
    Pl = np.stack([P[:, 2], -P[:, 0], -P[:, 1]], 1)
    Pb = np.array([rotate(q_pitch, p) for p in Pl[:: max(1, len(Pl) // 20000)]]) + np.array(C.FRONT_CAM_XYZ)
    floor = np.abs(Pb[:, 2]) < 0.02
    lc, ls = np.array(LOW_BOX["center"]), np.array(LOW_BOX["size"])
    on_box = np.all(np.abs(Pb - lc) <= ls / 2 + 0.02, 1) & (Pb[:, 2] > 0.04)
    rec.add("7. PointCloud", pc.header.frame_id == C.FRAME_FRONT_CAM_OPTICAL and floor.mean() > 0.3,
            f"{len(P)}점, frame {pc.header.frame_id}, 표본 {len(Pb)}점 중 바닥(|z|<2cm) {floor.mean()*100:.0f}%")
    rec.add("7. 카메라로 낮은 장애물 감지 (PointCloud)", bool(on_box.sum() > 50),
            f"낮은 상자 영역 점 {int(on_box.sum())}개 (상자 윗면 z≈0.10m, 점 z 최대 {Pb[on_box, 2].max() if on_box.any() else float('nan'):.3f})")

# ---------------------------------------------------------------------------
# 8. TF
# ---------------------------------------------------------------------------
need = [(C.FRAME_ODOM, C.FRAME_BASE), (C.FRAME_BASE, C.FRAME_LIDAR), (C.FRAME_BASE, C.FRAME_FRONT_CAM),
        (C.FRAME_BASE, C.FRAME_FRONT_CAM_OPTICAL), (C.FRAME_BASE, C.FRAME_ARM_MOUNT), (C.FRAME_BASE, C.FRAME_ARM_BASE),
        (C.FRAME_BASE, "link_6"), (C.FRAME_BASE, "gripper_center")]
missing = [e for e in need if e not in edges]
rec.add("8. TF 연결", not missing, f"필수 edge {len(need) - len(missing)}/{len(need)}, 누락 {missing}; 전체 edge {len(edges)}개")
parents = {}
for (p, c) in edges:
    parents.setdefault(c, set()).add(p)
multi = {c: ps for c, ps in parents.items() if len(ps) > 1}
rec.add("TF 트리 (프레임당 부모 1개, world→odom 미발행)", not multi and not any(p == "world" for p, _ in edges),
        f"부모 중복 {multi}, world 포함 {any(p == 'world' for p, _ in edges)}")
if (C.FRAME_BASE, C.FRAME_LIDAR) in edges:
    tr = edges[(C.FRAME_BASE, C.FRAME_LIDAR)][1].transform.translation
    exp = (C.ARM_LIDAR_XY[0], C.ARM_LIDAR_XY[1], C.ARM_LIDAR_SCAN_Z)
    rec.add("TF base_link→lidar_link 값", bool(np.allclose([tr.x, tr.y, tr.z], exp, atol=2e-3)),
            f"({tr.x:.3f}, {tr.y:.3f}, {tr.z:.3f}) 예상 {np.round(exp, 3)} [{edges[(C.FRAME_BASE, C.FRAME_LIDAR)][0]}]")
if (C.FRAME_BASE, C.FRAME_FRONT_CAM_OPTICAL) in edges:
    rq = edges[(C.FRAME_BASE, C.FRAME_FRONT_CAM_OPTICAL)][1].transform.rotation
    q = np.array([rq.w, rq.x, rq.y, rq.z])
    z_axis = rotate(q, np.array([0, 0, 1.0]))     # optical +Z(시선) 이 base 에서 향하는 방향
    exp_z = np.array([np.cos(cam_pitch), 0, -np.sin(cam_pitch)])
    rec.add("TF optical frame 방향 (시선 = 전방 하향)", bool(np.dot(z_axis, exp_z) > 0.999),
            f"optical +Z in base_link = {np.round(z_axis, 3)} (예상 {np.round(exp_z, 3)})")
if "clock" in got and len(got["clock"]) > 1:
    c0, c1 = got["clock"][0].clock, got["clock"][-1].clock
    rec.add("/clock 단조 증가 (sim time)", (c1.sec + c1.nanosec * 1e-9) > (c0.sec + c0.nanosec * 1e-9),
            f"{c0.sec + c0.nanosec*1e-9:.2f} → {c1.sec + c1.nanosec*1e-9:.2f} s")
if "joint_states" in got:
    js = got["joint_states"][-1]
    need_j = set(C.ARM.arm_joints + C.ARM.gripper_joints + C.BASE_JOINTS)
    rec.add("joint_states 관절 구성", need_j.issubset(set(js.name)), f"{len(js.name)}개: {list(js.name)}")
rec.add("LiDAR 사각지대 상세", "INFO", str(blind_info))

n_fail = rec.save()
if args.hold > 0:
    print(f"[HOLD] {args.hold}s 동안 계속 발행 (다른 터미널에서 ros2 topic list/hz 확인)", flush=True)
    t_end = time.time() + args.hold
    while time.time() < t_end and simulation_app.is_running():
        world.step(render=True)
        rclpy.spin_once(node, timeout_sec=0.0)
node.destroy_node()
rclpy.shutdown()
simulation_app.close()
sys.exit(1 if n_fail else 0)
