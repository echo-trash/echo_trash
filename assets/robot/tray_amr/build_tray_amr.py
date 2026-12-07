"""Echo Trash Tray AMR USD 생성 스크립트 (Arm AMR 의 build_robot.py 구조를 따르되 원본 파일은 수정하지 않음).

    source scripts/isaac_sim_env.sh <DOMAIN_ID>
    isaac_python assets/robot/tray_amr/build_tray_amr.py                    # headless 로 3개 USD 생성
    isaac_python assets/robot/tray_amr/build_tray_amr.py --publish-clock    # Tray 단독 씬용 (/clock 발행 포함)

결과 (모두 이 폴더):
  trash_basket.usd   ← 수거 바구니 단독 에셋 (강체 1개 + 바닥/벽 충돌체 5장 + tray_link 프레임)
  weight_sensor.usd  ← 무게 센서 단독 에셋 (하부 본체 + 측정판 + 측정용 Fixed Joint)
  tray_amr.usd       ← 위 두 에셋을 참조해 조립한 Tray AMR (+ build_report.json)

조립 구조 (하중 경로 = 바구니 → 측정판 → load_cell_joint → 본체 → 받침대 → 차체):
  /tray_amr                              ← Ranger Mini USD 참조 (바퀴·조향 그래프·odom 그래프 유지)
     base_link                           ← Articulation Root (Arm AMR 과 같은 이유로 루트 Xform 에서 이동)
     base_link/lidar_link                ← RTX LiDAR (RPLIDAR S2E), 받침대 아래 중앙
     base_link/camera_link               ← 전방 RGB-D
     tray_mount_link                     ← 받침대 (기둥 4개 + 상판), base_link 에 Fixed
     weight_sensor/sensor_body           ← 무게 센서 하부 본체, 받침대에 Fixed
     weight_sensor/sensor_platter        ← 측정판, 본체에 load_cell_joint (Fixed, 반력 측정)
     trash_basket                        ← 바구니, 측정판에 Fixed (받침대와 직접 연결 없음)
     ROS_Sensors (OmniGraph)             ← LiDAR / 카메라 / TF / joint_states / 무게 센서
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tray_config as C  # noqa: E402

parser = argparse.ArgumentParser(description="Build tray_amr.usd")
parser.add_argument("--stand-height", type=float, default=None, help="받침대 높이 (m), 0.10~0.15 권장")
parser.add_argument("--publish-clock", action="store_true", help="/clock 발행 노드 포함 (Tray 단독 씬용)")
parser.add_argument("--output", type=str, default=str(C.OUTPUT_USD))
args, _ = parser.parse_known_args()
if args.stand_height is not None:
    C.STAND.height = args.stand_height
    C.BASKET_BOTTOM_Z = C.STAND.top_z + C.SENSOR.thickness
    C.BASKET_TOP_Z = C.BASKET_BOTTOM_Z + C.BASKET.size[2]
PUBLISH_CLOCK = C.PUBLISH_CLOCK or args.publish_clock

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": True})

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

for ext in ("isaacsim.ros2.bridge", "isaacsim.sensors.rtx", "isaacsim.core.nodes", "omni.graph.scriptnode"):
    enable_extension(ext)
simulation_app.update()

import numpy as np  # noqa: E402
import omni.graph.core as og  # noqa: E402
import omni.kit.commands  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade  # noqa: E402

OUT = Path(args.output).resolve()
ROOT = f"/{C.ROBOT_ROOT_NAME}"
BASE = f"{ROOT}/{C.BASE_LINK}"
MOUNT = f"{ROOT}/{C.PRIM_MOUNT}"
SENSOR_ROOT = f"{ROOT}/{C.SENSOR_ROOT_NAME}"
SENSOR_BODY = f"{SENSOR_ROOT}/{C.SENSOR_BODY}"
PLATTER = f"{SENSOR_ROOT}/{C.SENSOR_PLATTER}"
BASKET_ROOT = f"{ROOT}/{C.BASKET_ROOT_NAME}"
JOINTS = f"{ROOT}/joints"
GRAPH = f"{ROOT}/ROS_Sensors"
report = {"warnings": []}


def warn(msg):
    print("[WARN]", msg)
    report["warnings"].append(msg)


# ---------------------------------------------------------------------------
# 공통 도우미 (build_robot.py 와 같은 방식)
# ---------------------------------------------------------------------------
def quat_from_rows(x_img, y_img, z_img) -> Gf.Quatd:
    return Gf.Matrix3d(*x_img, *y_img, *z_img).ExtractRotation().GetQuat()


def set_pose(prim, t, q=Gf.Quatd(1, 0, 0, 0)):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*t))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q))


def add_box(stage, path, center, size, color, collision=True):
    """크기 1 Cube + scale (새로 만드는 형상에만 scale 사용, Ranger 원본 scale 은 건드리지 않음)"""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*center))
    xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collision:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def box_parts_mass(parts):
    """[(질량, 중심, 크기)] → 총질량, 무게중심, 대각 관성 (박스 근사 + 평행축 정리)"""
    m_tot = sum(p[0] for p in parts)
    com = sum(p[0] * np.asarray(p[1], float) for p in parts) / m_tot
    inertia = np.zeros(3)
    for m, c, d in parts:
        d = np.asarray(d, float)
        ib = m / 12.0 * np.array([d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2])
        r = np.asarray(c, float) - com
        inertia += ib + m * np.array([r[1] ** 2 + r[2] ** 2, r[0] ** 2 + r[2] ** 2, r[0] ** 2 + r[1] ** 2])
    return m_tot, com, inertia


def apply_mass(prim, m, com, inertia):
    api = UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr(float(m))
    api.CreateCenterOfMassAttr(Gf.Vec3f(*np.asarray(com, float).tolist()))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*np.asarray(inertia, float).tolist()))


def fixed_joint(stage, path, body0, body1, pos0, pos1=(0, 0, 0)):
    j = UsdPhysics.FixedJoint.Define(stage, path)
    j.CreateBody0Rel().SetTargets([Sdf.Path(body0)])
    j.CreateBody1Rel().SetTargets([Sdf.Path(body1)])
    j.CreateLocalPos0Attr(Gf.Vec3f(*pos0))
    j.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateLocalPos1Attr(Gf.Vec3f(*pos1))
    j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    return j


def new_ascii_stage(path: Path, root_name: str):
    """단독 에셋용 Stage. .usd 확장자지만 ASCII 로 저장 → git diff 로 사람이 읽을 수 있게"""
    if path.exists():
        path.unlink()
    layer = Sdf.Layer.CreateNew(str(path), args={"format": "usda"})
    st = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(st, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(st, 1.0)
    root = st.DefinePrim(f"/{root_name}", "Xform")
    st.SetDefaultPrim(root)
    return st, root


def physics_material(st, path, static_f, dynamic_f, restitution=0.0):
    mat = UsdShade.Material.Define(st, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static_f)
    api.CreateDynamicFrictionAttr(dynamic_f)
    api.CreateRestitutionAttr(restitution)
    return mat


def bind_physics_material(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


# ---------------------------------------------------------------------------
# A. trash_basket.usd — 위가 열린 상자. 충돌체 = 바닥 1 + 벽 4 (속이 빈 구조, 막힌 박스 충돌체 아님)
#    원점 = 바깥 바닥면 중앙. tray_link = 안쪽 바닥면 중앙 (Part 4 적재 목표 기준)
# ---------------------------------------------------------------------------
B = C.BASKET
L, W, H = B.size
t = B.wall
bst, broot = new_ascii_stage(C.BASKET_USD, C.BASKET_ROOT_NAME)
UsdPhysics.RigidBodyAPI.Apply(broot)
bmat = physics_material(bst, f"/{C.BASKET_ROOT_NAME}/physics_material", C.BASKET_STATIC_FRICTION, C.BASKET_DYNAMIC_FRICTION)
panels = {
    "bottom": ((0, 0, t / 2), (L, W, t)),
    "wall_front": ((L / 2 - t / 2, 0, t + (H - t) / 2), (t, W, H - t)),
    "wall_back": ((-(L / 2 - t / 2), 0, t + (H - t) / 2), (t, W, H - t)),
    "wall_left": ((0, W / 2 - t / 2, t + (H - t) / 2), (L - 2 * t, t, H - t)),
    "wall_right": ((0, -(W / 2 - t / 2), t + (H - t) / 2), (L - 2 * t, t, H - t)),
}
bst.DefinePrim(f"/{C.BASKET_ROOT_NAME}/geometry", "Xform")
vol = {k: float(np.prod(s)) for k, (_, s) in panels.items()}
parts = []
for name, (c, s) in panels.items():
    cube = add_box(bst, f"/{C.BASKET_ROOT_NAME}/geometry/{name}", c, s, B.color)
    pc = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
    # 벽이 0.01 m 로 얇아 빠른 물체가 관통하지 않게 접촉 감지 여유를 둔다
    pc.CreateContactOffsetAttr(C.BASKET_CONTACT_OFFSET)
    pc.CreateRestOffsetAttr(C.BASKET_REST_OFFSET)
    parts.append((B.mass * vol[name] / sum(vol.values()), c, s))
bind_physics_material(broot, bmat)
m_b, com_b, I_b = box_parts_mass(parts)
apply_mass(broot, m_b, com_b, I_b)
tray = bst.DefinePrim(f"/{C.BASKET_ROOT_NAME}/{C.FRAME_TRAY}", "Xform")
set_pose(tray, (0, 0, t))
bst.GetRootLayer().customLayerData = {"echo_trash": {"generator": "build_tray_amr.py", "asset": "trash_basket"}}
bst.GetRootLayer().Save()
report["basket"] = {"size": list(B.size), "wall": t, "mass_kg": round(m_b, 3), "com": np.round(com_b, 4).tolist(),
                    "inner": [round(v, 3) for v in B.inner], "volume_l": round(B.volume_l, 1)}

# ---------------------------------------------------------------------------
# B. weight_sensor.usd — 하부 본체 + 측정판 (둘 다 강체) + load_cell_joint (Fixed, 반력 측정용)
#    원점 = 본체 바닥면 중앙. 장착 시 '본체를 장착면에 Fixed', '올릴 물체를 측정판에 Fixed' 하면 된다.
# ---------------------------------------------------------------------------
S = C.SENSOR
bx, by, bz = S.body_size
px_, py_, pz = S.platter_size
platter_z = bz + S.gap
sst, sroot = new_ascii_stage(C.SENSOR_USD, C.SENSOR_ROOT_NAME)
body = sst.DefinePrim(f"/{C.SENSOR_ROOT_NAME}/{C.SENSOR_BODY}", "Xform")
set_pose(body, (0, 0, 0))
UsdPhysics.RigidBodyAPI.Apply(body)
add_box(sst, f"/{C.SENSOR_ROOT_NAME}/{C.SENSOR_BODY}/geometry", (0, 0, bz / 2), (bx, by, bz), (0.20, 0.20, 0.22))
m, com, I = box_parts_mass([(S.body_mass, (0, 0, bz / 2), (bx, by, bz))])
apply_mass(body, m, com, I)
plat = sst.DefinePrim(f"/{C.SENSOR_ROOT_NAME}/{C.SENSOR_PLATTER}", "Xform")
set_pose(plat, (0, 0, platter_z))
UsdPhysics.RigidBodyAPI.Apply(plat)
add_box(sst, f"/{C.SENSOR_ROOT_NAME}/{C.SENSOR_PLATTER}/geometry", (0, 0, pz / 2), (px_, py_, pz), (0.75, 0.76, 0.78))
m, com, I = box_parts_mass([(S.platter_mass, (0, 0, pz / 2), (px_, py_, pz))])
apply_mass(plat, m, com, I)
# 측정 관절: 관절 프레임 = 측정판 원점(축 정렬) → 반력의 +Z 가 측정판 기준 수직 방향
fixed_joint(sst, f"/{C.SENSOR_ROOT_NAME}/{C.SENSOR_JOINT}", f"/{C.SENSOR_ROOT_NAME}/{C.SENSOR_BODY}",
            f"/{C.SENSOR_ROOT_NAME}/{C.SENSOR_PLATTER}", (0, 0, platter_z), (0, 0, 0))
sst.GetRootLayer().customLayerData = {"echo_trash": {"generator": "build_tray_amr.py", "asset": "weight_sensor",
                                                     "range_kg": S.range_max_kg}}
sst.GetRootLayer().Save()
report["weight_sensor"] = {"body": list(S.body_size), "platter": list(S.platter_size), "thickness": round(S.thickness, 4),
                           "body_mass": S.body_mass, "platter_mass": S.platter_mass}

# ---------------------------------------------------------------------------
# 0. tray_amr.usd 새 Stage 를 출력 경로에 먼저 저장 → 상대경로 참조가 이 파일 기준으로 해석
# ---------------------------------------------------------------------------
ctx = omni.usd.get_context()
ctx.new_stage()
simulation_app.update()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
ctx.save_as_stage(str(OUT))
simulation_app.update()
stage = ctx.get_stage()

# ---------------------------------------------------------------------------
# 1. 모바일 베이스: Ranger Mini 참조 + Articulation Root 를 base_link 로 이동 (Arm AMR 과 동일 이유)
# ---------------------------------------------------------------------------
root = stage.DefinePrim(ROOT, "Xform")
root.GetReferences().AddReference(C.BASE_USD_REL)
for vset, sel in C.BASE_VARIANTS.items():
    root.GetVariantSets().GetVariantSet(vset).SetVariantSelection(sel)
stage.SetDefaultPrim(root)
simulation_app.update()
if not root.HasAPI(UsdPhysics.ArticulationRootAPI):
    raise RuntimeError("Ranger Mini 참조 후 ArticulationRootAPI 가 루트에 없습니다 (참조 경로 확인)")
art_attrs = {a.GetName(): a.Get() for a in root.GetAttributes() if a.GetName().startswith("physxArticulation:")}
root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
root.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
base_prim = stage.GetPrimAtPath(BASE)
UsdPhysics.ArticulationRootAPI.Apply(base_prim)
PhysxSchema.PhysxArticulationAPI.Apply(base_prim)
for name, val in art_attrs.items():
    if val is not None and base_prim.GetAttribute(name):
        base_prim.GetAttribute(name).Set(val)
base_prim.GetAttribute("physxArticulation:enabledSelfCollisions").Set(False)
# 반복 횟수를 Arm AMR 과 같게: 측정 관절 반력이 정확하려면 solver 수렴이 충분해야 함
base_prim.GetAttribute("physxArticulation:solverPositionIterationCount").Set(64)
base_prim.GetAttribute("physxArticulation:solverVelocityIterationCount").Set(4)
for n in ("articulation_controller", "articulation_controller_01"):
    stage.GetPrimAtPath(f"{ROOT}/steering_wheel_controller/{n}").GetRelationship("inputs:targetPrim").SetTargets([Sdf.Path(BASE)])


def set_attr(path, name, value):
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        warn(f"prim 없음: {path}")
        return
    attr = prim.GetAttribute(name)
    if not attr:
        warn(f"속성 없음: {path}.{name}")
        return
    attr.Set(value)


# 1-1. 원본 주행/odom 그래프는 노드 그대로, 이름만 tray_robot 으로
set_attr(f"{ROOT}/steering_wheel_controller/ros2_subscribe_twist", "inputs:nodeNamespace", C.ROS_NAMESPACE)
set_attr(f"{ROOT}/steering_wheel_controller/ros2_subscribe_twist", "inputs:topicName", C.TOPIC_CMD_VEL)
set_attr(f"{ROOT}/ROS_Odometry/PublisherOdometry", "inputs:nodeNamespace", C.ROS_NAMESPACE)
set_attr(f"{ROOT}/ROS_Odometry/PublisherOdometry", "inputs:topicName", C.TOPIC_ODOM)
set_attr(f"{ROOT}/ROS_Odometry/PublisherOdometry", "inputs:odomFrameId", C.FRAME_ODOM)
set_attr(f"{ROOT}/ROS_Odometry/PublisherOdometry", "inputs:chassisFrameId", C.FRAME_BASE)
set_attr(f"{ROOT}/ROS_Odometry/TFOdom2Robot", "inputs:parentFrameId", C.FRAME_ODOM)
set_attr(f"{ROOT}/ROS_Odometry/TFOdom2Robot", "inputs:childFrameId", C.FRAME_BASE)
if not C.PUBLISH_WORLD_TO_ODOM:
    stage.GetPrimAtPath(f"{ROOT}/ROS_Odometry/TFWorld2Odom").GetAttribute("inputs:execIn").SetConnections([])

# 1-2. 안전 노드 (cmd_vel 타임아웃 + 정지 브레이크) — Arm AMR 스크립트 파일을 그대로 USD 에 넣음
SWC = f"{ROOT}/steering_wheel_controller"


def add_graph_node(name, node_type, inputs=(), outputs=(), exec_in=None, graph=None):
    node = stage.DefinePrim(f"{graph or SWC}/{name}", "OmniGraphNode")
    node.CreateAttribute("node:type", Sdf.ValueTypeNames.Token).Set(node_type)
    node.CreateAttribute("node:typeVersion", Sdf.ValueTypeNames.Int).Set(2)
    if exec_in:
        a = node.CreateAttribute("inputs:execIn", Sdf.ValueTypeNames.UInt, custom=True)
        a.SetCustomDataByKey("isExecution", True)
        a.SetConnections([Sdf.Path(exec_in)])
    for in_name, vtype, value, src in inputs:
        a = node.CreateAttribute(f"inputs:{in_name}", vtype, custom=True)
        if value is not None:
            a.Set(value)
        if src:
            a.SetConnections([Sdf.Path(src)])
    out = node.CreateAttribute("outputs:execOut", Sdf.ValueTypeNames.UInt, custom=True)
    out.SetCustomDataByKey("isExecution", True)
    for out_name, vtype in outputs:
        node.CreateAttribute(f"outputs:{out_name}", vtype, custom=True)
    return node


def script_inputs(script_path: Path):
    # 스크립트 본문을 USD 안에 포함 (파일 경로 참조가 아니라 다른 PC 에서도 그대로 동작)
    return [("script", Sdf.ValueTypeNames.String, script_path.read_text(encoding="utf-8"), None),
            ("usePath", Sdf.ValueTypeNames.Bool, False, None)]


D = Sdf.ValueTypeNames.Double
TICK = f"{SWC}/OnPlaybackTick.outputs:tick"
DT = f"{SWC}/OnPlaybackTick.outputs:deltaSeconds"
cmd_src = {"x": f"{SWC}/break_3_vector_01.outputs:x", "y": f"{SWC}/break_3_vector_01.outputs:y",
           "z": f"{SWC}/break_3_vector.outputs:z"}
if C.CMD_VEL_TIMEOUT_ENABLED:
    add_graph_node("cmd_msg_counter", "omni.graph.action.Counter", outputs=[("count", Sdf.ValueTypeNames.Int)],
                   exec_in=f"{SWC}/ros2_subscribe_twist.outputs:execOut")
    add_graph_node("cmd_watchdog", "omni.graph.scriptnode.ScriptNode", exec_in=TICK, inputs=[
        ("deltaSeconds", D, None, DT),
        ("Linear_X", D, None, cmd_src["x"]), ("Linear_Y", D, None, cmd_src["y"]), ("Angular_Z", D, None, cmd_src["z"]),
        ("msgCount", Sdf.ValueTypeNames.Int, None, f"{SWC}/cmd_msg_counter.outputs:count"),
        ("timeout", D, C.CMD_VEL_TIMEOUT_S, None),
    ] + script_inputs(C.MM_DIR / "cmd_watchdog_script.py"),
        outputs=[("Linear_X", D), ("Linear_Y", D), ("Angular_Z", D), ("timedOut", Sdf.ValueTypeNames.Bool)])
    cmd_src = {"x": f"{SWC}/cmd_watchdog.outputs:Linear_X", "y": f"{SWC}/cmd_watchdog.outputs:Linear_Y",
               "z": f"{SWC}/cmd_watchdog.outputs:Angular_Z"}
if C.LOAD_INTERLOCK_ENABLED:
    # 적재 한도 인터록: 만재면 cmd_vel 을 0 으로 (Nav2 가 명령해도 안 움직임). 노드 실행 순서 = 타임아웃 → 인터록 → 조향
    add_graph_node("load_interlock", "omni.graph.scriptnode.ScriptNode", exec_in=TICK, inputs=[
        ("Linear_X", D, None, cmd_src["x"]), ("Linear_Y", D, None, cmd_src["y"]), ("Angular_Z", D, None, cmd_src["z"]),
        ("weightNode", Sdf.ValueTypeNames.String, "ROS_Sensors/WeightSensor", None),
        ("enabled", Sdf.ValueTypeNames.Bool, True, None),
    ] + script_inputs(C.ASSET_DIR / "load_interlock_script.py"),
        outputs=[("Linear_X", D), ("Linear_Y", D), ("Angular_Z", D), ("blocked", Sdf.ValueTypeNames.Bool)])
    cmd_src = {"x": f"{SWC}/load_interlock.outputs:Linear_X", "y": f"{SWC}/load_interlock.outputs:Linear_Y",
               "z": f"{SWC}/load_interlock.outputs:Angular_Z"}
orig = stage.GetPrimAtPath(f"{SWC}/script_node")
for attr, key in (("Desired_Linear_Velocity_X", "x"), ("Desired_Linear_Velocity_Y", "y"),
                  ("Desired_Angular_Velocity", "z")):
    orig.GetAttribute(f"inputs:{attr}").SetConnections([Sdf.Path(cmd_src[key])])
if C.WHEEL_BRAKE_ENABLED:
    add_graph_node("wheel_brake", "omni.graph.scriptnode.ScriptNode", exec_in=TICK, inputs=[
        ("deltaSeconds", D, None, DT),
        ("Desired_Linear_Velocity_X", D, None, cmd_src["x"]), ("Desired_Linear_Velocity_Y", D, None, cmd_src["y"]),
        ("Desired_Angular_Velocity", D, None, cmd_src["z"]),
        ("holdTime", D, C.WHEEL_BRAKE_HOLD_S, None), ("brakeStiffness", D, C.WHEEL_BRAKE_STIFFNESS, None),
        ("cmdEps", D, C.WHEEL_BRAKE_CMD_EPS, None),
    ] + script_inputs(C.MM_DIR / "wheel_brake_script.py"), outputs=[("brakeEngaged", Sdf.ValueTypeNames.Bool)])
if C.STEER_FOLD_ENABLED:
    # 조향 보정 (Arm AMR 과 같은 스크립트): 원본 조향 노드 대신 같은 cmd 로 바퀴별 굴러가는 방향을 계산해
    # ±180° 경계 뒤집힘을 막고, 실제 바퀴가 정렬될 때까지 굴리지 않음. cmd 는 인터록까지 거친 최종 값
    DA = Sdf.ValueTypeNames.DoubleArray
    add_graph_node("steer_fold", "omni.graph.scriptnode.ScriptNode", exec_in=f"{SWC}/script_node.outputs:execOut", inputs=[
        ("Linear_X", D, None, cmd_src["x"]), ("Linear_Y", D, None, cmd_src["y"]), ("Angular_Z", D, None, cmd_src["z"]),
        ("linearGain", D, float(orig.GetAttribute("inputs:linearGain").Get()), None),
        ("angularGain", D, float(orig.GetAttribute("inputs:angularGain").Get()), None),
    ] + script_inputs(C.MM_DIR / "steer_fold_script.py"), outputs=[("Steer_Position_Command", DA), ("Wheel_Velocity_Command", DA)])
    for ctrl, attr, out in (("articulation_controller", "positionCommand", "Steer_Position_Command"),
                            ("articulation_controller_01", "velocityCommand", "Wheel_Velocity_Command")):
        cp = stage.GetPrimAtPath(f"{SWC}/{ctrl}")
        cp.GetAttribute(f"inputs:{attr}").SetConnections([Sdf.Path(f"{SWC}/steer_fold.outputs:{out}")])
        cp.GetAttribute("inputs:execIn").SetConnections([Sdf.Path(f"{SWC}/steer_fold.outputs:execOut")])
    report["steer_fold"] = True

# ---------------------------------------------------------------------------
# 2. 받침대 tray_mount_link: 기둥 4개(간격 Arm AMR 과 동일) + 넓은 상판, 별도 강체 + base_link 에 Fixed
# ---------------------------------------------------------------------------
ST = C.STAND
sx, sy = ST.plate_size_xy
spx, spy = ST.pillar_span_xy
qx, qy = ST.pillar_section
ph = ST.pillar_height
mount_origin = (ST.center_xy[0], ST.center_xy[1], C.DECK_TOP_Z)
mount = stage.DefinePrim(MOUNT, "Xform")
set_pose(mount, mount_origin)
UsdPhysics.RigidBodyAPI.Apply(mount)
gray = (0.55, 0.56, 0.58)
geo = f"{MOUNT}/geometry"
stage.DefinePrim(geo, "Xform")
add_box(stage, f"{geo}/top_plate", (0, 0, ST.height - ST.plate_thickness / 2), (sx, sy, ST.plate_thickness), gray)
pillar_xy = [(gx * (spx / 2 - qx / 2), gy * (spy / 2 - qy / 2)) for gx in (1, -1) for gy in (1, -1)]
for i, (x, y) in enumerate(pillar_xy):
    add_box(stage, f"{geo}/pillar_{i}", (x, y, ph / 2), (qx, qy, ph), gray)
m_plate = ST.plate_density * sx * sy * ST.plate_thickness
m_pillar = ST.pillar_linear_mass * ph
mparts = [(m_plate, (0, 0, ST.height - ST.plate_thickness / 2), (sx, sy, ST.plate_thickness))]
mparts += [(m_pillar, (x, y, ph / 2), (qx, qy, ph)) for x, y in pillar_xy]
m_s, com_s, I_s = box_parts_mass(mparts)
apply_mass(mount, m_s, com_s, I_s)
report["stand"] = {"mass_kg": round(m_s, 3), "height": ST.height, "plate": [sx, sy, ST.plate_thickness],
                   "pillar": [qx, qy, ph], "pillar_xy": pillar_xy, "top_z_in_base": round(ST.top_z, 4)}
fixed_joint(stage, f"{JOINTS}/tray_mount_joint", BASE, MOUNT, mount_origin)

# ---------------------------------------------------------------------------
# 3. 무게 센서 + 바구니 참조 및 고정
#    받침대 ─Fixed→ 센서 본체 ─load_cell_joint→ 측정판 ─Fixed→ 바구니
#    바구니는 받침대와 직접 연결하지 않는다 (하중이 센서를 우회하지 않도록)
# ---------------------------------------------------------------------------
sensor = stage.DefinePrim(SENSOR_ROOT, "Xform")
sensor.GetReferences().AddReference(f"./{C.SENSOR_USD.name}")
set_pose(sensor, (ST.center_xy[0], ST.center_xy[1], ST.top_z))
basket = stage.DefinePrim(BASKET_ROOT, "Xform")
basket.GetReferences().AddReference(f"./{C.BASKET_USD.name}")
set_pose(basket, (ST.center_xy[0], ST.center_xy[1], C.BASKET_BOTTOM_Z))
simulation_app.update()
for p in (SENSOR_BODY, PLATTER, BASKET_ROOT):
    if not stage.GetPrimAtPath(p).HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError(f"참조한 에셋에 강체가 없음: {p}")
fixed_joint(stage, f"{JOINTS}/sensor_mount_joint", MOUNT, SENSOR_BODY, (0, 0, ST.height))
fixed_joint(stage, f"{JOINTS}/basket_joint", PLATTER, BASKET_ROOT, (0, 0, pz))
for rel_name, targets in (("isaac:physics:robotJoints", [f"{JOINTS}/tray_mount_joint", f"{JOINTS}/sensor_mount_joint",
                                                         f"{SENSOR_ROOT}/{C.SENSOR_JOINT}", f"{JOINTS}/basket_joint"]),
                          ("isaac:physics:robotLinks", [MOUNT, SENSOR_BODY, PLATTER, BASKET_ROOT])):
    rel = root.GetRelationship(rel_name)
    if rel:
        for tgt in targets:
            rel.AddTarget(tgt)

# ---------------------------------------------------------------------------
# 4. LiDAR (Arm AMR 과 같은 위치·설정: 받침대 아래 중앙)
# ---------------------------------------------------------------------------
lidar_link = stage.DefinePrim(f"{BASE}/{C.PRIM_LIDAR}", "Xform")
set_pose(lidar_link, (ST.center_xy[0], ST.center_xy[1], C.LIDAR_SCAN_Z))
housing = UsdGeom.Cylinder.Define(stage, f"{BASE}/{C.PRIM_LIDAR}/housing")
housing.CreateRadiusAttr(C.LIDAR_HOUSING_RADIUS)
housing.CreateHeightAttr(C.LIDAR_HOUSING_HEIGHT)
housing.CreateAxisAttr("Z")
UsdGeom.Xformable(housing).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.005 - C.LIDAR_HOUSING_HEIGHT / 2))
housing.CreateDisplayColorAttr([Gf.Vec3f(0.08, 0.08, 0.09)])
# [12-04] 여기서 만든 LiDAR 는 USD 에 NVIDIA 에셋 서버(인터넷) 주소로 들어감 → 로봇 USD 를 다시 빌드했으면
#   `~/isaacsim/python.sh scripts/localize_isaac_assets.py` 로 저장소 안 사본(assets/third_party/nvidia_isaac_sensors)을 가리키게 바꿀 것 (오프라인 PC 대비)
#   (12-07) 바퀴 마찰 재질도 빠지므로 `python3 scripts/set_wheel_floor_friction.py` 도 이어서 실행 (바퀴 0.8/0.7 고무)
ok, lidar_prim = omni.kit.commands.execute(
    "IsaacSensorCreateRtxLidar", path=f"{BASE}/{C.PRIM_LIDAR}/rplidar_s2e", parent=None,
    config=C.LIDAR_CONFIG, translation=Gf.Vec3d(0, 0, 0), orientation=Gf.Quatd(1, 0, 0, 0))
simulation_app.update()
lidar_sensor = None
if lidar_prim is not None:
    for p in Usd.PrimRange(lidar_prim):
        if p.GetTypeName() == "OmniLidar":
            lidar_sensor = p
            break
if lidar_sensor is None:
    raise RuntimeError("OmniLidar prim 생성 실패 (RPLIDAR_S2E config / 에셋 서버 접근 확인)")
report["lidar_prim"] = str(lidar_sensor.GetPath())
for a in lidar_sensor.GetAttributes():
    if a.GetName().lower().endswith("nearrangem"):
        a.Set(C.LIDAR_MIN_RANGE_M)
        report["lidar_near_range_m"] = C.LIDAR_MIN_RANGE_M

# ---------------------------------------------------------------------------
# 5. 전방 RGB-D (옵션: C.ENABLE_FRONT_CAM=True 일 때만 생성)
# ---------------------------------------------------------------------------
cam = None
if C.ENABLE_FRONT_CAM:
    cam_link = stage.DefinePrim(f"{BASE}/{C.PRIM_FRONT_CAM}", "Xform")
    set_pose(cam_link, C.FRONT_CAM_XYZ, Gf.Quatd(Gf.Rotation(Gf.Vec3d(0, 1, 0), C.FRONT_CAM_PITCH_DEG).GetQuat()))
    cam = UsdGeom.Camera.Define(stage, f"{BASE}/{C.PRIM_FRONT_CAM}/front_camera")
    UsdGeom.Imageable(cam).MakeInvisible()   # 3D 뷰포트 거대 영사기 기즈모 숨김 (센서 렌더링·ROS 발행은 정상 동작)
    set_pose(cam.GetPrim(), (0, 0, 0), quat_from_rows((0, -1, 0), (0, 0, 1), (-1, 0, 0)))
    w, h = C.FRONT_CAM_RESOLUTION
    hap = C.FRONT_CAM_HORIZONTAL_APERTURE_MM
    focal = (hap / 2) / math.tan(math.radians(C.FRONT_CAM_HFOV_DEG) / 2)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(hap)
    cam.CreateVerticalApertureAttr(hap * h / w)
    cam.CreateClippingRangeAttr(Gf.Vec2f(*C.FRONT_CAM_CLIP))
    cam.CreateProjectionAttr("perspective")
    optical = stage.DefinePrim(f"{BASE}/{C.PRIM_FRONT_CAM}/{C.PRIM_FRONT_CAM_OPTICAL}", "Xform")
    set_pose(optical, (0, 0, 0), quat_from_rows((0, -1, 0), (0, 0, -1), (1, 0, 0)))
    add_box(stage, f"{BASE}/{C.PRIM_FRONT_CAM}/housing", (-0.015, 0, 0), (0.026, 0.124, 0.029), (0.12, 0.12, 0.13), collision=False)
    vfov = 2 * math.atan((hap * h / w / 2) / focal)
    # 카메라 시야 위쪽 경계가 수평보다 위로 올라가면 바구니가 화면에 걸릴 수 있음
    report["front_camera"] = {"vfov_deg": round(math.degrees(vfov), 2),
                              "upper_ray_pitch_down_deg": round(C.FRONT_CAM_PITCH_DEG - math.degrees(vfov) / 2, 2)}
else:
    report["front_camera"] = None

# ---------------------------------------------------------------------------
# 6. ROS 2 센서/상태 그래프 (Arm AMR 의 ROS_Sensors 에서 팔 TF 대신 트레이 TF + 무게 센서)
# ---------------------------------------------------------------------------
ns = C.ROS_NAMESPACE
keys = og.Controller.Keys
nodes = [
    ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
    ("Context", "isaacsim.ros2.bridge.ROS2Context"),
    ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
    ("PublishJointState", "isaacsim.ros2.bridge.ROS2PublishJointState"),
    ("TF_Sensors", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
    ("TF_Tray", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
    ("LidarRenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
    ("LidarScan", "isaacsim.ros2.bridge.ROS2RtxLidarHelper"),
]
if C.ENABLE_FRONT_CAM:
    nodes += [
        ("FrontCamRenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
        ("FrontCamRGB", "isaacsim.ros2.bridge.ROS2CameraHelper"),
        ("FrontCamDepth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
        ("FrontCamPoints", "isaacsim.ros2.bridge.ROS2CameraHelper"),
        ("FrontCamInfo", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
    ]
if PUBLISH_CLOCK:
    nodes.append(("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"))
tick = "OnPlaybackTick.outputs:tick"
ctxo = "Context.outputs:context"
conns = []
for n in ("PublishJointState", "TF_Sensors", "TF_Tray"):
    conns += [(tick, f"{n}.inputs:execIn"), (ctxo, f"{n}.inputs:context"),
              ("ReadSimTime.outputs:simulationTime", f"{n}.inputs:timeStamp")]
conns += [(tick, "LidarRenderProduct.inputs:execIn"),
          ("LidarRenderProduct.outputs:execOut", "LidarScan.inputs:execIn"),
          ("LidarRenderProduct.outputs:renderProductPath", "LidarScan.inputs:renderProductPath"),
          (ctxo, "LidarScan.inputs:context")]
if C.ENABLE_FRONT_CAM:
    conns.append((tick, "FrontCamRenderProduct.inputs:execIn"))
    for n in ("FrontCamRGB", "FrontCamDepth", "FrontCamPoints", "FrontCamInfo"):
        conns += [("FrontCamRenderProduct.outputs:execOut", f"{n}.inputs:execIn"),
                  ("FrontCamRenderProduct.outputs:renderProductPath", f"{n}.inputs:renderProductPath"),
                  (ctxo, f"{n}.inputs:context")]
if PUBLISH_CLOCK:
    conns += [(tick, "PublishClock.inputs:execIn"), (ctxo, "PublishClock.inputs:context"),
              ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp")]
values = [
    ("PublishJointState.inputs:nodeNamespace", ns), ("PublishJointState.inputs:topicName", C.TOPIC_JOINT_STATES),
    ("TF_Sensors.inputs:staticPublisher", True), ("TF_Sensors.inputs:topicName", "tf_static"),
    ("TF_Tray.inputs:topicName", "tf"),
    ("LidarScan.inputs:type", "point_cloud"), ("LidarScan.inputs:nodeNamespace", ns),
    ("LidarScan.inputs:fullScan", False),
    ("LidarScan.inputs:topicName", C.TOPIC_SCAN_POINTS), ("LidarScan.inputs:frameId", C.FRAME_LIDAR),
]
if C.ENABLE_FRONT_CAM:
    values += [
        ("FrontCamRenderProduct.inputs:width", w), ("FrontCamRenderProduct.inputs:height", h),
        ("FrontCamRGB.inputs:type", "rgb"), ("FrontCamRGB.inputs:topicName", C.TOPIC_CAM_RGB),
        ("FrontCamDepth.inputs:type", "depth"), ("FrontCamDepth.inputs:topicName", C.TOPIC_CAM_DEPTH),
        ("FrontCamPoints.inputs:type", "depth_pcl"), ("FrontCamPoints.inputs:topicName", C.TOPIC_CAM_POINTS),
        ("FrontCamInfo.inputs:topicName", C.TOPIC_CAM_INFO),
    ]
    for n in ("FrontCamRGB", "FrontCamDepth", "FrontCamPoints", "FrontCamInfo"):
        values += [(f"{n}.inputs:nodeNamespace", C.FRONT_CAM_NS), (f"{n}.inputs:frameId", C.FRAME_FRONT_CAM_OPTICAL)]
if PUBLISH_CLOCK:
    values.append(("PublishClock.inputs:topicName", C.TOPIC_CLOCK))
og.Controller.edit(
    {"graph_path": GRAPH, "evaluator_name": "execution", "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_SIMULATION},
    {keys.CREATE_NODES: nodes, keys.CONNECT: conns, keys.SET_VALUES: values},
)
simulation_app.update()

# TF 프레임 이름: Arm AMR 과 겹치지 않게 tray_robot/ 접두어 (tray_link 는 ICD 대로 접두어 없음)
tf_overrides = [(BASE, C.FRAME_BASE), (f"{BASE}/{C.PRIM_LIDAR}", C.FRAME_LIDAR), (MOUNT, C.FRAME_MOUNT)]
if C.ENABLE_FRONT_CAM:
    tf_overrides += [
        (f"{BASE}/{C.PRIM_FRONT_CAM}", C.FRAME_FRONT_CAM),
        (f"{BASE}/{C.PRIM_FRONT_CAM}/{C.PRIM_FRONT_CAM_OPTICAL}", C.FRAME_FRONT_CAM_OPTICAL),
    ]
for prim_path, frame in tf_overrides:
    if Sdf.Path(prim_path).name != frame:
        stage.GetPrimAtPath(prim_path).CreateAttribute("isaac:nameOverride", Sdf.ValueTypeNames.String).Set(frame)

S_ = Sdf.ValueTypeNames
G_TICK = f"{GRAPH}/OnPlaybackTick.outputs:tick"
add_graph_node("LidarScanAssembler", "omni.graph.scriptnode.ScriptNode", graph=GRAPH, exec_in=G_TICK, inputs=[
    ("nodeNamespace", S_.String, ns, None), ("inputTopic", S_.String, C.TOPIC_SCAN_POINTS, None),
    ("outputTopic", S_.String, C.TOPIC_SCAN, None), ("frameId", S_.String, C.FRAME_LIDAR, None),
    ("numBins", S_.Int, C.LIDAR_SCAN_BINS, None), ("scanRateHz", S_.Double, C.LIDAR_SCAN_RATE_HZ, None),
    ("rangeMin", S_.Double, C.LIDAR_MIN_RANGE_M, None), ("rangeMax", S_.Double, C.LIDAR_MAX_RANGE_M, None),
] + script_inputs(C.MM_DIR / "lidar_scan_assembler_script.py"))

# 무게 센서 노드: 설정값은 모두 노드 입력 → GUI Property 창에서 바로 확인·변경 가능
add_graph_node("WeightSensor", "omni.graph.scriptnode.ScriptNode", graph=GRAPH, exec_in=G_TICK, inputs=[
    ("deltaSeconds", D, None, f"{GRAPH}/OnPlaybackTick.outputs:deltaSeconds"),
    ("nodeNamespace", S_.String, ns, None),
    ("weightTopic", S_.String, C.TOPIC_BIN_WEIGHT, None),
    ("fullTopic", S_.String, C.TOPIC_BIN_FULL, None),
    ("itemAddedTopic", S_.String, C.TOPIC_ITEM_ADDED, None),
    ("articulationLink", S_.String, C.BASE_LINK, None),   # 로봇 루트 기준 상대 이름 (Articulation Root 링크)
    ("platterLink", S_.String, C.SENSOR_PLATTER, None),
    ("gravity", D, C.GRAVITY, None),
    ("forceSign", D, 1.0, None),            # 관절 반력 부호 (테스트에서 빈 상태 측정값 > 0 확인 후 확정)
    ("tareMassKg", D, C.TARE_MASS_KG, None),
    ("rangeMaxKg", D, C.SENSOR.range_max_kg, None),
    ("fullThresholdKg", D, C.FULL_THRESHOLD_KG, None),
    ("fullHysteresisKg", D, C.FULL_HYSTERESIS_KG, None),
    ("filterTau", D, C.FILTER_TAU_S, None),
    ("stableWindow", D, C.STABLE_WINDOW_S, None),
    ("stableBand", D, C.STABLE_BAND_KG, None),
    ("itemAddedMinKg", D, C.ITEM_ADDED_MIN_KG, None),
    ("publishRateHz", D, C.PUBLISH_RATE_HZ, None),
] + script_inputs(C.ASSET_DIR / "weight_sensor_script.py"),
    outputs=[("weightKg", D), ("rawLoadN", D), ("full", S_.Bool), ("stable", S_.Bool), ("overRange", S_.Bool)])


def set_targets(node, attr, paths):
    rel = stage.GetPrimAtPath(f"{GRAPH}/{node}").GetRelationship(attr)
    if not rel:
        raise RuntimeError(f"{node}.{attr} 관계 속성이 없습니다")
    rel.SetTargets([Sdf.Path(p) for p in paths])


set_targets("PublishJointState", "inputs:targetPrim", [BASE])
set_targets("TF_Sensors", "inputs:parentPrim", [BASE])
tf_sensor_targets = [f"{BASE}/{C.PRIM_LIDAR}"]
if C.ENABLE_FRONT_CAM:
    tf_sensor_targets += [f"{BASE}/{C.PRIM_FRONT_CAM}", f"{BASE}/{C.PRIM_FRONT_CAM}/{C.PRIM_FRONT_CAM_OPTICAL}"]
set_targets("TF_Sensors", "inputs:targetPrims", tf_sensor_targets)
# 받침대·바구니는 물리 강체 → 실제 자세를 동적 TF 로 (tray_robot/base_link → tray_link)
set_targets("TF_Tray", "inputs:parentPrim", [BASE])
set_targets("TF_Tray", "inputs:targetPrims", [MOUNT, f"{BASKET_ROOT}/{C.FRAME_TRAY}"])
set_targets("LidarRenderProduct", "inputs:cameraPrim", [str(lidar_sensor.GetPath())])
if C.ENABLE_FRONT_CAM and cam is not None:
    set_targets("FrontCamRenderProduct", "inputs:cameraPrim", [str(cam.GetPath())])

# ---------------------------------------------------------------------------
# 7. 검사: Articulation Root, 관절 연결(하중 경로), 충돌체 중첩, 질량/무게중심, 빈/만재 전복 여유
# ---------------------------------------------------------------------------
roots = [str(p.GetPath()) for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
report["articulation_roots"] = roots
if roots != [BASE]:
    warn(f"Articulation Root 가 하나가 아님: {roots}")
joints = {}
for p in Usd.PrimRange(root):
    if p.IsA(UsdPhysics.Joint) and p.IsActive():
        j = UsdPhysics.Joint(p)
        joints[p.GetName()] = {"type": p.GetTypeName(), "body0": [str(x) for x in j.GetBody0Rel().GetTargets()],
                               "body1": [str(x) for x in j.GetBody1Rel().GetTargets()]}
report["active_joints"] = len(joints)
report["tray_joints"] = {k: v for k, v in joints.items()
                         if k in ("tray_mount_joint", "sensor_mount_joint", C.SENSOR_JOINT, "basket_joint")}
world_joints = [n for n, j in joints.items() if not j["body0"] or not j["body1"]]
if world_joints:
    warn(f"World 에 연결된 관절이 남아 있음: {world_joints}")
# 바구니에 연결된 관절은 basket_joint 하나뿐이어야 함 (하중 우회 방지)
basket_links = [n for n, j in joints.items() if BASKET_ROOT in j["body0"] + j["body1"]]
report["joints_touching_basket"] = basket_links
if basket_links != ["basket_joint"]:
    warn(f"바구니에 basket_joint 외 관절이 있음 → 하중이 센서를 우회할 수 있음: {basket_links}")


def world_aabb(path):
    pts = []
    for p in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Cube):
            e = UsdGeom.Cube(p).GetSizeAttr().Get() / 2.0
            lo, hi = (-e, -e, -e), (e, e, e)
        elif p.IsA(UsdGeom.Cylinder):
            c = UsdGeom.Cylinder(p)
            r, hh = c.GetRadiusAttr().Get(), c.GetHeightAttr().Get() / 2.0
            lo = [-r, -r, -r]; hi = [r, r, r]
            k = "XYZ".index(c.GetAxisAttr().Get()); lo[k], hi[k] = -hh, hh
        elif p.IsA(UsdGeom.Mesh):
            P = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], dtype=float)
            if len(P):
                M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0), dtype=float)
                pts.append((np.c_[P, np.ones(len(P))] @ M)[:, :3])
            continue
        else:
            continue
        M = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0), dtype=float)
        corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        pts.append((corners @ M)[:, :3])
    if not pts:
        return np.full(3, np.inf), np.full(3, -np.inf)
    P = np.vstack(pts)
    return P.min(0), P.max(0)


boxes = {"base_collision": world_aabb(f"{BASE}/collisions"), "stand_plate": world_aabb(f"{geo}/top_plate"),
         "sensor_body": world_aabb(f"{SENSOR_BODY}/geometry"), "platter": world_aabb(f"{PLATTER}/geometry"),
         "basket": world_aabb(f"{BASKET_ROOT}/geometry"), "lidar_housing": world_aabb(str(housing.GetPath()))}
for i in range(4):
    boxes[f"pillar_{i}"] = world_aabb(f"{geo}/pillar_{i}")
overlaps = {}
for a, b in [("base_collision", "stand_plate"), ("base_collision", "basket"), ("stand_plate", "sensor_body"),
             ("sensor_body", "platter"), ("platter", "basket"), ("stand_plate", "basket")] + \
        [("lidar_housing", f"pillar_{i}") for i in range(4)]:
    lo = np.maximum(boxes[a][0], boxes[b][0]); hi = np.minimum(boxes[a][1], boxes[b][1])
    overlaps[f"{a}~{b}"] = {"overlap": bool(np.all(hi - lo > 1e-4)), "intersection_extent": np.round(hi - lo, 4).tolist()}
report["aabb_overlaps"] = overlaps
report["aabb"] = {k: [np.round(v[0], 4).tolist(), np.round(v[1], 4).tolist()] for k, v in boxes.items()}
if overlaps["stand_plate~basket"]["overlap"]:
    warn("바구니가 받침대 상판과 겹침 → 접촉으로 하중이 센서를 우회할 수 있음")

tot_m, tot_c, rows = 0.0, np.zeros(3), []
for p in Usd.PrimRange(root):
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        ma = UsdPhysics.MassAPI(p)
        mm = ma.GetMassAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None
        cc = ma.GetCenterOfMassAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None
        if not mm:
            warn(f"질량 미지정 강체: {p.GetPath()}")
            continue
        T = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)
        cw = np.array(T.Transform(Gf.Vec3d(*(cc if cc is not None and cc[0] > -1e30 else (0, 0, 0)))))
        tot_m += mm
        tot_c += mm * cw
        rows.append((str(p.GetPath()).replace(ROOT, ""), round(mm, 3)))
xs = [v[0] for v in C.WHEEL_POSITIONS.values()]
ys = [v[1] for v in C.WHEEL_POSITIONS.values()]


def tip_report(m, c_sum, label):
    c = c_sum / m
    return {f"{label}_mass_kg": round(m, 2), f"{label}_com": np.round(c, 4).tolist(),
            f"{label}_tip_accel_lateral_mps2": round(9.81 * (max(ys) - abs(c[1])) / c[2], 2),
            f"{label}_tip_accel_long_mps2": round(9.81 * min(c[0] - min(xs), max(xs) - c[0]) / c[2], 2)}


report.update(tip_report(tot_m, tot_c, "empty"))
# 최대 적재(순수 MAX_PAYLOAD_KG)를 바구니 안 중앙(바닥 + 0.15 m)에 둔다고 가정한 정적 전복 여유
load_c = np.array([ST.center_xy[0], ST.center_xy[1], C.BASKET_BOTTOM_Z + C.BASKET.wall + 0.15])
report.update(tip_report(tot_m + C.MAX_PAYLOAD_KG, tot_c + C.MAX_PAYLOAD_KG * load_c, "full_load"))
report["bodies"] = rows
report["tare_mass_kg"] = C.TARE_MASS_KG
report["basket_bottom_z"] = round(C.BASKET_BOTTOM_Z, 4)
report["basket_top_z"] = round(C.BASKET_TOP_Z, 4)
report["publish_clock"] = PUBLISH_CLOCK

# ---------------------------------------------------------------------------
# 8. 저장 + 정리 (Kit 이 넣은 /Render 등 제거) + ASCII 저장
# ---------------------------------------------------------------------------
stage.GetRootLayer().customLayerData = {
    "echo_trash": {"generator": "build_tray_amr.py", "base": C.BASE_USD_REL,
                   "basket": C.BASKET_USD.name, "weight_sensor": C.SENSOR_USD.name},
}
ctx.save_stage()
simulation_app.update()
layer = Sdf.Layer.FindOrOpen(str(OUT))
layer.Reload()
for spec in list(layer.rootPrims):
    if spec.name != C.ROBOT_ROOT_NAME and layer.GetPrimAtPath(spec.path):
        edit = Sdf.BatchNamespaceEdit()
        edit.Add(spec.path, Sdf.Path.emptyPath)
        layer.Apply(edit)
layer.defaultPrim = C.ROBOT_ROOT_NAME
OUT.write_text(layer.ExportToString(), encoding="utf-8")
Sdf.Layer.FindOrOpen(str(OUT)).Reload()

abs_paths = []
for f in (OUT, C.BASKET_USD, C.SENSOR_USD):
    abs_paths += [a for a in Sdf.Layer.FindOrOpen(str(f)).GetCompositionAssetDependencies() if a.startswith("/")]
report["absolute_asset_paths"] = abs_paths
if abs_paths:
    warn(f"절대경로 참조가 있음 (다른 PC 에서 깨짐): {abs_paths}")
rep_path = OUT.parent / "build_report.json"
rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k not in ("bodies", "aabb")}, indent=2, ensure_ascii=False, default=str))
print(f"[OK] saved {OUT}\n[OK] saved {C.BASKET_USD}\n[OK] saved {C.SENSOR_USD}\n[OK] report {rep_path}")
simulation_app.close()
