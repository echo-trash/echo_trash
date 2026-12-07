"""Echo Trash 모바일 매니퓰레이터 USD 생성 스크립트.

    isaac_python assets/robot/mobile_manipulator/build_robot.py            # headless 로 생성
    isaac_python assets/robot/mobile_manipulator/build_robot.py --stand-height 0.40

결과: assets/robot/mobile_manipulator/mobile_manipulator.usd (+ build_report.json)

조립 방식 (원본 파일은 수정하지 않고 '참조 + override' 만 사용):
  /mobile_manipulator                 ← Ranger Mini USD 참조 (바퀴 관절·드라이브, 조향 ScriptNode, odom 그래프 유지)
     base_link                        ← Articulation Root (원본은 루트 Xform 에 있던 것을 이동, 아래 1절 주석 참조)
     base_link/lidar_link/lidar       ← RTX LiDAR (RPLIDAR S2E), 차체 링크에 부착
     base_link/camera_link            ← 전방 RGB-D 카메라 (ICD /camera/...)
     arm_mount_link                   ← 받침대 (별도 강체, Fixed Joint 로 base_link 에 용접)
        arm_base_link                 ← 로봇팔 장착 기준 프레임 (TF)
     m0609_rg2                        ← M0609+RG2+D455 USD 참조 (World 고정 root_joint 비활성화)
     joints/arm_mount_joint           ← base_link ↔ arm_mount_link (Fixed)
     joints/arm_base_joint            ← arm_mount_link ↔ m0609_rg2/base_link (Fixed)
     ROS_Sensors (OmniGraph)          ← LiDAR / 카메라 / TF / joint_states / clock 발행
  → 바퀴 + 받침대 + 팔이 '하나의 Articulation' 이 되어 차체가 움직이면 팔 전체가 함께 움직인다.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mm_config as C  # noqa: E402

parser = argparse.ArgumentParser(description="Build mobile_manipulator.usd")
parser.add_argument("--stand-height", type=float, default=None, help="받침대 높이 (m)")
parser.add_argument("--plate-size", type=float, nargs=2, default=None, help="상판 크기 x y (m)")
parser.add_argument("--pillar-section", type=float, nargs=2, default=None, help="기둥 단면 x y (m)")
parser.add_argument("--output", type=str, default=str(C.OUTPUT_USD))
args, _ = parser.parse_known_args()
if args.stand_height is not None:
    C.STAND.height = args.stand_height
if args.plate_size is not None:
    C.STAND.plate_size_xy = tuple(args.plate_size)
if args.pillar_section is not None:
    C.STAND.pillar_section = tuple(args.pillar_section)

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
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

OUT = Path(args.output).resolve()
ROOT = f"/{C.ROBOT_ROOT_NAME}"
BASE = f"{ROOT}/{C.BASE_LINK}"
MOUNT = f"{ROOT}/{C.FRAME_ARM_MOUNT}"
ARM_ROOT = f"{ROOT}/{C.ARM.prim_name}"
JOINTS = f"{ROOT}/joints"
GRAPH = f"{ROOT}/ROS_Sensors"
report = {"warnings": []}


def warn(msg):
    print("[WARN]", msg)
    report["warnings"].append(msg)


def quat_from_rows(x_img, y_img, z_img) -> Gf.Quatd:
    """자식 프레임의 x/y/z 축이 부모 프레임에서 향하는 방향(행) → 쿼터니언"""
    m = Gf.Matrix3d(*x_img, *y_img, *z_img)
    return m.ExtractRotation().GetQuat()


def set_pose(prim, t, q=Gf.Quatd(1, 0, 0, 0)):
    """translate + orient 만 작성 (scale 은 건드리지 않음)"""
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*t))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q))


def _apply_physx_collision(prim, contact_offset=None, rest_offset=None):
    UsdPhysics.CollisionAPI.Apply(prim)
    if contact_offset is not None or rest_offset is not None:
        pcol = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        if contact_offset is not None:
            pcol.CreateContactOffsetAttr(float(contact_offset))
        if rest_offset is not None:
            pcol.CreateRestOffsetAttr(float(rest_offset))


def add_box(stage, path, center, size, color, collision=True, visible=True, contact_offset=None, rest_offset=None):
    """크기 1 Cube + scale 로 박스 생성 (새로 만드는 받침대 형상에만 scale 사용)"""
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*center))
    xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if not visible:
        UsdGeom.Imageable(cube).MakeInvisible()
    if collision:
        _apply_physx_collision(cube.GetPrim(), contact_offset=contact_offset, rest_offset=rest_offset)
    return cube


def world_aabb(stage, path, purposes=("default", "guide")):
    """월드 AABB. Cube/Cylinder 는 authored extent 가 틀린 경우가 있어(Ranger 충돌 박스) 크기 속성으로 직접 계산"""
    pts = []
    for p in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Cube):
            e = UsdGeom.Cube(p).GetSizeAttr().Get() / 2.0
            lo, hi = (-e, -e, -e), (e, e, e)
        elif p.IsA(UsdGeom.Cylinder):
            c = UsdGeom.Cylinder(p)
            r, hh = c.GetRadiusAttr().Get(), c.GetHeightAttr().Get() / 2.0
            ax = c.GetAxisAttr().Get()
            lo = [-r, -r, -r]; hi = [r, r, r]
            k = "XYZ".index(ax); lo[k], hi[k] = -hh, hh
        elif p.IsA(UsdGeom.Mesh):
            P = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], dtype=float)
            if len(P) == 0:
                continue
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


def aabb_overlap(a, b, tol=1e-4):
    lo = np.maximum(a[0], b[0])
    hi = np.minimum(a[1], b[1])
    d = hi - lo
    return bool(np.all(d > tol)), d


# ---------------------------------------------------------------------------
# 0. 새 Stage 를 출력 경로에 먼저 저장 → 이후 상대경로 참조가 이 파일 기준으로 해석된다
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
# 1. 모바일 베이스: Ranger Mini 참조 (루트 prim 자체가 참조 → 원본 Articulation Root / 그래프 유지)
# ---------------------------------------------------------------------------
root = stage.DefinePrim(ROOT, "Xform")
root.GetReferences().AddReference(C.BASE_USD_REL)
for vset, sel in C.BASE_VARIANTS.items():
    root.GetVariantSets().GetVariantSet(vset).SetVariantSelection(sel)
stage.SetDefaultPrim(root)
simulation_app.update()
if not root.HasAPI(UsdPhysics.ArticulationRootAPI):
    raise RuntimeError("Ranger Mini 참조 후 ArticulationRootAPI 가 루트에 없습니다")
# [중요] Articulation Root 를 루트 Xform → base_link 강체로 이동.
#  원본처럼 강체가 아닌 Xform 에 Root 가 있으면 PhysX 가 '트리 중심 링크'를 root link 로 고른다.
#  팔을 붙이면 그게 팔 link_3 가 되어, 초기 자세 설정 시 로봇 전체가 뒤집힌 채 생성됨 (실측 확인).
#  base_link 에 Root 를 두면 root link = 차체 → 차체 기준 floating base 가 된다.
art_attrs = {a.GetName(): a.Get() for a in root.GetAttributes() if a.GetName().startswith("physxArticulation:")}
root.RemoveAPI(UsdPhysics.ArticulationRootAPI)
root.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
base_prim = stage.GetPrimAtPath(BASE)
UsdPhysics.ArticulationRootAPI.Apply(base_prim)
PhysxSchema.PhysxArticulationAPI.Apply(base_prim)
for name, val in art_attrs.items():
    if val is not None and base_prim.GetAttribute(name):
        base_prim.GetAttribute(name).Set(val)
# 병합 Articulation 의 solver 반복 횟수: 원본 팔(64/4)과 Ranger(32/1) 중 큰 값 (팔 파지 안정성 유지)
# self-collision 은 두 원본 모두 False (Ranger 바퀴 충돌체가 차체 박스와 겹쳐 있어 그냥 켜면 폭주)
#  → 여기서는 일단 끄고, 6-1 에서 겹친 쌍을 제외한 뒤 켬 (C.SELF_COLLISION_ENABLED)
base_prim.GetAttribute("physxArticulation:enabledSelfCollisions").Set(False)
base_prim.GetAttribute("physxArticulation:solverPositionIterationCount").Set(64)
base_prim.GetAttribute("physxArticulation:solverVelocityIterationCount").Set(C.SOLVER_VELOCITY_ITERATIONS)
if C.CHASSIS_FULL_COLLIDER_ENABLED:
    add_box(stage, f"{BASE}/chassis_full_collider", C.CHASSIS_FULL_COLLIDER_CENTER, C.CHASSIS_FULL_COLLIDER_SIZE,
            (0.2, 0.2, 0.2), collision=True, visible=False,
            contact_offset=C.COLLIDER_CONTACT_OFFSET, rest_offset=C.COLLIDER_REST_OFFSET)
# 기존 조향 컨트롤러 노드는 그대로 두고 대상 prim 만 새 Articulation Root(base_link) 로 지정
for n in ("articulation_controller", "articulation_controller_01"):
    rel = stage.GetPrimAtPath(f"{ROOT}/steering_wheel_controller/{n}").GetRelationship("inputs:targetPrim")
    rel.SetTargets([Sdf.Path(BASE)])

# 1-1. 기존 ROS 그래프는 노드 구성은 그대로 두고 이름(namespace)만 override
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


set_attr(f"{ROOT}/steering_wheel_controller/ros2_subscribe_twist", "inputs:nodeNamespace", C.ROS_NAMESPACE)
set_attr(f"{ROOT}/steering_wheel_controller/ros2_subscribe_twist", "inputs:topicName", C.TOPIC_CMD_VEL)
set_attr(f"{ROOT}/ROS_Odometry/PublisherOdometry", "inputs:nodeNamespace", C.ROS_NAMESPACE)
set_attr(f"{ROOT}/ROS_Odometry/PublisherOdometry", "inputs:topicName", C.TOPIC_ODOM)
set_attr(f"{ROOT}/ROS_Odometry/PublisherOdometry", "inputs:odomFrameId", C.FRAME_ODOM)
set_attr(f"{ROOT}/ROS_Odometry/PublisherOdometry", "inputs:chassisFrameId", C.FRAME_BASE)
set_attr(f"{ROOT}/ROS_Odometry/TFOdom2Robot", "inputs:parentFrameId", C.FRAME_ODOM)
set_attr(f"{ROOT}/ROS_Odometry/TFOdom2Robot", "inputs:childFrameId", C.FRAME_BASE)
if not C.PUBLISH_WORLD_TO_ODOM:
    # world→odom 을 내보내면 SLAM/AMCL 의 map→odom 과 odom 의 부모가 둘이 되어 TF 트리가 깨진다
    # (prim 비활성화만으로는 OmniGraph 가 초기 몇 프레임 실행해 world→odom 이 새어 나옴 → 실행 입력 연결을 끊는다)
    stage.GetPrimAtPath(f"{ROOT}/ROS_Odometry/TFWorld2Odom").GetAttribute("inputs:execIn").SetConnections([])

# 1-2. 원본 조향 그래프에 안전 노드 2개를 '추가' (원본 노드는 그대로, 속도 입력 배선만 안전 노드 출력으로 바꿈)
#      ros2_subscribe_twist → break_3_vector(원본) → [cmd_watchdog] → script_node(원본 4륜 조향) / [wheel_brake]
SWC = f"{ROOT}/steering_wheel_controller"


def add_graph_node(name, node_type, inputs=(), outputs=(), exec_in=None, graph=None):
    """OmniGraph 노드 prim 을 USD 로 직접 정의. inputs: (이름, 타입, 값, 연결원) 목록"""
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


def script_inputs(script_file):
    # 스크립트 본문을 USD 안에 넣는다 (파일 경로 참조가 아니라서 다른 PC 에서도 그대로 동작)
    return [("script", Sdf.ValueTypeNames.String, (C.ASSET_DIR / script_file).read_text(encoding="utf-8"), None),
            ("usePath", Sdf.ValueTypeNames.Bool, False, None)]


D = Sdf.ValueTypeNames.Double
TICK = f"{SWC}/OnPlaybackTick.outputs:tick"
DT = f"{SWC}/OnPlaybackTick.outputs:deltaSeconds"
cmd_src = {"x": f"{SWC}/break_3_vector_01.outputs:x", "y": f"{SWC}/break_3_vector_01.outputs:y",
           "z": f"{SWC}/break_3_vector.outputs:z"}

if C.CMD_VEL_TIMEOUT_ENABLED:
    # 수신 노드는 메시지를 받을 때만 execOut 을 내보낸다 → Counter 로 세면 '새 메시지 도착'을 알 수 있다
    add_graph_node("cmd_msg_counter", "omni.graph.action.Counter", outputs=[("count", Sdf.ValueTypeNames.Int)],
                   exec_in=f"{SWC}/ros2_subscribe_twist.outputs:execOut")
    add_graph_node("cmd_watchdog", "omni.graph.scriptnode.ScriptNode", exec_in=TICK, inputs=[
        ("deltaSeconds", D, None, DT),
        ("Linear_X", D, None, cmd_src["x"]), ("Linear_Y", D, None, cmd_src["y"]), ("Angular_Z", D, None, cmd_src["z"]),
        ("msgCount", Sdf.ValueTypeNames.Int, None, f"{SWC}/cmd_msg_counter.outputs:count"),
        ("timeout", D, C.CMD_VEL_TIMEOUT_S, None),
    ] + script_inputs("cmd_watchdog_script.py"),
        outputs=[("Linear_X", D), ("Linear_Y", D), ("Angular_Z", D), ("timedOut", Sdf.ValueTypeNames.Bool)])
    cmd_src = {"x": f"{SWC}/cmd_watchdog.outputs:Linear_X", "y": f"{SWC}/cmd_watchdog.outputs:Linear_Y",
               "z": f"{SWC}/cmd_watchdog.outputs:Angular_Z"}
    # 원본 4륜 조향 노드의 속도 입력 3개만 안전 처리된 값으로 다시 연결 (노드 자체·스크립트는 그대로)
    orig = stage.GetPrimAtPath(f"{SWC}/script_node")
    for attr, key in (("Desired_Linear_Velocity_X", "x"), ("Desired_Linear_Velocity_Y", "y"),
                      ("Desired_Angular_Velocity", "z")):
        orig.GetAttribute(f"inputs:{attr}").SetConnections([Sdf.Path(cmd_src[key])])
    report["cmd_vel_timeout_s"] = C.CMD_VEL_TIMEOUT_S

if C.WHEEL_BRAKE_ENABLED:
    # cmd_vel 이 0 으로 유지되면 바퀴를 현재 각도에 고정 — 실행 중에만 적용, USD Drive 값은 불변
    add_graph_node("wheel_brake", "omni.graph.scriptnode.ScriptNode", exec_in=TICK, inputs=[
        ("deltaSeconds", D, None, DT),
        ("Desired_Linear_Velocity_X", D, None, cmd_src["x"]), ("Desired_Linear_Velocity_Y", D, None, cmd_src["y"]),
        ("Desired_Angular_Velocity", D, None, cmd_src["z"]),
        ("holdTime", D, C.WHEEL_BRAKE_HOLD_S, None), ("brakeStiffness", D, C.WHEEL_BRAKE_STIFFNESS, None),
        ("cmdEps", D, C.WHEEL_BRAKE_CMD_EPS, None),
    ] + script_inputs("wheel_brake_script.py"), outputs=[("brakeEngaged", Sdf.ValueTypeNames.Bool)])
    report["wheel_brake"] = {"hold_s": C.WHEEL_BRAKE_HOLD_S, "stiffness": C.WHEEL_BRAKE_STIFFNESS}

if getattr(C, "STEER_FOLD_ENABLED", False):
    # 원본 조향 노드 출력 → [steer_fold] → 관절 컨트롤러. 각도를 [-90°, 90°] 로 접고 바퀴 속도 부호를 맞춘다
    # (원본은 ±180° 경계에서 명령이 뒤집혀 실제 바퀴가 거의 한 바퀴씩 돌았음 — WORKLOG 19번)
    DA = Sdf.ValueTypeNames.DoubleArray
    # 3차: 원본과 같은 cmd 로 바퀴별 굴러가는 방향을 직접 계산 (원본 노드는 그래프에 그대로 두되 출력은 안 씀)
    _o = stage.GetPrimAtPath(f"{SWC}/script_node")
    add_graph_node("steer_fold", "omni.graph.scriptnode.ScriptNode", exec_in=f"{SWC}/script_node.outputs:execOut", inputs=[
        ("Linear_X", D, None, cmd_src["x"]), ("Linear_Y", D, None, cmd_src["y"]), ("Angular_Z", D, None, cmd_src["z"]),
        ("linearGain", D, float(_o.GetAttribute("inputs:linearGain").Get()), None),
        ("angularGain", D, float(_o.GetAttribute("inputs:angularGain").Get()), None),
    ] + script_inputs("steer_fold_script.py"), outputs=[("Steer_Position_Command", DA), ("Wheel_Velocity_Command", DA)])
    # 관절 컨트롤러: 값은 접힌 출력에서, 실행은 접기 노드 다음에 (같은 프레임 안에서 순서 보장)
    for ctrl, attr, out in (("articulation_controller", "positionCommand", "Steer_Position_Command"),
                            ("articulation_controller_01", "velocityCommand", "Wheel_Velocity_Command")):
        cp = stage.GetPrimAtPath(f"{SWC}/{ctrl}")
        cp.GetAttribute(f"inputs:{attr}").SetConnections([Sdf.Path(f"{SWC}/steer_fold.outputs:{out}")])
        cp.GetAttribute("inputs:execIn").SetConnections([Sdf.Path(f"{SWC}/steer_fold.outputs:execOut")])
    report["steer_fold"] = True

# ---------------------------------------------------------------------------
# 2. 받침대 arm_mount_link: 별도 강체 + base_link 에 Fixed Joint
#    (base_link 는 질량 42kg 이 명시돼 있어 자식 형상의 질량이 무시되므로 별도 링크로 만든다)
# ---------------------------------------------------------------------------
S = C.STAND
sx, sy = S.plate_size_xy
px, py = S.pillar_section
ph = S.pillar_height
mount_origin = (S.center_xy[0], S.center_xy[1], C.DECK_TOP_Z)     # base_link 기준
mount = stage.DefinePrim(MOUNT, "Xform")
set_pose(mount, mount_origin)
UsdPhysics.RigidBodyAPI.Apply(mount)
gray = (0.55, 0.56, 0.58)
geo = f"{MOUNT}/geometry"
stage.DefinePrim(geo, "Xform")
add_box(stage, f"{geo}/top_plate", (0, 0, S.height - S.plate_thickness / 2), (sx, sy, S.plate_thickness), gray)
# 기둥: 바깥 모서리 간격 = pillar_span (Tray AMR 처럼 상판이 기둥 밖으로 나온 구조면 상판보다 좁음)
spx, spy = S.pillar_span
pillar_xy = [(sgx * (spx / 2 - px / 2), sgy * (spy / 2 - py / 2)) for sgx in (1, -1) for sgy in (1, -1)]
for i, (x, y) in enumerate(pillar_xy):
    add_box(stage, f"{geo}/pillar_{i}", (x, y, ph / 2), (px, py, ph), gray)
box_parts = []
if S.has_controller_box:
    # 받침대 상판 위 컨트롤러 박스 (충돌체 + 질량) → 그 위 팔 장착판
    bx, by, bz = S.controller_box_size
    apx, apy = S.arm_plate_size_xy; apt = S.arm_plate_thickness
    add_box(stage, f"{geo}/controller_box", (0, 0, S.height + bz / 2), (bx, by, bz), (0.85, 0.86, 0.88))
    add_box(stage, f"{geo}/arm_plate", (0, 0, S.height + bz + apt / 2), (apx, apy, apt), gray)
    box_parts = [(S.controller_box_mass, np.array([0, 0, S.height + bz / 2]), np.array([bx, by, bz])),
                 (S.plate_density * apx * apy * apt, np.array([0, 0, S.height + bz + apt / 2]), np.array([apx, apy, apt]))]

# 질량/관성 (박스 근사, 평행축 정리)
if C.MOUNT_CORE_COLLIDER_ENABLED:
    add_box(stage, f"{MOUNT}/mount_core_collider", C.MOUNT_CORE_COLLIDER_CENTER, C.MOUNT_CORE_COLLIDER_SIZE,
            gray, collision=True, visible=False,
            contact_offset=C.COLLIDER_CONTACT_OFFSET, rest_offset=C.COLLIDER_REST_OFFSET)
m_plate = S.plate_density * sx * sy * S.plate_thickness
m_pillar = S.pillar_linear_mass * ph
parts = [(m_plate, np.array([0, 0, S.height - S.plate_thickness / 2]), np.array([sx, sy, S.plate_thickness]))]
parts += [(m_pillar, np.array([x, y, ph / 2]), np.array([px, py, ph])) for x, y in pillar_xy]
parts += box_parts
m_tot = sum(p[0] for p in parts)
com = sum(p[0] * p[1] for p in parts) / m_tot
inertia = np.zeros(3)
for m, c, d in parts:
    ib = m / 12.0 * np.array([d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2])
    r = c - com
    inertia += ib + m * np.array([r[1] ** 2 + r[2] ** 2, r[0] ** 2 + r[2] ** 2, r[0] ** 2 + r[1] ** 2])
mass_api = UsdPhysics.MassAPI.Apply(mount)
mass_api.CreateMassAttr(float(m_tot))
mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*com.tolist()))
mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia.tolist()))
report["stand"] = {"mass_kg": round(m_tot, 3), "com_in_mount": np.round(com, 4).tolist(),
                   "diag_inertia": np.round(inertia, 5).tolist(), "height": S.height,
                   "plate": [sx, sy, S.plate_thickness], "pillar": [px, py, ph], "pillar_span": list(S.pillar_span),
                   "controller_box": {"size": list(S.controller_box_size), "mass_kg": S.controller_box_mass} if S.has_controller_box else None,
                   "center_xy_in_base": list(S.center_xy), "top_z_in_base": S.top_z}

# 팔 장착 기준 프레임 (TF: arm_base_link)
arm_base_frame = stage.DefinePrim(f"{MOUNT}/{C.FRAME_ARM_BASE}", "Xform")
set_pose(arm_base_frame, (0, 0, S.arm_top_h + C.ARM.mount_z_offset), Gf.Quatd(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(C.ARM.mount_yaw)).GetQuat()))

# ---------------------------------------------------------------------------
# 3. 로봇팔 참조 + World 고정 관절 해제 + 받침대에 Fixed Joint
# ---------------------------------------------------------------------------
arm = stage.DefinePrim(ARM_ROOT, "Xform")
if C.ARM.usd_prim:
    arm.GetReferences().AddReference(C.ARM.usd_rel, C.ARM.usd_prim)   # 큰 씬 파일 안의 팔 prim 하나만 참조
else:
    arm.GetReferences().AddReference(C.ARM.usd_rel)
simulation_app.update()
arm_q = Gf.Quatd(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(C.ARM.mount_yaw)).GetQuat())
arm_t = (S.center_xy[0], S.center_xy[1], S.top_z + C.ARM.mount_z_offset)   # 팔 바닥면이 상판 윗면에 닿게
# 원본 scale 값 보존 (Scale 변경 금지)
orig_scale = None
for op in UsdGeom.Xformable(arm).GetOrderedXformOps():
    if op.GetOpType() == UsdGeom.XformOp.TypeScale:
        orig_scale = op.Get()
xf = UsdGeom.Xformable(arm)
xf.ClearXformOpOrder()
xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*arm_t))
xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(arm_q)
if orig_scale is not None:
    xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(orig_scale))
report["arm_original_scale"] = list(orig_scale) if orig_scale is not None else None

if C.ARM.com_fix_vendor:
    _MODEL = C.ARM.base_link.rsplit("/", 1)[0]          # 팔 prim 기준 두산 모델 경로 (M1013/Model 또는 Model)
    _TOOL = C.ARM.ee_prim.rsplit("/", 1)[0]             # 그리퍼 루트 (M1013/Tool_2FGP20 또는 Tool_2FGP20)
    # 팀원 조립 씬은 실험용 바닥(Floor 6×6 m 충돌체)·PhysicsScene·조명까지 같은 /World 안에 있음 → 통째로 참조하면
    #  받침대 높이(0.68 m)에 보이지 않는 6 m 바닥이 생겨 팔이 막히고 차체를 들어 올림 → 로봇과 무관한 prim 은 끈다
    for extra in ("Floor", "PhysicsScene", "DomeLight"):
        xp = stage.GetPrimAtPath(f"{ARM_ROOT}/{extra}")
        if xp.IsValid():
            xp.SetActive(False)
            report.setdefault("m1013_disabled_scene_prims", []).append(extra)
    # 두산 공식 m1013.usd 의 링크 질량중심(physics:centerOfMass)이 링크 좌표가 아니라 로봇 바닥(/Root/m1013) 좌표로 적혀 있음
    #  (예: link_6 COM z=1.400 = 영점 자세에서의 높이) → 팔을 접으면 질량이 1 m 이상 떨어진 곳에 있는 것처럼 계산됨
    #  원본(vendor)은 그대로 두고, 영점 자세의 링크 자세로 링크 좌표 COM 을 계산해 우리 USD 에서만 덮어씀
    vendor_path = (OUT.parent / C.ARM.com_fix_vendor).resolve()
    if not vendor_path.exists():
        raise FileNotFoundError(f"COM 보정 기준 {vendor_path} 없음")
    vst = Usd.Stage.Open(str(vendor_path))
    vroot_inv = UsdGeom.Xformable(vst.GetPrimAtPath("/Root/m1013")).ComputeLocalToWorldTransform(0).GetInverse()
    fixed = {}
    for vp in vst.Traverse():
        if vp.HasAPI(UsdPhysics.MassAPI) and (UsdPhysics.MassAPI(vp).GetMassAttr().Get() or 0) > 0.01:
            T = UsdGeom.Xformable(vp).ComputeLocalToWorldTransform(0) * vroot_inv
            c_local = T.GetInverse().Transform(Gf.Vec3d(*UsdPhysics.MassAPI(vp).GetCenterOfMassAttr().Get()))
            dst = stage.GetPrimAtPath(f"{ARM_ROOT}/{_MODEL}/{vp.GetName()}")
            if dst.IsValid():
                UsdPhysics.MassAPI(dst).GetCenterOfMassAttr().Set(Gf.Vec3f(*c_local))
                fixed[vp.GetName()] = [round(v, 4) for v in c_local]
    report["m1013_com_fixed_local"] = fixed
    # 팀원 조립 씬에는 저장 당시(동작 중)의 링크 자세·관절 상태가 들어 있어, 물리 시작 전에는 팔이 차 옆에 흩어져 보임
    #  → 링크 자세를 원본 영점 자세로, 관절 상태를 0 으로 덮어씀 (Play 전에도 받침대 위에 바르게 표시)
    for vp in vst.Traverse():
        dst = stage.GetPrimAtPath(f"{ARM_ROOT}/{_MODEL}/{vp.GetName()}") if vp.GetParent().GetPath() == "/Root/m1013" else None
        if dst is None or not dst.IsValid() or not vp.IsA(UsdGeom.Xformable):
            continue
        for a in ("xformOp:translate", "xformOp:orient"):
            if vp.HasAttribute(a) and dst.HasAttribute(a):
                dst.GetAttribute(a).Set(vp.GetAttribute(a).Get())
        for a in ("physics:velocity", "physics:angularVelocity"):
            if dst.HasAttribute(a):
                dst.GetAttribute(a).Set(Gf.Vec3f(0, 0, 0))
    for jp in Usd.PrimRange(stage.GetPrimAtPath(f"{ARM_ROOT}/{_MODEL}")):
        for a in ("state:angular:physics:position", "state:angular:physics:velocity"):
            if jp.HasAttribute(a):
                jp.GetAttribute(a).Set(0.0)
    # 그리퍼(Tool_2FGP20)도 저장 당시 위치에 떠 있음 → WristMount 관절 정의(tool0 ↔ Housing)대로 손목 끝에 맞춤
    tool = stage.GetPrimAtPath(f"{ARM_ROOT}/{_TOOL}")
    wm = UsdPhysics.FixedJoint(stage.GetPrimAtPath(f"{ARM_ROOT}/{_TOOL}/WristMount"))
    tool0_w = UsdGeom.Xformable(stage.GetPrimAtPath(f"{ARM_ROOT}/{_MODEL}/tool0")).ComputeLocalToWorldTransform(0)
    j_off = Gf.Matrix4d().SetRotate(Gf.Quatd(wm.GetLocalRot0Attr().Get())) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(wm.GetLocalPos0Attr().Get()))
    housing_w = j_off * tool0_w                                      # 원하는 Housing 월드 자세
    h_prim = stage.GetPrimAtPath(f"{ARM_ROOT}/{_TOOL}/Housing")
    h_local = UsdGeom.Xformable(h_prim).GetLocalTransformation()      # Tool_2FGP20 기준 Housing
    parent_w = UsdGeom.Xformable(tool.GetParent()).ComputeLocalToWorldTransform(0)
    tool_local = h_local.GetInverse() * housing_w * parent_w.GetInverse()
    UsdGeom.Xformable(tool).MakeMatrixXform().Set(tool_local)
    for n in ("Housing", "FingerNegative", "FingerPositive"):
        q = stage.GetPrimAtPath(f"{ARM_ROOT}/{_TOOL}/{n}")
        for a in ("physics:velocity", "physics:angularVelocity"):
            if q.HasAttribute(a):
                q.GetAttribute(a).Set(Gf.Vec3f(0, 0, 0))

if C.ARM.inline_gripper:
    _MODEL = C.ARM.base_link.rsplit("/", 1)[0]
    _TOOL = C.ARM.ee_prim.rsplit("/", 1)[0]
    wm_prim = stage.GetPrimAtPath(f"{ARM_ROOT}/WristMount")
    if not wm_prim.IsValid():
        wm_prim = stage.GetPrimAtPath(f"{ARM_ROOT}/{_TOOL}/WristMount")
    if wm_prim.IsValid():
        wm = UsdPhysics.FixedJoint(wm_prim)
        wm.GetLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        wm.GetLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        wm.GetLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        wm.GetLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    tool = stage.GetPrimAtPath(f"{ARM_ROOT}/{_TOOL}")
    tool0_w = UsdGeom.Xformable(stage.GetPrimAtPath(f"{ARM_ROOT}/{_MODEL}/tool0")).ComputeLocalToWorldTransform(0)
    h_prim = stage.GetPrimAtPath(f"{ARM_ROOT}/{_TOOL}/Housing")
    h_local = UsdGeom.Xformable(h_prim).GetLocalTransformation()
    parent_w = UsdGeom.Xformable(tool.GetParent()).ComputeLocalToWorldTransform(0)
    tool_local = h_local.GetInverse() * tool0_w * parent_w.GetInverse()
    UsdGeom.Xformable(tool).MakeMatrixXform().Set(tool_local)
    simulation_app.update()
    report["inline_gripper"] = True

if C.ARM.wrist_camera_parent:
    # 손목 RGB-D (RealSense D455): 그리퍼 링크의 자식으로 붙여 같은 강체로 움직임
    #  D455 에셋의 RSD455 는 자체 강체(RigidBodyAPI) → 그대로면 따로 떨어짐. M0609 에셋과 같이 질량만 남기고 강체 해제
    cam_xyz, cam_rpy = C.ARM.wrist_camera_pose
    cam = stage.DefinePrim(f"{ARM_ROOT}/{C.ARM.wrist_camera_parent}/realsense_d455", "Xform")
    cam.GetReferences().AddReference("./third_party/m0609_rg2_d455/rsd455/rsd455.usd")
    rot = Gf.Rotation(Gf.Vec3d(1, 0, 0), cam_rpy[0]) * Gf.Rotation(Gf.Vec3d(0, 1, 0), cam_rpy[1]) * Gf.Rotation(Gf.Vec3d(0, 0, 1), cam_rpy[2])
    set_pose(cam, cam_xyz, Gf.Quatd(rot.GetQuat()))
    simulation_app.update()
    rs = stage.GetPrimAtPath(f"{cam.GetPath()}/RSD455")
    if rs.IsValid():
        rs.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(["PhysicsMassAPI"]))
    else:
        warn("D455 에셋 안에 RSD455 prim 없음")
    report["wrist_camera"] = {"parent": C.ARM.wrist_camera_parent, "xyz": list(cam_xyz), "rpy_deg": list(cam_rpy)}

wf = stage.GetPrimAtPath(f"{ARM_ROOT}/{C.ARM.world_fixed_joint}")
if wf.IsValid():
    wf.SetActive(False)   # World 고정 + 팔 전용 ArticulationRoot 를 함께 비활성화
else:
    warn(f"World 고정 관절 {C.ARM.world_fixed_joint} 를 찾지 못함")

# 팔 USD 안의 별도 ArticulationRoot 제거 (예: M0609 곡면 그리퍼 시험 월드의 Tool_2FGP20)
#  Root 가 둘이면 그리퍼가 '따로 노는 로봇' 으로 잡혀 WristMount 고정 관절이 두 articulation 사이 외부 관절이 됨
#  → 차체 base_link 하나만 Root 로 두고 그리퍼 슬라이드 관절도 같은 articulation 에서 제어
for rel in C.ARM.extra_articulation_roots:
    xr = stage.GetPrimAtPath(f"{ARM_ROOT}/{rel}")
    if not xr.IsValid():
        warn(f"제거할 ArticulationRoot {rel} 를 찾지 못함")
        continue
    xr.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    xr.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
    report.setdefault("arm_extra_articulation_roots_removed", []).append(rel)

# 팔 관절 최대 토크를 실제 로봇 값으로 (C.ARM.joint_max_torque_nm) — 강성·감쇠는 원본 유지
if C.ARM.joint_max_torque_nm:
    _jp = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(ARM_ROOT)) if p.IsA(UsdPhysics.RevoluteJoint)}
    for jn, tq in zip(C.ARM.arm_joints, C.ARM.joint_max_torque_nm):
        if jn not in _jp:
            warn(f"토크 설정할 관절 {jn} 없음"); continue
        drv = UsdPhysics.DriveAPI.Get(_jp[jn], "angular")
        before = drv.GetMaxForceAttr().Get()
        drv.CreateMaxForceAttr().Set(float(tq))
        report.setdefault("arm_joint_max_torque_nm", {})[jn] = [before, tq]
    print("[arm torque] 원본 → 실제:", report.get("arm_joint_max_torque_nm"))

arm_base = f"{ARM_ROOT}/{C.ARM.base_link}"
# 팔 바닥 충돌체: main 원통(r 0.092) 대신 6-0 의 collider_crop + collider_slices_z (판 + 목 + 원통 4구간, WORKLOG 28번)
j1 = UsdPhysics.FixedJoint.Define(stage, f"{JOINTS}/arm_mount_joint")
j1.CreateBody0Rel().SetTargets([BASE])
j1.CreateBody1Rel().SetTargets([MOUNT])
j1.CreateLocalPos0Attr(Gf.Vec3f(*mount_origin))
j1.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
j1.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
j1.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
j2 = UsdPhysics.FixedJoint.Define(stage, f"{JOINTS}/arm_base_joint")
j2.CreateBody0Rel().SetTargets([MOUNT])
j2.CreateBody1Rel().SetTargets([arm_base])
j2.CreateLocalPos0Attr(Gf.Vec3f(0, 0, S.arm_top_h))
j2.CreateLocalRot0Attr(Gf.Quatf(arm_q))
j2.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
j2.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))

# IsaacRobotAPI 목록에 새 관절/링크 추가 (Robot Inspector 등 도구용 정보)
for rel_name, targets in (("isaac:physics:robotJoints", [f"{JOINTS}/arm_mount_joint", f"{JOINTS}/arm_base_joint"]),
                          ("isaac:physics:robotLinks", [MOUNT])):
    rel = root.GetRelationship(rel_name)
    if rel:
        for t in targets:
            rel.AddTarget(t)

# ---------------------------------------------------------------------------
# 4. LiDAR: base_link 자식 (받침대 아래 중앙), RTX RPLIDAR S2E
# ---------------------------------------------------------------------------
lidar_link = stage.DefinePrim(f"{BASE}/{C.PRIM_LIDAR}", "Xform")
set_pose(lidar_link, (C.ARM_LIDAR_XY[0], C.ARM_LIDAR_XY[1], C.ARM_LIDAR_SCAN_Z))   # 앞 범퍼 위 (받침대 자리는 컨트롤러 박스)
# 하우징은 스캔 평면 '아래'에만 (평면을 가리면 모든 빔이 막힘), 충돌체 없음
housing = UsdGeom.Cylinder.Define(stage, f"{BASE}/{C.PRIM_LIDAR}/housing")
housing.CreateRadiusAttr(C.LIDAR_HOUSING_RADIUS)
housing.CreateHeightAttr(C.LIDAR_HOUSING_HEIGHT)
housing.CreateAxisAttr("Z")
UsdGeom.Xformable(housing).AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.005 - C.LIDAR_HOUSING_HEIGHT / 2))
housing.CreateDisplayColorAttr([Gf.Vec3f(0.08, 0.08, 0.09)])
if C.SENSOR_HOUSING_COLLISION_ENABLED:
    _apply_physx_collision(housing.GetPrim(), contact_offset=C.COLLIDER_CONTACT_OFFSET, rest_offset=C.COLLIDER_REST_OFFSET)

# [12-04] 여기서 만든 LiDAR 는 USD 에 NVIDIA 에셋 서버(인터넷) 주소로 들어감 → 로봇 USD 를 다시 빌드했으면
#   `~/isaacsim/python.sh scripts/localize_isaac_assets.py` 로 저장소 안 사본(assets/third_party/nvidia_isaac_sensors)을 가리키게 바꿀 것 (오프라인 PC 대비)
#   (12-07) 바퀴 마찰 재질도 빠지므로 `python3 scripts/set_wheel_floor_friction.py` 도 이어서 실행 (바퀴 0.8/0.7 고무)
ok, lidar_prim = omni.kit.commands.execute(
    "IsaacSensorCreateRtxLidar",
    path=f"{BASE}/{C.PRIM_LIDAR}/rplidar_s2e",
    parent=None,
    config=C.LIDAR_CONFIG,
    translation=Gf.Vec3d(0, 0, 0),
    orientation=Gf.Quatd(1, 0, 0, 0),
)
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
report["lidar_asset"] = [str(r.assetPath) for r in lidar_prim.GetMetadata("references").GetAddedOrExplicitItems()] \
    if lidar_prim.HasMetadata("references") else None
# 센서 prim 이 링크와 같은 자세인지 확인 (LaserScan frame_id = lidar_link 로 쓰기 위해)
rel_tf = UsdGeom.Xformable(lidar_sensor).ComputeLocalToWorldTransform(0) * \
    UsdGeom.Xformable(lidar_link).ComputeLocalToWorldTransform(0).GetInverse()
if not Gf.IsClose(rel_tf, Gf.Matrix4d(1), 1e-6):
    warn(f"OmniLidar prim 이 lidar_link 와 다른 자세: {rel_tf}")
near_attr = None
for a in lidar_sensor.GetAttributes():
    if a.GetName().lower().endswith("nearrangem"):
        near_attr = a
if near_attr is not None:
    report["lidar_near_range_original"] = near_attr.Get()
    near_attr.Set(C.ARM_LIDAR_MIN_RANGE_M)
    report["lidar_near_range_attr"] = near_attr.GetName()
else:
    warn("LiDAR near range 속성을 찾지 못해 기본값 사용 (기둥 반사가 scan 에 포함될 수 있음)")

# ---------------------------------------------------------------------------
# 5. 전방 RGB-D 카메라 (옵션: C.ENABLE_FRONT_CAM=True 일 때만 생성)
# ---------------------------------------------------------------------------
cam = None
if C.ENABLE_FRONT_CAM:
    cam_link = stage.DefinePrim(f"{BASE}/{C.PRIM_FRONT_CAM}", "Xform")
    set_pose(cam_link, C.FRONT_CAM_XYZ, Gf.Quatd(Gf.Rotation(Gf.Vec3d(0, 1, 0), C.FRONT_CAM_PITCH_DEG).GetQuat()))
    cam = UsdGeom.Camera.Define(stage, f"{BASE}/{C.PRIM_FRONT_CAM}/front_camera")
    UsdGeom.Imageable(cam).MakeInvisible()   # 3D 뷰포트 거대 영사기 기즈모 숨김 (센서 렌더링·ROS 발행은 정상 동작)
    # USD 카메라: -Z 가 시선, +Y 가 위 → 링크(+X 전방, +Z 위)에 맞춘다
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
    # ROS optical: +Z 시선, +X 오른쪽, +Y 아래
    set_pose(optical, (0, 0, 0), quat_from_rows((0, -1, 0), (0, 0, -1), (1, 0, 0)))
    body = add_box(stage, f"{BASE}/{C.PRIM_FRONT_CAM}/housing", (-0.015, 0, 0), (0.026, 0.124, 0.029),
                   (0.12, 0.12, 0.13), collision=C.SENSOR_HOUSING_COLLISION_ENABLED,
                   contact_offset=C.COLLIDER_CONTACT_OFFSET, rest_offset=C.COLLIDER_REST_OFFSET)
    report["front_camera"] = {"focal_mm": round(focal, 3), "vfov_deg": round(math.degrees(2 * math.atan((hap * h / w / 2) / focal)), 2),
                              "xyz": list(C.FRONT_CAM_XYZ), "pitch_deg": C.FRONT_CAM_PITCH_DEG}
else:
    report["front_camera"] = None

# ---------------------------------------------------------------------------
# 6. ROS 2 센서/상태 그래프 (OmniGraph = 시뮬레이터 ↔ ROS 2 배선판)
# ---------------------------------------------------------------------------
ns = C.ROS_NAMESPACE
keys = og.Controller.Keys
nodes = [
    ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
    ("Context", "isaacsim.ros2.bridge.ROS2Context"),
    ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
    ("PublishJointState", "isaacsim.ros2.bridge.ROS2PublishJointState"),
    ("TF_Sensors", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
    ("TF_Arm", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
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
if C.PUBLISH_CLOCK:
    nodes.append(("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"))
tick = "OnPlaybackTick.outputs:tick"
ctxo = "Context.outputs:context"
conns = [
    (tick, "PublishJointState.inputs:execIn"), (ctxo, "PublishJointState.inputs:context"),
    ("ReadSimTime.outputs:simulationTime", "PublishJointState.inputs:timeStamp"),
    (tick, "TF_Sensors.inputs:execIn"), (ctxo, "TF_Sensors.inputs:context"),
    ("ReadSimTime.outputs:simulationTime", "TF_Sensors.inputs:timeStamp"),
    (tick, "TF_Arm.inputs:execIn"), (ctxo, "TF_Arm.inputs:context"),
    ("ReadSimTime.outputs:simulationTime", "TF_Arm.inputs:timeStamp"),
    (tick, "LidarRenderProduct.inputs:execIn"),
    ("LidarRenderProduct.outputs:execOut", "LidarScan.inputs:execIn"),
    ("LidarRenderProduct.outputs:renderProductPath", "LidarScan.inputs:renderProductPath"),
    (ctxo, "LidarScan.inputs:context"),
]
if C.ENABLE_FRONT_CAM:
    conns.append((tick, "FrontCamRenderProduct.inputs:execIn"))
    for n in ("FrontCamRGB", "FrontCamDepth", "FrontCamPoints", "FrontCamInfo"):
        conns += [("FrontCamRenderProduct.outputs:execOut", f"{n}.inputs:execIn"),
                  ("FrontCamRenderProduct.outputs:renderProductPath", f"{n}.inputs:renderProductPath"),
                  (ctxo, f"{n}.inputs:context")]
if C.PUBLISH_CLOCK:
    conns += [(tick, "PublishClock.inputs:execIn"), (ctxo, "PublishClock.inputs:context"),
              ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp")]
values = [
    ("PublishJointState.inputs:nodeNamespace", ns), ("PublishJointState.inputs:topicName", C.TOPIC_JOINT_STATES),
    ("TF_Sensors.inputs:staticPublisher", True), ("TF_Sensors.inputs:topicName", "tf_static"),
    ("TF_Arm.inputs:topicName", "tf"),
    # Isaac 5.1 laser_scan(FlatScan) 은 S2E 에서 빔이 빠짐 → 프레임별 점군만 발행하고
    # 아래 LidarScanAssembler(ScriptNode)가 1회전씩 모아 /arm_robot/scan 을 만든다 (WORKLOG 8번)
    ("LidarScan.inputs:type", "point_cloud"), ("LidarScan.inputs:nodeNamespace", ns),
    ("LidarScan.inputs:fullScan", False),
    ("LidarScan.inputs:topicName", C.TOPIC_SCAN_POINTS), ("LidarScan.inputs:frameId", C.FRAME_LIDAR),
]
if C.ENABLE_FRONT_CAM:
    cam_ns = C.FRONT_CAM_NS   # ICD: 탐색 카메라는 전역 /camera/...
    values += [
        ("FrontCamRenderProduct.inputs:width", w), ("FrontCamRenderProduct.inputs:height", h),
        ("FrontCamRGB.inputs:type", "rgb"), ("FrontCamRGB.inputs:topicName", C.TOPIC_CAM_RGB),
        ("FrontCamDepth.inputs:type", "depth"), ("FrontCamDepth.inputs:topicName", C.TOPIC_CAM_DEPTH),
        ("FrontCamPoints.inputs:type", "depth_pcl"), ("FrontCamPoints.inputs:topicName", C.TOPIC_CAM_POINTS),
        ("FrontCamInfo.inputs:topicName", C.TOPIC_CAM_INFO),
    ]
    for n in ("FrontCamRGB", "FrontCamDepth", "FrontCamPoints", "FrontCamInfo"):
        values += [(f"{n}.inputs:nodeNamespace", cam_ns), (f"{n}.inputs:frameId", C.FRAME_FRONT_CAM_OPTICAL)]
if C.PUBLISH_CLOCK:
    values.append(("PublishClock.inputs:topicName", C.TOPIC_CLOCK))
# ReadSimTime 이 Stop 시 0 으로 돌아가도록 (Stop→Play 후 시간 단조 증가는 ROS 쪽 use_sim_time 이 처리)
og.Controller.edit(
    {"graph_path": GRAPH, "evaluator_name": "execution", "pipeline_stage": og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_SIMULATION},
    {keys.CREATE_NODES: nodes, keys.CONNECT: conns, keys.SET_VALUES: values},
)
simulation_app.update()


# TF 프레임 이름 = prim 이름이 기본. 다르게 내보낼 prim 은 isaac:nameOverride 로 이름표를 붙인다
tf_overrides = [(BASE, C.FRAME_BASE), (f"{BASE}/{C.PRIM_LIDAR}", C.FRAME_LIDAR)]
if C.ENABLE_FRONT_CAM:
    tf_overrides += [
        (f"{BASE}/{C.PRIM_FRONT_CAM}", C.FRAME_FRONT_CAM),
        (f"{BASE}/{C.PRIM_FRONT_CAM}/{C.PRIM_FRONT_CAM_OPTICAL}", C.FRAME_FRONT_CAM_OPTICAL),
    ]
for prim_path, frame in tf_overrides:
    if Sdf.Path(prim_path).name != frame:
        stage.GetPrimAtPath(prim_path).CreateAttribute("isaac:nameOverride", Sdf.ValueTypeNames.String).Set(frame)


# 프레임별 점군 → 1회전 LaserScan 조립 노드 (스크립트 본문을 USD 안에 포함)
S_ = Sdf.ValueTypeNames
add_graph_node("LidarScanAssembler", "omni.graph.scriptnode.ScriptNode", graph=GRAPH,
               exec_in=f"{GRAPH}/OnPlaybackTick.outputs:tick", inputs=[
                   ("nodeNamespace", S_.String, ns, None),
                   ("inputTopic", S_.String, C.TOPIC_SCAN_POINTS, None),
                   ("outputTopic", S_.String, C.TOPIC_SCAN, None),
                   ("frameId", S_.String, C.FRAME_LIDAR, None),
                   ("numBins", S_.Int, C.LIDAR_SCAN_BINS, None),
                   ("scanRateHz", S_.Double, C.LIDAR_SCAN_RATE_HZ, None),
                   ("rangeMin", S_.Double, C.ARM_LIDAR_MIN_RANGE_M, None),
                   ("rangeMax", S_.Double, C.LIDAR_MAX_RANGE_M, None),
               ] + script_inputs("lidar_scan_assembler_script.py"))


def set_targets(node, attr, paths):
    rel = stage.GetPrimAtPath(f"{GRAPH}/{node}").GetRelationship(attr)
    if not rel:
        raise RuntimeError(f"{node}.{attr} 관계 속성이 없습니다")
    rel.SetTargets([Sdf.Path(p) for p in paths])


set_targets("PublishJointState", "inputs:targetPrim", [BASE])   # Articulation Root prim
set_targets("TF_Sensors", "inputs:parentPrim", [BASE])
tf_sensor_targets = [f"{BASE}/{C.PRIM_LIDAR}"]
if C.ENABLE_FRONT_CAM:
    tf_sensor_targets += [f"{BASE}/{C.PRIM_FRONT_CAM}", f"{BASE}/{C.PRIM_FRONT_CAM}/{C.PRIM_FRONT_CAM_OPTICAL}"]
set_targets("TF_Sensors", "inputs:targetPrims", tf_sensor_targets)
# 받침대·팔 프레임은 동적 TF 로 (물리 강체 자세를 그대로 내보냄)
set_targets("TF_Arm", "inputs:parentPrim", [BASE])
set_targets("TF_Arm", "inputs:targetPrims", [MOUNT, f"{MOUNT}/{C.FRAME_ARM_BASE}"] +
            [f"{ARM_ROOT}/{l}" for l in C.ARM.tf_links if stage.GetPrimAtPath(f"{ARM_ROOT}/{l}").IsValid()])
set_targets("LidarRenderProduct", "inputs:cameraPrim", [str(lidar_sensor.GetPath())])
if C.ENABLE_FRONT_CAM and cam is not None:
    set_targets("FrontCamRenderProduct", "inputs:cameraPrim", [str(cam.GetPath())])
missing_tf = [l for l in C.ARM.tf_links if not stage.GetPrimAtPath(f"{ARM_ROOT}/{l}").IsValid()]
if missing_tf:
    warn(f"TF 대상 팔 링크 없음: {missing_tf}")

# ---------------------------------------------------------------------------
# 6-0. 충돌체 자르기 (C.ARM.collider_crop): 범위 안 점만으로 볼록 껍데기 충돌체를 새로 만들고 원본 충돌은 끔 (시각 메쉬는 그대로)
#   M0609 base_link: 메쉬에 늘어진 케이블 포함 → 껍데기가 34 cm 쐐기 → 몸통 회전 시 link_2 가 허공에서 걸림 (11-28)
# ---------------------------------------------------------------------------
from scipy.spatial import ConvexHull  # noqa: E402
for rel, (lo, hi) in C.ARM.collider_crop.items():
    body = stage.GetPrimAtPath(f"{ARM_ROOT}/{rel}")
    if not body.IsValid():
        warn(f"충돌체 자를 강체 {rel} 없음"); continue
    Bi = np.linalg.inv(np.array(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(0)).T)
    pts, cols = [], []
    for q in Usd.PrimRange(body):
        if q != body and q.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        if q.HasAPI(UsdPhysics.CollisionAPI):
            cols.append(q)
            for m in Usd.PrimRange(q):
                if m.IsA(UsdGeom.Mesh):
                    X = np.array(UsdGeom.Mesh(m).GetPointsAttr().Get() or [], float)
                    if len(X):
                        Mw = np.array(UsdGeom.Xformable(m).ComputeLocalToWorldTransform(0)).T
                        pts.append(((Bi @ Mw) @ np.c_[X, np.ones(len(X))].T).T[:, :3])
    if not pts:
        warn(f"{rel}: 충돌 메쉬 점 없음"); continue
    P = np.vstack(pts); keep = np.all((P >= np.array(lo)) & (P <= np.array(hi)), axis=1); K = P[keep]
    for q in cols:
        q.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    # 높이 구간별 볼록 껍데기 (collider_slices_z 없으면 하나)
    bands = C.ARM.collider_slices_z.get(rel, [(-1e9, 1e9)])
    Vall, pieces = [], []
    for bi, (z0, z1) in enumerate(bands):
        Kb = K[(K[:, 2] >= z0) & (K[:, 2] <= z1)]
        if len(Kb) < 4:
            warn(f"{rel}: z {z0}~{z1} 구간 점 부족 ({len(Kb)})"); continue
        h = ConvexHull(Kb); V = Kb[h.vertices]; idx = {v: i for i, v in enumerate(h.vertices)}
        name = "collisions_cropped" if len(bands) == 1 else f"collisions_cropped_{bi}"
        cm = UsdGeom.Mesh.Define(stage, f"{body.GetPath()}/{name}")
        cm.CreatePointsAttr([Gf.Vec3f(*v) for v in V.tolist()])
        cm.CreateFaceVertexCountsAttr([3] * len(h.simplices))
        cm.CreateFaceVertexIndicesAttr([int(idx[i]) for tri in h.simplices for i in tri])
        cm.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(cm.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(cm.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        Vall.append(V); pieces.append({"z": [z0, z1], "xy_half": np.round(np.abs(V[:, :2]).max(0), 3).tolist(), "z_range": np.round([V[:, 2].min(), V[:, 2].max()], 4).tolist()})
    V = np.vstack(Vall)
    report.setdefault("collider_crop", {})[rel] = {"points_total": int(len(P)), "points_kept": int(keep.sum()),
                                                  "extent_before": [np.round(P.min(0), 3).tolist(), np.round(P.max(0), 3).tolist()],
                                                  "extent_after": [np.round(V.min(0), 3).tolist(), np.round(V.max(0), 3).tolist()],
                                                  "pieces": pieces}
    print(f"[collider crop] {rel}: 점 {len(P)} → {int(keep.sum())}, 범위 {np.round(V.min(0), 3).tolist()} ~ {np.round(V.max(0), 3).tolist()}")

# ---------------------------------------------------------------------------
# 6-1. 자기 충돌 켜기 + 원래 붙어 있는 강체 쌍만 제외 (팔이 차체·받침대·라이다를 관통하던 문제, 11-28)
#   영점 자세(팔 똑바로 섬)에서 충돌체 AABB 가 SELF_COLLISION_FILTER_GAP 안으로 붙은 쌍 = 바퀴↔차체, 조향↔바퀴,
#   팔 바닥↔받침대, 이웃 링크, 그리퍼 몸체↔손가락 등 → FilteredPairsAPI 로 제외. 나머지(그리퍼·손목 ↔ 차체 등)는 충돌함
# ---------------------------------------------------------------------------
if C.SELF_COLLISION_ENABLED:
    bodies = [p for p in Usd.PrimRange(root) if p.IsActive() and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    body_set = {str(b.GetPath()) for b in bodies}

    def collider_aabb(body):
        """이 강체에 속한 충돌체만의 월드 AABB (자식 강체 아래는 제외)"""
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        it = iter(Usd.PrimRange(body, Usd.TraverseInstanceProxies()))
        for q in it:
            if q != body and str(q.GetPath()) in body_set:
                it.PruneChildren(); continue
            if not q.IsActive() or not q.HasAPI(UsdPhysics.CollisionAPI):
                continue
            en = q.GetAttribute("physics:collisionEnabled")
            if en and en.Get() is False:
                continue
            a, b = world_aabb(stage, str(q.GetPath()), ("default", "guide", "proxy"))
            lo, hi = np.minimum(lo, a), np.maximum(hi, b)
        return lo, hi

    boxes_c = {str(b.GetPath()): collider_aabb(b) for b in bodies}
    boxes_c = {k: v for k, v in boxes_c.items() if np.all(np.isfinite(v[0]))}
    keys = sorted(boxes_c)
    g = C.SELF_COLLISION_FILTER_GAP

    # 관절 연결 그래프: 충돌체 없는 강체(tool0 등)는 통과해서 '바로 이웃한 충돌 강체'를 찾음
    adj = {k: set() for k in body_set}
    for p in Usd.PrimRange(root):
        if p.IsA(UsdPhysics.Joint) and p.IsActive():
            j = UsdPhysics.Joint(p)
            b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]; b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
            if b0 and b1 and b0[0] in adj and b1[0] in adj:
                adj[b0[0]].add(b1[0]); adj[b1[0]].add(b0[0])

    def joint_neighbors(a):
        seen, stack, out = {a}, list(adj[a]), set()
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            if n in boxes_c:
                out.add(n)
            else:
                stack.extend(adj[n])
        return out

    nbr = {k: joint_neighbors(k) for k in keys}
    arm_prefix = ARM_ROOT + "/"
    filtered = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            (alo, ahi), (blo, bhi) = boxes_c[a], boxes_c[b]
            close = np.all(alo - g <= bhi) and np.all(blo - g <= ahi)
            # 팔 내부 쌍은 관절로 바로 이웃한 경우만 제외 (11-28: AABB 기준만 쓰니 link_4·link_5 ↔ 그리퍼 몸체까지 빠져 관통 감지 못 함)
            # 차체 쪽 쌍(바퀴↔차체, 팔 받침↔차체 등)은 원본 에셋이 겹쳐 만들어져 있어 기존 AABB 기준 유지
            if a.startswith(arm_prefix) and b.startswith(arm_prefix):
                close = b in nbr[a]
            if close:
                UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(a)).CreateFilteredPairsRel().AddTarget(Sdf.Path(b))
                filtered.append([a.replace(ROOT, ""), b.replace(ROOT, "")])
    base_prim.GetAttribute("physxArticulation:enabledSelfCollisions").Set(True)
    report["self_collision_bodies"] = len(boxes_c)
    report["self_collision_filtered_pairs"] = filtered
    print(f"[self-collision] 강체 {len(boxes_c)} 개, 충돌 제외 쌍 {len(filtered)} 개 / 전체 {len(keys) * (len(keys) - 1) // 2}")

# ---------------------------------------------------------------------------
# 7. 검사: Articulation Root 개수, 관절 구성, 충돌체 중첩(AABB), 질량/무게중심
# ---------------------------------------------------------------------------
roots = [str(p.GetPath()) for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
report["articulation_roots"] = roots
if roots != [BASE]:
    warn(f"Articulation Root 가 하나가 아님: {roots}")
art_api = stage.GetPrimAtPath(BASE).GetAttribute("physxArticulation:enabledSelfCollisions")
report["self_collisions"] = art_api.Get() if art_api else None

joints = {}
for p in Usd.PrimRange(root):
    if p.IsA(UsdPhysics.Joint) and p.IsActive():
        j = UsdPhysics.Joint(p)
        joints[p.GetName()] = {"type": p.GetTypeName(), "body0": [str(t) for t in j.GetBody0Rel().GetTargets()],
                               "body1": [str(t) for t in j.GetBody1Rel().GetTargets()]}
report["active_joints"] = len(joints)
world_joints = [n for n, j in joints.items() if not j["body0"] or not j["body1"]]
if world_joints:
    warn(f"World 에 연결된 관절이 남아 있음: {world_joints}")
mimic = [n for n in joints if stage.GetPrimAtPath(f"{ARM_ROOT}/joints/{n}").IsValid()
         and any(s.startswith("PhysxMimicJointAPI") for s in stage.GetPrimAtPath(f"{ARM_ROOT}/joints/{n}").GetAppliedSchemas())]
report["mimic_joints"] = mimic
drv = {}
# 관절 prim 위치는 팔 USD 마다 다름 (M0609: <팔>/joints/<이름>, M1013: <링크>/<이름>) → 이름으로 찾기
_arm_joint_prims = {q.GetName(): q for q in Usd.PrimRange(stage.GetPrimAtPath(ARM_ROOT)) if q.IsA(UsdPhysics.Joint)}
for n, deg in zip(C.ARM.arm_joints, C.ARM_HOME_DEG):
    p = _arm_joint_prims.get(n)
    if p is not None:
        UsdPhysics.DriveAPI.Apply(p, "angular").CreateTargetPositionAttr(float(deg))
        p.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(float(deg))
for n in C.ARM.arm_joints + C.ARM.gripper_joints:
    p = _arm_joint_prims.get(n)
    if p is None:
        warn(f"팔 관절 {n} 을 찾지 못함")
        continue
    drv[n] = {k: p.GetAttribute(a).Get() for k, a in (("lower_deg", "physics:lowerLimit"), ("upper_deg", "physics:upperLimit"),
                                                     ("stiffness", "drive:angular:physics:stiffness"),
                                                     ("damping", "drive:angular:physics:damping"),
                                                     ("max_force", "drive:angular:physics:maxForce"))}
report["arm_drives_kept"] = drv

# 충돌체 AABB 중첩 (정지 자세 = USD 초기 자세)
arm_base_col_path = f"{arm_base}/base_cylinder_collider" if stage.GetPrimAtPath(f"{arm_base}/base_cylinder_collider").IsValid() else f"{arm_base}/collisions"
coll_groups = {
    "base_collision": f"{BASE}/collisions",
    "stand": f"{MOUNT}/geometry",
    "arm_base_link": arm_base_col_path,
    "arm_link_1": f"{ARM_ROOT}/link_1/collisions",
}
boxes = {k: world_aabb(stage, v) for k, v in coll_groups.items() if stage.GetPrimAtPath(v).IsValid()}
for pillar in range(len(pillar_xy)):
    boxes[f"pillar_{pillar}"] = world_aabb(stage, f"{geo}/pillar_{pillar}")
boxes["lidar_housing"] = world_aabb(stage, str(housing.GetPath()), ("default",))
overlaps = {}
pairs = [("base_collision", "stand"), ("stand", "arm_base_link"), ("lidar_housing", "base_collision")] + \
        [("lidar_housing", f"pillar_{i}") for i in range(len(pillar_xy))] + [("lidar_housing", "stand")]
for a, b in pairs:
    if a in boxes and b in boxes:
        hit, d = aabb_overlap(boxes[a], boxes[b])
        overlaps[f"{a}~{b}"] = {"overlap": hit, "intersection_extent": np.round(d, 4).tolist()}
report["aabb_overlaps"] = overlaps
report["aabb"] = {k: [np.round(v[0], 4).tolist(), np.round(v[1], 4).tolist()] for k, v in boxes.items()}
arm_base_world = UsdGeom.Xformable(stage.GetPrimAtPath(arm_base)).ComputeLocalToWorldTransform(0).ExtractTranslation()
report["arm_base_link_world"] = list(np.round(arm_base_world, 4))
if abs(arm_base_world[2] - (S.top_z + C.ARM.mount_z_offset)) > 1e-4:
    warn(f"팔 base_link 높이 {arm_base_world[2]:.4f} != 상판 {S.top_z:.4f} + 오프셋 {C.ARM.mount_z_offset} (원본 팔 base_link 오프셋 확인)")

# 전체 질량/무게중심 (각 강체 MassAPI 값 사용, 정지 자세)
tot_m, tot_c, rows = 0.0, np.zeros(3), []
for p in Usd.PrimRange(root):
    if p.HasAPI(UsdPhysics.RigidBodyAPI):
        ma = UsdPhysics.MassAPI(p)
        m = ma.GetMassAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None
        c = ma.GetCenterOfMassAttr().Get() if p.HasAPI(UsdPhysics.MassAPI) else None
        if not m:
            warn(f"질량 미지정 강체: {p.GetPath()}")
            continue
        T = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)
        cw = np.array(T.Transform(Gf.Vec3d(*(c if c is not None and c[0] > -1e30 else (0, 0, 0)))))
        tot_m += m
        tot_c += m * cw
        rows.append((str(p.GetPath()).replace(ROOT, ""), round(m, 3)))
tot_c /= tot_m
report["total_mass_kg"] = round(tot_m, 2)
report["total_com_xyz"] = np.round(tot_c, 4).tolist()
xs = [v[0] for v in C.WHEEL_POSITIONS.values()]
ys = [v[1] for v in C.WHEEL_POSITIONS.values()]
margin = min(tot_c[0] - min(xs), max(xs) - tot_c[0], tot_c[1] - min(ys), max(ys) - tot_c[1])
report["com_support_margin_m"] = round(float(margin), 4)
report["static_tip_accel_lateral_mps2"] = round(9.81 * (max(ys) - abs(tot_c[1])) / tot_c[2], 2)
report["static_tip_accel_long_mps2"] = round(9.81 * min(tot_c[0] - min(xs), max(xs) - tot_c[0]) / tot_c[2], 2)
report["bodies"] = rows

# ---------------------------------------------------------------------------
# 8. 저장 + 정리 (Kit 이 넣은 /Render 등 로봇과 무관한 prim 제거)
# ---------------------------------------------------------------------------
stage.GetRootLayer().customLayerData = {
    "echo_trash": {"generator": "build_robot.py", "base": C.BASE_USD_REL, "arm": C.ARM.usd_rel},
}
ctx.save_stage()
simulation_app.update()
layer = Sdf.Layer.FindOrOpen(str(OUT))
layer.Reload()
for spec in list(layer.rootPrims):
    if spec.name != C.ROBOT_ROOT_NAME:
        layer.RemoveRootPrim(spec) if hasattr(layer, "RemoveRootPrim") else None
        if layer.GetPrimAtPath(spec.path):
            edit = Sdf.BatchNamespaceEdit()
            edit.Add(spec.path, Sdf.Path.emptyPath)
            layer.Apply(edit)
layer.defaultPrim = C.ROBOT_ROOT_NAME
# .usd 확장자지만 ASCII(usda) 로 저장 → git diff 로 변경 내용을 사람이 읽을 수 있게
# (.usd 파일 포맷은 내용 헤더를 보고 crate/ascii 를 자동 판별하므로 ASCII 텍스트를 그대로 써도 된다)
text = layer.ExportToString()
OUT.write_text(text, encoding="utf-8")
Sdf.Layer.FindOrOpen(str(OUT)).Reload()

abs_paths = [a for a in Sdf.Layer.FindOrOpen(str(OUT)).GetCompositionAssetDependencies() if a.startswith("/")]
report["absolute_asset_paths_in_root_layer"] = abs_paths
rep_path = OUT.parent / ("build_report.json" if C.ARM_VARIANT == "m1013a" else f"build_report_{C.ARM_VARIANT}.json")
rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k not in ("bodies", "aabb", "arm_drives_kept")}, indent=2,
                 ensure_ascii=False, default=str))
print(f"[OK] saved {OUT}\n[OK] report {rep_path}")
simulation_app.close()
