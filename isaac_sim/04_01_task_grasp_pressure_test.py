"""[3단계 테스크 A: 쓰레기 물리 확인 & Robotiq 2F-140 수평 접촉 압력 파지 테스트]

이미 세팅된 Stage(/World/TrashBags/<TARGET_BAG_NAME>)의 쓰레기 봉투를 대상으로:
1. 타겟 봉투의 현재 월드 좌표를 읽어 옆면(X축 방향)에 Robotiq 2F-140 수평 테스트 리그(/World/GripperRig)를 배치합니다.
2. 수평 접근 -> 양쪽 핑거팁 ContactSensor 압력(>= TARGET_CONTACT_FORCE_N)이 안정적으로 잡힐 때까지 닫기
   -> 들어올리기(LIFT_Z) 순서로 물리/파지 반응을 검증합니다.
"""

import asyncio
import traceback
from typing import Optional, Tuple

import omni.kit.app
import omni.timeline
import omni.usd
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.sensors.physics import ContactSensor
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

# ============================================================
# 상단 설정 상수
# ============================================================
TARGET_BAG_PATH = "/World/TrashBags/TrashBag_01"
RIG_ROOT_PATH = "/World/GripperRig"

# 타겟 봉투 중심 기준 상대 오프셋
APPROACH_START_OFFSET_X = -0.34   # 봉투 중심 X보다 34cm 뒤에서 시작
APPROACH_TARGET_OFFSET_X = -0.22  # Robotiq 2F-140 핑거팁이 봉투 중심(x=0)에 오도록 -22cm
GRASP_HEIGHT_Z = 0.14             # 바닥 기준 봉투 허리 높이 (m)
LIFT_HEIGHT_Z = 0.45              # 들어올릴 목표 높이 (m)

# 접촉 압력 감지 기반 파지 파라미터
TARGET_CONTACT_FORCE_N = 8.0      # 양쪽 핑거팁 목표 접촉 압력 (N)
HOLD_FRAMES_AT_FORCE = 8          # 목표 힘 이상 연속 유지 프레임 수
CLOSE_STEP_DEG = 0.8              # 스텝당 그리퍼 닫힘 증분 (deg)
MAX_GRIP_DEG = 42.0               # 최대 닫힘 각도 제한 (deg)
GRIP_JOINT_MAX_FORCE = 40.0       # finger_joint 최대 토크/힘 제한
APPROACH_FRAMES = 90
LIFT_FRAMES = 120


def _get_prim_world_pos(stage: Usd.Stage, prim_path: str) -> Optional[Gf.Vec3d]:
    """대상 프림의 현재 월드 좌표를 반환합니다."""
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return None
    xformable = UsdGeom.Xformable(prim)
    mat = xformable.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return mat.ExtractTranslation()


def _create_prismatic_drive(
    stage: Usd.Stage,
    joint_path: str,
    body0_path: str,
    body1_path: str,
    axis: str,
    lower: float,
    upper: float,
    init_target: float,
) -> UsdPhysics.DriveAPI:
    """그리퍼 테스트 리그의 수평/수직 이동용 Prismatic Joint를 생성합니다."""
    joint = UsdPhysics.PrismaticJoint.Define(stage, joint_path)
    joint.CreateAxisAttr(axis)
    joint.CreateLowerLimitAttr(lower)
    joint.CreateUpperLimitAttr(upper)
    joint.CreateBody0Rel().SetTargets([Sdf.Path(body0_path)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(body1_path)])
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(5e4)
    drive.CreateDampingAttr(2e3)
    drive.CreateMaxForceAttr(1500.0)
    drive.CreateTargetPositionAttr(init_target)
    return drive


def setup_gripper_rig(stage: Usd.Stage, bag_pos: Gf.Vec3d) -> Tuple[UsdPhysics.DriveAPI, UsdPhysics.DriveAPI, UsdPhysics.DriveAPI, ContactSensor, ContactSensor]:
    """타겟 봉투 옆에 Robotiq 2F-140 수평 파지 리그와 ContactSensor를 구성합니다."""
    if stage.GetPrimAtPath(RIG_ROOT_PATH).IsValid():
        stage.RemovePrim(Sdf.Path(RIG_ROOT_PATH))

    start_x = float(bag_pos[0]) + APPROACH_START_OFFSET_X
    start_y = float(bag_pos[1])

    # 리그 전체를 시작 월드 좌표(start_x, start_y, GRASP_HEIGHT_Z)에 배치해 조인트 초기 오차 0 유지
    rig_xf = UsdGeom.Xform.Define(stage, RIG_ROOT_PATH)
    UsdGeom.XformCommonAPI(rig_xf.GetPrim()).SetTranslate(Gf.Vec3d(start_x, start_y, GRASP_HEIGHT_Z))
    # 캐리지와 그리퍼가 하나의 단일 Articulation으로 풀리도록 루트에 ArticulationRoot 적용
    UsdPhysics.ArticulationRootAPI.Apply(rig_xf.GetPrim())

    # 1) 월드 고정 앵커 + X/Z 상대 이동용 경량 캐리지
    anchor_path = f"{RIG_ROOT_PATH}/Anchor"
    anchor_prim = UsdGeom.Xform.Define(stage, anchor_path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(anchor_prim)
    UsdPhysics.MassAPI.Apply(anchor_prim).CreateMassAttr(10.0)
    UsdPhysics.MassAPI(anchor_prim).CreateDiagonalInertiaAttr(Gf.Vec3f(0.5, 0.5, 0.5))

    anchor_joint = UsdPhysics.FixedJoint.Define(stage, f"{RIG_ROOT_PATH}/AnchorFixed")
    anchor_joint.CreateBody1Rel().SetTargets([Sdf.Path(anchor_path)])

    carriage_x_path = f"{RIG_ROOT_PATH}/CarriageX"
    cx_prim = UsdGeom.Xform.Define(stage, carriage_x_path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(cx_prim)
    cx_mass = UsdPhysics.MassAPI.Apply(cx_prim)
    cx_mass.CreateMassAttr(5.0)
    cx_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1, 0.1, 0.1))

    carriage_z_path = f"{RIG_ROOT_PATH}/CarriageZ"
    cz_prim = UsdGeom.Xform.Define(stage, carriage_z_path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(cz_prim)
    cz_mass = UsdPhysics.MassAPI.Apply(cz_prim)
    cz_mass.CreateMassAttr(5.0)
    cz_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.1, 0.1, 0.1))

    drive_x = _create_prismatic_drive(
        stage,
        f"{RIG_ROOT_PATH}/DriveX",
        anchor_path,
        carriage_x_path,
        "X",
        -0.5,
        0.8,
        0.0,
    )
    drive_z = _create_prismatic_drive(
        stage,
        f"{RIG_ROOT_PATH}/DriveZ",
        carriage_x_path,
        carriage_z_path,
        "Z",
        -0.15,
        0.8,
        0.0,
    )

    # 2) Robotiq 2F-140 로드 (수평 +X 방향을 향하도록 Y축 +90도 회전)
    assets_root = get_assets_root_path()
    if not assets_root:
        raise RuntimeError("Isaac Sim ASSETS_ROOT를 찾을 수 없습니다.")
    robotiq_usd = f"{assets_root}/Isaac/Robots/Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd"

    gripper_path = f"{RIG_ROOT_PATH}/Robotiq2F140"
    add_reference_to_stage(usd_path=robotiq_usd, prim_path=gripper_path)
    g_prim = stage.GetPrimAtPath(gripper_path)
    if g_prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        g_prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    g_xf = UsdGeom.Xformable(g_prim)
    g_xf.ClearXformOpOrder()
    g_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))
    g_xf.AddRotateYOp().Set(90.0)

    mount_joint = UsdPhysics.FixedJoint.Define(stage, f"{RIG_ROOT_PATH}/MountFixed")
    mount_joint.CreateBody0Rel().SetTargets([Sdf.Path(carriage_z_path)])
    mount_joint.CreateBody1Rel().SetTargets([Sdf.Path(f"{gripper_path}/robotiq_base_link")])
    mount_joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    # Robotiq2F140이 Y축 +90도 회전되어 있으므로 CarriageZ 측 localRot0도 동일하게 맞춤
    mount_joint.CreateLocalRot0Attr().Set(Gf.Quatf(0.7071068, 0.0, 0.7071068, 0.0))

    finger_joint_prim = stage.GetPrimAtPath(f"{gripper_path}/finger_joint")
    if not finger_joint_prim.IsValid():
        finger_joint_prim = stage.GetPrimAtPath(f"{gripper_path}/robotiq_base_link/finger_joint")
    if not finger_joint_prim.IsValid():
        raise RuntimeError(f"finger_joint를 찾을 수 없습니다: {gripper_path}")

    finger_drive = UsdPhysics.DriveAPI.Get(finger_joint_prim, "angular")
    if not finger_drive:
        finger_drive = UsdPhysics.DriveAPI.Apply(finger_joint_prim, "angular")
    finger_drive.CreateMaxForceAttr(GRIP_JOINT_MAX_FORCE)
    finger_drive.CreateTargetPositionAttr(0.0)

    # 3) 양쪽 핑거팁 접촉 압력 센서 (Fingertip_01은 instance proxy이므로 부모 RigidBody에 부착, radius=-1로 전체 접촉 감지)
    left_sensor = ContactSensor(
        prim_path=f"{gripper_path}/left_inner_finger/LeftContact",
        name="left_fingertip_contact",
        min_threshold=0.0,
        max_threshold=1000.0,
        radius=-1,
    )
    right_sensor = ContactSensor(
        prim_path=f"{gripper_path}/right_inner_finger/RightContact",
        name="right_fingertip_contact",
        min_threshold=0.0,
        max_threshold=1000.0,
        radius=-1,
    )

    return drive_x, drive_z, finger_drive, left_sensor, right_sensor


async def run_pressure_grasp_task() -> None:
    """씬의 타겟 봉투를 찾아 수평 접촉 압력 파지 및 들어올리기를 수행합니다."""
    try:
        await _run_pressure_grasp_task_impl()
    except Exception:
        err = traceback.format_exc()
        print("[GraspTask][ERROR]", err)


async def _run_pressure_grasp_task_impl() -> None:
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        print("[GraspTask] 열린 Stage가 없습니다. 먼저 01_env_setup_base.py를 실행하세요.")
        return

    bag_pos = _get_prim_world_pos(stage, TARGET_BAG_PATH)
    if bag_pos is None:
        print(
            f"[GraspTask] 타겟 봉투 '{TARGET_BAG_PATH}'를 찾을 수 없습니다.\n"
            "먼저 02_01_place_trashbags.py를 실행해 봉투를 배치하세요."
        )
        return

    print(f"[GraspTask] 타겟 봉투 감지: {TARGET_BAG_PATH} at {tuple(round(v, 3) for v in bag_pos)}")

    app = omni.kit.app.get_app()
    tl = omni.timeline.get_timeline_interface()
    tl.stop()
    await app.next_update_async()

    drive_x, drive_z, finger_drive, left_sensor, right_sensor = setup_gripper_rig(stage, bag_pos)
    await app.next_update_async()
    tl.play()

    approach_dx = APPROACH_TARGET_OFFSET_X - APPROACH_START_OFFSET_X
    lift_dz = LIFT_HEIGHT_Z - GRASP_HEIGHT_Z

    # Play 직후 물리 뷰 안정화 및 ContactSensor 초기화
    for _ in range(5):
        await app.next_update_async()
    left_sensor.initialize()
    right_sensor.initialize()

    for _ in range(20):
        await app.next_update_async()

    # Phase 1: 수평 접근
    print(f"[GraspTask] Phase 1: 수평 접근 (dx: 0.000m -> {approach_dx:+.3f}m)")
    for i in range(APPROACH_FRAMES):
        alpha = (i + 1) / APPROACH_FRAMES
        drive_x.GetTargetPositionAttr().Set(approach_dx * alpha)
        await app.next_update_async()

    # Phase 2: 접촉 압력 감지 기반 파지
    print(f"[GraspTask] Phase 2: 접촉 압력({TARGET_CONTACT_FORCE_N}N) 도달 시까지 닫기")
    grip_deg = 0.0
    stable_frames = 0
    for step in range(180):
        lf = float(left_sensor.get_current_frame().get("force", 0.0))
        rf = float(right_sensor.get_current_frame().get("force", 0.0))

        if lf >= TARGET_CONTACT_FORCE_N and rf >= TARGET_CONTACT_FORCE_N:
            stable_frames += 1
            if step % 5 == 0 or stable_frames == HOLD_FRAMES_AT_FORCE:
                print(
                    f"  [압력 유지 {stable_frames}/{HOLD_FRAMES_AT_FORCE}] "
                    f"angle={grip_deg:.1f}deg, L={lf:.2f}N, R={rf:.2f}N"
                )
            if stable_frames >= HOLD_FRAMES_AT_FORCE:
                print(f"[GraspTask] 목표 압력 도달 -> 파지 확정 ({grip_deg:.1f}deg)")
                break
        else:
            stable_frames = 0
            if grip_deg < MAX_GRIP_DEG:
                grip_deg = min(MAX_GRIP_DEG, grip_deg + CLOSE_STEP_DEG)
                finger_drive.GetTargetPositionAttr().Set(grip_deg)

        await app.next_update_async()

    # Phase 3: 수직 들어올리기
    print(f"[GraspTask] Phase 3: 들어올리기 (dz: 0.000m -> {lift_dz:+.3f}m)")
    for i in range(LIFT_FRAMES):
        alpha = (i + 1) / LIFT_FRAMES
        drive_z.GetTargetPositionAttr().Set(lift_dz * alpha)
        await app.next_update_async()

    for _ in range(30):
        await app.next_update_async()

    final_pos = _get_prim_world_pos(stage, TARGET_BAG_PATH)
    final_z = float(final_pos[2]) if final_pos is not None else -1.0
    print(
        f"[GraspTask] 완료: grip={grip_deg:.1f}deg | "
        f"초기 Z={bag_pos[2]:.3f}m -> 최종 Z={final_z:.3f}m"
    )


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    asyncio.ensure_future(run_pressure_grasp_task())
