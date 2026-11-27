"""
Echo Trash — Robotiq 2F-140 수평 파지 + 접촉 압력(힘) 기반 리프트 & Collider 비교 테스트

실행 방법:
  VS Code (Isaac Sim 익스텐션)에서 이 파일을 열고 그대로 실행(Run)하세요.
  상단의 COLLIDER_MODE만 바꿔가며 3종 Collider 결과를 비교할 수 있습니다.
"""

import asyncio
import math
import os
from pathlib import Path

import omni.kit.app
import omni.timeline
import omni.usd
from isaacsim.sensors.physics import ContactSensor
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

# ==============================================================================
# 테스트 설정 파라미터 (여기만 바꿔가며 테스트)
# ==============================================================================
COLLIDER_MODE = "convexDecomposition"  # "convexDecomposition" | "sdf" | "convexHull"

BAG_MASS_KG = 0.8
BAG_SCALE = 0.00445
BAG_POS = (0.50, 0.0, 0.002)

# 수평 파지 높이 (Robotiq 손목 중심 Z, 봉투 상단~목 부근)
GRASP_Z = 0.19
APPROACH_START_X = 0.22
APPROACH_TARGET_X = 0.34   # 손가락 끝이 봉투 목 좌우에 걸치는 X 위치
LIFT_Z = 0.45

# 압력(접촉력) 기준 파지 파라미터
TARGET_CONTACT_FORCE_N = 8.0   # 좌·우 패드 각각 이 힘(N) 이상이면 적정 압력으로 판단
HOLD_FRAMES_AT_FORCE = 8       # 목표 압력이 연속 N프레임 유지되면 리프트 시작
CLOSE_STEP_DEG = 0.8           # 한 스텝당 그리퍼 닫힘 각도 증가량(deg)
MAX_GRIP_DEG = 42.0


def _find_repo_root() -> Path:
    """VS Code 원격 실행(__file__ 미정의) 환경에서도 레포 루트를 찾습니다."""
    candidates = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[1])
    candidates.extend([
        Path(os.path.expanduser("~/echo_trash")),
        Path(os.path.expanduser("~/workspace/echo_trash")),
    ])
    for c in candidates:
        if (c / "assets" / "props" / "trashbag_2k.gltf" / "trashbag_2k.usd").exists():
            return c
    raise FileNotFoundError(
        "trashbag_2k.usd를 찾을 수 없습니다. Isaac Sim PC의 echo_trash 브랜치를 확인해 주세요."
    )


def _set_xform_op(prim, op_type, val):
    xf = UsdGeom.Xformable(prim)
    for op in xf.GetOrderedXformOps():
        if op.GetOpType() == op_type:
            op.Set(val)
            return
    if op_type == UsdGeom.XformOp.TypeTranslate:
        xf.AddTranslateOp().Set(val)
    elif op_type == UsdGeom.XformOp.TypeOrient:
        xf.AddOrientOp().Set(val)
    elif op_type == UsdGeom.XformOp.TypeScale:
        xf.AddScaleOp().Set(val)


def build_scene():
    repo_root = _find_repo_root()
    bag_usd = str(repo_root / "assets" / "props" / "trashbag_2k.gltf" / "trashbag_2k.usd")

    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    # 1. 물리 씬 및 조명·바닥
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr().Set(9.81)
    PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateSolverTypeAttr().Set("TGS")

    UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr().Set(1000.0)
    light = UsdLux.DistantLight.Define(stage, "/World/DistantLight")
    light.CreateIntensityAttr().Set(2500.0)
    light.AddRotateXYZOp().Set(Gf.Vec3f(45.0, 20.0, 0.0))

    ground = UsdGeom.Mesh.Define(stage, "/World/GroundPlane")
    ground.CreatePointsAttr([(-4, -4, 0), (4, -4, 0), (4, 4, 0), (-4, 4, 0)])
    ground.CreateFaceVertexCountsAttr([4])
    ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    ground.CreateNormalsAttr([(0, 0, 1)] * 4)
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())

    # 2. 봉투 기본 물리 재질 (과도한 젤리 없이 적정 마찰)
    bag_mat = UsdShade.Material.Define(stage, "/World/BagPhysMat")
    pm = UsdPhysics.MaterialAPI.Apply(bag_mat.GetPrim())
    pm.CreateStaticFrictionAttr().Set(1.6)
    pm.CreateDynamicFrictionAttr().Set(1.3)
    pm.CreateRestitutionAttr().Set(0.0)

    # 3. 쓰레기봉투 스폰 + 선택된 COLLIDER_MODE 적용
    bag_xf = UsdGeom.Xform.Define(stage, "/World/Bag")
    bag_xf.GetPrim().GetReferences().AddReference(bag_usd)
    _set_xform_op(bag_xf.GetPrim(), UsdGeom.XformOp.TypeTranslate, Gf.Vec3d(BAG_POS[0], BAG_POS[1], 0.0))
    _set_xform_op(bag_xf.GetPrim(), UsdGeom.XformOp.TypeOrient, Gf.Quatf(0.70710678, 0.70710678, 0.0, 0.0))
    _set_xform_op(bag_xf.GetPrim(), UsdGeom.XformOp.TypeScale, Gf.Vec3f(BAG_SCALE, BAG_SCALE, BAG_SCALE))

    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    b = bbox_cache.ComputeWorldBound(bag_xf.GetPrim()).ComputeAlignedBox()
    dz = BAG_POS[2] - b.GetMin()[2]
    _set_xform_op(bag_xf.GetPrim(), UsdGeom.XformOp.TypeTranslate, Gf.Vec3d(BAG_POS[0], BAG_POS[1], dz))

    UsdPhysics.RigidBodyAPI.Apply(bag_xf.GetPrim())
    px_bag = PhysxSchema.PhysxRigidBodyAPI.Apply(bag_xf.GetPrim())
    px_bag.CreateSolverPositionIterationCountAttr().Set(16)
    px_bag.CreateSolverVelocityIterationCountAttr().Set(4)
    UsdPhysics.MassAPI.Apply(bag_xf.GetPrim()).CreateMassAttr().Set(BAG_MASS_KG)

    for p in Usd.PrimRange(bag_xf.GetPrim()):
        if p.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(p)
            mc = UsdPhysics.MeshCollisionAPI.Apply(p)
            mc.CreateApproximationAttr().Set(COLLIDER_MODE)
            if COLLIDER_MODE == "convexDecomposition":
                cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(p)
                cd.CreateHullVertexLimitAttr().Set(64)
                cd.CreateMaxConvexHullsAttr().Set(32)
            elif COLLIDER_MODE == "sdf":
                sdf = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(p)
                sdf.CreateSdfResolutionAttr().Set(128)
            UsdShade.MaterialBindingAPI.Apply(p).Bind(
                bag_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
            )

    # 4. 수평 캐리어(X, Z 직동 관절) + Robotiq 2F-140 구성
    carrier_root = UsdGeom.Xform.Define(stage, "/World/GripperRig")
    UsdPhysics.ArticulationRootAPI.Apply(carrier_root.GetPrim())
    px_art = PhysxSchema.PhysxArticulationAPI.Apply(carrier_root.GetPrim())
    px_art.CreateEnabledSelfCollisionsAttr().Set(False)
    px_art.CreateSolverPositionIterationCountAttr().Set(16)
    px_art.CreateSolverVelocityIterationCountAttr().Set(4)

    # 고정 베이스 -> X 캐리지 -> Z 캐리지 -> Robotiq 2F-140 (수평 +X 방향)
    world_anchor = UsdGeom.Xform.Define(stage, "/World/GripperRig/Anchor")
    anchor_joint = UsdPhysics.FixedJoint.Define(stage, "/World/GripperRig/AnchorFixed")
    anchor_joint.CreateBody1Rel().SetTargets([world_anchor.GetPath()])

    x_stage = UsdGeom.Xform.Define(stage, "/World/GripperRig/XStage")
    UsdPhysics.RigidBodyAPI.Apply(x_stage.GetPrim())
    UsdPhysics.MassAPI.Apply(x_stage.GetPrim()).CreateMassAttr().Set(2.0)

    x_joint = UsdPhysics.PrismaticJoint.Define(stage, "/World/GripperRig/DriveX")
    x_joint.CreateAxisAttr().Set("X")
    x_joint.CreateBody0Rel().SetTargets([world_anchor.GetPath()])
    x_joint.CreateBody1Rel().SetTargets([x_stage.GetPath()])
    x_drv = UsdPhysics.DriveAPI.Apply(x_joint.GetPrim(), "linear")
    x_drv.CreateTypeAttr().Set("force")
    x_drv.CreateStiffnessAttr().Set(5000.0)
    x_drv.CreateDampingAttr().Set(500.0)
    x_drv.CreateTargetPositionAttr().Set(APPROACH_START_X)

    z_stage = UsdGeom.Xform.Define(stage, "/World/GripperRig/ZStage")
    UsdPhysics.RigidBodyAPI.Apply(z_stage.GetPrim())
    UsdPhysics.MassAPI.Apply(z_stage.GetPrim()).CreateMassAttr().Set(2.0)

    z_joint = UsdPhysics.PrismaticJoint.Define(stage, "/World/GripperRig/DriveZ")
    z_joint.CreateAxisAttr().Set("Z")
    z_joint.CreateBody0Rel().SetTargets([x_stage.GetPath()])
    z_joint.CreateBody1Rel().SetTargets([z_stage.GetPath()])
    z_drv = UsdPhysics.DriveAPI.Apply(z_joint.GetPrim(), "linear")
    z_drv.CreateTypeAttr().Set("force")
    z_drv.CreateStiffnessAttr().Set(5000.0)
    z_drv.CreateDampingAttr().Set(500.0)
    z_drv.CreateTargetPositionAttr().Set(GRASP_Z)

    grp_url = get_assets_root_path() + "/Isaac/Robots/Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd"
    grp_prim = stage.DefinePrim("/World/GripperRig/Robotiq_2F_140", "Xform")
    grp_prim.GetReferences().AddReference(grp_url)
    if grp_prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        grp_prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    grp_xf = UsdGeom.Xformable(grp_prim)
    grp_xf.ClearXformOpOrder()
    grp_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.0))

    # Robotiq 기본 +X 방향을 그대로 ZStage에 고정 (수평 접근)
    base_link = stage.GetPrimAtPath("/World/GripperRig/Robotiq_2F_140/robotiq_base_link")
    mount_joint = UsdPhysics.FixedJoint.Define(stage, "/World/GripperRig/MountFixed")
    mount_joint.CreateBody0Rel().SetTargets([z_stage.GetPath()])
    mount_joint.CreateBody1Rel().SetTargets([base_link.GetPath()])

    fj_prim = stage.GetPrimAtPath("/World/GripperRig/Robotiq_2F_140/finger_joint")
    fj_drv = UsdPhysics.DriveAPI.Get(fj_prim, "angular")
    fj_drv.CreateStiffnessAttr().Set(15.0)
    fj_drv.CreateDampingAttr().Set(1.5)
    fj_drv.CreateMaxForceAttr().Set(35.0)
    fj_drv.CreateTargetPositionAttr().Set(0.0)

    # 5. 좌/우 손가락 끝 접촉(압력) 센서 부착
    PhysxSchema.PhysxContactReportAPI.Apply(
        stage.GetPrimAtPath("/World/GripperRig/Robotiq_2F_140/left_inner_finger/Fingertip_01")
    )
    PhysxSchema.PhysxContactReportAPI.Apply(
        stage.GetPrimAtPath("/World/GripperRig/Robotiq_2F_140/right_inner_finger/Fingertip_01")
    )
    left_sensor = ContactSensor(
        prim_path="/World/GripperRig/Robotiq_2F_140/left_inner_finger/Fingertip_01/LeftContact",
        name="left_pad_contact",
        min_threshold=0.0,
        max_threshold=1000.0,
        radius=-1,
    )
    right_sensor = ContactSensor(
        prim_path="/World/GripperRig/Robotiq_2F_140/right_inner_finger/Fingertip_01/RightContact",
        name="right_pad_contact",
        min_threshold=0.0,
        max_threshold=1000.0,
        radius=-1,
    )

    print(f"[SETUP_OK] COLLIDER_MODE={COLLIDER_MODE}")
    return stage, x_drv, z_drv, fj_drv, left_sensor, right_sensor, bag_xf.GetPrim()


async def run_pressure_grasp_test():
    stage, x_drv, z_drv, fj_drv, left_sensor, right_sensor, bag_prim = build_scene()
    app = omni.kit.app.get_app()
    tl = omni.timeline.get_timeline_interface()

    tl.stop()
    await app.next_update_async()
    left_sensor.initialize()
    right_sensor.initialize()
    tl.play()

    # Phase 1: 수평 접근 (+X)
    print("[PHASE 1] 수평 접근 중...")
    x_drv.GetTargetPositionAttr().Set(APPROACH_TARGET_X)
    for _ in range(90):
        await app.next_update_async()

    # Phase 2: 목표 접촉 압력(TARGET_CONTACT_FORCE_N)에 도달할 때까지 점진적 닫힘
    print(f"[PHASE 2] 접촉 압력 감지 파지 시작 (목표 >= {TARGET_CONTACT_FORCE_N} N)...")
    grip_deg = 0.0
    stable_count = 0
    for step in range(180):
        lf = float(left_sensor.get_current_frame().get("force", 0.0))
        rf = float(right_sensor.get_current_frame().get("force", 0.0))

        if lf >= TARGET_CONTACT_FORCE_N and rf >= TARGET_CONTACT_FORCE_N:
            stable_count += 1
            if stable_count >= HOLD_FRAMES_AT_FORCE:
                print(
                    f"[GRASP_TRIGGERED] step={step}, grip_deg={grip_deg:.1f}, "
                    f"L_force={lf:.2f}N, R_force={rf:.2f}N"
                )
                break
        else:
            stable_count = 0
            grip_deg = min(MAX_GRIP_DEG, grip_deg + CLOSE_STEP_DEG)
            fj_drv.GetTargetPositionAttr().Set(grip_deg)

        await app.next_update_async()

    # Phase 3: 리프트 (+Z) 및 유지
    print(f"[PHASE 3] 리프트 시작 (Z -> {LIFT_Z}m)...")
    z_drv.GetTargetPositionAttr().Set(LIFT_Z)
    for _ in range(120):
        await app.next_update_async()

    bag_pos = UsdGeom.Xformable(bag_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    print(f"[RESULT] COLLIDER={COLLIDER_MODE}, lifted_bag_z={bag_pos[2]:.3f}m")
    tl.pause()


asyncio.ensure_future(run_pressure_grasp_test())
