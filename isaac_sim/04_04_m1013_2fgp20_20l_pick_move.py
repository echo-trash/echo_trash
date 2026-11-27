"""[M1013 + Curved 2FGP20 20L(5kg) 봉투 파지 -> 10초 유지 -> 트레이 이동/투하 테스트]

구석 좌표(-20.0, -20.0, 0.0)에 독립 실험 구역을 구성해 기존 씬을 방해하지 않고:
  1. Doosan M1013 + 커스텀 Curved 2FGP20 조립 (AMR 상판 높이 0.30m 페데스탈)
  2. 20L / 5.0kg 묶인 봉투(full-trash-bag-tied.usd) 스폰
  3. 대칭 접촉 압력 파지(40N, 8프레임) -> 인양 -> 10초 유지(슬립 검증) -> 옆 트레이(+Y) 회전 투하
까지 전체 Pick-Hold-Move-Place 시퀀스를 검증합니다.

실행 방법 (VS Code Isaac Sim 익스텐션):
  본문 클릭 후 Run -> Stage에서 /World/M1013_20L_CornerLab 클릭 후 'F' 키
"""

import asyncio
import math
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import omni.kit.app
import omni.timeline
import omni.usd
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.sensors.physics import ContactSensor
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

# ============================================================
# 1. 상단 설정 상수
# ============================================================
# True면 로봇/그리퍼(Housing CAD 복구)/20L 봉투/트레이를 스폰만 하고 정지 (외형·연결 확인용)
# False면 6단계 파지 -> 10초 유지 -> 트레이 이동/투하 시퀀스까지 자동 실행
SPAWN_ONLY = True

# Stage에 기존 로봇/봉투가 있으면 그 옆(+2.2m)에 자동 배치하고, 없으면 아래 기본 좌표 사용
AUTO_PLACE_NEXT_TO_EXISTING = True
CORNER_ORIGIN = (-20.0, -20.0, 0.0)
LAB_ROOT = "/World/M1013_20L_CornerLab"

M1013_REL_USD = "assets/robots/comparison/m1013.usd"
GRIPPER_REL_USD = "assets/robots/grippers/2fgp20_custom/2fgp20_curved_gripper.usd"
GRIPPER_CAD_FALLBACK_REL_USD = "assets/robots/grippers/2fgp20_custom/2FGP20_original_cad.usd"
BAG_REL_USD = "assets/props/full_trash_bag_tied/full-trash-bag-tied.usd"

PEDESTAL_HEIGHT_M = 0.30          # AMR 상판 모사 높이
BAG_OFFSET_XY = (0.78, 0.0)       # 로봇 전방 0.78m
BAG_MASS_KG = 5.0
TRAY_OFFSET_XY = (0.0, 0.78)      # 로봇 좌측(+Y) 0.78m 가상 트레이
TRAY_WALL_HEIGHT_M = 0.40

# 파지 & 유지 파라미터 (twofgp20_controller.py 기준)
CLOSE_STEP_M = 0.001
CONTACT_FORCE_N = 40.0
STABLE_CONTACT_FRAMES = 8
MAX_CLOSE_FRAMES = 600
HOLD_DURATION_SEC = 10.0          # 공중 10초 유지 슬립 검증
SIM_HZ = 60.0

# M1013 관절 자세 프리셋 (deg: J1~J6) - 전방 0.78m 수평 접근용
POSE_HOME_DEG = [0.0, -15.0, 95.0, 0.0, 10.0, 0.0]
POSE_PRE_GRASP_DEG = [0.0, 22.0, 98.0, 0.0, -30.0, 0.0]
POSE_APPROACH_DEG = [0.0, 38.0, 82.0, 0.0, -30.0, 0.0]
POSE_LIFT_DEG = [0.0, -5.0, 92.0, 0.0, 3.0, 0.0]
POSE_TRAY_ABOVE_DEG = [90.0, -5.0, 92.0, 0.0, 3.0, 0.0]
POSE_TRAY_DROP_DEG = [90.0, 20.0, 85.0, 0.0, -15.0, 0.0]


# ============================================================
# 2. 경로 & USD 유틸
# ============================================================
def _find_repo_root() -> Path:
    candidates: List[Path] = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[1])
    home = Path.home()
    candidates.extend([home / "echo_trash", home / "workspace" / "echo_trash"])
    for root in candidates:
        if (root / M1013_REL_USD).is_file() and (root / GRIPPER_REL_USD).is_file():
            return root
    raise FileNotFoundError(
        f"M1013/2FGP20 에셋을 찾을 수 없습니다. MSI PC에서 git pull/체크아웃 상태를 확인하세요: {[str(c) for c in candidates]}"
    )


def _world_pos(stage: Usd.Stage, prim_path: str) -> Gf.Vec3d:
    prim = stage.GetPrimAtPath(prim_path)
    mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return mat.ExtractTranslation()


def _ensure_basic_env(stage: Usd.Stage) -> None:
    if not stage.GetPrimAtPath("/World/physicsScene").IsValid():
        scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr().Set(9.81)
        PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateSolverTypeAttr().Set("TGS")

    if not stage.GetPrimAtPath("/World/EvenDomeLight").IsValid():
        UsdLux.DomeLight.Define(stage, "/World/EvenDomeLight").CreateIntensityAttr().Set(650.0)

    if not stage.GetPrimAtPath("/World/GroundPlane").IsValid() and not stage.GetPrimAtPath("/World/defaultGroundPlane").IsValid():
        ground = UsdGeom.Mesh.Define(stage, "/World/GroundPlane")
        ground.CreatePointsAttr([(-35, -35, 0), (35, -35, 0), (35, 35, 0), (-35, 35, 0)])
        ground.CreateFaceVertexCountsAttr([4])
        ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        ground.CreateNormalsAttr([(0, 0, 1)] * 4)
        UsdPhysics.CollisionAPI.Apply(ground.GetPrim())


def _create_static_box(
    stage: Usd.Stage, prim_path: str, pos: Tuple[float, float, float],
    size: Tuple[float, float, float], color: Tuple[float, float, float],
) -> None:
    cube = UsdGeom.Cube.Define(stage, prim_path)
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    xf = UsdGeom.Xformable(cube.GetPrim())
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xf.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)


def _repair_2fgp20_cad_references(stage: Usd.Stage, tool_prim: Usd.Prim, repo_root: Path) -> int:
    """2fgp20_curved_gripper.usd 내부의 깨진 /tmp/ 절대 경로 참조를 로컬 2FGP20_original_cad.usd로 복구합니다."""
    cad_usd = str(repo_root / GRIPPER_CAD_FALLBACK_REL_USD)
    repaired = 0
    for p in Usd.PrimRange(tool_prim):
        refs = p.GetPrimIndex().rootNode.layerStack if hasattr(p, "GetPrimIndex") else None
        _ = refs
        # Housing/CAD 또는 이름에 CAD가 포함된 프림이 비어있거나 /tmp 참조를 가질 때 복구
        spec_stack = p.GetPrimStack()
        has_tmp_ref = False
        for spec in spec_stack:
            if spec.hasReferences:
                for item in spec.referenceList.GetAddedOrExplicitItems():
                    if "/tmp/" in item.assetPath:
                        has_tmp_ref = True
                        break
        if has_tmp_ref or (p.GetName() == "CAD" and p.GetParent().GetName() == "Housing" and not p.GetChildren()):
            p.GetReferences().ClearReferences()
            p.GetReferences().AddReference(cad_usd)
            repaired += 1
    if repaired:
        print(f"[M1013_Lab] 2FGP20 본체 CAD 깨진 /tmp/ 참조 {repaired}건 복구 완료 -> {cad_usd}")
    return repaired


def _detect_spawn_origin(stage: Usd.Stage) -> Tuple[float, float, float]:
    """Stage에 이미 띄워진 로봇/쓰레기 옆(+2.2m) 좌표를 자동 탐색합니다."""
    if not AUTO_PLACE_NEXT_TO_EXISTING:
        return CORNER_ORIGIN
    for cand_path in (
        "/World/ArmComparison",
        "/World/M1013",
        "/World/CurvedGripper_TestBags",
        "/World/CustomGripperShowcase",
        "/World/TrashBags",
    ):
        prim = stage.GetPrimAtPath(cand_path)
        if prim.IsValid():
            bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(prim).ComputeAlignedBox()
            if not bbox.IsEmpty():
                mx = bbox.GetMax()
                mn = bbox.GetMin()
                return (float(mx[0]) + 1.8, float((mn[1] + mx[1]) * 0.5), 0.0)
    return CORNER_ORIGIN


def _build_corner_lab(stage: Usd.Stage, repo_root: Path) -> Tuple[str, str, str]:
    """기존 로봇/쓰레기 옆(또는 구석)에 페데스탈 + M1013 + 복구된 2FGP20 + 20L 봉투 + 가상 트레이를 생성합니다."""
    if stage.GetPrimAtPath(LAB_ROOT).IsValid():
        stage.RemovePrim(Sdf.Path(LAB_ROOT))

    ox, oy, oz = _detect_spawn_origin(stage)
    print(f"[M1013_Lab] 스폰 원점: ({ox:.2f}, {oy:.2f}, {oz:.2f})")
    UsdGeom.Xform.Define(stage, LAB_ROOT)

    # 1) AMR 상판 모사 페데스탈
    _create_static_box(
        stage, f"{LAB_ROOT}/Pedestal",
        (ox, oy, oz + PEDESTAL_HEIGHT_M * 0.5),
        (0.45, 0.45, PEDESTAL_HEIGHT_M),
        (0.25, 0.28, 0.32),
    )

    # 2) 가상 적재 트레이 (오픈형 4면 벽, 테두리 0.40m)
    tx, ty = ox + TRAY_OFFSET_XY[0], oy + TRAY_OFFSET_XY[1]
    tray_root = f"{LAB_ROOT}/TrayDropZone"
    UsdGeom.Xform.Define(stage, tray_root)
    _create_static_box(stage, f"{tray_root}/Floor", (tx, ty, oz + 0.04), (0.56, 0.56, 0.08), (0.30, 0.35, 0.40))
    wh = TRAY_WALL_HEIGHT_M
    _create_static_box(stage, f"{tray_root}/Wall_N", (tx, ty + 0.27, oz + wh * 0.5), (0.56, 0.02, wh), (0.35, 0.45, 0.55))
    _create_static_box(stage, f"{tray_root}/Wall_S", (tx, ty - 0.27, oz + wh * 0.5), (0.56, 0.02, wh), (0.35, 0.45, 0.55))
    _create_static_box(stage, f"{tray_root}/Wall_E", (tx + 0.27, ty, oz + wh * 0.5), (0.02, 0.52, wh), (0.35, 0.45, 0.55))
    _create_static_box(stage, f"{tray_root}/Wall_W", (tx - 0.27, ty, oz + wh * 0.5), (0.02, 0.52, wh), (0.35, 0.45, 0.55))

    # 3) M1013 로드 + 바닥 고정
    arm_path = f"{LAB_ROOT}/M1013"
    add_reference_to_stage(usd_path=str(repo_root / M1013_REL_USD), prim_path=arm_path)
    arm_prim = stage.GetPrimAtPath(arm_path)
    xf_arm = UsdGeom.Xformable(arm_prim)
    xf_arm.ClearXformOpOrder()
    xf_arm.AddTranslateOp().Set(Gf.Vec3d(ox, oy, oz + PEDESTAL_HEIGHT_M))
    UsdPhysics.ArticulationRootAPI.Apply(arm_prim)
    px_art = PhysxSchema.PhysxArticulationAPI.Apply(arm_prim)
    px_art.CreateEnabledSelfCollisionsAttr().Set(False)
    px_art.CreateSolverPositionIterationCountAttr().Set(32)
    px_art.CreateSolverVelocityIterationCountAttr().Set(4)

    # 베이스 링크 월드 고정 조인트
    base_link = None
    for cand in ("base_link", "base"):
        p = stage.GetPrimAtPath(f"{arm_path}/{cand}")
        if p.IsValid():
            base_link = p
            break
    if base_link is None:
        for p in Usd.PrimRange(arm_prim):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                base_link = p
                break
    if base_link is None:
        raise RuntimeError(f"M1013 베이스 RigidBody를 찾을 수 없습니다: {arm_path}")

    fixed_base = UsdPhysics.FixedJoint.Define(stage, f"{LAB_ROOT}/ArmBaseFixed")
    fixed_base.CreateBody1Rel().SetTargets([base_link.GetPath()])

    # 4) Curved 2FGP20 로드 및 M1013 끝단(tool0 / link_6)에 장착
    flange_prim = None
    for cand in ("tool0", "link_6", "link6"):
        for p in Usd.PrimRange(arm_prim):
            if p.GetName() == cand:
                flange_prim = p
                break
        if flange_prim is not None:
            break
    if flange_prim is None:
        raise RuntimeError(f"M1013 플랜지 링크(tool0/link_6)를 찾을 수 없습니다: {arm_path}")

    tool_path = f"{arm_path}/Tool_2FGP20"
    add_reference_to_stage(usd_path=str(repo_root / GRIPPER_REL_USD), prim_path=tool_path)
    tool_prim = stage.GetPrimAtPath(tool_path)
    _repair_2fgp20_cad_references(stage, tool_prim, repo_root)
    if tool_prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        tool_prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)

    # 그리퍼를 플랜지 위치에 정렬 + FixedJoint 결합
    flange_mat = UsdGeom.Xformable(flange_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    xf_tool = UsdGeom.Xformable(tool_prim)
    xf_tool.ClearXformOpOrder()
    xf_tool.AddTranslateOp().Set(flange_mat.ExtractTranslation())
    rot_q = flange_mat.ExtractRotationQuat()
    xf_tool.AddOrientOp().Set(Gf.Quatf(float(rot_q.GetReal()), Gf.Vec3f(*rot_q.GetImaginary())))

    gripper_body = None
    for cand in ("Housing", "Tool_2FGP20", "base_link"):
        for p in Usd.PrimRange(tool_prim):
            if p.GetName() == cand and p.HasAPI(UsdPhysics.RigidBodyAPI):
                gripper_body = p
                break
        if gripper_body is not None:
            break
    if gripper_body is None:
        for p in Usd.PrimRange(tool_prim):
            if p.HasAPI(UsdPhysics.RigidBodyAPI):
                gripper_body = p
                break
    if gripper_body is None:
        raise RuntimeError(f"2FGP20 Housing RigidBody를 찾을 수 없습니다: {tool_path}")

    wrist_mount = UsdPhysics.FixedJoint.Define(stage, f"{arm_path}/WristMount")
    wrist_mount.CreateBody0Rel().SetTargets([flange_prim.GetPath()])
    wrist_mount.CreateBody1Rel().SetTargets([gripper_body.GetPath()])

    # 5) 20L / 5.0 kg 묶인 봉투 스폰
    bag_path = f"{LAB_ROOT}/TrashBag_20L_5kg"
    add_reference_to_stage(usd_path=str(repo_root / BAG_REL_USD), prim_path=bag_path)
    bag_prim = stage.GetPrimAtPath(bag_path)
    bx, by = ox + BAG_OFFSET_XY[0], oy + BAG_OFFSET_XY[1]
    xf_bag = UsdGeom.Xformable(bag_prim)
    xf_bag.ClearXformOpOrder()
    xf_bag.AddTranslateOp().Set(Gf.Vec3d(bx, by, oz + 0.005))

    UsdPhysics.RigidBodyAPI.Apply(bag_prim)
    px_bag = PhysxSchema.PhysxRigidBodyAPI.Apply(bag_prim)
    px_bag.CreateSolverPositionIterationCountAttr().Set(16)
    px_bag.CreateSolverVelocityIterationCountAttr().Set(4)
    UsdPhysics.MassAPI.Apply(bag_prim).CreateMassAttr().Set(BAG_MASS_KG)

    mat_path = f"{LAB_ROOT}/BagPhysMat"
    mat = UsdShade.Material.Define(stage, mat_path)
    pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pm.CreateStaticFrictionAttr(1.4)
    pm.CreateDynamicFrictionAttr(1.1)
    pm.CreateRestitutionAttr(0.0)
    mat_bind = UsdShade.Material(mat.GetPrim())

    for p in Usd.PrimRange(bag_prim):
        if p.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexDecomposition")
            UsdShade.MaterialBindingAPI.Apply(p).Bind(
                mat_bind, UsdShade.Tokens.weakerThanDescendants, "physics"
            )

    return arm_path, tool_path, bag_path


# ============================================================
# 3. M1013 관절 & 2FGP20 접촉 파지 제어
# ============================================================
def _collect_arm_drives(stage: Usd.Stage, arm_path: str) -> List[UsdPhysics.DriveAPI]:
    """M1013 하위 RevoluteJoint(6개)의 angular DriveAPI를 수집하고 5kg용 게인을 설정합니다."""
    joints = []
    for p in Usd.PrimRange(stage.GetPrimAtPath(arm_path)):
        if p.IsA(UsdPhysics.RevoluteJoint) and "Tool_2FGP20" not in str(p.GetPath()):
            joints.append(p)
    joints.sort(key=lambda p: p.GetName())
    drives: List[UsdPhysics.DriveAPI] = []
    for jp in joints[:6]:
        d = UsdPhysics.DriveAPI.Get(jp, "angular")
        if not d:
            d = UsdPhysics.DriveAPI.Apply(jp, "angular")
        d.CreateStiffnessAttr(1e5)
        d.CreateDampingAttr(1e4)
        d.CreateMaxForceAttr(500.0)
        drives.append(d)
    if len(drives) < 6:
        raise RuntimeError(f"M1013 회전 관절 6개를 찾지 못했습니다 (발견: {[j.GetName() for j in joints]})")
    return drives


async def _move_arm_deg(drives: List[UsdPhysics.DriveAPI], start_deg: List[float], target_deg: List[float], frames: int) -> None:
    app = omni.kit.app.get_app()
    for i in range(1, frames + 1):
        alpha = 0.5 * (1.0 - math.cos(math.pi * i / frames))  # 코사인 보간(부드러운 가감속)
        for d, s_deg, t_deg in zip(drives, start_deg, target_deg):
            d.GetTargetPositionAttr().Set(s_deg + (t_deg - s_deg) * alpha)
        await app.next_update_async()


async def _create_2fgp20_sensors(stage: Usd.Stage, tool_path: str) -> Tuple[ContactSensor, ContactSensor]:
    sensors: List[ContactSensor] = []
    for side in ("Negative", "Positive"):
        body_path = f"{tool_path}/Finger{side}"
        candidates = [
            p for p in Usd.PrimRange(stage.GetPrimAtPath(body_path))
            if "Siliconepart" in str(p.GetPath()) and p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)
        ]
        if not candidates:
            # Siliconepart 이름이 없으면 Finger 하위 첫 충돌 메쉬 fallback
            candidates = [
                p for p in Usd.PrimRange(stage.GetPrimAtPath(body_path))
                if p.IsA(UsdGeom.Mesh) and p.HasAPI(UsdPhysics.CollisionAPI)
            ]
        if not candidates:
            raise RuntimeError(f"핑거 접촉 콜라이더를 찾을 수 없습니다: {body_path}")
        sensors.append(
            ContactSensor(
                prim_path=f"{candidates[0].GetPath()}/ContactSensor",
                name=f"m1013_2fgp20_{side.lower()}",
                min_threshold=0.0,
                max_threshold=1000.0,
                radius=-1,
            )
        )
    await omni.kit.app.get_app().next_update_async()
    for s in sensors:
        s.initialize()
    return sensors[0], sensors[1]


def _set_gripper_open(stage: Usd.Stage, tool_path: str) -> None:
    for j_name in ("FingerNegativeSlide", "FingerPositiveSlide"):
        j_prim = stage.GetPrimAtPath(f"{tool_path}/{j_name}")
        if j_prim.IsValid():
            j_prim.GetAttribute("drive:linear:physics:targetPosition").Set(0.0)


async def _close_until_contact(
    stage: Usd.Stage, tool_path: str, neg_sensor: ContactSensor, pos_sensor: ContactSensor
) -> Tuple[bool, float, float]:
    neg_j = stage.GetPrimAtPath(f"{tool_path}/FingerNegativeSlide")
    pos_j = stage.GetPrimAtPath(f"{tool_path}/FingerPositiveSlide")
    neg_drive = neg_j.GetAttribute("drive:linear:physics:targetPosition")
    pos_drive = pos_j.GetAttribute("drive:linear:physics:targetPosition")
    neg_target = float(neg_drive.Get() or 0.0)
    pos_target = float(pos_drive.Get() or 0.0)
    neg_lim = float(neg_j.GetAttribute("physics:upperLimit").Get())
    pos_lim = float(pos_j.GetAttribute("physics:lowerLimit").Get())

    neg_ok = pos_ok = both_ok = 0
    neg_f = pos_f = 0.0
    app = omni.kit.app.get_app()

    for _ in range(MAX_CLOSE_FRAMES):
        neg_f = float((neg_sensor.get_current_frame() or {}).get("force", 0.0))
        pos_f = float((pos_sensor.get_current_frame() or {}).get("force", 0.0))

        neg_ok = neg_ok + 1 if neg_f >= CONTACT_FORCE_N else 0
        pos_ok = pos_ok + 1 if pos_f >= CONTACT_FORCE_N else 0
        both_ok = both_ok + 1 if (neg_ok >= STABLE_CONTACT_FRAMES and pos_ok >= STABLE_CONTACT_FRAMES) else 0

        if both_ok >= STABLE_CONTACT_FRAMES:
            return True, neg_f, pos_f

        if neg_ok < STABLE_CONTACT_FRAMES and neg_target < neg_lim:
            neg_target = min(neg_lim, neg_target + CLOSE_STEP_M)
            neg_drive.Set(neg_target)
        if pos_ok < STABLE_CONTACT_FRAMES and pos_target > pos_lim:
            pos_target = max(pos_lim, pos_target - CLOSE_STEP_M)
            pos_drive.Set(pos_target)

        await app.next_update_async()

    return False, neg_f, pos_f


# ============================================================
# 4. 메인 6단계 실행 루프
# ============================================================
async def run_pick_hold_move_place() -> None:
    try:
        repo_root = _find_repo_root()
        ctx = omni.usd.get_context()
        stage = ctx.get_stage()
        if stage is None:
            ctx.new_stage()
            stage = ctx.get_stage()
        _ensure_basic_env(stage)

        app = omni.kit.app.get_app()
        tl = omni.timeline.get_timeline_interface()
        tl.stop()
        await app.next_update_async()

        arm_path, tool_path, bag_path = _build_corner_lab(stage, repo_root)
        drives = _collect_arm_drives(stage, arm_path)
        for d, deg in zip(drives, POSE_HOME_DEG):
            d.GetTargetPositionAttr().Set(deg)
        _set_gripper_open(stage, tool_path)

        if SPAWN_ONLY:
            print("[M1013_Lab] SPAWN_ONLY=True: 복구된 M1013+2FGP20 및 20L 봉투 배치를 완료했습니다. (시뮬레이션 정지 상태)")
            return

        await app.next_update_async()
        tl.play()
        neg_sensor, pos_sensor = await _create_2fgp20_sensors(stage, tool_path)
        for _ in range(15):
            await app.next_update_async()

        # Phase 1: Pre-Grasp -> Approach
        print("[M1013_Lab] 1. 봉투 전방 접근 중...")
        await _move_arm_deg(drives, POSE_HOME_DEG, POSE_PRE_GRASP_DEG, 60)
        await _move_arm_deg(drives, POSE_PRE_GRASP_DEG, POSE_APPROACH_DEG, 60)

        # Phase 2: 대칭 접촉 파지
        print(f"[M1013_Lab] 2. 대칭 접촉 파지 시작 (목표 >= {CONTACT_FORCE_N}N)...")
        ok, nf, pf = await _close_until_contact(stage, tool_path, neg_sensor, pos_sensor)
        print(f"[M1013_Lab]    파지 결과: ok={ok}, L={nf:.1f}N, R={pf:.1f}N")

        # Phase 3: 수직 인양
        print("[M1013_Lab] 3. 수직 인양 중...")
        await _move_arm_deg(drives, POSE_APPROACH_DEG, POSE_LIFT_DEG, 90)
        z_after_lift = float(_world_pos(stage, bag_path)[2])

        # Phase 4: 10초 공중 유지 (슬립 검증)
        hold_frames = int(HOLD_DURATION_SEC * SIM_HZ)
        print(f"[M1013_Lab] 4. 10초 공중 유지 및 슬립 검증 ({hold_frames}프레임)...")
        for _ in range(hold_frames):
            await app.next_update_async()
        z_after_hold = float(_world_pos(stage, bag_path)[2])
        slip_m = z_after_lift - z_after_hold
        print(f"[M1013_Lab]    인양 직후 Z={z_after_lift:.3f}m -> 10초 후 Z={z_after_hold:.3f}m (슬립={slip_m:+.3f}m)")

        # Phase 5: 옆 트레이(+Y) 상공으로 회전 이동
        print("[M1013_Lab] 5. 트레이 상공(+90 deg)으로 이동 중...")
        await _move_arm_deg(drives, POSE_LIFT_DEG, POSE_TRAY_ABOVE_DEG, 120)

        # Phase 6: 트레이 하강 및 투하
        print("[M1013_Lab] 6. 트레이 내부 하강 및 투하...")
        await _move_arm_deg(drives, POSE_TRAY_ABOVE_DEG, POSE_TRAY_DROP_DEG, 60)
        _set_gripper_open(stage, tool_path)
        for _ in range(60):
            await app.next_update_async()

        final_bag_pos = _world_pos(stage, bag_path)
        print(
            f"[M1013_Lab] 완료! 최종 봉투 위치: "
            f"({final_bag_pos[0]:.3f}, {final_bag_pos[1]:.3f}, {final_bag_pos[2]:.3f})"
        )
    except Exception:
        print("[M1013_Lab][ERROR]", traceback.format_exc())


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    asyncio.ensure_future(run_pick_hold_move_place())
