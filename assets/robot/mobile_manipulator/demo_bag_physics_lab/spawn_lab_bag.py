"""
물리 튜닝 프리셋(Tier 1 강체 / Tier 2 2분할 처짐 / Tier 3 FEM 연체)을 적용해
Arm AMR 정면에 쓰레기 봉투 1개를 스폰합니다. (원본 USD 수정 없음)
"""

import builtins
import importlib.util
import os
from pathlib import Path

import numpy as np
import omni.timeline
import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt


def _repo_root() -> Path:
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve()
    candidates = []
    f = globals().get("__file__")
    if f:
        p = Path(f).resolve()
        candidates.extend([p] + list(p.parents))
    candidates.extend([Path.cwd()] + list(Path.cwd().parents))
    candidates.extend([Path.home() / "workspace" / "echo_trash", Path.home() / "echo_trash"])
    for cand in candidates:
        if (cand / "AGENTS.md").is_file() and (cand / "assets" / "robot").is_dir():
            return cand
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요")


ROOT = _repo_root()
LAB_DIR = ROOT / "assets/robot/mobile_manipulator/demo_bag_physics_lab"

# 미니 바구니 드롭 기준 (setup_lab_scene.py와 동일)
BASKET_CENTER_XY = (0.0, -0.70)
BASKET_FLOOR_Z = 0.02
BASKET_RIM_Z = 0.26

POSE_ROT_DEG = {
    "standing": (0.0, 0.0, 0.0),
    "lying_x": (0.0, 90.0, 0.0),
    "lying_y": (90.0, 0.0, 0.0),
    "tilted_25": (25.0, 0.0, 15.0),
}


def _load_presets_module():
    spec = importlib.util.spec_from_file_location("_lab_presets", LAB_DIR / "bag_physics_presets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_rigid_phys_mat(stage: Usd.Stage, path: str, cfg: dict) -> UsdShade.Material:
    mat_prim = UsdShade.Material.Define(stage, path).GetPrim()
    pm = UsdPhysics.MaterialAPI.Apply(mat_prim)
    pm.CreateStaticFrictionAttr(float(cfg.get("static_friction", 1.2)))
    pm.CreateDynamicFrictionAttr(float(cfg.get("dynamic_friction", 1.0)))
    pm.CreateRestitutionAttr(float(cfg.get("restitution", 0.0)))

    pxm = PhysxSchema.PhysxMaterialAPI.Apply(mat_prim)
    pxm.CreateFrictionCombineModeAttr("max")
    pxm.CreateRestitutionCombineModeAttr("min")
    stiff = float(cfg.get("compliant_stiffness", 0.0))
    damp = float(cfg.get("compliant_damping", 0.0))
    if stiff > 0.0:
        pxm.CreateCompliantContactStiffnessAttr(stiff)
        pxm.CreateCompliantContactDampingAttr(damp)
    return UsdShade.Material(mat_prim)


def _bind_phys_mat_recursive(prim: Usd.Prim, phys_mat: UsdShade.Material):
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh) or p.HasAPI(UsdPhysics.CollisionAPI):
            UsdShade.MaterialBindingAPI.Apply(p).Bind(
                phys_mat, UsdShade.Tokens.strongerThanDescendants, "physics"
            )


def _spawn_tier1(stage: Usd.Stage, cfg: dict, phys_mat: UsdShade.Material):
    """Tier 1: TiedBagModel 기반 강체 + Compliant Contact + 저중심 + 감쇠 튜닝
    [Step 4] 비균일 ScaleOp을 RigidBody 부모가 아닌 자식(ScaledModel)에 배치해 회전 시 전단(Shear) 찌그러짐과 공전 원천 차단.
    """
    bag_src = (
        str(ROOT / "isaac_sim/2fgp20_m1013/m1013_20l_lift_snapshot.usd"),
        "/World/CurvedGripper_TestBags/M1013_Row2/TiedBagModel",
    )
    root = stage.DefinePrim("/World/test_bags/bag_lab", "Xform")
    b = stage.DefinePrim("/World/test_bags/bag_lab/TiedBagModel", "Xform")
    scaled = stage.DefinePrim("/World/test_bags/bag_lab/TiedBagModel/ScaledWrap", "Xform")
    ref_prim = stage.DefinePrim("/World/test_bags/bag_lab/TiedBagModel/ScaledWrap/Model", "Xform")
    ref_prim.GetReferences().AddReference(*bag_src)

    # 스케일 계산 (RigidBody 자식 ScaledWrap에 적용 -> RigidBody 자체는 scale=(1,1,1) 유지!)
    bc = UsdGeom.BBoxCache(0, ["default"])
    r0 = bc.ComputeWorldBound(ref_prim).ComputeAlignedRange()
    s0 = np.array(r0.GetMax()) - np.array(r0.GetMin())
    scale_vec = np.array(cfg["size_m"], dtype=float) / np.maximum(s0, 1e-4)
    UsdGeom.Xformable(scaled).AddScaleOp().Set(Gf.Vec3f(*scale_vec))

    # RigidBody + MassAPI는 scale=(1,1,1)인 b에 적용
    UsdPhysics.RigidBodyAPI.Apply(b)
    rb = PhysxSchema.PhysxRigidBodyAPI.Apply(b)
    rb.CreateLinearDampingAttr(float(cfg.get("linear_damping", 0.8)))
    rb.CreateAngularDampingAttr(float(cfg.get("angular_damping", 3.5)))
    rb.CreateMaxDepenetrationVelocityAttr(float(cfg.get("max_depenetration_vel", 0.75)))
    rb.CreateSolverPositionIterationCountAttr(24)
    rb.CreateSolverVelocityIterationCountAttr(8)

    mass_api = UsdPhysics.MassAPI.Apply(b)
    mass_api.CreateMassAttr(float(cfg["mass_kg"]))

    # 충돌체 근사 및 물리 재질 적용
    approx = str(cfg.get("collider_approx", "convexDecomposition"))
    for p in Usd.PrimRange(scaled):
        if p.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(p)
            mc = UsdPhysics.MeshCollisionAPI.Apply(p)
            mc.CreateApproximationAttr(approx)
            if approx == "sdf":
                PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(p).CreateSdfResolutionAttr(96)
            pc = PhysxSchema.PhysxCollisionAPI.Apply(p)
            pc.CreateContactOffsetAttr(0.005)
            pc.CreateRestOffsetAttr(0.0)
            pc.CreateMinTorsionalPatchRadiusAttr(0.08)
    _bind_phys_mat_recursive(scaled, phys_mat)

    # 위치/회전은 scale=(1,1,1)인 root에 적용
    xf = UsdGeom.Xformable(root)
    t_op = xf.AddTranslateOp()
    rot_deg = POSE_ROT_DEG.get(cfg.get("pose_mode", "standing"), (0.0, 0.0, 0.0))
    if any(abs(v) > 1e-3 for v in rot_deg):
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*rot_deg))

    # 저중심(CenterOfMass): b 기준(이미 Z-up, m 단위 바운드)에서 바닥으로부터 com_z_ratio 높이 설정
    com_ratio = cfg.get("com_z_ratio", None)
    if com_ratio is not None:
        bc.Clear()
        lr = bc.ComputeWorldBound(scaled).ComputeAlignedRange()
        lmin, lmax = np.array(lr.GetMin()), np.array(lr.GetMax())
        lcenter = 0.5 * (lmin + lmax)
        com_local = Gf.Vec3f(
            float(lcenter[0]),
            float(lcenter[1]),
            float(lmin[2] + (lmax[2] - lmin[2]) * float(com_ratio)),
        )
        mass_api.CreateCenterOfMassAttr(com_local)

    return root, b, t_op, {"tier": 1, "rigid_path": str(b.GetPath()), "mesh_root": str(b.GetPath())}


def _spawn_tier2(stage: Usd.Stage, cfg: dict, phys_mat: UsdShade.Material):
    """Tier 2: 상단 매듭(Neck) + 하단 몸통(Body) 2분할 탄성 처짐 모델"""
    src_usd = ROOT / "assets/props/trashbag_2k.gltf/trashbag_tier2_dualsag.usd"
    root = stage.DefinePrim("/World/test_bags/bag_lab", "Xform")
    b = stage.DefinePrim("/World/test_bags/bag_lab/DualSagBag", "Xform")
    b.GetReferences().AddReference(str(src_usd))  # defaultPrim = /TrashBag (하위 Body, Neck, Joint 포함)

    # 크기 스케일 (균일 스케일로 관절/비율 유지)
    bc = UsdGeom.BBoxCache(0, ["default"])
    r0 = bc.ComputeWorldBound(b).ComputeAlignedRange()
    s0 = np.array(r0.GetMax()) - np.array(r0.GetMin())
    h_scale = float(cfg["size_m"][2]) / max(float(s0[2]), 1e-4)

    xf = UsdGeom.Xformable(root)
    t_op = xf.AddTranslateOp()
    rot_deg = POSE_ROT_DEG.get(cfg.get("pose_mode", "standing"), (0.0, 0.0, 0.0))
    if any(abs(v) > 1e-3 for v in rot_deg):
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*rot_deg))
    xf.AddScaleOp().Set(Gf.Vec3f(h_scale, h_scale, h_scale))

    # 질량/감쇠/관절 파라미터 프리셋 오버라이드
    total_mass = float(cfg["mass_kg"])
    neck_ratio = float(cfg.get("neck_mass_ratio", 0.16))
    body_prim = stage.GetPrimAtPath("/World/test_bags/bag_lab/DualSagBag/Body")
    neck_prim = stage.GetPrimAtPath("/World/test_bags/bag_lab/DualSagBag/Neck")

    for prim, m_val in ((body_prim, total_mass * (1.0 - neck_ratio)), (neck_prim, total_mass * neck_ratio)):
        if prim.IsValid():
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(m_val))
            rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            rb.CreateLinearDampingAttr(float(cfg.get("linear_damping", 0.8)))
            rb.CreateAngularDampingAttr(float(cfg.get("angular_damping", 3.2)))
            rb.CreateMaxDepenetrationVelocityAttr(float(cfg.get("max_depenetration_vel", 0.75)))

    # D6 관절 탄성/감쇠/각도 제한 오버라이드
    for p in Usd.PrimRange(b):
        if p.IsA(UsdPhysics.Joint):
            lim_deg = float(cfg.get("joint_rot_limit_deg", 22.0))
            stiff = float(cfg.get("joint_stiffness", 14.0))
            damp = float(cfg.get("joint_damping", 3.5))
            for axis in ("rotX", "rotY", "rotZ"):
                lim = UsdPhysics.LimitAPI.Apply(p, axis)
                a_deg = lim_deg * 0.6 if axis == "rotZ" else lim_deg
                lim.CreateLowAttr(-a_deg)
                lim.CreateHighAttr(a_deg)
                drv = UsdPhysics.DriveAPI.Apply(p, axis)
                drv.CreateStiffnessAttr(stiff)
                drv.CreateDampingAttr(damp)

    _bind_phys_mat_recursive(b, phys_mat)
    return root, b, t_op, {
        "tier": 2,
        "rigid_path": str(body_prim.GetPath()) if body_prim.IsValid() else str(b.GetPath()),
        "neck_path": str(neck_prim.GetPath()) if neck_prim.IsValid() else "",
        "mesh_root": str(b.GetPath()),
    }


def _spawn_tier3(stage: Usd.Stage, cfg: dict):
    """Tier 3: FEM 볼륨 연체(PhysxDeformableBodyAPI) 실시간 구겨짐 모델"""
    from omni.physx.scripts import deformableUtils

    src_usd = ROOT / "assets/props/trashbag_2k.gltf/trashbag_2k.usd"
    src_stage = Usd.Stage.Open(str(src_usd), Usd.Stage.LoadAll)
    src_mesh = UsdGeom.Mesh(src_stage.GetPrimAtPath("/World/Plane_006"))

    raw_pts = src_mesh.GetPointsAttr().Get()
    raw_nors = src_mesh.GetNormalsAttr().Get()
    face_counts = list(src_mesh.GetFaceVertexCountsAttr().Get())
    face_indices = list(src_mesh.GetFaceVertexIndicesAttr().Get())

    # Y-up -> Z-up 변환 후 목표 size_m에 정확히 스케일
    pts_zup = np.array([[float(p[0]), float(-p[2]), float(p[1])] for p in raw_pts], dtype=np.float64)
    pmin = pts_zup.min(axis=0)
    pmax = pts_zup.max(axis=0)
    span = np.maximum(pmax - pmin, 1e-6)
    center_xy = 0.5 * (pmin[:2] + pmax[:2])
    pts_norm = np.column_stack([
        (pts_zup[:, 0] - center_xy[0]) / span[0] * float(cfg["size_m"][0]),
        (pts_zup[:, 1] - center_xy[1]) / span[1] * float(cfg["size_m"][1]),
        (pts_zup[:, 2] - pmin[2]) / span[2] * float(cfg["size_m"][2]),
    ])

    root = stage.DefinePrim("/World/test_bags/bag_lab", "Xform")
    xf = UsdGeom.Xformable(root)
    t_op = xf.AddTranslateOp()
    rot_deg = POSE_ROT_DEG.get(cfg.get("pose_mode", "standing"), (0.0, 0.0, 0.0))
    if any(abs(v) > 1e-3 for v in rot_deg):
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*rot_deg))

    mesh = UsdGeom.Mesh.Define(stage, "/World/test_bags/bag_lab/DeformableMesh")
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts_norm]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(face_counts))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(face_indices))
    if raw_nors:
        nors_zup = Vt.Vec3fArray([Gf.Vec3f(float(n[0]), float(-n[2]), float(n[1])) for n in raw_nors])
        mesh.CreateNormalsAttr(nors_zup)
        mesh.SetNormalsInterpolation(src_mesh.GetNormalsInterpolation())
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)

    # 비닐 시각 재질
    vis_mat = UsdShade.Material.Define(stage, "/World/LabPhysicsMaterials/DeformableVisMat")
    pbr = UsdShade.Shader.Define(stage, "/World/LabPhysicsMaterials/DeformableVisMat/PBR")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.10, 0.11, 0.13))
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.38)
    vis_mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(vis_mat)

    # FEM 연체 물리 및 재질 적용
    deform_mat_path = "/World/LabPhysicsMaterials/TrashbagDeformableMat"
    deformableUtils.add_deformable_body_material(
        stage,
        deform_mat_path,
        youngs_modulus=float(cfg.get("youngs_modulus", 3.5e4)),
        poissons_ratio=float(cfg.get("poissons_ratio", 0.32)),
        elasticity_damping=float(cfg.get("elasticity_damping", 0.16)),
        damping_scale=float(cfg.get("damping_scale", 0.85)),
        density=float(cfg.get("density", 140.0)),
        dynamic_friction=float(cfg.get("dynamic_friction", 1.45)),
    )
    deformableUtils.add_physx_deformable_body(
        stage,
        mesh.GetPath(),
        collision_simplification=True,
        simulation_hexahedral_resolution=int(cfg.get("sim_hex_res", 10)),
        solver_position_iteration_count=int(cfg.get("solver_iters", 24)),
        vertex_velocity_damping=float(cfg.get("vertex_velocity_damping", 0.008)),
        self_collision=bool(cfg.get("self_collision", True)),
    )
    if "contact_offset" in cfg:
        pc = PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
        pc.CreateContactOffsetAttr(float(cfg["contact_offset"]))
        pc.CreateRestOffsetAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        UsdShade.Material(stage.GetPrimAtPath(deform_mat_path)),
        UsdShade.Tokens.weakerThanDescendants,
        "physics",
    )

    return root, mesh.GetPrim(), t_op, {
        "tier": 3,
        "rigid_path": "",
        "mesh_root": str(mesh.GetPath()),
    }


def spawn_lab_bag(preset_name: str = None, pose_override: str = None):
    omni.timeline.get_timeline_interface().stop()
    stage = omni.usd.get_context().get_stage()

    presets_mod = _load_presets_module()
    p_name = preset_name or getattr(builtins, "_lab_preset", "tier1_compliant_soft")
    p_pose = pose_override if pose_override is not None else getattr(builtins, "_lab_pose_override", None)
    cfg = presets_mod.get_preset(p_name, pose_override=p_pose)

    for p in ("/World/test_bags", "/World/LabPhysicsMaterials"):
        if stage.GetPrimAtPath(p).IsValid():
            stage.RemovePrim(p)

    stage.DefinePrim("/World/test_bags", "Xform")
    UsdGeom.Scope.Define(stage, "/World/LabPhysicsMaterials")

    tier = int(cfg["tier"])
    if tier == 1:
        phys_mat = _make_rigid_phys_mat(stage, "/World/LabPhysicsMaterials/BagRigidPhysMat", cfg)
        root, bag_prim, t_op, meta = _spawn_tier1(stage, cfg, phys_mat)
    elif tier == 2:
        phys_mat = _make_rigid_phys_mat(stage, "/World/LabPhysicsMaterials/BagRigidPhysMat", cfg)
        root, bag_prim, t_op, meta = _spawn_tier2(stage, cfg, phys_mat)
    elif tier == 3:
        root, bag_prim, t_op, meta = _spawn_tier3(stage, cfg)
    else:
        raise ValueError(f"지원하지 않는 tier: {tier}")

    # Arm AMR 기준 정면(df, dl)에 바닥 z=0.01m로 정확히 안착 배치
    car = UsdGeom.Xformable(stage.GetPrimAtPath("/World/arm_amr")).ComputeLocalToWorldTransform(0)
    cp = np.array(car.ExtractTranslation())
    fwd = np.array(car.TransformDir(Gf.Vec3d(1, 0, 0)))
    left = np.array(car.TransformDir(Gf.Vec3d(0, 1, 0)))
    df, dl = cfg.get("spawn_offset_xy", (0.765, 0.0))
    target = cp + fwd * float(df) + left * float(dl)

    bc = UsdGeom.BBoxCache(0, ["default"])
    r = bc.ComputeWorldBound(bag_prim).ComputeAlignedRange()
    c = (np.array(r.GetMin()) + np.array(r.GetMax())) / 2.0
    t_op.Set(Gf.Vec3d(float(target[0] - c[0]), float(target[1] - c[1]), float(0.01 - r.GetMin()[2])))

    bc.Clear()
    r2 = bc.ComputeWorldBound(bag_prim).ComputeAlignedRange()
    sz = np.array(r2.GetMax()) - np.array(r2.GetMin())
    c2 = (np.array(r2.GetMin()) + np.array(r2.GetMax())) / 2.0

    drop_xyz = np.array([BASKET_CENTER_XY[0], BASKET_CENTER_XY[1], BASKET_RIM_Z + 0.06 + sz[2] / 2.0])

    bag_entry = {
        "name": f"bag_{p_name}",
        "path": meta["rigid_path"] or meta["mesh_root"],
        "mesh_root": meta["mesh_root"],
        "neck_path": meta.get("neck_path", ""),
        "tier": tier,
        "center": c2,
        "drop": drop_xyz,
        "size": sz,
        "preset": cfg,
    }
    builtins._bags = [bag_entry]
    builtins._tray_dir = -left / np.linalg.norm(left)
    builtins._lab_active_cfg = cfg

    print(
        f"[LabBag] 스폰 완료 | preset='{p_name}' (Tier {tier}, pose={cfg['pose_mode']}) | "
        f"실측 크기={np.round(sz, 3).tolist()} m | mass={cfg['mass_kg']} kg | "
        f"drop={np.round(drop_xyz, 3).tolist()}"
    )


if __name__ == "__main__":
    spawn_lab_bag()
