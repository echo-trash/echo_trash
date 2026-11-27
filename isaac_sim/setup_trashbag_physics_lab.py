"""
Echo Trash — 비간섭 3종 쓰레기봉투 물리 비교 실험실 (Live Stage 주입용)

노트북에서 작업 중인 기존 프림(/World/Arm, /World/Bag, /World/Tray, /World/TestCam 등)은
일절 수정하지 않고, 로봇팔 최대 리치(0.90m) 바깥 안전 구역(x = 1.15 ~ 2.05m)의
`/World/BagPhysicsLab` 하위에만 3가지 물리 모델 비교 테스트벤치를 생성합니다.
또한 기존 작업과 신규 물리 실험을 한 화면에 모두 담는 `/World/OverviewCam`을 추가합니다.

구성 레인 (X축 배치):
  - Lane 1 (x = 1.15m, 파란 패드): Tier 1 — 저중심(Bottom-Heavy) + 고감쇠 + SDF 정밀 충돌 + Compliant 마찰 강체
  - Lane 2 (x = 1.58m, 노란 패드): Tier 2 — 상단 매듭(Neck) + 하단 몸통(Body) 2분할 탄성 처짐(Sagging) 모델
  - Lane 3 (x = 2.01m, 초록 패드): Tier 3 — FEM 볼륨 연체(PhysxDeformableBodyAPI) 실시간 구겨짐 모델

각 레인별 2열 동시 검증 (Y축 배치):
  - 앞열 (y = -0.12m): 3cm 경사 턱(Curb) 낙하·충격 흡수·안착 비교
  - 뒷열 (y = +0.42m): 미니 트레이 내 2연속 봉투 낙하·다중 적재(튕김 vs 안착) 비교
"""

from pathlib import Path
import math
import os
import omni.usd
import omni.kit.viewport.utility as vp_util
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from omni.physx.scripts import deformableUtils


LAB_ROOT = "/World/BagPhysicsLab"
OVERVIEW_CAM_PATH = "/World/OverviewCam"
ASSET_SCALE = 0.00445  # glTF(cm) -> 약 23.5 x 20.6 x 25.6 cm 실물 규격 스케일


def _resolve_repo_root(stage: Usd.Stage) -> Path:
    stage_url = stage.GetRootLayer().realPath or ""
    if stage_url:
        p = Path(stage_url).resolve()
        for parent in [p] + list(p.parents):
            if (parent / "AGENTS.md").exists():
                return parent
    return Path(__file__).resolve().parents[1]


def _extract_meter_zup_mesh_data(stage: Usd.Stage, repo_root: Path):
    """원본 trashbag_2k.usd(Y-up, cm)에서 (scale=1, Z-up, m) 정점·법선·UV·인덱스를 추출합니다."""
    src_usd = repo_root / "assets" / "props" / "trashbag_2k.gltf" / "trashbag_2k.usd"
    src_stage = Usd.Stage.Open(str(src_usd), Usd.Stage.LoadAll)
    src_mesh = UsdGeom.Mesh(src_stage.GetPrimAtPath("/World/Plane_006"))

    raw_pts = src_mesh.GetPointsAttr().Get()
    raw_nors = src_mesh.GetNormalsAttr().Get()
    nor_interp = src_mesh.GetNormalsInterpolation() if raw_nors else UsdGeom.Tokens.vertex
    face_counts = list(src_mesh.GetFaceVertexCountsAttr().Get())
    face_indices = list(src_mesh.GetFaceVertexIndicesAttr().Get())

    primvars_api = UsdGeom.PrimvarsAPI(src_mesh)
    st_pv = primvars_api.GetPrimvar("st")
    st_vals = st_pv.Get() if st_pv else None
    st_interp = st_pv.GetInterpolation() if st_pv else UsdGeom.Tokens.vertex

    min_y = min(p[1] for p in raw_pts)
    pts_m = Vt.Vec3fArray([
        Gf.Vec3f(
            float(p[0] * ASSET_SCALE),
            float(-p[2] * ASSET_SCALE),
            float((p[1] - min_y) * ASSET_SCALE),
        )
        for p in raw_pts
    ])
    nors_m = Vt.Vec3fArray([
        Gf.Vec3f(float(n[0]), float(-n[2]), float(n[1]))
        for n in raw_nors
    ]) if raw_nors else None

    return {
        "points": pts_m,
        "normals": nors_m,
        "nor_interp": nor_interp,
        "face_counts": Vt.IntArray(face_counts),
        "face_indices": Vt.IntArray(face_indices),
        "st_vals": st_vals,
        "st_interp": st_interp,
        "tex_dir": repo_root / "assets" / "props" / "trashbag_2k.gltf" / "textures",
    }


def _split_submesh_by_z(mesh_data: dict, z_min: float, z_max: float, z_origin: float):
    """Z 구간[z_min, z_max]에 속하는 삼각형만 추출해 z_origin 기준 로컬 메쉬 데이터를 반환합니다."""
    pts = mesh_data["points"]
    nors = mesh_data["normals"]
    nor_interp = mesh_data["nor_interp"]
    st_vals = mesh_data["st_vals"]
    indices = mesh_data["face_indices"]

    old_to_new = {}
    new_pts = []
    new_nors = []
    new_sts = []
    new_indices = []
    st_interp = mesh_data["st_interp"]

    for tri_i in range(0, len(indices), 3):
        i0, i1, i2 = int(indices[tri_i]), int(indices[tri_i + 1]), int(indices[tri_i + 2])
        zc = (pts[i0][2] + pts[i1][2] + pts[i2][2]) / 3.0
        if not (z_min <= zc <= z_max):
            continue
        for k, old_idx in enumerate((i0, i1, i2)):
            if old_idx not in old_to_new:
                old_to_new[old_idx] = len(new_pts)
                p = pts[old_idx]
                new_pts.append(Gf.Vec3f(p[0], p[1], p[2] - z_origin))
                if nors is not None and nor_interp == UsdGeom.Tokens.vertex:
                    new_nors.append(nors[old_idx])
                if st_vals is not None and st_interp == UsdGeom.Tokens.vertex:
                    new_sts.append(st_vals[old_idx])
            new_indices.append(old_to_new[old_idx])
            if nors is not None and nor_interp == UsdGeom.Tokens.faceVarying:
                new_nors.append(nors[tri_i + k])
            if st_vals is not None and st_interp == UsdGeom.Tokens.faceVarying:
                new_sts.append(st_vals[tri_i + k])

    return {
        "points": Vt.Vec3fArray(new_pts),
        "normals": Vt.Vec3fArray(new_nors) if new_nors else None,
        "nor_interp": nor_interp,
        "face_counts": Vt.IntArray([3] * (len(new_indices) // 3)),
        "face_indices": Vt.IntArray(new_indices),
        "st_vals": Vt.Vec2fArray(new_sts) if new_sts else None,
        "st_interp": st_interp if st_vals is not None else UsdGeom.Tokens.vertex,
    }


def _author_mesh_prim(
    stage: Usd.Stage,
    mesh_path: str,
    mesh_data: dict,
    vis_mat: UsdShade.Material,
) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, mesh_path)
    mesh.CreatePointsAttr(mesh_data["points"])
    mesh.CreateFaceVertexCountsAttr(mesh_data["face_counts"])
    mesh.CreateFaceVertexIndicesAttr(mesh_data["face_indices"])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)

    if mesh_data["normals"] is not None:
        mesh.CreateNormalsAttr(mesh_data["normals"])
        mesh.SetNormalsInterpolation(mesh_data.get("nor_interp", UsdGeom.Tokens.vertex))

    if mesh_data["st_vals"] is not None:
        pv_api = UsdGeom.PrimvarsAPI(mesh)
        st_pv = pv_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, mesh_data["st_interp"])
        st_pv.Set(mesh_data["st_vals"])

    extent = UsdGeom.Boundable.ComputeExtentFromPlugins(mesh, Usd.TimeCode.Default())
    if extent:
        mesh.CreateExtentAttr(extent)

    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(vis_mat)
    return mesh


def _asset_tex_path(stage: Usd.Stage, tex_file: Path) -> Sdf.AssetPath:
    """저장되는 USD 파일 기준 상대 경로로 텍스처를 기록해 다른 PC(노트북/MSI)에서도 깨지지 않게 합니다."""
    real_path = stage.GetRootLayer().realPath or ""
    if real_path:
        rel = os.path.relpath(str(tex_file), str(Path(real_path).resolve().parent)).replace("\\", "/")
        if not rel.startswith("."):
            rel = "./" + rel
        return Sdf.AssetPath(rel)
    return Sdf.AssetPath(str(tex_file))


def _create_visual_materials(stage: Usd.Stage, tex_dir: Path, root_prefix: str = LAB_ROOT):
    """원본 텍스처를 연결한 봉투 재질 + 레인 식별용 바닥 패드 재질을 생성합니다."""
    looks_path = f"{root_prefix}/Looks"
    UsdGeom.Scope.Define(stage, looks_path)

    bag_mat = UsdShade.Material.Define(stage, f"{looks_path}/TrashbagVisualMat")
    pbr = UsdShade.Shader.Define(stage, f"{looks_path}/TrashbagVisualMat/PBRShader")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.02)
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.42)  # 비닐 특유의 반광 질감

    st_reader = UsdShade.Shader.Define(stage, f"{looks_path}/TrashbagVisualMat/stReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")

    diff_tex = UsdShade.Shader.Define(stage, f"{looks_path}/TrashbagVisualMat/DiffuseTex")
    diff_tex.CreateIdAttr("UsdUVTexture")
    diff_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(_asset_tex_path(stage, tex_dir / "trashbag_diff_2k.jpg"))
    diff_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(diff_tex.ConnectableAPI(), "rgb")

    norm_tex = UsdShade.Shader.Define(stage, f"{looks_path}/TrashbagVisualMat/NormalTex")
    norm_tex.CreateIdAttr("UsdUVTexture")
    norm_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(_asset_tex_path(stage, tex_dir / "trashbag_nor_gl_2k.jpg"))
    norm_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    norm_tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
    norm_tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
    norm_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
    pbr.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(norm_tex.ConnectableAPI(), "rgb")

    bag_mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")

    def _make_color_mat(name: str, rgb: tuple, rough: float = 0.6):
        m = UsdShade.Material.Define(stage, f"{looks_path}/{name}")
        s = UsdShade.Shader.Define(stage, f"{looks_path}/{name}/Shader")
        s.CreateIdAttr("UsdPreviewSurface")
        s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
        return m

    lane_mats = {
        "tier1": _make_color_mat("Lane1BlueMat", (0.16, 0.42, 0.78)),
        "tier2": _make_color_mat("Lane2AmberMat", (0.82, 0.56, 0.14)),
        "tier3": _make_color_mat("Lane3GreenMat", (0.18, 0.65, 0.36)),
        "tray": _make_color_mat("MiniTrayMat", (0.28, 0.30, 0.33), rough=0.5),
    }
    return bag_mat, lane_mats


def _create_physics_materials(stage: Usd.Stage, root_prefix: str = LAB_ROOT):
    """강체 Compliant 비닐 재질과 FEM 연체 비닐 재질을 정식 스키마(Apply)와 함께 생성합니다."""
    mat_scope = f"{root_prefix}/PhysicsMaterials"
    UsdGeom.Scope.Define(stage, mat_scope)

    # 1) Tier 1 & 2용 Compliant 비닐 물리 재질 (PhysxMaterialAPI 정식 적용)
    rigid_mat_prim = UsdShade.Material.Define(stage, f"{mat_scope}/TrashbagCompliantMat").GetPrim()
    phys_mat = UsdPhysics.MaterialAPI.Apply(rigid_mat_prim)
    phys_mat.CreateStaticFrictionAttr(1.6)
    phys_mat.CreateDynamicFrictionAttr(1.3)
    phys_mat.CreateRestitutionAttr(0.0)

    physx_mat = PhysxSchema.PhysxMaterialAPI.Apply(rigid_mat_prim)
    physx_mat.CreateFrictionCombineModeAttr("max")
    physx_mat.CreateRestitutionCombineModeAttr("min")
    physx_mat.CreateCompliantContactStiffnessAttr(4000.0)
    physx_mat.CreateCompliantContactDampingAttr(650.0)

    # 2) Tier 3용 FEM Deformable 물리 재질 (포아송비 0.32로 공기층 압축 모사 + 감쇠로 젤리 현상 제거)
    deform_mat_path = f"{mat_scope}/TrashbagDeformableMat"
    deformableUtils.add_deformable_body_material(
        stage,
        deform_mat_path,
        youngs_modulus=2.8e4,
        poissons_ratio=0.32,
        elasticity_damping=0.14,
        damping_scale=0.85,
        density=85.0,
        dynamic_friction=1.35,
    )
    return UsdShade.Material(rigid_mat_prim), UsdShade.Material(stage.GetPrimAtPath(deform_mat_path))


def _build_lane_fixtures(stage: Usd.Stage, lane_name: str, x_center: float, pad_mat, tray_mat):
    """레인별 식별 패드, 앞열 3cm 경사 충격 턱(Curb), 뒷열 다중 적재용 미니 트레이를 생성합니다."""
    base = f"{LAB_ROOT}/Fixtures/{lane_name}"
    UsdGeom.Xform.Define(stage, base)

    def _box(path: str, pos: tuple, size: tuple, mat, collide: bool = True):
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.Xformable(cube)
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        xf.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
        if collide:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return cube

    # 레인 컬러 마커 패드 (시각 전용, 물리 간섭 없음)
    _box(f"{base}/ColorStrip", (x_center, 0.14, 0.001), (0.42, 1.22, 0.002), pad_mat, collide=False)
    # 앞열(y = -0.28) 경사 낙하 테스트용 3cm 턱 (봉투 모서리가 걸리며 넘어질 때 구름/안착 차이 극대화)
    _box(f"{base}/ImpactCurb", (x_center + 0.04, -0.28, 0.015), (0.10, 0.28, 0.03), pad_mat, collide=True)

    # 뒷열(y = +0.52) 실물 트레이 규격(0.42 x 0.42 x 0.12 m) 2연속 봉투 적재 테스트 트레이
    ty = 0.52
    _box(f"{base}/MiniTrayFloor", (x_center, ty, 0.01), (0.42, 0.42, 0.02), tray_mat, collide=True)
    _box(f"{base}/MiniTrayW_PosX", (x_center + 0.20, ty, 0.06), (0.02, 0.42, 0.12), tray_mat, collide=True)
    _box(f"{base}/MiniTrayW_NegX", (x_center - 0.20, ty, 0.06), (0.02, 0.42, 0.12), tray_mat, collide=True)
    _box(f"{base}/MiniTrayW_PosY", (x_center, ty + 0.20, 0.06), (0.42, 0.02, 0.12), tray_mat, collide=True)
    _box(f"{base}/MiniTrayW_NegY", (x_center, ty - 0.20, 0.06), (0.42, 0.02, 0.12), pad_mat, collide=True)


def _spawn_tier1_bag(
    stage: Usd.Stage,
    bag_path: str,
    pos: tuple,
    rot_xyz_deg: tuple,
    mesh_data: dict,
    vis_mat: UsdShade.Material,
    phys_mat: UsdShade.Material,
):
    """Tier 1: 저중심(Bottom-Heavy) + 고감쇠 + SDF 정밀 메쉬 충돌 + Compliant 마찰 강체 봉투"""
    root_xf = UsdGeom.Xform.Define(stage, bag_path)
    root_prim = root_xf.GetPrim()
    root_xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    root_xf.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz_deg))

    UsdPhysics.RigidBodyAPI.Apply(root_prim)
    rb_physx = PhysxSchema.PhysxRigidBodyAPI.Apply(root_prim)
    rb_physx.CreateLinearDampingAttr(0.8)
    rb_physx.CreateAngularDampingAttr(3.8)
    rb_physx.CreateMaxDepenetrationVelocityAttr(0.75)

    mass_api = UsdPhysics.MassAPI.Apply(root_prim)
    mass_api.CreateMassAttr(1.2)
    # 전체 높이 0.256m 중 바닥에서 약 6.2cm 지점으로 무게중심을 낮춰 오뚝이처럼 바닥이 묵직하게 착지하도록 유도
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0.008, -0.008, 0.062))

    mesh = _author_mesh_prim(stage, f"{bag_path}/Mesh", mesh_data, vis_mat)
    mesh_prim = mesh.GetPrim()

    UsdPhysics.CollisionAPI.Apply(mesh_prim)
    mesh_col = UsdPhysics.MeshCollisionAPI.Apply(mesh_prim)
    mesh_col.CreateApproximationAttr("sdf")

    sdf_api = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(mesh_prim)
    sdf_api.CreateSdfResolutionAttr(128)

    col_physx = PhysxSchema.PhysxCollisionAPI.Apply(mesh_prim)
    col_physx.CreateContactOffsetAttr(0.01)
    col_physx.CreateRestOffsetAttr(0.0)
    col_physx.CreateMinTorsionalPatchRadiusAttr(0.03)

    UsdShade.MaterialBindingAPI.Apply(mesh_prim).Bind(phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def _spawn_tier2_dual_sag_bag(
    stage: Usd.Stage,
    bag_path: str,
    pos: tuple,
    rot_xyz_deg: tuple,
    body_mesh_data: dict,
    neck_mesh_data: dict,
    z_split: float,
    vis_mat: UsdShade.Material,
    phys_mat: UsdShade.Material,
):
    """Tier 2: 상단 매듭(Neck)과 하단 몸통(Body)을 탄성 구면/D6 관절로 이은 2분할 처짐 봉투"""
    grp = UsdGeom.Xform.Define(stage, bag_path)
    grp.AddTranslateOp().Set(Gf.Vec3d(*pos))
    grp.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz_deg))

    # 1) 하단 몸통 (Body: 질량 1.02 kg, 바닥 편향 무게중심)
    body_xf = UsdGeom.Xform.Define(stage, f"{bag_path}/Body")
    body_prim = body_xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body_prim)
    body_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(body_prim)
    body_rb.CreateLinearDampingAttr(0.8)
    body_rb.CreateAngularDampingAttr(3.2)
    body_rb.CreateMaxDepenetrationVelocityAttr(0.75)

    body_mass = UsdPhysics.MassAPI.Apply(body_prim)
    body_mass.CreateMassAttr(1.02)
    body_mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.058))

    body_mesh = _author_mesh_prim(stage, f"{bag_path}/Body/Mesh", body_mesh_data, vis_mat).GetPrim()
    UsdPhysics.CollisionAPI.Apply(body_mesh)
    UsdPhysics.MeshCollisionAPI.Apply(body_mesh).CreateApproximationAttr("convexDecomposition")
    cd_body = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(body_mesh)
    cd_body.CreateMaxConvexHullsAttr(24)
    cd_body.CreateHullVertexLimitAttr(48)
    UsdShade.MaterialBindingAPI.Apply(body_mesh).Bind(phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics")

    # 2) 상단 매듭 목 (Neck: 질량 0.18 kg, 잘록한 목 z=z_split 위치에 배치)
    neck_xf = UsdGeom.Xform.Define(stage, f"{bag_path}/Neck")
    neck_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, z_split))
    neck_prim = neck_xf.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(neck_prim)
    neck_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(neck_prim)
    neck_rb.CreateLinearDampingAttr(0.8)
    neck_rb.CreateAngularDampingAttr(2.5)
    neck_rb.CreateMaxDepenetrationVelocityAttr(0.75)

    neck_mass = UsdPhysics.MassAPI.Apply(neck_prim)
    neck_mass.CreateMassAttr(0.18)
    neck_mass.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.032))

    neck_mesh = _author_mesh_prim(stage, f"{bag_path}/Neck/Mesh", neck_mesh_data, vis_mat).GetPrim()
    UsdPhysics.CollisionAPI.Apply(neck_mesh)
    UsdPhysics.MeshCollisionAPI.Apply(neck_mesh).CreateApproximationAttr("convexDecomposition")
    cd_neck = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(neck_mesh)
    cd_neck.CreateMaxConvexHullsAttr(16)
    cd_neck.CreateHullVertexLimitAttr(48)
    UsdShade.MaterialBindingAPI.Apply(neck_mesh).Bind(phys_mat, UsdShade.Tokens.weakerThanDescendants, "physics")

    # Body <-> Neck 인접부 자체 충돌 필터링
    fp = UsdPhysics.FilteredPairsAPI.Apply(body_prim)
    fp.CreateFilteredPairsRel().AddTarget(neck_prim.GetPath())

    # 3) 매듭 허리(z = z_split) 탄성 꺾임 관절 (선형 변위 고정 + 회전 ±22° 스프링 복원력)
    joint = UsdPhysics.Joint.Define(stage, f"{bag_path}/NeckWaistJoint")
    joint_prim = joint.GetPrim()
    joint.CreateBody0Rel().SetTargets([body_prim.GetPath()])
    joint.CreateBody1Rel().SetTargets([neck_prim.GetPath()])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, float(z_split)))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    for lin_axis in ("transX", "transY", "transZ"):
        lim = UsdPhysics.LimitAPI.Apply(joint_prim, lin_axis)
        lim.CreateLowAttr(1.0)   # low > high -> D6 축 완전 고정(Locked)
        lim.CreateHighAttr(-1.0)

    for rot_axis, max_deg, stiff, damp in (
        ("rotX", 22.0, 12.0, 3.0),
        ("rotY", 22.0, 12.0, 3.0),
        ("rotZ", 12.0, 18.0, 4.0),
    ):
        lim = UsdPhysics.LimitAPI.Apply(joint_prim, rot_axis)
        lim.CreateLowAttr(-max_deg)
        lim.CreateHighAttr(max_deg)
        drv = UsdPhysics.DriveAPI.Apply(joint_prim, rot_axis)
        drv.CreateTypeAttr("force")
        drv.CreateStiffnessAttr(stiff)
        drv.CreateDampingAttr(damp)
        drv.CreateTargetPositionAttr(0.0)


def _spawn_tier3_deformable_bag(
    stage: Usd.Stage,
    bag_path: str,
    pos: tuple,
    rot_xyz_deg: tuple,
    mesh_data: dict,
    vis_mat: UsdShade.Material,
    deform_mat: UsdShade.Material,
):
    """Tier 3: FEM 볼륨 연체(PhysxDeformableBodyAPI) 실시간 구겨짐·눌림 봉투"""
    grp = UsdGeom.Xform.Define(stage, bag_path)
    grp.AddTranslateOp().Set(Gf.Vec3d(*pos))
    grp.AddRotateXYZOp().Set(Gf.Vec3f(*rot_xyz_deg))

    mesh = _author_mesh_prim(stage, f"{bag_path}/Mesh", mesh_data, vis_mat)
    deformableUtils.add_physx_deformable_body(
        stage,
        mesh.GetPath(),
        collision_simplification=True,
        simulation_hexahedral_resolution=10,
        solver_position_iteration_count=24,
        vertex_velocity_damping=0.005,
        self_collision=True,
    )
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
        deform_mat, UsdShade.Tokens.weakerThanDescendants, "physics"
    )


def _setup_overview_camera(stage: Usd.Stage, switch_viewport: bool = True):
    """노트북의 M0609+트레이 작업(좌측)과 3종 물리 비교 실험실(우측)을 한눈에 담는 광각 카메라"""
    cam = UsdGeom.Camera.Define(stage, OVERVIEW_CAM_PATH)
    cam.CreateFocalLengthAttr(21.0)  # 왜곡은 적으면서 좌(x=-0.35)~우(x=+2.45) 전체를 한 번에 포착
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(15.2908)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000.0))

    # 타겟 중심 (x=1.02, y=0.18, z=0.28)을 정면 상단 3/4 각도에서 조망 (앞열/뒷열 겹침 방지)
    cam_pos = Gf.Vec3d(1.02, -3.10, 1.85)
    target = Gf.Vec3d(1.02, 0.20, 0.28)
    dy = target[1] - cam_pos[1]
    dz = target[2] - cam_pos[2]
    pitch_from_z_deg = 90.0 + math.degrees(math.atan2(dz, dy))

    xf = UsdGeom.Xformable(cam)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(cam_pos)
    xf.AddRotateXYZOp().Set(Gf.Vec3f(float(pitch_from_z_deg), 0.0, 0.0))

    if switch_viewport:
        vp = vp_util.get_active_viewport()
        if vp is not None:
            vp.camera_path = OVERVIEW_CAM_PATH


def build_trashbag_physics_lab(switch_viewport: bool = True, target_stage: Usd.Stage = None):
    stage = target_stage if target_stage is not None else omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("열려 있는 USD Stage가 없습니다.")

    # 기존 실험 프림만 깔끔하게 재생성 (노트북의 /World/Arm, /World/Bag, /World/Tray 등은 절대 건드리지 않음)
    for path in (LAB_ROOT, OVERVIEW_CAM_PATH):
        if stage.GetPrimAtPath(path).IsValid():
            stage.RemovePrim(path)

    UsdGeom.Xform.Define(stage, LAB_ROOT)
    repo_root = _resolve_repo_root(stage)
    mesh_data = _extract_meter_zup_mesh_data(stage, repo_root)

    # Tier 2용 상/하단 분할 메쉬 (잘록한 매듭 허리 z=0.172m 기준 분할)
    z_split = 0.172
    body_mesh_data = _split_submesh_by_z(mesh_data, -0.01, z_split + 0.008, 0.0)
    neck_mesh_data = _split_submesh_by_z(mesh_data, z_split - 0.006, 0.30, z_split)

    vis_mat, lane_mats = _create_visual_materials(stage, mesh_data["tex_dir"])
    rigid_phys_mat, deform_phys_mat = _create_physics_materials(stage)

    # 레인 X 좌표: 로봇팔 리치(0.90m) 및 노트북 근접 TestCam 화각 바깥 비간섭 구역
    x_t1, x_t2, x_t3 = 1.25, 1.76, 2.27
    _build_lane_fixtures(stage, "Lane1_Tier1_SDF_Compliant", x_t1, lane_mats["tier1"], lane_mats["tray"])
    _build_lane_fixtures(stage, "Lane2_Tier2_DualBody_Sag", x_t2, lane_mats["tier2"], lane_mats["tray"])
    _build_lane_fixtures(stage, "Lane3_Tier3_FEM_Deformable", x_t3, lane_mats["tier3"], lane_mats["tray"])

    # --- 앞열 (y = -0.28m): 3cm 턱 위 경사 낙하 & 바닥 안착 비교 ---
    _spawn_tier1_bag(
        stage, f"{LAB_ROOT}/Tier1_CurbDrop", (x_t1, -0.28, 0.30), (24.0, -14.0, 0.0),
        mesh_data, vis_mat, rigid_phys_mat,
    )
    _spawn_tier2_dual_sag_bag(
        stage, f"{LAB_ROOT}/Tier2_CurbDrop", (x_t2, -0.28, 0.30), (24.0, -14.0, 0.0),
        body_mesh_data, neck_mesh_data, z_split, vis_mat, rigid_phys_mat,
    )
    _spawn_tier3_deformable_bag(
        stage, f"{LAB_ROOT}/Tier3_CurbDrop", (x_t3, -0.28, 0.30), (24.0, -14.0, 0.0),
        mesh_data, vis_mat, deform_phys_mat,
    )

    # --- 뒷열 (y = +0.52m): 트레이 내 2연속 봉투 적재(겹침·튕김) 비교 ---
    for suffix, dx, dy, z_drop, rot in (
        ("TrayBagA", -0.05, 0.49, 0.08, (6.0, 5.0, 12.0)),
        ("TrayBagB", +0.03, 0.55, 0.44, (-16.0, 14.0, -20.0)),
    ):
        _spawn_tier1_bag(
            stage, f"{LAB_ROOT}/Tier1_{suffix}", (x_t1 + dx, dy, z_drop), rot,
            mesh_data, vis_mat, rigid_phys_mat,
        )
        _spawn_tier2_dual_sag_bag(
            stage, f"{LAB_ROOT}/Tier2_{suffix}", (x_t2 + dx, dy, z_drop), rot,
            body_mesh_data, neck_mesh_data, z_split, vis_mat, rigid_phys_mat,
        )
        _spawn_tier3_deformable_bag(
            stage, f"{LAB_ROOT}/Tier3_{suffix}", (x_t3 + dx, dy, z_drop), rot,
            mesh_data, vis_mat, deform_phys_mat,
        )

    _setup_overview_camera(stage, switch_viewport=switch_viewport)
    print(
        f"[OK] {LAB_ROOT} 생성 완료 (x = {x_t1}, {x_t2}, {x_t3} m) & 뷰포트 카메라 -> {OVERVIEW_CAM_PATH}"
    )


def install_cooperative_watcher():
    """노트북 스크립트가 스테이지를 새로고침(new_stage/open_stage)하더라도,
    노트북 시뮬레이션이 멈춘(IDLE) 시점에 비간섭 실험실과 OverviewCam을 자동 복원합니다."""
    import builtins
    import omni.timeline
    import omni.kit.app

    prev = getattr(builtins, "_echo_trash_lab_sub", None)
    if prev is not None:
        prev.unsubscribe()
        builtins._echo_trash_lab_sub = None

    state = {"cooldown": 0, "was_playing": False}

    def _on_update(_e):
        tl = omni.timeline.get_timeline_interface()
        # 노트북에서 시뮬레이션 실행 중이면 절대 끼어들지 않음
        if tl.is_playing():
            state["was_playing"] = True
            state["cooldown"] = 45
            return
        if state["cooldown"] > 0:
            state["cooldown"] -= 1
            return
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return
        if not stage.GetPrimAtPath("/World/GroundPlane").IsValid():
            return
        if not stage.GetPrimAtPath(LAB_ROOT).IsValid():
            try:
                build_trashbag_physics_lab(switch_viewport=True)
                state["was_playing"] = False
                state["cooldown"] = 60
            except Exception as exc:
                print("[BagPhysicsLab watcher warn]:", exc)
                state["cooldown"] = 180
        elif state["was_playing"]:
            # 노트북 테스트 실행 직후 멈췄을 때 전체 조망 카메라로 복귀 (평소 수동 카메라 조작은 방해하지 않음)
            state["was_playing"] = False
            if stage.GetPrimAtPath(OVERVIEW_CAM_PATH).IsValid():
                vp = vp_util.get_active_viewport()
                if vp is not None:
                    vp.camera_path = OVERVIEW_CAM_PATH

    app = omni.kit.app.get_app()
    builtins._echo_trash_lab_sub = app.get_update_event_stream().create_subscription_to_pop(
        _on_update, name="echo_trash_bag_physics_lab_watcher"
    )
    print("[OK] 노트북 협업용 자동 복원 워처 활성화 완료")


def remove_trashbag_physics_lab(restore_test_cam: bool = True):
    """실험 종료 후 워처 해제 및 /World/BagPhysicsLab, /World/OverviewCam만 깔끔하게 제거합니다."""
    import builtins

    prev = getattr(builtins, "_echo_trash_lab_sub", None)
    if prev is not None:
        prev.unsubscribe()
        builtins._echo_trash_lab_sub = None

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        return
    if restore_test_cam and stage.GetPrimAtPath("/World/TestCam").IsValid():
        vp = vp_util.get_active_viewport()
        if vp is not None:
            vp.camera_path = "/World/TestCam"
    for path in (LAB_ROOT, OVERVIEW_CAM_PATH):
        if stage.GetPrimAtPath(path).IsValid():
            stage.RemovePrim(path)
    print("[OK] 실험 프림 제거 및 /World/TestCam 복구 완료")


def export_standalone_usds(repo_root: Path = None):
    """노트북이나 다른 PC에서도 파이썬 실행 없이 바로 열거나 레퍼런스로 가져다 쓸 수 있도록
    독립 실험실 씬 USD 1종 + 개별 쓰레기봉투 물리 프리셋 USD 3종을 상대 경로 기반으로 저장합니다."""
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[1]

    # 1) 독립 실행 가능한 전체 3종 비교 실험실 씬 (isaac_sim/trashbag_physics_lab.usd)
    lab_usd_path = repo_root / "isaac_sim" / "trashbag_physics_lab.usd"
    if lab_usd_path.exists():
        lab_usd_path.unlink()
    lab_stage = Usd.Stage.CreateNew(str(lab_usd_path))
    UsdGeom.SetStageUpAxis(lab_stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(lab_stage, 1.0)
    world_xf = UsdGeom.Xform.Define(lab_stage, "/World")
    lab_stage.SetDefaultPrim(world_xf.GetPrim())

    ps = UsdPhysics.Scene.Define(lab_stage, "/World/PhysicsScene")
    ps.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
    ps.CreateGravityMagnitudeAttr(9.81)
    psx = PhysxSchema.PhysxSceneAPI.Apply(ps.GetPrim())
    psx.CreateSolverTypeAttr("TGS")
    psx.CreateEnableGPUDynamicsAttr(True)
    psx.CreateBroadphaseTypeAttr("GPU")

    dome = UsdGeom.Xform.Define(lab_stage, "/World/Lights")
    from pxr import UsdLux
    dl = UsdLux.DomeLight.Define(lab_stage, "/World/Lights/DomeLight")
    dl.CreateIntensityAttr(900.0)
    sun = UsdLux.DistantLight.Define(lab_stage, "/World/Lights/DistantLight")
    sun.CreateIntensityAttr(2200.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(45.0, 20.0, 0.0))

    gp = UsdGeom.Mesh.Define(lab_stage, "/World/GroundPlane")
    gp.CreatePointsAttr(Vt.Vec3fArray([
        Gf.Vec3f(-5.0, -5.0, 0.0), Gf.Vec3f(5.0, -5.0, 0.0),
        Gf.Vec3f(5.0, 5.0, 0.0), Gf.Vec3f(-5.0, 5.0, 0.0),
    ]))
    gp.CreateFaceVertexCountsAttr(Vt.IntArray([4]))
    gp.CreateFaceVertexIndicesAttr(Vt.IntArray([0, 1, 2, 3]))
    gp.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(0.0, 0.0, 1.0)] * 4))
    gp.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    UsdPhysics.CollisionAPI.Apply(gp.GetPrim())

    build_trashbag_physics_lab(switch_viewport=False, target_stage=lab_stage)
    lab_stage.GetRootLayer().Save()

    # 2) 개별 레퍼런스용 단품 봉투 프리셋 3종 (assets/props/trashbag_2k.gltf/trashbag_tier*.usd)
    mesh_data = _extract_meter_zup_mesh_data(lab_stage, repo_root)
    z_split = 0.172
    body_mesh_data = _split_submesh_by_z(mesh_data, -0.01, z_split + 0.008, 0.0)
    neck_mesh_data = _split_submesh_by_z(mesh_data, z_split - 0.006, 0.30, z_split)

    prop_dir = repo_root / "assets" / "props" / "trashbag_2k.gltf"
    preset_specs = [
        ("trashbag_tier1_sdf.usd", "tier1"),
        ("trashbag_tier2_dualsag.usd", "tier2"),
        ("trashbag_tier3_deformable.usd", "tier3"),
    ]
    for fname, mode in preset_specs:
        out_p = prop_dir / fname
        if out_p.exists():
            out_p.unlink()
        st = Usd.Stage.CreateNew(str(out_p))
        UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(st, 1.0)
        root_path = "/TrashBag"
        UsdGeom.Xform.Define(st, root_path)
        vis_mat, _ = _create_visual_materials(st, mesh_data["tex_dir"], root_prefix=f"{root_path}/Assets")
        rigid_mat, deform_mat = _create_physics_materials(st, root_prefix=f"{root_path}/Assets")

        if mode == "tier1":
            _spawn_tier1_bag(st, root_path, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), mesh_data, vis_mat, rigid_mat)
        elif mode == "tier2":
            _spawn_tier2_dual_sag_bag(
                st, root_path, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0),
                body_mesh_data, neck_mesh_data, z_split, vis_mat, rigid_mat,
            )
        else:
            _spawn_tier3_deformable_bag(
                st, root_path, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), mesh_data, vis_mat, deform_mat
            )

        st.SetDefaultPrim(st.GetPrimAtPath(root_path))
        st.GetRootLayer().Save()

    print("[OK] 독립 실험실 씬 및 3종 단품 프리셋 USD 저장 완료")


if __name__ == "__main__":
    build_trashbag_physics_lab(switch_viewport=True)
    install_cooperative_watcher()
