"""[순정 그리퍼 핑거 실물 연장(25~30cm 쓰레기 대응) · 일괄 스폰 · USD 내보내기]

기존 도형 부착 방식 대신, 각 그리퍼의 실제 핑거팁 자식 메쉬(Instanceable 해제 포함)를
base_link -> finger_link 실제 기하 방향(자동 계산)을 따라 길이를 늘리고
25~30cm급 20L 봉투를 감쌀 수 있도록 외측 개구폭을 확장합니다.

사용 방법 (VS Code Isaac Sim 원격 실행):
  - MODE = "showcase_all" : 구석(-20, 20, 0)에 [순정 vs 28cm 확장형] 나란히 배치 + 20L(5kg) 봉투 비교
  - MODE = "export_all"   : assets/robot/assembled/<모델>_extended_28cm.usd 저장
"""

import asyncio
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import omni.kit.app
import omni.kit.commands
import omni.usd
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

# ============================================================
# 1. 상단 설정 상수
# ============================================================
MODE = "showcase_all"  # "showcase_all" | "export_all"

GRIPPER_MODELS = ("robotiq_2f_140", "robotiq_3f", "onrobot_rg6", "onrobot_2fg14")
MODELS_TO_BUILD = list(GRIPPER_MODELS)

# 25~30cm 쓰레기 봉투 대응 핑거 확장 파라미터
TARGET_BAG_WIDTH_M = 0.28     # 목표 파지 대상 폭 (28cm)
FINGER_LENGTH_SCALE = 2.4     # 순정 핑거팁 메쉬 길이 방향 연장 배율
OUTWARD_SPREAD_M = 0.065      # 핑거당 바깥쪽 확장 오프셋 (양쪽 합 +13cm -> 총 ~27~30cm 개구)
OUTWARD_TILT_DEG = 10.0       # 바깥쪽으로 살짝 벌어지는 각도 (deg)

# 20L / 5kg 실물 규격 쓰레기 봉투 파라미터
BAG_ASSET_REL_PATH = "assets/props/trashbag_2k.gltf/trashbag_tier1_sdf.usd"
BAG_20L_SCALE = 1.40
BAG_20L_MASS_KG = 5.0

SHOWCASE_ORIGIN = (-20.0, 20.0, 0.0)
SHOWCASE_ROOT = "/World/CustomGripperShowcase"

GRIPPER_SPECS: Dict[str, Dict] = {
    "robotiq_2f_140": {
        "display_name": "Robotiq 2F-140",
        "source_type": "isaac_builtin",
        "rel_usd": "Isaac/Robots/Robotiq/2F-140/Robotiq_2F_140_physics_edit.usd",
        "base_link": "robotiq_base_link",
        "finger_links": ["left_inner_finger", "right_inner_finger"],
        "length_scale": 2.5,
        "spread_m": 0.065,
    },
    "robotiq_3f": {
        "display_name": "Robotiq 3-Finger",
        "source_type": "urdf_convert",
        "rel_urdf": "assets/robot/external/robotiq_3f_ros/robotiq_3f_gripper_visualization/cfg/robotiq-3f-gripper_articulated.urdf",
        "converted_usd": "assets/robot/external/robotiq_3f_converted.usd",
        "base_link": "palm",
        "finger_links": ["finger_1_link_3", "finger_2_link_3", "finger_middle_link_3"],
        "length_scale": 2.2,
        "spread_m": 0.055,
    },
    "onrobot_rg6": {
        "display_name": "OnRobot RG6",
        "source_type": "external_usd",
        "rel_usd": "assets/robot/external/onrobot-isaacsim/assets/onrobot_rg6/simready_usd/onrobot_rg6.usda",
        "base_link": "Geometry/base_link",
        "finger_links": ["Geometry/left_finger_tip_link", "Geometry/right_finger_tip_link"],
        "length_scale": 2.3,
        "spread_m": 0.060,
    },
    "onrobot_2fg14": {
        "display_name": "OnRobot 2FG14",
        "source_type": "external_usd",
        "rel_usd": "assets/robot/external/onrobot-isaacsim/assets/onrobot_2fg14/simready_usd/onrobot_2fg14.usda",
        "base_link": "Geometry/base_link",
        "finger_links": ["Geometry/left_fingertip_link", "Geometry/right_fingertip_link"],
        "length_scale": 2.6,
        "spread_m": 0.085,
    },
}


# ============================================================
# 2. 경로 탐색 & 에셋 로드 유틸
# ============================================================
def _find_repo_root() -> Optional[Path]:
    candidates: List[Path] = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[1])
    home = Path.home()
    candidates.extend([home / "echo_trash", home / "workspace" / "echo_trash"])
    for root in candidates:
        if (root / "assets").is_dir() and (root / "isaac_sim").is_dir():
            return root
    return None


def _resolve_gripper_usd(model_key: str, repo_root: Optional[Path]) -> str:
    spec = GRIPPER_SPECS[model_key]
    src_type = spec["source_type"]

    if src_type == "isaac_builtin":
        assets_root = get_assets_root_path()
        if not assets_root:
            raise RuntimeError("Isaac Sim ASSETS_ROOT를 찾을 수 없습니다.")
        return f"{assets_root}/{spec['rel_usd']}"

    if repo_root is None:
        raise FileNotFoundError(f"[{model_key}] 원격 PC에 echo_trash 레포 폴더가 없습니다.")

    if src_type == "external_usd":
        usd_path = repo_root / spec["rel_usd"]
        if not usd_path.is_file():
            raise FileNotFoundError(
                f"[{model_key}] 에셋 없음: {usd_path} (MSI에서 'bash scripts/fetch_gripper_assets.sh' 실행 필요)"
            )
        return str(usd_path)

    if src_type == "urdf_convert":
        converted_usd = repo_root / spec["converted_usd"]
        if converted_usd.is_file():
            return str(converted_usd)
        urdf_path = repo_root / spec["rel_urdf"]
        if not urdf_path.is_file():
            raise FileNotFoundError(
                f"[{model_key}] URDF 없음: {urdf_path} (MSI에서 'bash scripts/fetch_gripper_assets.sh' 실행 필요)"
            )
        converted_usd.parent.mkdir(parents=True, exist_ok=True)
        _, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
        import_config.merge_fixed_joints = False
        import_config.fix_base = False
        import_config.make_default_prim = True
        import_config.create_physics_scene = False
        import_config.self_collision = False
        omni.kit.commands.execute(
            "URDFParseAndImportFile",
            urdf_path=str(urdf_path),
            import_config=import_config,
            dest_path=str(converted_usd),
        )
        return str(converted_usd)

    raise ValueError(f"알 수 없는 source_type: {src_type}")


def _find_prim_by_rel_or_name(stage: Usd.Stage, root_path: str, rel_path: str) -> Optional[Usd.Prim]:
    exact = stage.GetPrimAtPath(f"{root_path}/{rel_path}")
    if exact.IsValid():
        return exact
    target_name = rel_path.split("/")[-1]
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        if prim.GetName() == target_name:
            return prim
    return None


def _world_pos(prim: Usd.Prim) -> Gf.Vec3d:
    mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return mat.ExtractTranslation()


def _extend_existing_finger_meshes(
    stage: Usd.Stage,
    base_prim: Usd.Prim,
    finger_prims: List[Usd.Prim],
    length_scale: float,
    spread_m: float,
) -> int:
    """그리퍼의 실제 base_link -> finger_links 벡터로 정방향을 자동 계산해
    순정 핑거팁 자식 메쉬의 길이를 늘리고 바깥쪽으로 벌려 25~30cm 대응 크기로 확장합니다."""
    if not finger_prims:
        return 0

    base_pos = _world_pos(base_prim)
    finger_positions = [_world_pos(p) for p in finger_prims]
    center_pos = sum(finger_positions, Gf.Vec3d(0.0, 0.0, 0.0)) / float(len(finger_positions))

    # 그리퍼 전방(손끝이 뻗는 방향): base_link -> 핑거 중심
    extend_world = (center_pos - base_pos)
    if extend_world.GetLength() < 1e-5:
        extend_world = Gf.Vec3d(0.0, 0.0, -1.0)
    else:
        extend_world.Normalize()

    modified_count = 0
    for f_prim, f_pos in zip(finger_prims, finger_positions):
        # 중심축 -> 현재 핑거 바깥쪽 방향(수평 성분)
        radial = f_pos - center_pos
        radial_perp = radial - extend_world * Gf.Dot(radial, extend_world)
        if radial_perp.GetLength() < 1e-5:
            outward_world = Gf.Vec3d(1.0, 0.0, 0.0)
        else:
            outward_world = radial_perp.GetNormalized()

        # 핑거 링크 월드 회전 행렬의 역변환으로 로컬 축 계산 (USD row-vector 규약)
        f_world_mat = UsdGeom.Xformable(f_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        inv_rot = f_world_mat.ExtractRotationMatrix().GetTranspose()
        extend_local = (extend_world * inv_rot).GetNormalized()
        outward_local = (outward_world * inv_rot).GetNormalized()

        # 가장 큰 로컬 축 성분(X/Y/Z)을 길이 연장 축으로 선택
        abs_xyz = [abs(extend_local[0]), abs(extend_local[1]), abs(extend_local[2])]
        major_idx = abs_xyz.index(max(abs_xyz))
        scale_vec = [1.0, 1.0, 1.0]
        scale_vec[major_idx] = length_scale

        # 바깥쪽 벌림 각도 회전축 (extend × outward)
        tilt_axis = Gf.Cross(extend_local, outward_local)
        if tilt_axis.GetLength() > 1e-5:
            tilt_axis.Normalize()

        # 직계 자식 Xform/Mesh(순정 핑거팁·패드)에 대해 instanceable 해제 후 연장·확장 적용
        children = [c for c in f_prim.GetChildren() if c.IsA(UsdGeom.Imageable)]
        if not children:
            continue

        # 핑거 길이가 늘어난 만큼 손끝 방향으로도 절반 보정 이동해 연결부 틈 방지
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        f_box = bbox_cache.ComputeLocalBound(f_prim).ComputeAlignedBox()
        f_size = f_box.GetSize()
        orig_len = max(float(f_size[major_idx]), 0.04)
        shift_along_extend = extend_local * (orig_len * (length_scale - 1.0) * 0.35)
        shift_outward = outward_local * spread_m

        for child in children:
            if child.IsInstanceable():
                child.SetInstanceable(False)

            xf = UsdGeom.Xformable(child)
            # 기존 트랜스폼을 유지한 채 바깥쪽 오프셋 + 길이 스케일 추가
            xf.AddTranslateOp(opSuffix="ext_offset").Set(shift_outward + shift_along_extend)
            if tilt_axis.GetLength() > 1e-5:
                rot_q = Gf.Rotation(tilt_axis, OUTWARD_TILT_DEG).GetQuat()
                xf.AddOrientOp(opSuffix="ext_tilt").Set(
                    Gf.Quatf(float(rot_q.GetReal()), Gf.Vec3f(*rot_q.GetImaginary()))
                )
            xf.AddScaleOp(opSuffix="ext_scale").Set(Gf.Vec3f(*scale_vec))

        modified_count += 1

    return modified_count


def build_gripper_on_stage(
    stage: Usd.Stage,
    prim_path: str,
    model_key: str,
    extended: bool,
    position: Tuple[float, float, float],
    orientation_euler_deg: Tuple[float, float, float] = (0.0, 180.0, 0.0),
) -> Usd.Prim:
    repo_root = _find_repo_root()
    usd_path = _resolve_gripper_usd(model_key, repo_root)
    spec = GRIPPER_SPECS[model_key]

    if stage.GetPrimAtPath(prim_path).IsValid():
        stage.RemovePrim(Sdf.Path(prim_path))

    add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
    g_prim = stage.GetPrimAtPath(prim_path)

    xf = UsdGeom.Xformable(g_prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*position))
    xf.AddRotateXYZOp().Set(Gf.Vec3f(*orientation_euler_deg))

    if extended:
        base_prim = _find_prim_by_rel_or_name(stage, prim_path, spec["base_link"]) or g_prim
        finger_prims = []
        for link_rel in spec["finger_links"]:
            lp = _find_prim_by_rel_or_name(stage, prim_path, link_rel)
            if lp is not None:
                finger_prims.append(lp)

        cnt = _extend_existing_finger_meshes(
            stage=stage,
            base_prim=base_prim,
            finger_prims=finger_prims,
            length_scale=spec["length_scale"],
            spread_m=spec["spread_m"],
        )
        print(f"[GripperExt] {spec['display_name']} 확장 완료 (핑거 {cnt}/{len(spec['finger_links'])}개) -> {prim_path}")
    else:
        print(f"[GripperOrig] {spec['display_name']} 순정 로드 -> {prim_path}")

    return g_prim


# ============================================================
# 3. 씬 환경 & 실행 모드
# ============================================================
def _ensure_basic_stage_env(stage: Usd.Stage) -> None:
    if not stage.GetPrimAtPath("/World/physicsScene").IsValid():
        scene = UsdPhysics.Scene.Define(stage, "/World/physicsScene")
        scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr().Set(9.81)
        PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateSolverTypeAttr().Set("TGS")

    if not stage.GetPrimAtPath("/World/EvenDomeLight").IsValid():
        UsdLux.DomeLight.Define(stage, "/World/EvenDomeLight").CreateIntensityAttr().Set(650.0)

    if not stage.GetPrimAtPath("/World/GroundPlane").IsValid() and not stage.GetPrimAtPath("/World/defaultGroundPlane").IsValid():
        ground = UsdGeom.Mesh.Define(stage, "/World/GroundPlane")
        ground.CreatePointsAttr([(-30, -30, 0), (30, -30, 0), (30, 30, 0), (-30, 30, 0)])
        ground.CreateFaceVertexCountsAttr([4])
        ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        ground.CreateNormalsAttr([(0, 0, 1)] * 4)
        UsdPhysics.CollisionAPI.Apply(ground.GetPrim())


def _spawn_20l_bag(stage: Usd.Stage, prim_path: str, pos_xyz: tuple) -> Usd.Prim:
    repo_root = _find_repo_root()
    if repo_root is None:
        raise FileNotFoundError("레포 루트를 찾지 못해 봉투 에셋을 스폰할 수 없습니다.")
    bag_usd = repo_root / BAG_ASSET_REL_PATH
    if not bag_usd.is_file():
        raise FileNotFoundError(f"봉투 에셋 없음: {bag_usd}")

    if stage.GetPrimAtPath(prim_path).IsValid():
        stage.RemovePrim(Sdf.Path(prim_path))

    xf = UsdGeom.Xform.Define(stage, prim_path)
    prim = xf.GetPrim()
    prim.GetReferences().AddReference(str(bag_usd))

    xformable = UsdGeom.Xformable(prim)
    xformable.ClearXformOpOrder()
    xformable.AddTranslateOp().Set(Gf.Vec3d(*pos_xyz))
    xformable.AddScaleOp().Set(Gf.Vec3f(BAG_20L_SCALE, BAG_20L_SCALE, BAG_20L_SCALE))

    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(BAG_20L_MASS_KG)
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexDecomposition")
    return prim


def run_showcase_all(stage: Usd.Stage) -> None:
    """구석(-20, 20, 0)에 [순정] vs [28cm 확장형]을 나란히 배치해 차이를 비교합니다."""
    if stage.GetPrimAtPath(SHOWCASE_ROOT).IsValid():
        stage.RemovePrim(Sdf.Path(SHOWCASE_ROOT))
    UsdGeom.Xform.Define(stage, SHOWCASE_ROOT)

    ox, oy, oz = SHOWCASE_ORIGIN
    try:
        _spawn_20l_bag(stage, f"{SHOWCASE_ROOT}/RefBag_20L_5kg", (ox - 0.75, oy, oz + 0.005))
    except FileNotFoundError as exc:
        print(f"[Showcase][WARN] 비교 봉투 생략: {exc}")

    success_cnt = 0
    for row, model_key in enumerate(MODELS_TO_BUILD):
        for col, (suffix, is_ext) in enumerate([("original", False), ("extended_28cm", True)]):
            prim_path = f"{SHOWCASE_ROOT}/{model_key}_{suffix}"
            pos = (ox + col * 0.65, oy + row * 0.65, oz + 0.50)
            try:
                build_gripper_on_stage(
                    stage=stage,
                    prim_path=prim_path,
                    model_key=model_key,
                    extended=is_ext,
                    position=pos,
                    orientation_euler_deg=(0.0, 180.0, 0.0),
                )
                success_cnt += 1
            except FileNotFoundError as exc:
                print(f"[Showcase][SKIP] {model_key}_{suffix}: {exc}")
            except Exception as exc:
                print(f"[Showcase][ERR] {model_key}_{suffix}: {exc}")

    print(f"[Showcase] 완료: {success_cnt}개 그리퍼 스폰 -> {SHOWCASE_ROOT} (위치: {SHOWCASE_ORIGIN})")


def run_export_all() -> None:
    repo_root = _find_repo_root()
    if repo_root is None:
        raise FileNotFoundError("레포 루트를 찾지 못해 USD 내보내기를 수행할 수 없습니다.")
    out_dir = repo_root / "assets" / "robot" / "assembled"
    out_dir.mkdir(parents=True, exist_ok=True)

    exported = 0
    for model_key in MODELS_TO_BUILD:
        try:
            out_file = out_dir / f"{model_key}_extended_28cm.usd"
            temp_stage = Usd.Stage.CreateInMemory()
            UsdGeom.SetStageUpAxis(temp_stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(temp_stage, 1.0)
            root_prim = UsdGeom.Xform.Define(temp_stage, "/Gripper").GetPrim()
            temp_stage.SetDefaultPrim(root_prim)
            build_gripper_on_stage(
                stage=temp_stage,
                prim_path="/Gripper",
                model_key=model_key,
                extended=True,
                position=(0.0, 0.0, 0.0),
                orientation_euler_deg=(0.0, 0.0, 0.0),
            )
            temp_stage.GetRootLayer().Export(str(out_file))
            print(f"[Export] 저장 완료: {out_file}")
            exported += 1
        except FileNotFoundError as exc:
            print(f"[Export][SKIP] {model_key}: {exc}")
        except Exception as exc:
            print(f"[Export][ERR] {model_key}: {exc}")
    print(f"[Export] 총 {exported}개 USD 저장 완료 -> {out_dir}")


async def main() -> None:
    try:
        ctx = omni.usd.get_context()
        stage = ctx.get_stage()
        if stage is None:
            ctx.new_stage()
            stage = ctx.get_stage()
        _ensure_basic_stage_env(stage)

        if MODE == "showcase_all":
            run_showcase_all(stage)
        elif MODE == "export_all":
            run_export_all()
        else:
            print(f"[오류] 알 수 없는 MODE: {MODE}")
    except Exception:
        print("[CustomGripper][ERROR]", traceback.format_exc())


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    asyncio.ensure_future(main())
