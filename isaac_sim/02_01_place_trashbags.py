"""[2단계: 파트 전용 배치 — 종량제 쓰레기 봉투 배치]

이미 세팅된 Stage(/World)의 /World/TrashBags 그룹 아래에 종량제 봉투를 배치합니다.
- 다른 팀원의 로봇/복도 세팅과 충돌하지 않도록 /World/TrashBags 네임스페이스만 관리합니다.
- 상단 상수(TRASH_PLACEMENTS, COLLIDER_MODE, CLEAR_EXISTING_TRASHBAGS)를 수정해
  단독 테스트 위치 또는 복도 내 문 앞 위치에 여러 봉투를 배치할 수 있습니다.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

# ============================================================
# 상단 설정 상수
# ============================================================
TRASH_GROUP_PATH = "/World/TrashBags"
# 이미 Z-up, 미터(m) 단위로 실물 규격(~0.24 x 0.21 x 0.26 m) 정규화된 USD 사용
TRASH_ASSET_REL_PATH = "assets/props/trashbag_2k.gltf/trashbag_tier1_sdf.usd"
PRESETS_REL_PATH = "assets/props/trashbag_color_presets.json"

# "corridor" (복도 내 다중 외형 배치) | "zone_b" (독립 테스트 구역 1개 배치)
PLACEMENT_MODE = "corridor"

# "convexDecomposition" | "sdf" | "convexHull" 중 선택
COLLIDER_MODE = "convexDecomposition"
CLEAR_EXISTING_TRASHBAGS = True  # True면 기존 /World/TrashBags 아래를 비우고 새로 배치

DEFAULT_MASS_KG = 0.8
DEFAULT_SCALE = 1.0
BAG_STATIC_FRICTION = 0.85
BAG_DYNAMIC_FRICTION = 0.75
BAG_RESTITUTION = 0.02

# 복도 내 다양한 외형(색상·크기·각도) 데이터 확보용 배치 목록 (복도 카펫 z ≈ 0.015m)
CORRIDOR_PLACEMENTS: List[Dict] = [
    {
        "name": "TrashBag_Door2_White20L",
        "pos": (-5.97, 3.33, 0.015),
        "yaw_deg": 15.0,
        "mass_kg": 0.9,
        "scale": 1.0,
        "preset": "kr_white_20l",
    },
    {
        "name": "TrashBag_MidL_Pink20L",
        "pos": (-2.20, 3.30, 0.015),
        "yaw_deg": -35.0,
        "mass_kg": 0.85,
        "scale": 0.95,
        "preset": "kr_pink_20l",
    },
    {
        "name": "TrashBag_MidR_Sky10L",
        "pos": (1.60, 2.15, 0.015),
        "yaw_deg": 70.0,
        "mass_kg": 0.55,
        "scale": 0.82,
        "preset": "kr_sky_10l",
    },
    {
        "name": "TrashBag_Inner_Yellow5L",
        "pos": (5.00, 3.25, 0.015),
        "yaw_deg": 125.0,
        "mass_kg": 0.35,
        "scale": 0.68,
        "preset": "kr_yellow_5l",
    },
]

# 단독 테스트용 Zone B (원점 복도와 20m 이격)
ZONE_B_PLACEMENTS: List[Dict] = [
    {
        "name": "TrashBag_01",
        "pos": (20.0, 0.0, 0.002),
        "yaw_deg": 0.0,
        "mass_kg": DEFAULT_MASS_KG,
        "scale": DEFAULT_SCALE,
        "preset": "kr_white_20l",
    },
]

TRASH_PLACEMENTS: List[Dict] = (
    CORRIDOR_PLACEMENTS if PLACEMENT_MODE == "corridor" else ZONE_B_PLACEMENTS
)


def _find_repo_root() -> Path:
    """VS Code 원격 실행(__file__ 없음)까지 고려해 echo_trash 루트를 찾습니다."""
    candidates: List[Path] = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[1])
    home = Path.home()
    candidates.extend([home / "echo_trash", home / "workspace" / "echo_trash"])
    for root in candidates:
        if (root / TRASH_ASSET_REL_PATH).is_file():
            return root
    raise FileNotFoundError(
        f"'{TRASH_ASSET_REL_PATH}'를 찾을 수 없습니다. 확인한 경로: {[str(c) for c in candidates]}"
    )


def _ensure_bag_physics_material(stage: Usd.Stage) -> str:
    """봉투 마찰 특성이 과도한 튕김 없이 파지되도록 전용 PhysicsMaterial을 생성합니다."""
    mat_path = f"{TRASH_GROUP_PATH}/BagPhysicsMat"
    if not stage.GetPrimAtPath(mat_path).IsValid():
        mat = UsdShade.Material.Define(stage, mat_path)
        phys_mat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        phys_mat.CreateStaticFrictionAttr(BAG_STATIC_FRICTION)
        phys_mat.CreateDynamicFrictionAttr(BAG_DYNAMIC_FRICTION)
        phys_mat.CreateRestitutionAttr(BAG_RESTITUTION)
    return mat_path


def _apply_collider_and_material(bag_prim: Usd.Prim, collider_mode: str, mat_path: str) -> None:
    """봉투 하위 Mesh들에 지정한 Collider 근사 방식과 물리 재질을 바인딩합니다."""
    stage = bag_prim.GetStage()
    mat_prim = stage.GetPrimAtPath(mat_path)
    mat_binding = UsdShade.Material(mat_prim)

    for prim in Usd.PrimRange(bag_prim):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        col_api = UsdPhysics.CollisionAPI.Apply(prim)
        col_api.CreateCollisionEnabledAttr(True)
        mesh_col = UsdPhysics.MeshCollisionAPI.Apply(prim)
        mesh_col.CreateApproximationAttr(collider_mode)

        if collider_mode == "sdf":
            sdf_api = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim)
            sdf_api.CreateSdfResolutionAttr(128)

        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            mat_binding,
            UsdShade.Tokens.weakerThanDescendants,
            "physics",
        )


def _load_color_presets(repo_root: Path) -> Dict[str, Tuple[float, float, float]]:
    """trashbag_color_presets.json에서 프리셋별 RGB 색상을 로드합니다."""
    presets_file = repo_root / PRESETS_REL_PATH
    if not presets_file.is_file():
        return {}
    data = json.loads(presets_file.read_text(encoding="utf-8"))
    out: Dict[str, Tuple[float, float, float]] = {}
    for key, val in data.get("presets", {}).items():
        rgb = val.get("rgb")
        if isinstance(rgb, list) and len(rgb) == 3:
            out[key] = (float(rgb[0]), float(rgb[1]), float(rgb[2]))
    return out


def _apply_visual_preset(bag_prim: Usd.Prim, rgb: Optional[Tuple[float, float, float]]) -> None:
    """봉투 내부 TrashbagVisualMat의 diffuseColor를 프리셋 색상으로 변경(주름 NormalTex 유지)."""
    if rgb is None:
        return
    for prim in Usd.PrimRange(bag_prim):
        if not prim.IsA(UsdShade.Shader):
            continue
        if prim.GetName() == "PBRShader":
            shader = UsdShade.Shader(prim)
            diff_in = shader.GetInput("diffuseColor")
            if diff_in:
                diff_in.ClearSources()
                diff_in.Set(Gf.Vec3f(*rgb))


def place_trashbags(
    placements: Optional[List[Dict]] = None,
    collider_mode: str = COLLIDER_MODE,
    clear_existing: bool = CLEAR_EXISTING_TRASHBAGS,
) -> List[str]:
    """지정된 좌표 목록에 종량제 봉투들을 배치하고 생성/유지된 프림 경로를 반환합니다."""
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("열린 Stage가 없습니다. 먼저 01_env_setup_base.py를 실행하세요.")

    if not stage.GetPrimAtPath("/World").IsValid():
        UsdGeom.Xform.Define(stage, "/World")

    if clear_existing and stage.GetPrimAtPath(TRASH_GROUP_PATH).IsValid():
        stage.RemovePrim(Sdf.Path(TRASH_GROUP_PATH))
        print(f"[PlaceTrash] 기존 그룹 제거 후 재성성: {TRASH_GROUP_PATH}")

    if not stage.GetPrimAtPath(TRASH_GROUP_PATH).IsValid():
        UsdGeom.Xform.Define(stage, TRASH_GROUP_PATH)

    repo_root = _find_repo_root()
    bag_usd = repo_root / TRASH_ASSET_REL_PATH
    color_presets = _load_color_presets(repo_root)
    mat_path = _ensure_bag_physics_material(stage)

    targets = placements if placements is not None else TRASH_PLACEMENTS
    placed_paths: List[str] = []

    for item in targets:
        name = item["name"]
        prim_path = f"{TRASH_GROUP_PATH}/{name}"
        if stage.GetPrimAtPath(prim_path).IsValid():
            print(f"[PlaceTrash] 이미 존재하여 유지: {prim_path}")
            placed_paths.append(prim_path)
            continue

        pos = tuple(float(v) for v in item["pos"])
        yaw_deg = float(item.get("yaw_deg", 0.0))
        mass_kg = float(item.get("mass_kg", DEFAULT_MASS_KG))
        scale = float(item.get("scale", DEFAULT_SCALE))
        preset_key = item.get("preset")
        rgb = color_presets.get(preset_key) if preset_key else None

        bag_xf = UsdGeom.Xform.Define(stage, prim_path)
        bag_prim = bag_xf.GetPrim()
        bag_prim.GetReferences().AddReference(str(bag_usd))

        xapi = UsdGeom.XformCommonAPI(bag_prim)
        xapi.SetTranslate(Gf.Vec3d(*pos))
        xapi.SetRotate(Gf.Vec3f(0.0, 0.0, yaw_deg))
        xapi.SetScale(Gf.Vec3f(scale, scale, scale))

        rb = UsdPhysics.RigidBodyAPI.Apply(bag_prim)
        rb.CreateRigidBodyEnabledAttr(True)
        physx_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(bag_prim)
        physx_rb.CreateSolverPositionIterationCountAttr(16)
        physx_rb.CreateSolverVelocityIterationCountAttr(4)

        mass_api = UsdPhysics.MassAPI.Apply(bag_prim)
        mass_api.CreateMassAttr(mass_kg)

        _apply_collider_and_material(bag_prim, collider_mode, mat_path)
        _apply_visual_preset(bag_prim, rgb)
        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
        )
        size = bbox_cache.ComputeWorldBound(bag_prim).ComputeAlignedRange().GetSize()
        print(
            f"[PlaceTrash] 배치 완료: {prim_path} | preset={preset_key} | pos={pos} | "
            f"size_m={tuple(round(float(v), 3) for v in size)}"
        )
        placed_paths.append(prim_path)

    return placed_paths


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    place_trashbags()
