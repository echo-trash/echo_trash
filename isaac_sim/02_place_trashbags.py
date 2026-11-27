"""[2단계: 파트 전용 배치 — 종량제 쓰레기 봉투 배치]

이미 세팅된 Stage(/World)의 /World/TrashBags 그룹 아래에 종량제 봉투를 배치합니다.
- 다른 팀원의 로봇/복도 세팅과 충돌하지 않도록 /World/TrashBags 네임스페이스만 관리합니다.
- 상단 상수(TRASH_PLACEMENTS, COLLIDER_MODE, CLEAR_EXISTING_TRASHBAGS)를 수정해
  단독 테스트 위치 또는 복도 내 문 앞 위치에 여러 봉투를 배치할 수 있습니다.
"""

from pathlib import Path
from typing import Dict, List, Optional

import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

# ============================================================
# 상단 설정 상수
# ============================================================
TRASH_GROUP_PATH = "/World/TrashBags"
# 이미 Z-up, 미터(m) 단위로 실물 규격(~0.24 x 0.21 x 0.26 m) 정규화된 USD 사용
TRASH_ASSET_REL_PATH = "assets/props/trashbag_2k.gltf/trashbag_tier1_sdf.usd"

# "convexDecomposition" | "sdf" | "convexHull" 중 선택
COLLIDER_MODE = "convexDecomposition"
CLEAR_EXISTING_TRASHBAGS = True  # True면 기존 /World/TrashBags 아래를 비우고 새로 배치

DEFAULT_MASS_KG = 0.8
DEFAULT_SCALE = 1.0
BAG_STATIC_FRICTION = 0.85
BAG_DYNAMIC_FRICTION = 0.75
BAG_RESTITUTION = 0.02

# 배치할 종량제 봉투 목록 (원점 복도와 겹치지 않는 Zone B: x=20.0 구역 기본 사용)
TRASH_PLACEMENTS: List[Dict] = [
    {
        "name": "TrashBag_01",
        "pos": (20.0, 0.0, 0.002),
        "yaw_deg": 0.0,
        "mass_kg": DEFAULT_MASS_KG,
        "scale": DEFAULT_SCALE,
    },
]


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
        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
        )
        size = bbox_cache.ComputeWorldBound(bag_prim).ComputeAlignedRange().GetSize()
        print(
            f"[PlaceTrash] 배치 완료: {prim_path} | pos={pos} | "
            f"size_m={tuple(round(float(v), 3) for v in size)} | collider={collider_mode}"
        )
        placed_paths.append(prim_path)

    return placed_paths


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    place_trashbags()
