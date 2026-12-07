"""[02_06 카탈로그: 저장소 내 전체 쓰레기봉투 3D 모델 7종 일렬 비교 스폰]

기존 씬/타인 로봇을 건드리지 않고 SessionLayer의 /World/BagCatalog_P3 아래,
Zone B (20.0, 6.0, 0.0)에 모든 봉투 모델 7종을 높이 0.32m로 맞춰 나란히 띄웁니다:
  1. PolyHaven_Tier1      (trashbag_tier1_sdf.usd)
  2. FullTiedBag          (full-trash-bag-tied.usd)
  3. Part4_TiedBagModel   (m1013_20l_lift_snapshot.usd 내 TiedBagModel)
  4. Pack_Bag00           (trash_bags_pack/scene_converted.usd -> Bag00)
  5. Pack_Bag02           (trash_bags_pack/scene_converted.usd -> Bag02)
  6. Pack_Bag03           (trash_bags_pack/scene_converted.usd -> Bag03)
  7. Pack_Bag04           (trash_bags_pack/scene_converted.usd -> Bag04)
"""

import asyncio
import traceback
from pathlib import Path
from typing import List, Optional, Tuple

import omni.kit.app
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom

# ============================================================
# 상단 설정 상수
# ============================================================
CATALOG_GROUP_PATH = "/World/BagCatalog_P3"
CATALOG_CENTER_POS: Tuple[float, float, float] = (20.0, 6.0, 0.002)
SPACING_M = 0.55
TARGET_HEIGHT_M = 0.32

FOCUS_DEBUG_CAM = True
DEBUG_CAM_PATH = "/World/DebugCamRig/DebugCam"
DEBUG_CAM_EYE_OFFSET: Tuple[float, float, float] = (-2.80, 0.0, 1.35)


def _find_repo_root() -> Path:
    candidates: List[Path] = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[1])
    home = Path.home()
    candidates.extend([home / "echo_trash", home / "workspace" / "echo_trash"])
    for root in candidates:
        if (root / "assets/props").is_dir():
            return root
    raise FileNotFoundError("echo_trash 저장소 루트를 찾을 수 없습니다.")


def _set_camera_look_at(cam_prim: Usd.Prim, cam_pos: Gf.Vec3d, target_pos: Gf.Vec3d) -> None:
    forward = (target_pos - cam_pos).GetNormalized()
    world_up = Gf.Vec3d(0.0, 0.0, 1.0)
    right = Gf.Cross(forward, world_up).GetNormalized()
    up = Gf.Cross(right, forward).GetNormalized()
    mat = Gf.Matrix4d(
        right[0], right[1], right[2], 0.0,
        up[0], up[1], up[2], 0.0,
        -forward[0], -forward[1], -forward[2], 0.0,
        cam_pos[0], cam_pos[1], cam_pos[2], 1.0,
    )
    xf = UsdGeom.Xformable(cam_prim)
    ops = xf.GetOrderedXformOps()
    if len(ops) == 1 and ops[0].GetOpType() == UsdGeom.XformOp.TypeTransform:
        ops[0].Set(mat)
    else:
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(mat)


def _count_visible_tris(root_prim: Usd.Prim, only_mesh_key: Optional[str] = None) -> int:
    total = 0
    for p in Usd.PrimRange(root_prim):
        if p.IsA(UsdGeom.Mesh):
            name_low = p.GetName().lower()
            if only_mesh_key is not None:
                if only_mesh_key in name_low:
                    fvc = UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get()
                    if fvc:
                        total += len(fvc)
                else:
                    UsdGeom.Imageable(p).MakeInvisible()
            else:
                if "shadow" in name_low:
                    UsdGeom.Imageable(p).MakeInvisible()
                else:
                    fvc = UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get()
                    if fvc:
                        total += len(fvc)
    return total


async def preview_all_bag_models() -> None:
    repo_root = _find_repo_root()
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        print("[BagCatalog] 열린 Stage가 없습니다.")
        return

    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))

    if stage.GetPrimAtPath(CATALOG_GROUP_PATH).IsValid():
        stage.RemovePrim(Sdf.Path(CATALOG_GROUP_PATH))
        await omni.kit.app.get_app().next_update_async()

    UsdGeom.Xform.Define(stage, CATALOG_GROUP_PATH)

    pack_usd = str(repo_root / "assets/props/trash_bags_pack/scene_converted.usd")
    entries = [
        ("Bag_01_PolyHaven_Tier1", str(repo_root / "assets/props/trashbag_2k.gltf/trashbag_tier1_sdf.usd"), None, None),
        ("Bag_02_FullTiedBag", str(repo_root / "assets/props/full_trash_bag_tied/full-trash-bag-tied.usd"), None, None),
        (
            "Bag_03_Part4_TiedBagModel",
            str(repo_root / "isaac_sim/2fgp20_m1013/m1013_20l_lift_snapshot.usd"),
            "/World/CurvedGripper_TestBags/M1013_Row2/TiedBagModel",
            None,
        ),
        ("Bag_04_Pack_Bag00", pack_usd, None, "bag00"),
        ("Bag_05_Pack_Bag02", pack_usd, None, "bag02"),
        ("Bag_06_Pack_Bag03", pack_usd, None, "bag03"),
        ("Bag_07_Pack_Bag04", pack_usd, None, "bag04"),
    ]

    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    mid = (len(entries) - 1) * 0.5

    for idx, (label, usd_path, sub_prim, mesh_key) in enumerate(entries):
        if not Path(usd_path).is_file():
            print(f"[BagCatalog][SKIP] 파일 없음: {usd_path}")
            continue

        sx = CATALOG_CENTER_POS[0]
        sy = CATALOG_CENTER_POS[1] + (idx - mid) * SPACING_M
        sz = CATALOG_CENTER_POS[2]

        slot_path = f"{CATALOG_GROUP_PATH}/{label}"
        slot_prim = UsdGeom.Xform.Define(stage, slot_path).GetPrim()
        UsdGeom.XformCommonAPI(slot_prim).SetTranslate(Gf.Vec3d(sx, sy, sz))

        model_prim = UsdGeom.Xform.Define(stage, f"{slot_path}/Model").GetPrim()
        if sub_prim:
            model_prim.GetReferences().AddReference(usd_path, Sdf.Path(sub_prim))
        else:
            model_prim.GetReferences().AddReference(usd_path)

        tris = _count_visible_tris(model_prim, only_mesh_key=mesh_key)

        m_xf = UsdGeom.Xformable(model_prim)
        m_xf.ClearXformOpOrder()
        t_op = m_xf.AddTranslateOp()
        s_op = m_xf.AddScaleOp()

        bbox_cache.Clear()
        bbox = bbox_cache.ComputeLocalBound(model_prim).ComputeAlignedRange()
        size_xyz = bbox.GetSize()
        scale_ratio = TARGET_HEIGHT_M / max(float(size_xyz[2]), 1e-4)
        s_op.Set(Gf.Vec3f(scale_ratio, scale_ratio, scale_ratio))

        center = bbox.GetMidpoint()
        min_z = float(bbox.GetMin()[2])
        t_op.Set(Gf.Vec3d(-float(center[0]) * scale_ratio, -float(center[1]) * scale_ratio, -min_z * scale_ratio))
        print(f"[BagCatalog] {label}: y={sy:.2f}, tris={tris}, raw_z={float(size_xyz[2]):.3f}")

    if FOCUS_DEBUG_CAM:
        look_at = Gf.Vec3d(CATALOG_CENTER_POS[0], CATALOG_CENTER_POS[1], CATALOG_CENTER_POS[2] + 0.16)
        cam_pos = Gf.Vec3d(
            CATALOG_CENTER_POS[0] + DEBUG_CAM_EYE_OFFSET[0],
            CATALOG_CENTER_POS[1] + DEBUG_CAM_EYE_OFFSET[1],
            CATALOG_CENTER_POS[2] + DEBUG_CAM_EYE_OFFSET[2],
        )
        cam_prim = stage.GetPrimAtPath(DEBUG_CAM_PATH)
        if cam_prim.IsValid():
            _set_camera_look_at(cam_prim, cam_pos, look_at)
        try:
            from isaacsim.core.utils.viewports import set_camera_view
            set_camera_view(
                eye=[float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])],
                target=[float(look_at[0]), float(look_at[1]), float(look_at[2])],
            )
        except Exception:
            pass
        print("[BagCatalog] 7종 일렬 스폰 & 뷰포트 시점 이동 완료")


async def _run_safe() -> None:
    try:
        await preview_all_bag_models()
    except Exception:
        print("[BagCatalog][ERROR] 예외 발생:")
        traceback.print_exc()


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    asyncio.ensure_future(_run_safe())
