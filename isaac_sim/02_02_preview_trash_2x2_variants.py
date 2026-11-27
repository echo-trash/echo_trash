"""[2x2 단일 모델 외형 수치 비교 & 개별 선택 저장 스튜디오]

1. 상단 TARGET_MODEL ("Bag00" | "Bag02" | "Bag03" | "kr_bag") 1개를 고릅니다.
2. SLOT_STYLES ("00", "01", "10", "11")에 4가지 색상/불투명도/거칠기 수치를 적어 실행하면
   해당 모델 1종에 4가지 수치를 각각 적용해 Zone B (20.0, 2.5) 2x2 격자로 보여줍니다.
3. 마음에 드는 슬롯만 SAVE_SLOTS (예: ["01"])에 적어 재실행하면
   assets/props/selected_trash_variants.json 에 개별 저장됩니다.
"""

import asyncio
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import omni.kit.asset_converter as converter
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

# ============================================================
# 1. 테스트할 모델 1개 선택 & 저장 옵션
# ============================================================
TARGET_MODEL = "Bag02"  # "Bag00" | "Bag02" | "Bag03" | "kr_bag"
GRID_MODE = "5x3_palette"  # "5x3_palette" (5색 x 3투명도 병렬 비교) | "2x2_custom" (아래 SLOT_STYLES 4개 비교)

# 5가지 확정 색상 & 3가지 투명도 단계 (5x3_palette 모드용)
PALETTE_COLORS: Dict[str, Tuple[float, float, float]] = {
    "orange": (0.90, 0.35, 0.08),
    "sky": (0.35, 0.68, 0.92),
    "white": (0.92, 0.93, 0.95),
    "black": (0.04, 0.04, 0.05),
    "yellow": (0.92, 0.78, 0.12),
}
PALETTE_OPACITIES: List[float] = [1.00, 0.83, 0.65, 0.50, 0.35]

# 마음에 드는 슬롯만 저장할 때 입력 (예: ["white_100", "sky_78"], 안 할 땐 [])
SAVE_SLOTS: List[str] = []
SAVE_TAG_PREFIX = "pick"

# ============================================================
# 2. 선택한 모델 1개에 적용할 4가지 수치 조합 (2x2 격자)
# ============================================================
SLOT_STYLES: Dict[str, Dict] = {
    "00": {"tint_rgb": (0.95, 0.96, 0.97), "disconnect_base_tex": True, "opacity": 1.00, "roughness": 0.25},
    "01": {"tint_rgb": (0.95, 0.96, 0.97), "disconnect_base_tex": True, "opacity": 0.60, "roughness": 0.20},
    "10": {"tint_rgb": (0.94, 0.65, 0.74), "disconnect_base_tex": True, "opacity": 0.82, "roughness": 0.25},
    "11": {"tint_rgb": (0.58, 0.82, 0.96), "disconnect_base_tex": True, "opacity": 0.82, "roughness": 0.25},
}

# ============================================================
# 경로 및 스튜디오 배치 상수
# ============================================================
PACK_REL_DIR = "assets/props/trash_bags_pack"
GLTF_FILENAME = "scene.gltf"
CONVERTED_USD_NAME = "scene_converted.usd"
KR_BAG_REL_PATH = "assets/props/trashbag_2k.gltf/trashbag_tier1_sdf.usd"
SAVE_JSON_REL_PATH = "assets/props/selected_trash_variants.json"

STUDIO_ROOT_PATH = "/World/TrashVariants2x2"
ORIGIN_POS = (20.0, 2.5, 0.0)
GRID_SPACING_M = 0.55
TARGET_HEIGHT_M = 0.27

FOCUS_DEBUG_CAM = True
DEBUG_CAM_PATH = "/World/DebugCamRig/DebugCam"
DEBUG_CAM_OFFSET = (-3.60, 0.0, 2.25)


def _find_repo_root() -> Path:
    candidates: List[Path] = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[1])
    home = Path.home()
    candidates.extend([home / "echo_trash", home / "workspace" / "echo_trash"])
    for root in candidates:
        if (root / PACK_REL_DIR / GLTF_FILENAME).is_file():
            return root
    raise FileNotFoundError(f"'{PACK_REL_DIR}'를 찾을 수 없습니다.")


def _isolate_pack_submesh(root_prim: Usd.Prim, keyword: str) -> None:
    for p in Usd.PrimRange(root_prim):
        if p.IsA(UsdGeom.Mesh):
            if keyword.lower() not in p.GetName().lower():
                UsdGeom.Imageable(p).MakeInvisible()


def _set_shader_input(shader: UsdShade.Shader, name: str, val, val_type, disconnect: bool = False) -> None:
    inp = shader.GetInput(name)
    if not inp:
        inp = shader.CreateInput(name, val_type)
    if disconnect:
        inp.ClearSources()
    inp.Set(val)


def _apply_appearance(
    stage: Usd.Stage,
    slot_path: str,
    root_prim: Usd.Prim,
    submesh_keyword: str,
    tint_rgb: Optional[Tuple[float, float, float]],
    disconnect_base_tex: bool,
    opacity: Optional[float],
    roughness: Optional[float],
) -> None:
    """glTF MDL의 텍스처 알파=0 이슈를 피하기 위해, 색상/투명도 지정 시 UsdPreviewSurface를 생성해 직접 바인딩합니다."""
    if tint_rgb is None and opacity is None:
        return

    mat_path = f"{slot_path}/PreviewMat"
    mat = UsdShade.Material.Define(stage, mat_path)
    pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PBRShader")
    pbr.CreateIdAttr("UsdPreviewSurface")
    rgb = tint_rgb if tint_rgb is not None else (0.25, 0.25, 0.25)
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness if roughness is not None else 0.25))
    pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity if opacity is not None else 1.0))
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")

    for p in Usd.PrimRange(root_prim):
        if p.IsA(UsdGeom.Mesh):
            if submesh_keyword and submesh_keyword.lower() not in p.GetName().lower():
                continue
            UsdShade.MaterialBindingAPI.Apply(p).Bind(
                mat, UsdShade.Tokens.strongerThanDescendants
            )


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


def _build_slot_entries() -> List[Dict]:
    entries: List[Dict] = []
    if GRID_MODE == "5x3_palette":
        color_items = list(PALETTE_COLORS.items())
        r_mid = (len(PALETTE_OPACITIES) - 1) * 0.5
        c_mid = (len(color_items) - 1) * 0.5
        for r_idx, opacity in enumerate(PALETTE_OPACITIES):
            for c_idx, (cname, rgb) in enumerate(color_items):
                slot_key = f"{cname}_{int(round(opacity * 100))}"
                entries.append(
                    {
                        "slot_key": slot_key,
                        "grid_rc": (r_idx - r_mid, c_idx - c_mid),
                        "model": TARGET_MODEL,
                        "source": "kr_bag" if TARGET_MODEL == "kr_bag" else "pack",
                        "submesh_keyword": "" if TARGET_MODEL == "kr_bag" else TARGET_MODEL,
                        "target_height_m": TARGET_HEIGHT_M,
                        "tint_rgb": rgb,
                        "disconnect_base_tex": True,
                        "opacity": opacity,
                        "roughness": 0.25,
                    }
                )
        return entries

    for key in ("00", "01", "10", "11"):
        r, c = int(key[0]), int(key[1])
        entries.append(
            {
                "slot_key": key,
                "grid_rc": (r - 0.5, c - 0.5),
                "model": TARGET_MODEL,
                "source": "kr_bag" if TARGET_MODEL == "kr_bag" else "pack",
                "submesh_keyword": "" if TARGET_MODEL == "kr_bag" else TARGET_MODEL,
                "target_height_m": TARGET_HEIGHT_M,
                **SLOT_STYLES[key],
            }
        )
    return entries


def _save_selected_slots(repo_root: Path, entries: List[Dict]) -> None:
    if not SAVE_SLOTS:
        return
    out_file = repo_root / SAVE_JSON_REL_PATH
    saved: List[Dict] = []
    if out_file.is_file():
        try:
            saved = json.loads(out_file.read_text(encoding="utf-8"))
            if not isinstance(saved, list):
                saved = []
        except Exception:
            saved = []

    by_key = {e["slot_key"]: e for e in entries}
    for key in SAVE_SLOTS:
        if key not in by_key:
            print(f"[Variants2x2] 경고: 잘못된 슬롯 키 '{key}' 무시")
            continue
        item = dict(by_key[key])
        item["saved_name"] = f"{SAVE_TAG_PREFIX}_{item['model']}_op{int(item['opacity']*100)}_r{int(item['roughness']*100)}"
        saved.append(item)
        print(f"[Variants2x2] 선택 저장 추가: {item['saved_name']} (slot={key})")

    out_file.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Variants2x2] JSON 저장 완료 ({len(saved)}개 누적): {out_file}")


async def build_2x2_variants() -> None:
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        print("[Variants2x2] 열린 Stage가 없습니다. 먼저 01_env_setup_base.py를 실행하세요.")
        return

    repo_root = _find_repo_root()
    pack_dir = repo_root / PACK_REL_DIR
    pack_usd = pack_dir / CONVERTED_USD_NAME
    if not pack_usd.is_file():
        ctx = converter.AssetConverterContext()
        ctx.ignore_materials = False
        ctx.use_meter_as_world_unit = True
        task = converter.get_instance().create_converter_task(
            str(pack_dir / GLTF_FILENAME), str(pack_usd), None, ctx
        )
        ok = await task.wait_until_finished()
        if not ok:
            print(f"[Variants2x2] 변환 실패: {task.get_error_message()}")
            return

    kr_usd = repo_root / KR_BAG_REL_PATH
    entries = _build_slot_entries()
    print(f"[Variants2x2] 선택 모델='{TARGET_MODEL}' -> 4가지 수치 2x2 배치")

    if stage.GetPrimAtPath("/World/PreviewNewTrash").IsValid():
        stage.RemovePrim(Sdf.Path("/World/PreviewNewTrash"))
    if stage.GetPrimAtPath(STUDIO_ROOT_PATH).IsValid():
        stage.RemovePrim(Sdf.Path(STUDIO_ROOT_PATH))
    UsdGeom.Xform.Define(stage, STUDIO_ROOT_PATH)

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )

    for item in entries:
        r, c = item["grid_rc"]
        slot_x = ORIGIN_POS[0] + r * GRID_SPACING_M
        slot_y = ORIGIN_POS[1] + c * GRID_SPACING_M
        slot_z = ORIGIN_POS[2]

        slot_path = f"{STUDIO_ROOT_PATH}/Slot_{item['slot_key']}_{item['model']}"
        slot_xf = UsdGeom.Xform.Define(stage, slot_path)
        UsdGeom.XformCommonAPI(slot_xf.GetPrim()).SetTranslate(Gf.Vec3d(slot_x, slot_y, slot_z))

        model_path = f"{slot_path}/Model"
        model_prim = UsdGeom.Xform.Define(stage, model_path).GetPrim()
        ref_usd = pack_usd if item["source"] == "pack" else kr_usd
        model_prim.GetReferences().AddReference(str(ref_usd))

        if item["source"] == "pack":
            _isolate_pack_submesh(model_prim, item["submesh_keyword"])

        _apply_appearance(
            stage,
            slot_path,
            model_prim,
            item["submesh_keyword"],
            item.get("tint_rgb"),
            bool(item.get("disconnect_base_tex", False)),
            item.get("opacity"),
            item.get("roughness"),
        )

        m_xf = UsdGeom.Xformable(model_prim)
        m_xf.ClearXformOpOrder()
        t_op = m_xf.AddTranslateOp()
        s_op = m_xf.AddScaleOp()

        bbox_cache.Clear()
        bbox = bbox_cache.ComputeLocalBound(model_prim).ComputeAlignedRange()
        size = bbox.GetSize()
        scale_ratio = float(item["target_height_m"]) / max(float(size[2]), 1e-4)
        s_op.Set(Gf.Vec3f(scale_ratio, scale_ratio, scale_ratio))

        center = bbox.GetMidpoint()
        min_z = float(bbox.GetMin()[2])
        t_op.Set(Gf.Vec3d(-center[0] * scale_ratio, -center[1] * scale_ratio, -min_z * scale_ratio))

        print(
            f"  [Slot {item['slot_key']}] model={item['model']} | tint={item.get('tint_rgb')} | "
            f"opacity={item.get('opacity')} | rough={item.get('roughness')}"
        )

    _save_selected_slots(repo_root, entries)

    if FOCUS_DEBUG_CAM:
        cam_prim = stage.GetPrimAtPath(DEBUG_CAM_PATH)
        if cam_prim.IsValid():
            look_at = Gf.Vec3d(ORIGIN_POS[0], ORIGIN_POS[1], ORIGIN_POS[2] + 0.14)
            cam_pos = Gf.Vec3d(
                ORIGIN_POS[0] + DEBUG_CAM_OFFSET[0],
                ORIGIN_POS[1] + DEBUG_CAM_OFFSET[1],
                ORIGIN_POS[2] + DEBUG_CAM_OFFSET[2],
            )
            _set_camera_look_at(cam_prim, cam_pos, look_at)
            print("[Variants2x2] 디버그 카메라를 2x2 스튜디오 정면으로 이동했습니다.")


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    asyncio.ensure_future(build_2x2_variants())
