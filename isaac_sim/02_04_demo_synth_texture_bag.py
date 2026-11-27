"""[02_04 데모: 실제 라벨 + 숫자 폴더 가중치 내부 아이템 합성 텍스처 3종 생성 & 3D 배치]

1. assets/props/trash_synth_assets/labels/ 와 inner_items/<가중치>/ 를 읽어
   서로 다른 색상·라벨·시드로 3장의 원통형 합성 텍스처를 생성합니다.
2. Zone B (20.0, 2.5) 바닥에 3개의 Bag02 봉투를 나란히 띄워 확인합니다.
   (로컬 터미널에서 실행 시 텍스처 PNG 3장만 생성하고 종료합니다.)
"""

import asyncio
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    import omni.kit.app
    import omni.kit.asset_converter as converter
    import omni.usd
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    HAS_ISAAC = True
except ImportError:
    HAS_ISAAC = False

# ============================================================
# 상단 설정 상수
# ============================================================
PACK_REL_DIR = "assets/props/trash_bags_pack"
SYNTH_ASSETS_REL_DIR = "assets/props/trash_synth_assets"
GLTF_FILENAME = "scene.gltf"
CONVERTED_USD_NAME = "scene_converted.usd"

DEMO_GROUP_PATH = "/World/DemoSynthBags"
DEMO_ORIGIN_POS = (20.0, 2.5, 0.0)
SPACING_M = 0.65
TARGET_HEIGHT_M = 0.28

INNER_BLUR_RADIUS = 5.0
INNER_SPRITE_COUNT = 420
INNER_DESATURATE_FACTOR = 0.72
LABEL_CENTER_Y_RATIO = 0.66
LABEL_TARGET_WIDTH_PX = 165
SUBDIVIDE_LEVELS = 2
DEFAULT_ROOT_ITEM_WEIGHT = 1.0
# Isaac Sim 실행 중 기존 텍스처를 덮어쓰면 파일 감시 스레드와 충돌할 수 있어,
# 이미 생성된 PNG가 있을 때는 재사용합니다. (새로 뽑고 싶을 때만 True)
REGENERATE_TEXTURES_IN_ISAAC = False

# 생성할 3가지 샘플 조합
DEMO_SAMPLES: List[Dict] = [
    {
        "name": "Bag_01_White_20L",
        "out_png": "demo_synth_01_white.png",
        "base_rgb": (238, 242, 246),
        "label_hint": "incheon_20L_black",
        "inner_strength": 0.58,
        "seed": 101,
    },
    {
        "name": "Bag_02_Sky_10L",
        "out_png": "demo_synth_02_sky.png",
        "base_rgb": (155, 208, 238),
        "label_hint": "incheon_10L_blue",
        "inner_strength": 0.52,
        "seed": 202,
    },
    {
        "name": "Bag_03_Orange_30L",
        "out_png": "demo_synth_03_orange.png",
        "base_rgb": (240, 148, 68),
        "label_hint": "incheon_30L_brown",
        "inner_strength": 0.52,
        "seed": 303,
    },
]

FOCUS_DEBUG_CAM = True
DEBUG_CAM_PATH = "/World/DebugCamRig/DebugCam"
DEBUG_CAM_OFFSET = (-1.55, 0.0, 0.85)


def _find_pack_dir() -> Path:
    candidates: List[Path] = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[1])
    home = Path.home()
    candidates.extend([home / "echo_trash", home / "workspace" / "echo_trash"])
    for root in candidates:
        p = root / PACK_REL_DIR
        if (p / GLTF_FILENAME).is_file():
            return p
    raise FileNotFoundError(f"'{PACK_REL_DIR}'를 찾을 수 없습니다.")


def _load_weighted_inner_items(inner_root: Path) -> Tuple[List[Image.Image], List[float]]:
    sprites: List[Image.Image] = []
    weights: List[float] = []
    if not inner_root.is_dir():
        return sprites, weights

    for sub in sorted(inner_root.iterdir()):
        if sub.is_dir():
            try:
                w_val = float(sub.name)
            except ValueError:
                continue
            if w_val > 0:
                pngs = sorted(sub.glob("*.png"))
                if pngs:
                    per_item_w = w_val / len(pngs)
                    for p in pngs:
                        sprites.append(Image.open(p).convert("RGBA"))
                        weights.append(per_item_w)
    for p in sorted(inner_root.glob("*.png")):
        sprites.append(Image.open(p).convert("RGBA"))
        weights.append(DEFAULT_ROOT_ITEM_WEIGHT)
    return sprites, weights


def synthesize_bag_texture(pack_dir: Path, sample: Dict, force_regen: bool = True) -> Path:
    """지정된 샘플 설정(색상·라벨·시드·비침 강도)으로 1024x512 합성 PNG를 생성합니다."""
    synth_dir = pack_dir / "textures_synth"
    synth_dir.mkdir(parents=True, exist_ok=True)
    out_path = synth_dir / sample["out_png"]
    if not force_regen and out_path.is_file():
        print(f"[DemoSynth] 기존 텍스처 재사용: {out_path.name}")
        return out_path

    repo_root = pack_dir.parents[2]
    synth_assets_dir = repo_root / SYNTH_ASSETS_REL_DIR
    label_files = sorted((synth_assets_dir / "labels").glob("*.png"))
    sprites, weights = _load_weighted_inner_items(synth_assets_dir / "inner_items")

    w, h = 1024, 512
    rng = random.Random(sample["seed"])
    base_rgb: Tuple[int, int, int] = sample["base_rgb"]

    # 1) 내부 쓰레기 레이어 (작고 촘촘하게 채운 뒤 부드럽게 블러 + 채도 완화)
    inner_img = Image.new("RGBA", (w, h), (*base_rgb, 255))
    if sprites:
        chosen = rng.choices(sprites, weights=weights, k=INNER_SPRITE_COUNT)
        for sp in chosen:
            target_sz = rng.randint(24, 54)
            ratio = target_sz / max(sp.width, sp.height, 1)
            sx = ratio * rng.uniform(0.75, 1.25)
            sy = ratio * rng.uniform(0.75, 1.25)
            sp_rs = sp.resize(
                (max(14, int(sp.width * sx)), max(14, int(sp.height * sy))),
                Image.BILINEAR,
            ).rotate(rng.uniform(0, 360), expand=True, resample=Image.BILINEAR)
            cx = rng.randint(0, w)
            cy = rng.randint(int(h * 0.30), int(h * 0.95))
            for ox in (-w, 0, w):
                inner_img.alpha_composite(sp_rs, (cx + ox - sp_rs.width // 2, cy - sp_rs.height // 2))
        inner_rgb = inner_img.convert("RGB")
    else:
        inner_rgb = Image.new("RGB", (w, h), base_rgb)

    inner_blur = inner_rgb.filter(ImageFilter.GaussianBlur(radius=INNER_BLUR_RADIUS))
    inner_arr = np.asarray(inner_blur, dtype=np.float32)
    # 비닐을 투과할 때 원색이 죽고 부드럽게 보이는 효과 (채도 완화)
    luma = inner_arr.mean(axis=2, keepdims=True)
    inner_arr = luma * (1.0 - INNER_DESATURATE_FACTOR) + inner_arr * INNER_DESATURATE_FACTOR
    base_arr = np.full((h, w, 3), base_rgb, dtype=np.float32)

    y_grad = np.linspace(0.15, 1.0, h, dtype=np.float32)[:, None, None]
    eff_strength = np.clip(float(sample["inner_strength"]) * y_grad, 0.0, 0.72)
    mixed = base_arr * (1.0 - eff_strength) + inner_arr * eff_strength

    # 2) 앞·뒷면 라벨 합성
    bag_rgba = Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    if label_files:
        hint = sample.get("label_hint", "")
        matched = [p for p in label_files if hint and hint in p.stem]
        lbl_path = matched[0] if matched else rng.choice(label_files)
        lbl = Image.open(lbl_path).convert("RGBA")
        scale = LABEL_TARGET_WIDTH_PX / max(lbl.width, 1)
        lbl_rs = lbl.resize((LABEL_TARGET_WIDTH_PX, max(16, int(lbl.height * scale))), Image.BILINEAR)
        cy = int(h * LABEL_CENTER_Y_RATIO)
        for center_x in (int(w * 0.25), int(w * 0.75)):
            bag_rgba.alpha_composite(lbl_rs, (center_x - lbl_rs.width // 2, cy - lbl_rs.height // 2))

    bag_img = bag_rgba.convert("RGB").filter(ImageFilter.GaussianBlur(radius=0.4))
    tmp_path = synth_dir / f".tmp_{sample['out_png']}"
    bag_img.save(tmp_path, format="PNG")
    os.replace(tmp_path, out_path)
    print(f"[DemoSynth] 생성 완료: {out_path.name} (sprites={len(sprites)}, label={sample.get('label_hint')})")
    return out_path


if HAS_ISAAC:
    def _subdivide_mesh_triangles(mesh_prim: Usd.Prim, levels: int = 2) -> None:
        """로우폴리(238삼각형) 메쉬의 UV 선형 보간 왜곡을 없애기 위해 삼각형을 4등분 세분화합니다."""
        if levels <= 0:
            return
        mesh = UsdGeom.Mesh(mesh_prim)
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
        fvc = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
        fvi = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)

        # 팬 삼각분할(모든 다각형 -> 삼각형)
        tris: List[Tuple[int, int, int]] = []
        idx = 0
        for cnt in fvc:
            face = fvi[idx : idx + cnt]
            idx += cnt
            for k in range(1, cnt - 1):
                tris.append((int(face[0]), int(face[k]), int(face[k + 1])))

        pts_list = pts.tolist()
        for _ in range(levels):
            edge_mid: Dict[Tuple[int, int], int] = {}

            def _mid(a: int, b: int) -> int:
                key = (a, b) if a < b else (b, a)
                if key not in edge_mid:
                    pa, pb = pts_list[a], pts_list[b]
                    edge_mid[key] = len(pts_list)
                    pts_list.append([(pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5, (pa[2] + pb[2]) * 0.5])
                return edge_mid[key]

            new_tris: List[Tuple[int, int, int]] = []
            for i0, i1, i2 in tris:
                m01 = _mid(i0, i1)
                m12 = _mid(i1, i2)
                m20 = _mid(i2, i0)
                new_tris.extend([
                    (i0, m01, m20),
                    (m01, i1, m12),
                    (m20, m12, i2),
                    (m01, m12, m20),
                ])
            tris = new_tris

        flat_fvi = [v for t in tris for v in t]
        mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts_list]))
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(tris)))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(flat_fvi))
        # 기존 로우폴리 normals/tangents가 세분화된 토폴로지와 개수가 달라지므로 제거(렌더러 자동 계산)
        for attr_name in ("normals", "primvars:normals"):
            if mesh_prim.HasProperty(attr_name):
                mesh_prim.RemoveProperty(attr_name)

    def _apply_cylindrical_uv(mesh_prim: Usd.Prim) -> None:
        mesh = UsdGeom.Mesh(mesh_prim)
        raw_pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
        fvc = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
        fvi = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)

        # glTF->USD 변환 시 중간 노드의 회전(예: RotateX 90)으로 로컬 축이 Z-up과 다를 수 있으므로
        # 실제 월드 좌표계(+Z가 위쪽 꼬다리 방향)로 변환해 원통 UV를 계산
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        l2w = xform_cache.GetLocalToWorldTransform(mesh_prim)
        w_pts = np.array(
            [
                [p[0], p[1], p[2]]
                for p in (l2w.Transform(Gf.Vec3d(float(pt[0]), float(pt[1]), float(pt[2]))) for pt in raw_pts)
            ],
            dtype=np.float32,
        )

        cx, cy = float(w_pts[:, 0].mean()), float(w_pts[:, 1].mean())
        # 바닥에 눕혀진 날개 면에서도 v가 멈추지 않도록 높이(z)에서 중심 반경(r)의 일부를 빼서 전개 거리로 매핑
        radii_all = np.hypot(w_pts[:, 0] - cx, w_pts[:, 1] - cy)
        surf_h = w_pts[:, 2] - 0.45 * radii_all
        h_min = float(surf_h.min())
        h_span = max(float(surf_h.max()) - h_min, 1e-4)

        # 공식 API로 기존 st primvar(+indices)를 통째로 제거한 뒤 faceVarying으로 새로 생성
        primvars_api = UsdGeom.PrimvarsAPI(mesh)
        if primvars_api.HasPrimvar("st"):
            primvars_api.RemovePrimvar("st")

        uv_list = []
        idx = 0
        for cnt in fvc:
            face_indices = fvi[idx : idx + cnt]
            idx += cnt
            radii = [float(radii_all[vi]) for vi in face_indices]
            max_r = max(radii) if radii else 1e-4
            fu = [(math.atan2(float(w_pts[vi, 1]) - cy, float(w_pts[vi, 0]) - cx) + math.pi) / (2.0 * math.pi) for vi in face_indices]
            # USD 표준: v=0이 이미지 하단(바닥/날개 끝), v=1이 이미지 상단(꼬다리)
            fv = [(float(surf_h[vi]) - h_min) / h_span for vi in face_indices]
            if max(fu) - min(fu) > 0.5:
                fu = [u + 1.0 if u < 0.5 else u for u in fu]
            # 극점(중심축 근처) 버텍스는 이웃 u 평균으로 맞춰 꼬다리/바닥 소용돌이 왜곡 방지
            valid_u = [u for u, r in zip(fu, radii) if r >= 0.08 * max_r]
            if valid_u and len(valid_u) < len(fu):
                mean_u = sum(valid_u) / len(valid_u)
                fu = [mean_u if r < 0.08 * max_r else u for u, r in zip(fu, radii)]
            for u, v in zip(fu, fv):
                uv_list.append(Gf.Vec2f(float(u), float(v)))

        st_pv = primvars_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st_pv.Set(Vt.Vec2fArray(uv_list))

    def _bind_synth_material(stage: Usd.Stage, slot_path: str, root_prim: Usd.Prim, synth_tex: Path) -> None:
        mat_path = f"{slot_path}/SynthBagMat"
        mat = UsdShade.Material.Define(stage, mat_path)
        pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PBRShader")
        pbr.CreateIdAttr("UsdPreviewSurface")
        pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.36)
        pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)

        st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/stReader")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_out = st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        diff_tex = UsdShade.Shader.Define(stage, f"{mat_path}/DiffuseTex")
        diff_tex.CreateIdAttr("UsdUVTexture")
        diff_tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(synth_tex))
        diff_tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        diff_tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        diff_tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
        diff_tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
        diff_out = diff_tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(diff_out)
        mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")

        for p in Usd.PrimRange(root_prim):
            if p.IsA(UsdGeom.Mesh):
                if "bag02" in p.GetName().lower():
                    _subdivide_mesh_triangles(p, levels=SUBDIVIDE_LEVELS)
                    _apply_cylindrical_uv(p)
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
                else:
                    UsdGeom.Imageable(p).MakeInvisible()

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

    async def run_demo_synth_bags() -> None:
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            print("[DemoSynth] 열린 Stage가 없습니다. 먼저 01_env_setup_base.py를 실행하세요.")
            return

        pack_dir = _find_pack_dir()
        pack_usd = pack_dir / CONVERTED_USD_NAME
        if not pack_usd.is_file():
            ctx = converter.AssetConverterContext()
            ctx.ignore_materials = False
            ctx.use_meter_as_world_unit = True
            task = converter.get_instance().create_converter_task(str(pack_dir / GLTF_FILENAME), str(pack_usd), None, ctx)
            if not await task.wait_until_finished():
                print(f"[DemoSynth] 변환 실패: {task.get_error_message()}")
                return

        removed_any = False
        for old_path in ("/World/TrashVariants2x2", "/World/PreviewNewTrash", "/World/DemoSynthBag", DEMO_GROUP_PATH):
            if stage.GetPrimAtPath(old_path).IsValid():
                stage.RemovePrim(Sdf.Path(old_path))
                removed_any = True
        if removed_any:
            await omni.kit.app.get_app().next_update_async()

        UsdGeom.Xform.Define(stage, DEMO_GROUP_PATH)
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])

        mid_idx = (len(DEMO_SAMPLES) - 1) * 0.5
        for idx, sample in enumerate(DEMO_SAMPLES):
            sx = DEMO_ORIGIN_POS[0]
            sy = DEMO_ORIGIN_POS[1] + (idx - mid_idx) * SPACING_M
            sz = DEMO_ORIGIN_POS[2]
            slot_path = f"{DEMO_GROUP_PATH}/{sample['name']}"
            slot_prim = UsdGeom.Xform.Define(stage, slot_path).GetPrim()
            UsdGeom.XformCommonAPI(slot_prim).SetTranslate(Gf.Vec3d(sx, sy, sz))

            model_prim = UsdGeom.Xform.Define(stage, f"{slot_path}/Model").GetPrim()
            model_prim.GetReferences().AddReference(str(pack_usd))

            synth_tex = synthesize_bag_texture(pack_dir, sample, force_regen=REGENERATE_TEXTURES_IN_ISAAC)
            _bind_synth_material(stage, slot_path, model_prim, synth_tex)

            m_xf = UsdGeom.Xformable(model_prim)
            m_xf.ClearXformOpOrder()
            t_op = m_xf.AddTranslateOp()
            s_op = m_xf.AddScaleOp()

            bbox_cache.Clear()
            bbox = bbox_cache.ComputeLocalBound(model_prim).ComputeAlignedRange()
            scale_ratio = TARGET_HEIGHT_M / max(float(bbox.GetSize()[2]), 1e-4)
            s_op.Set(Gf.Vec3f(scale_ratio, scale_ratio, scale_ratio))

            center = bbox.GetMidpoint()
            min_z = float(bbox.GetMin()[2])
            t_op.Set(Gf.Vec3d(-center[0] * scale_ratio, -center[1] * scale_ratio, -min_z * scale_ratio))

        if FOCUS_DEBUG_CAM:
            cam_prim = stage.GetPrimAtPath(DEBUG_CAM_PATH)
            if cam_prim.IsValid():
                look_at = Gf.Vec3d(DEMO_ORIGIN_POS[0], DEMO_ORIGIN_POS[1], DEMO_ORIGIN_POS[2] + 0.14)
                cam_pos = Gf.Vec3d(
                    DEMO_ORIGIN_POS[0] + DEBUG_CAM_OFFSET[0],
                    DEMO_ORIGIN_POS[1] + DEBUG_CAM_OFFSET[1],
                    DEMO_ORIGIN_POS[2] + DEBUG_CAM_OFFSET[2],
                )
                _set_camera_look_at(cam_prim, cam_pos, look_at)
                print("[DemoSynth] 3종 합성 봉투 배치 & 카메라 이동 완료")


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    if HAS_ISAAC:
        asyncio.ensure_future(run_demo_synth_bags())
    else:
        pack_dir = _find_pack_dir()
        for sample in DEMO_SAMPLES:
            synthesize_bag_texture(pack_dir, sample)
