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

# 다층 깊이(Multi-Depth) 광학 근사 파라미터: (스프라이트 수, 크기범위, 블러반경, 채도유지, 강도배율)
DEPTH_LAYERS = [
    # Layer 1: 깊은 내부 (공기층 거리 큼 -> 강한 산란/블러, 은은한 채움)
    {"count": 180, "sz_range": (38, 92), "blur": 16.0, "sat": 0.55, "str_mul": 0.48, "contact_mask": False},
    # Layer 2: 중간 깊이 (적당한 산란)
    {"count": 70,  "sz_range": (32, 76), "blur": 6.5,  "sat": 0.78, "str_mul": 0.72, "contact_mask": False},
    # Layer 3: 비닐 밀착 접촉면 (d_obj ≈ 0 -> Contact Hardening: 중앙 선명, 가장자리 페이드)
    {"count": 22,  "sz_range": (38, 82), "blur": 1.2,  "sat": 0.95, "str_mul": 1.05, "contact_mask": True},
]
LABEL_CENTER_Y_RATIO = 0.62
LABEL_TARGET_WIDTH_PX = 185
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
        "inner_strength": 0.68,
        "seed": 101,
    },
    {
        "name": "Bag_02_Sky_10L",
        "out_png": "demo_synth_02_sky.png",
        "base_rgb": (155, 208, 238),
        "label_hint": "incheon_10L_blue",
        "inner_strength": 0.62,
        "seed": 202,
    },
    {
        "name": "Bag_03_Orange_30L",
        "out_png": "demo_synth_03_orange.png",
        "base_rgb": (240, 148, 68),
        "label_hint": "incheon_30L_brown",
        "inner_strength": 0.62,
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


def _apply_radial_contact_mask(sp_rgba: Image.Image) -> Image.Image:
    """비닐에 꽉 닿은 중앙부만 또렷하고, 비닐이 뜨는 가장자리는 부드럽게 페이드되는 접촉 마스크."""
    arr = np.asarray(sp_rgba, dtype=np.float32).copy()
    hh, ww = arr.shape[:2]
    yy, xx = np.mgrid[0:hh, 0:ww]
    nx = (xx - ww * 0.5) / max(ww * 0.5, 1.0)
    ny = (yy - hh * 0.5) / max(hh * 0.5, 1.0)
    r = np.hypot(nx, ny)
    # 중심(r<=0.45)은 1.0 유지, 가장자리(r>=0.98)로 갈수록 0.0으로 부드럽게 감쇠
    falloff = np.clip((0.98 - r) / 0.53, 0.0, 1.0)
    falloff = falloff * falloff * (3.0 - 2.0 * falloff)  # smoothstep
    arr[:, :, 3] *= falloff
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")


def synthesize_bag_texture(pack_dir: Path, sample: Dict, force_regen: bool = True) -> Path:
    """다층 깊이(Multi-Depth) 블러 + 접촉면(Contact Hardening) 광학 근사로 1024x512 합성 PNG를 생성합니다."""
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
    base_strength = float(sample["inner_strength"])

    # 높이별 비침 그라데이션 (위쪽 꼬다리 빈 공간 -> 아래쪽 내용물 밀집)
    y_grad = np.linspace(0.12, 1.0, h, dtype=np.float32)[:, None, None]
    mixed = np.full((h, w, 3), base_rgb, dtype=np.float32)

    if sprites:
        for layer in DEPTH_LAYERS:
            layer_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            chosen = rng.choices(sprites, weights=weights, k=layer["count"])
            sz_lo, sz_hi = layer["sz_range"]
            for sp in chosen:
                target_sz = rng.randint(sz_lo, sz_hi)
                ratio = target_sz / max(sp.width, sp.height, 1)
                sx = ratio * rng.uniform(0.75, 1.25)
                sy = ratio * rng.uniform(0.75, 1.25)
                sp_rs = sp.resize(
                    (max(14, int(sp.width * sx)), max(14, int(sp.height * sy))),
                    Image.BILINEAR,
                ).rotate(rng.uniform(0, 360), expand=True, resample=Image.BILINEAR)
                if layer["contact_mask"]:
                    sp_rs = _apply_radial_contact_mask(sp_rs)
                cx = rng.randint(0, w)
                cy = rng.randint(int(h * 0.30), int(h * 0.94))
                for ox in (-w, 0, w):
                    layer_img.alpha_composite(sp_rs, (cx + ox - sp_rs.width // 2, cy - sp_rs.height // 2))

            # 레이어별 물리적 산란 블러 (RGB와 Alpha 모두 함께 흐림)
            layer_blur = layer_img.filter(ImageFilter.GaussianBlur(radius=layer["blur"]))
            arr = np.asarray(layer_blur, dtype=np.float32)
            rgb = arr[:, :, :3]
            alpha = arr[:, :, 3:4] / 255.0

            # 깊이별 채도 감쇠 (멀수록 우유빛/무채색에 가까워짐)
            sat = layer["sat"]
            luma = rgb.mean(axis=2, keepdims=True)
            rgb = luma * (1.0 - sat) + rgb * sat

            eff_a = np.clip(alpha * base_strength * layer["str_mul"] * y_grad, 0.0, 0.85)
            mixed = mixed * (1.0 - eff_a) + rgb * eff_a

    # 2) 오른쪽 절반(u: 0.5~1.0, 앞/뒷면용)에만 라벨 합성; 왼쪽 절반(u: 0.0~0.5)은 라벨 없는 순수 쓰레기 타일
    bag_rgba = Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    if label_files:
        hint = sample.get("label_hint", "")
        matched = [p for p in label_files if hint and hint in p.stem]
        lbl_path = matched[0] if matched else rng.choice(label_files)
        lbl = Image.open(lbl_path).convert("RGBA")
        scale = LABEL_TARGET_WIDTH_PX / max(lbl.width, 1)
        lbl_rs = lbl.resize((LABEL_TARGET_WIDTH_PX, max(16, int(lbl.height * scale))), Image.BILINEAR)
        cy = int(h * LABEL_CENTER_Y_RATIO)
        center_x = int(w * 0.75)
        bag_rgba.alpha_composite(lbl_rs, (center_x - lbl_rs.width // 2, cy - lbl_rs.height // 2))

    bag_img = bag_rgba.convert("RGB").filter(ImageFilter.GaussianBlur(radius=0.3))
    tmp_path = synth_dir / f".tmp_{sample['out_png']}"
    bag_img.save(tmp_path, format="PNG")
    os.replace(tmp_path, out_path)
    print(f"[DemoSynth] Multi-Depth 생성 완료: {out_path.name} (sprites={len(sprites)}, label={sample.get('label_hint')})")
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
        """주름·날개에서의 찰흙 왜곡을 막기 위해 법선 방향별 Triplanar(Box) UV를 적용합니다."""
        mesh = UsdGeom.Mesh(mesh_prim)
        raw_pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
        fvc = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
        fvi = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)

        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        l2w = xform_cache.GetLocalToWorldTransform(mesh_prim)
        w_pts = np.array(
            [
                [p[0], p[1], p[2]]
                for p in (l2w.Transform(Gf.Vec3d(float(pt[0]), float(pt[1]), float(pt[2]))) for pt in raw_pts)
            ],
            dtype=np.float32,
        )

        bmin = w_pts.min(axis=0)
        bmax = w_pts.max(axis=0)
        span = np.maximum(bmax - bmin, 1e-4)
        norm_pts = (w_pts - bmin) / span

        primvars_api = UsdGeom.PrimvarsAPI(mesh)
        if primvars_api.HasPrimvar("st"):
            primvars_api.RemovePrimvar("st")

        uv_list = []
        idx = 0
        for cnt in fvc:
            face_indices = fvi[idx : idx + cnt]
            idx += cnt
            p0, p1, p2 = w_pts[face_indices[0]], w_pts[face_indices[1]], w_pts[face_indices[2]]
            n = np.cross(p1 - p0, p2 - p0)
            an = np.abs(n)

            if an[2] >= an[0] and an[2] >= an[1]:
                # 윗면 / 바닥 날개 -> 왼쪽 절반(순수 쓰레기) X-Y 1:1 투영
                for vi in face_indices:
                    u = 0.02 + float(norm_pts[vi, 0]) * 0.46
                    v = 0.05 + float(norm_pts[vi, 1]) * 0.65
                    uv_list.append(Gf.Vec2f(u, v))
            elif an[0] >= an[1]:
                # 앞 / 뒷면(+X / -X) -> 오른쪽 절반(라벨 + 쓰레기), 방향별 좌우 반전 보정
                flip_y = n[0] < 0
                for vi in face_indices:
                    uy = 1.0 - float(norm_pts[vi, 1]) if flip_y else float(norm_pts[vi, 1])
                    u = 0.52 + uy * 0.46
                    v = 0.02 + float(norm_pts[vi, 2]) * 0.96
                    uv_list.append(Gf.Vec2f(u, v))
            else:
                # 좌 / 우 옆면 -> 왼쪽 절반(순수 쓰레기) X-Z 투영
                for vi in face_indices:
                    u = 0.02 + float(norm_pts[vi, 0]) * 0.46
                    v = 0.02 + float(norm_pts[vi, 2]) * 0.96
                    uv_list.append(Gf.Vec2f(u, v))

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
