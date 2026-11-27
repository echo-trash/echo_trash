"""[02_05 데모 (방식 A): 3D 내부 코어 + 2D 아이템 카드 배치 + 반투명 비닐 외피]

비닐 표면 텍스처에 아이템을 굽는 대신, 실제 3D 공간에
  1) 불투명 내부 코어 (휴지/채움재 톤 -> 텅 빈 껍데기 아티팩트 방지)
  2) 숫자 폴더 가중치로 샘플링한 2D 아이템 PNG 카드 36장 (알파 컷아웃, 외피 안쪽에 접선 배치)
  3) 라벨 잉크만 불투명(alpha=1.0), 비닐은 반투명(alpha~0.60)인 Bag02 외피 쉘
을 조합해 실제 시차(Parallax)와 3D 깊이감을 구현합니다.
"""

import asyncio
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter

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

DEMO_GROUP_PATH = "/World/DemoInnerCardsBags"
DEMO_ORIGIN_POS = (20.0, 2.5, 0.0)
SPACING_M = 0.65
TARGET_HEIGHT_M = 0.28

INNER_CARD_COUNT = 36
CARD_SIZE_RANGE_M = (0.042, 0.082)
LABEL_CENTER_Y_RATIO = 0.62
LABEL_TARGET_WIDTH_PX = 185
SUBDIVIDE_LEVELS = 2
DEFAULT_ROOT_ITEM_WEIGHT = 1.0
REGENERATE_TEXTURES_IN_ISAAC = False

DEMO_SAMPLES: List[Dict] = [
    {
        "name": "BagA_01_White_20L",
        "shell_png": "demo_shell_01_white.png",
        "base_rgb": (240, 244, 248),
        "shell_alpha": 152,  # 0~255 (약 60% 불투명 비닐)
        "core_rgb": (0.86, 0.87, 0.88),
        "label_hint": "incheon_20L_black",
        "seed": 101,
    },
    {
        "name": "BagA_02_Sky_10L",
        "shell_png": "demo_shell_02_sky.png",
        "base_rgb": (150, 206, 238),
        "shell_alpha": 158,
        "core_rgb": (0.78, 0.84, 0.88),
        "label_hint": "incheon_10L_blue",
        "seed": 202,
    },
    {
        "name": "BagA_03_Orange_30L",
        "shell_png": "demo_shell_03_orange.png",
        "base_rgb": (242, 148, 66),
        "shell_alpha": 162,
        "core_rgb": (0.84, 0.72, 0.62),
        "label_hint": "incheon_30L_brown",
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


def _load_weighted_item_paths(inner_root: Path) -> Tuple[List[Path], List[float]]:
    """숫자 폴더 이름을 그룹 가중치로 읽어 (이미지 경로 리스트, 정규화 가중치 리스트) 반환."""
    paths: List[Path] = []
    weights: List[float] = []
    if not inner_root.is_dir():
        return paths, weights

    for sub in sorted(inner_root.iterdir()):
        if sub.is_dir():
            try:
                w_val = float(sub.name)
            except ValueError:
                continue
            if w_val > 0:
                pngs = sorted(sub.glob("*.png"))
                if pngs:
                    per_w = w_val / len(pngs)
                    for p in pngs:
                        paths.append(p)
                        weights.append(per_w)
    for p in sorted(inner_root.glob("*.png")):
        paths.append(p)
        weights.append(DEFAULT_ROOT_ITEM_WEIGHT)
    return paths, weights


def synthesize_shell_rgba(pack_dir: Path, sample: Dict, force_regen: bool = True) -> Path:
    """비닐 본체는 반투명(shell_alpha), 라벨 잉크만 불투명(255)인 RGBA 외피 텍스처를 생성합니다."""
    synth_dir = pack_dir / "textures_synth"
    synth_dir.mkdir(parents=True, exist_ok=True)
    out_path = synth_dir / sample["shell_png"]
    if not force_regen and out_path.is_file():
        print(f"[Demo3DCards] 기존 외피 텍스처 재사용: {out_path.name}")
        return out_path

    repo_root = pack_dir.parents[2]
    label_files = sorted((repo_root / SYNTH_ASSETS_REL_DIR / "labels").glob("*.png"))

    w, h = 1024, 512
    base_rgb: Tuple[int, int, int] = sample["base_rgb"]
    base_a = int(sample["shell_alpha"])

    # 위쪽 꼬다리(접힌 비닐이 겹치는 부분)는 조금 더 불투명(+35)하게 그라데이션
    alpha_grad = np.linspace(min(235, base_a + 35), base_a, h, dtype=np.uint8)[:, None]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = base_rgb
    rgba[:, :, 3] = alpha_grad
    shell_img = Image.fromarray(rgba, mode="RGBA")

    if label_files:
        hint = sample.get("label_hint", "")
        matched = [p for p in label_files if hint and hint in p.stem]
        lbl_path = matched[0] if matched else label_files[0]
        lbl = Image.open(lbl_path).convert("RGBA")
        scale = LABEL_TARGET_WIDTH_PX / max(lbl.width, 1)
        lbl_rs = lbl.resize((LABEL_TARGET_WIDTH_PX, max(16, int(lbl.height * scale))), Image.BILINEAR)
        cy = int(h * LABEL_CENTER_Y_RATIO)
        center_x = int(w * 0.75)
        # 라벨 잉크가 있는 픽셀은 불투명도 255에 가깝게 합성
        shell_img.alpha_composite(lbl_rs, (center_x - lbl_rs.width // 2, cy - lbl_rs.height // 2))

    tmp_path = synth_dir / f".tmp_{sample['shell_png']}"
    shell_img.save(tmp_path, format="PNG")
    os.replace(tmp_path, out_path)
    print(f"[Demo3DCards] 외피 RGBA 생성 완료: {out_path.name}")
    return out_path


if HAS_ISAAC:
    def _subdivide_mesh_triangles(mesh_prim: Usd.Prim, levels: int = 2) -> None:
        if levels <= 0:
            return
        mesh = UsdGeom.Mesh(mesh_prim)
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
        fvc = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
        fvi = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)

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
                m01, m12, m20 = _mid(i0, i1), _mid(i1, i2), _mid(i2, i0)
                new_tris.extend([(i0, m01, m20), (m01, i1, m12), (m20, m12, i2), (m01, m12, m20)])
            tris = new_tris

        mesh.GetPointsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts_list]))
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * len(tris)))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([v for t in tris for v in t]))
        for attr_name in ("normals", "primvars:normals"):
            if mesh_prim.HasProperty(attr_name):
                mesh_prim.RemoveProperty(attr_name)

    def _apply_triplanar_uv(mesh_prim: Usd.Prim) -> None:
        mesh = UsdGeom.Mesh(mesh_prim)
        raw_pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
        fvc = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
        fvi = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)

        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        l2w = xform_cache.GetLocalToWorldTransform(mesh_prim)
        w_pts = np.array(
            [[p[0], p[1], p[2]] for p in (l2w.Transform(Gf.Vec3d(float(pt[0]), float(pt[1]), float(pt[2]))) for pt in raw_pts)],
            dtype=np.float32,
        )
        bmin, bmax = w_pts.min(axis=0), w_pts.max(axis=0)
        norm_pts = (w_pts - bmin) / np.maximum(bmax - bmin, 1e-4)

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
                for vi in face_indices:
                    uv_list.append(Gf.Vec2f(0.02 + float(norm_pts[vi, 0]) * 0.46, 0.05 + float(norm_pts[vi, 1]) * 0.65))
            elif an[0] >= an[1]:
                flip_y = n[0] < 0
                for vi in face_indices:
                    uy = 1.0 - float(norm_pts[vi, 1]) if flip_y else float(norm_pts[vi, 1])
                    uv_list.append(Gf.Vec2f(0.52 + uy * 0.46, 0.02 + float(norm_pts[vi, 2]) * 0.96))
            else:
                for vi in face_indices:
                    uv_list.append(Gf.Vec2f(0.02 + float(norm_pts[vi, 0]) * 0.46, 0.02 + float(norm_pts[vi, 2]) * 0.96))

        st_pv = primvars_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st_pv.Set(Vt.Vec2fArray(uv_list))

    def _bind_translucent_shell_material(stage: Usd.Stage, slot_path: str, root_prim: Usd.Prim, shell_tex: Path) -> None:
        mat_path = f"{slot_path}/TranslucentShellMat"
        mat = UsdShade.Material.Define(stage, mat_path)
        pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PBRShader")
        pbr.CreateIdAttr("UsdPreviewSurface")
        pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.28)
        pbr.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.44)
        pbr.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(0.35)
        pbr.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.18)

        st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/stReader")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_out = st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        tex = UsdShade.Shader.Define(stage, f"{mat_path}/ShellTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(shell_tex))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)

        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
        pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
            tex.CreateOutput("a", Sdf.ValueTypeNames.Float)
        )
        mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")

        for p in Usd.PrimRange(root_prim):
            if p.IsA(UsdGeom.Mesh):
                if "bag02" in p.GetName().lower():
                    _subdivide_mesh_triangles(p, levels=SUBDIVIDE_LEVELS)
                    _apply_triplanar_uv(p)
                    UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
                else:
                    UsdGeom.Imageable(p).MakeInvisible()

    def _create_item_card_material(stage: Usd.Stage, mat_path: str, img_path: Path) -> UsdShade.Material:
        """2D 아이템 PNG용 알파 컷아웃 머티리얼 (opacityThreshold로 카드 간 Z-sorting 깨짐 방지)."""
        mat = UsdShade.Material.Define(stage, mat_path)
        pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PBRShader")
        pbr.CreateIdAttr("UsdPreviewSurface")
        pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.75)
        pbr.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.25)

        st_reader = UsdShade.Shader.Define(stage, f"{mat_path}/stReader")
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_out = st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        tex = UsdShade.Shader.Define(stage, f"{mat_path}/ItemTex")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(img_path))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)

        pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
        pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
            tex.CreateOutput("a", Sdf.ValueTypeNames.Float)
        )
        mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
        return mat

    def _populate_inner_volume(
        stage: Usd.Stage,
        slot_path: str,
        sample: Dict,
        item_paths: List[Path],
        item_weights: List[float],
        shared_item_mats: Dict[Path, UsdShade.Material],
    ) -> None:
        """봉투 내부에 불투명 코어 + 2D 아이템 PNG 카드 36장을 3D 공간에 배치합니다."""
        inner_root = f"{slot_path}/InnerVolume"
        UsdGeom.Xform.Define(stage, inner_root)

        # 1) 불투명 내부 코어 (휴지/채움재 덩어리 -> 뒷면이 비쳐 보이지 않게 막음)
        core_path = f"{inner_root}/InnerCore"
        core = UsdGeom.Sphere.Define(stage, core_path)
        core.CreateRadiusAttr(0.068)
        core_xf = UsdGeom.XformCommonAPI(core.GetPrim())
        core_xf.SetTranslate(Gf.Vec3d(0.0, 0.0, 0.088))
        core_xf.SetScale(Gf.Vec3f(1.05, 1.05, 1.15))

        core_mat_path = f"{inner_root}/CoreMat"
        core_mat = UsdShade.Material.Define(stage, core_mat_path)
        core_pbr = UsdShade.Shader.Define(stage, f"{core_mat_path}/PBRShader")
        core_pbr.CreateIdAttr("UsdPreviewSurface")
        core_pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*sample["core_rgb"]))
        core_pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.92)
        core_mat.CreateSurfaceOutput().ConnectToSource(core_pbr.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(core.GetPrim()).Bind(core_mat, UsdShade.Tokens.strongerThanDescendants)

        if not item_paths:
            return

        # 2) 2D 아이템 카드 배치 (외피 바로 안쪽의 원뿔대 껍질 영역에 접선 정렬)
        rng = random.Random(sample["seed"])
        chosen_paths = rng.choices(item_paths, weights=item_weights, k=INNER_CARD_COUNT)

        for ci, img_p in enumerate(chosen_paths):
            card_path = f"{inner_root}/Card_{ci:02d}"
            mesh = UsdGeom.Mesh.Define(stage, card_path)
            sz = rng.uniform(*CARD_SIZE_RANGE_M)
            hs = sz * 0.5
            mesh.CreatePointsAttr([Gf.Vec3f(-hs, 0.0, -hs), Gf.Vec3f(hs, 0.0, -hs), Gf.Vec3f(hs, 0.0, hs), Gf.Vec3f(-hs, 0.0, hs)])
            mesh.CreateFaceVertexCountsAttr([4])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
            mesh.CreateDoubleSidedAttr(True)
            st_pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
            st_pv.Set(Vt.Vec2fArray([Gf.Vec2f(0.0, 0.0), Gf.Vec2f(1.0, 0.0), Gf.Vec2f(1.0, 1.0), Gf.Vec2f(0.0, 1.0)]))

            # 높이 z에 따라 원뿔 형태로 반경 축소 (아래는 넓고 위는 좁아짐)
            z_pos = rng.uniform(0.032, 0.175)
            z_ratio = (z_pos - 0.032) / (0.175 - 0.032)
            max_r = 0.105 * (1.0 - 0.52 * z_ratio)
            r_pos = rng.uniform(max_r * 0.58, max_r)
            theta = rng.uniform(0.0, 2.0 * math.pi)
            x_pos = r_pos * math.cos(theta)
            y_pos = r_pos * math.sin(theta)

            # 카드가 봉투 바깥쪽(theta 방향)을 향하도록 회전 + 자연스러운 기울기/롤
            yaw_deg = math.degrees(theta) + 90.0 + rng.uniform(-22.0, 22.0)
            pitch_deg = rng.uniform(-28.0, 28.0)
            roll_deg = rng.uniform(0.0, 360.0)
            xf = UsdGeom.XformCommonAPI(mesh.GetPrim())
            xf.SetTranslate(Gf.Vec3d(x_pos, y_pos, z_pos))
            xf.SetRotate(Gf.Vec3f(pitch_deg, roll_deg, yaw_deg), UsdGeom.XformCommonAPI.RotationOrderXYZ)

            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(
                shared_item_mats[img_p], UsdShade.Tokens.strongerThanDescendants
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

    async def run_demo_inner_cards() -> None:
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            print("[Demo3DCards] 열린 Stage가 없습니다. 먼저 01_env_setup_base.py를 실행하세요.")
            return

        pack_dir = _find_pack_dir()
        pack_usd = pack_dir / CONVERTED_USD_NAME
        if not pack_usd.is_file():
            ctx = converter.AssetConverterContext()
            ctx.ignore_materials = False
            ctx.use_meter_as_world_unit = True
            task = converter.get_instance().create_converter_task(str(pack_dir / GLTF_FILENAME), str(pack_usd), None, ctx)
            if not await task.wait_until_finished():
                print(f"[Demo3DCards] 변환 실패: {task.get_error_message()}")
                return

        removed_any = False
        for old_path in ("/World/TrashVariants2x2", "/World/PreviewNewTrash", "/World/DemoSynthBags", DEMO_GROUP_PATH):
            if stage.GetPrimAtPath(old_path).IsValid():
                stage.RemovePrim(Sdf.Path(old_path))
                removed_any = True
        if removed_any:
            await omni.kit.app.get_app().next_update_async()

        UsdGeom.Xform.Define(stage, DEMO_GROUP_PATH)
        repo_root = pack_dir.parents[2]
        item_paths, item_weights = _load_weighted_item_paths(repo_root / SYNTH_ASSETS_REL_DIR / "inner_items")

        # 2D 아이템 머티리얼은 공용 1회만 정의해 모든 봉투가 재사용
        mat_lib = f"{DEMO_GROUP_PATH}/ItemMaterials"
        UsdGeom.Scope.Define(stage, mat_lib)
        shared_item_mats: Dict[Path, UsdShade.Material] = {}
        for i, p in enumerate(item_paths):
            shared_item_mats[p] = _create_item_card_material(stage, f"{mat_lib}/ItemMat_{i:02d}", p)

        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        mid_idx = (len(DEMO_SAMPLES) - 1) * 0.5

        for idx, sample in enumerate(DEMO_SAMPLES):
            sx = DEMO_ORIGIN_POS[0]
            sy = DEMO_ORIGIN_POS[1] + (idx - mid_idx) * SPACING_M
            sz = DEMO_ORIGIN_POS[2]
            slot_path = f"{DEMO_GROUP_PATH}/{sample['name']}"
            slot_prim = UsdGeom.Xform.Define(stage, slot_path).GetPrim()
            UsdGeom.XformCommonAPI(slot_prim).SetTranslate(Gf.Vec3d(sx, sy, sz))

            # 1) 내부 코어 + 2D 아이템 카드 배치
            _populate_inner_volume(stage, slot_path, sample, item_paths, item_weights, shared_item_mats)

            # 2) 반투명 Bag02 외피 쉘 배치
            model_prim = UsdGeom.Xform.Define(stage, f"{slot_path}/OuterShell").GetPrim()
            model_prim.GetReferences().AddReference(str(pack_usd))

            shell_tex = synthesize_shell_rgba(pack_dir, sample, force_regen=REGENERATE_TEXTURES_IN_ISAAC)
            _bind_translucent_shell_material(stage, slot_path, model_prim, shell_tex)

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
                print("[Demo3DCards] 방식 A (내부 코어 + 2D 카드 + 반투명 외피) 3종 배치 완료")


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    if HAS_ISAAC:
        asyncio.ensure_future(run_demo_inner_cards())
    else:
        pack_dir = _find_pack_dir()
        for sample in DEMO_SAMPLES:
            synthesize_shell_rgba(pack_dir, sample, force_regen=True)
