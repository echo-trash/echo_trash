"""[02_07 선정 4종 쓰레기봉투 모델 합성 텍스처 비교 테스트]

사용자가 7종 카탈로그에서 1차 선정한 4종 모델에 한국형 종량제 합성 텍스처
(Multi-Depth 블러 + Contact Hardening + 라벨)를 입혀 나란히 비교합니다:
  1. PolyHaven_Tier1     (trashbag_tier1_sdf.usd)
  2. Part4_TiedBagModel  (m1013_20l_lift_snapshot.usd -> TiedBagModel: Bag_body + Tie_flaps 분리)
  3. Pack_Bag00          (trash_bags_pack/scene_converted.usd -> Bag00)
  4. Pack_Bag03          (trash_bags_pack/scene_converted.usd -> Bag03)

- SessionLayer의 /World/Selected4_P3 아래 Zone B (20.0, 6.0, 0.002)에 스폰
- 기존에 바인딩된 PNG와 충돌하지 않도록 전용 파일명(sel4_*.png) 사용
"""

import asyncio
import builtins
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

# ============================================================
# 상단 설정 상수
# ============================================================
GROUP_PATH = "/World/Selected4_P3"
CENTER_POS: Tuple[float, float, float] = (5.5, 2.0, 0.002)
SPACING_M = 0.60
TARGET_HEIGHT_M = 0.34
SUBDIVIDE_MAX_TRIS = 3000
SUBDIVIDE_LEVELS = 2

ENABLE_PLAY_RESPAWN = True
FOCUS_DEBUG_CAM = True
DEBUG_CAM_PATH = "/World/DebugCamRig/DebugCam"
DEBUG_CAM_EYE_OFFSET: Tuple[float, float, float] = (-2.20, 0.0, 1.05)

# 4종 선정 모델 및 매핑할 합성 텍스처(파일명 충돌 방지용 sel4_* 접두사)
SELECTED_ENTRIES: List[Dict] = [
    {
        "label": "Sel_01_PolyHaven_Tier1",
        "usd_rel": "assets/props/trashbag_2k.gltf/trashbag_tier1_sdf.usd",
        "sub_prim": None,
        "only_mesh_key": None,
        "tex_name": "sel4_white_20l.png",
        "tie_rgb": (0.90, 0.91, 0.93),
    },
    {
        "label": "Sel_02_Part4_TiedBagModel",
        "usd_rel": "isaac_sim/2fgp20_m1013/m1013_20l_lift_snapshot.usd",
        "sub_prim": "/World/CurvedGripper_TestBags/M1013_Row2/TiedBagModel",
        "only_mesh_key": None,
        "tex_name": "sel4_sky_10l.png",
        "tie_rgb": (0.72, 0.87, 0.96),
    },
    {
        "label": "Sel_03_Pack_Bag00",
        "usd_rel": "assets/props/trash_bags_pack/scene_converted.usd",
        "sub_prim": None,
        "only_mesh_key": "bag00",
        "tex_name": "sel4_orange_30l.png",
        "tie_rgb": (0.94, 0.56, 0.25),
    },
    {
        "label": "Sel_04_Pack_Bag03",
        "usd_rel": "assets/props/trash_bags_pack/scene_converted.usd",
        "sub_prim": None,
        "only_mesh_key": "bag03",
        "tex_name": "sel4_dark_20l.png",
        "tie_rgb": (0.16, 0.17, 0.19),
    },
]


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


def _subdivide_mesh_triangles(mesh_prim: Usd.Prim, levels: int = 2) -> None:
    """저폴리곤 메시의 왜곡을 줄이기 위해 삼각형 4분할을 수행합니다."""
    mesh = UsdGeom.Mesh(mesh_prim)
    pts_attr = mesh.GetPointsAttr()
    fvc_attr = mesh.GetFaceVertexCountsAttr()
    fvi_attr = mesh.GetFaceVertexIndicesAttr()

    pts = [tuple(float(c) for c in p) for p in pts_attr.Get()]
    fvc = list(fvc_attr.Get())
    fvi = list(fvi_attr.Get())

    tris: List[Tuple[int, int, int]] = []
    idx = 0
    for cnt in fvc:
        poly = fvi[idx : idx + cnt]
        idx += cnt
        for k in range(1, cnt - 1):
            tris.append((poly[0], poly[k], poly[k + 1]))

    for _ in range(levels):
        edge_mid: Dict[Tuple[int, int], int] = {}
        new_tris: List[Tuple[int, int, int]] = []

        def _mid(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key in edge_mid:
                return edge_mid[key]
            pa, pb = pts[a], pts[b]
            pts.append(((pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5, (pa[2] + pb[2]) * 0.5))
            mid_idx = len(pts) - 1
            edge_mid[key] = mid_idx
            return mid_idx

        for v0, v1, v2 in tris:
            m01 = _mid(v0, v1)
            m12 = _mid(v1, v2)
            m20 = _mid(v2, v0)
            new_tris.extend([(v0, m01, m20), (m01, v1, m12), (m20, m12, v2), (m01, m12, m20)])
        tris = new_tris

    pts_attr.Set(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    fvc_attr.Set(Vt.IntArray([3] * len(tris)))
    fvi_attr.Set(Vt.IntArray([v for tri in tris for v in tri]))


def _apply_triplanar_uv(mesh_prim: Usd.Prim) -> None:
    """법선 방향별 Triplanar UV를 적용해 1024x512 합성 텍스처를 입힙니다."""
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

    uv_list: List[Gf.Vec2f] = []
    idx = 0
    for cnt in fvc:
        face_indices = fvi[idx : idx + cnt]
        idx += cnt
        if cnt < 3:
            for _ in range(cnt):
                uv_list.append(Gf.Vec2f(0.25, 0.5))
            continue
        p0, p1, p2 = w_pts[face_indices[0]], w_pts[face_indices[1]], w_pts[face_indices[2]]
        n = np.cross(p1 - p0, p2 - p0)
        an = np.abs(n)

        if an[2] >= an[0] and an[2] >= an[1]:
            for vi in face_indices:
                u = 0.02 + float(norm_pts[vi, 0]) * 0.46
                v = 0.05 + float(norm_pts[vi, 1]) * 0.65
                uv_list.append(Gf.Vec2f(u, v))
        elif an[0] >= an[1]:
            flip_y = n[0] < 0
            for vi in face_indices:
                uy = 1.0 - float(norm_pts[vi, 1]) if flip_y else float(norm_pts[vi, 1])
                u = 0.52 + uy * 0.46
                v = 0.02 + float(norm_pts[vi, 2]) * 0.96
                uv_list.append(Gf.Vec2f(u, v))
        else:
            for vi in face_indices:
                u = 0.02 + float(norm_pts[vi, 0]) * 0.46
                v = 0.02 + float(norm_pts[vi, 2]) * 0.96
                uv_list.append(Gf.Vec2f(u, v))

    st_pv = primvars_api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st_pv.Set(Vt.Vec2fArray(uv_list))


def _create_synth_material(stage: Usd.Stage, mat_path: str, synth_tex: Path) -> UsdShade.Material:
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
    return mat


def _create_solid_vinyl_material(stage: Usd.Stage, mat_path: str, rgb: Tuple[float, float, float]) -> UsdShade.Material:
    mat = UsdShade.Material.Define(stage, mat_path)
    pbr = UsdShade.Shader.Define(stage, f"{mat_path}/PBRShader")
    pbr.CreateIdAttr("UsdPreviewSurface")
    pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
    pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.38)
    mat.CreateSurfaceOutput().ConnectToSource(pbr.ConnectableAPI(), "surface")
    return mat


def _apply_materials_and_visibility(
    stage: Usd.Stage,
    slot_path: str,
    model_prim: Usd.Prim,
    only_mesh_key: Optional[str],
    synth_tex: Path,
    tie_rgb: Tuple[float, float, float],
) -> int:
    synth_mat = _create_synth_material(stage, f"{slot_path}/SynthBagMat", synth_tex)
    tie_mat = _create_solid_vinyl_material(stage, f"{slot_path}/TieVinylMat", tie_rgb)

    visible_tris = 0
    for p in Usd.PrimRange(model_prim):
        if not p.IsA(UsdGeom.Mesh):
            continue
        name_low = p.GetName().lower()
        if "shadow" in name_low:
            UsdGeom.Imageable(p).MakeInvisible()
            continue
        if only_mesh_key is not None and only_mesh_key not in name_low:
            UsdGeom.Imageable(p).MakeInvisible()
            continue

        fvc = UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get()
        tri_cnt = len(fvc) if fvc else 0

        # Tie_flaps는 손잡이 매듭이므로 봉투 바탕색 단색 비닐 재질 적용
        if "tie" in name_low or "flap" in name_low:
            UsdShade.MaterialBindingAPI.Apply(p).Bind(tie_mat, UsdShade.Tokens.strongerThanDescendants)
            visible_tris += tri_cnt
            continue

        if tri_cnt > 0 and tri_cnt < SUBDIVIDE_MAX_TRIS:
            _subdivide_mesh_triangles(p, levels=SUBDIVIDE_LEVELS)
            fvc2 = UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get()
            tri_cnt = len(fvc2) if fvc2 else tri_cnt

        _apply_triplanar_uv(p)
        UsdShade.MaterialBindingAPI.Apply(p).Bind(synth_mat, UsdShade.Tokens.strongerThanDescendants)
        visible_tris += tri_cnt

    return visible_tris


async def run_selected4_synth_test() -> None:
    repo_root = _find_repo_root()
    tex_dir = repo_root / "assets/props/trash_bags_pack/textures_synth"

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        print("[Selected4] 열린 Stage가 없습니다.")
        return

    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))

    if stage.GetPrimAtPath(GROUP_PATH).IsValid():
        stage.RemovePrim(Sdf.Path(GROUP_PATH))
        await omni.kit.app.get_app().next_update_async()

    UsdGeom.Xform.Define(stage, GROUP_PATH)
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    mid = (len(SELECTED_ENTRIES) - 1) * 0.5

    for idx, entry in enumerate(SELECTED_ENTRIES):
        usd_path = repo_root / entry["usd_rel"]
        tex_path = tex_dir / entry["tex_name"]
        if not usd_path.is_file():
            print(f"[Selected4][SKIP] USD 없음: {usd_path}")
            continue
        if not tex_path.is_file():
            print(f"[Selected4][SKIP] 텍스처 없음: {tex_path}")
            continue

        sx = CENTER_POS[0]
        sy = CENTER_POS[1] + (idx - mid) * SPACING_M
        sz = CENTER_POS[2]

        slot_path = f"{GROUP_PATH}/{entry['label']}"
        slot_prim = UsdGeom.Xform.Define(stage, slot_path).GetPrim()
        UsdGeom.XformCommonAPI(slot_prim).SetTranslate(Gf.Vec3d(sx, sy, sz))

        model_prim = UsdGeom.Xform.Define(stage, f"{slot_path}/Model").GetPrim()
        if entry["sub_prim"]:
            model_prim.GetReferences().AddReference(str(usd_path), Sdf.Path(entry["sub_prim"]))
        else:
            model_prim.GetReferences().AddReference(str(usd_path))

        # 먼저 가시성/재질/UV를 적용하기 전에 바운딩으로 위치/스케일 정규화
        # (Triplanar UV가 월드 좌표 기준이므로 먼저 스케일/위치를 맞춘 뒤 UV 생성)
        for p in Usd.PrimRange(model_prim):
            if p.IsA(UsdGeom.Mesh):
                name_low = p.GetName().lower()
                if "shadow" in name_low or (entry["only_mesh_key"] and entry["only_mesh_key"] not in name_low):
                    UsdGeom.Imageable(p).MakeInvisible()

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

        tris = _apply_materials_and_visibility(
            stage=stage,
            slot_path=slot_path,
            model_prim=model_prim,
            only_mesh_key=entry["only_mesh_key"],
            synth_tex=tex_path,
            tie_rgb=entry["tie_rgb"],
        )
        print(f"[Selected4] {entry['label']}: y={sy:.2f}, tex={entry['tex_name']}, tris={tris}")

    if FOCUS_DEBUG_CAM:
        look_at = Gf.Vec3d(CENTER_POS[0], CENTER_POS[1], CENTER_POS[2] + 0.17)
        cam_pos = Gf.Vec3d(
            CENTER_POS[0] + DEBUG_CAM_EYE_OFFSET[0],
            CENTER_POS[1] + DEBUG_CAM_EYE_OFFSET[1],
            CENTER_POS[2] + DEBUG_CAM_EYE_OFFSET[2],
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
        print("[Selected4] 4종 합성 텍스처 비교 스폰 & 뷰포트 시점 이동 완료")


async def _run_safe() -> None:
    try:
        await run_selected4_synth_test()
    except Exception:
        print("[Selected4][ERROR] 예외 발생:")
        traceback.print_exc()


def _register_play_callback() -> None:
    """Play 버튼을 누를 때마다 테스트를 반복 실행하도록 타임라인 이벤트를 구독합니다."""
    if getattr(builtins, "_p3_selected4_play_sub", None) is not None:
        builtins._p3_selected4_play_sub.unsubscribe()
        builtins._p3_selected4_play_sub = None

    if not ENABLE_PLAY_RESPAWN:
        return

    timeline = omni.timeline.get_timeline_interface()
    stream = timeline.get_timeline_event_stream()

    def _on_timeline_event(event) -> None:
        if event.type == int(omni.timeline.TimelineEventType.PLAY):
            print("[Selected4] Play 감지 -> 4종 테스트 재실행")
            asyncio.ensure_future(_run_safe())

    builtins._p3_selected4_play_sub = stream.create_subscription_to_pop(
        _on_timeline_event, name="Selected4_P3_PlayRespawn"
    )
    print("[Selected4] Play 버튼 반복 실행 콜백 등록 완료")


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    _register_play_callback()
    asyncio.ensure_future(_run_safe())
