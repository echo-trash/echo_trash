"""[추가 다운로드 쓰레기 에셋 프리뷰 스크립트]

assets/props/trash_bags_pack/scene.gltf (trash_bags.zip 압축 해제분)를
USD로 변환(이미 변환된 파일이 있으면 재사용)해 Zone B 옆(20.0, 2.5, 0.0)에 띄우고
하위 봉투 메시 목록, 크기(BBox), 외형을 확인합니다.

주의: 원격 Isaac Sim(10.10.0.2)에서 실행하려면 MSI PC 디스크에도
      assets/props/trash_bags_pack/ 폴더가 동기화되어 있어야 합니다.
"""

import asyncio
from pathlib import Path
from typing import List, Optional

import omni.kit.asset_converter as converter
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom

# ============================================================
# 상단 설정 상수
# ============================================================
PACK_REL_DIR = "assets/props/trash_bags_pack"
GLTF_FILENAME = "scene.gltf"
CONVERTED_USD_NAME = "scene_converted.usd"

PREVIEW_PRIM_PATH = "/World/PreviewNewTrash"
PREVIEW_POS = (20.0, 5.0, 0.0)
ROTATE_X_DEG = 0.0             # AssetConverter USD는 이미 Z-up이므로 0.0 유지
HIDE_SHADOW_PLANE = True       # 검은 사각 Shadow_0 평면 숨김
AUTO_NORMALIZE_HEIGHT = True   # 높이가 비정상적으로 크면 TARGET_HEIGHT_M 기준으로 자동 스케일
TARGET_HEIGHT_M = 0.35

FOCUS_DEBUG_CAM = True         # True면 /World/DebugCamRig/DebugCam을 프리뷰 앞으로 자동 이동
DEBUG_CAM_PATH = "/World/DebugCamRig/DebugCam"
DEBUG_CAM_OFFSET = (-1.6, 0.9, 0.75)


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
    raise FileNotFoundError(
        f"'{PACK_REL_DIR}/{GLTF_FILENAME}'를 찾을 수 없습니다. "
        f"(MSI PC에서 실행 중이라면 git pull 또는 폴더 복사가 필요합니다.)"
    )


def _set_camera_look_at(cam_prim: Usd.Prim, cam_pos: Gf.Vec3d, target_pos: Gf.Vec3d) -> None:
    forward = (target_pos - cam_pos).GetNormalized()
    world_up = Gf.Vec3d(0.0, 0.0, 1.0)
    if abs(Gf.Dot(forward, world_up)) > 0.99:
        world_up = Gf.Vec3d(0.0, 1.0, 0.0)
    right = Gf.Cross(forward, world_up).GetNormalized()
    up = Gf.Cross(right, forward).GetNormalized()

    rot_mat = Gf.Matrix4d(
        right[0], right[1], right[2], 0.0,
        up[0], up[1], up[2], 0.0,
        -forward[0], -forward[1], -forward[2], 0.0,
        cam_pos[0], cam_pos[1], cam_pos[2], 1.0,
    )
    xf = UsdGeom.Xformable(cam_prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(rot_mat)


async def preview_new_trash_pack() -> None:
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        print("[PreviewTrash] 열린 Stage가 없습니다. 먼저 01_env_setup_base.py를 실행하세요.")
        return

    pack_dir = _find_pack_dir()
    gltf_path = pack_dir / GLTF_FILENAME
    usd_path = pack_dir / CONVERTED_USD_NAME

    if not usd_path.is_file():
        print(f"[PreviewTrash] glTF -> USD 변환 중: {gltf_path} -> {usd_path}")
        ctx = converter.AssetConverterContext()
        ctx.ignore_materials = False
        ctx.use_meter_as_world_unit = True
        task = converter.get_instance().create_converter_task(str(gltf_path), str(usd_path), None, ctx)
        ok = await task.wait_until_finished()
        if not ok or not usd_path.is_file():
            print(f"[PreviewTrash] 변환 실패: {task.get_error_message()}")
            return
        print("[PreviewTrash] 변환 완료!")
    else:
        print(f"[PreviewTrash] 기존 변환 USD 사용: {usd_path}")

    if stage.GetPrimAtPath(PREVIEW_PRIM_PATH).IsValid():
        stage.RemovePrim(Sdf.Path(PREVIEW_PRIM_PATH))

    xf = UsdGeom.Xform.Define(stage, PREVIEW_PRIM_PATH)
    prim = xf.GetPrim()
    prim.GetReferences().AddReference(str(usd_path))

    xformable = UsdGeom.Xformable(prim)
    xformable.ClearXformOpOrder()
    t_op = xformable.AddTranslateOp()
    t_op.Set(Gf.Vec3d(*PREVIEW_POS))
    xformable.AddRotateXOp().Set(ROTATE_X_DEG)
    s_op = xformable.AddScaleOp()
    s_op.Set(Gf.Vec3f(1.0, 1.0, 1.0))

    # 검은 사각 가짜 그림자 평면(Shadow) 숨김 처리 (BBox 계산 전에 숨겨야 크기 왜곡 방지)
    if HIDE_SHADOW_PLANE:
        for p in Usd.PrimRange(prim):
            if "shadow" in p.GetName().lower():
                UsdGeom.Imageable(p).MakeInvisible()

    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
    )
    bbox = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
    size = bbox.GetSize()
    print(f"[PreviewTrash] 원본 로드 크기(m): {tuple(round(float(v), 4) for v in size)}")

    if AUTO_NORMALIZE_HEIGHT and size[2] > 1e-4:
        ratio = TARGET_HEIGHT_M / float(size[2])
        if abs(ratio - 1.0) > 0.25:
            s_op.Set(Gf.Vec3f(ratio, ratio, ratio))
            bbox_cache.Clear()
            bbox = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
            size = bbox.GetSize()
            print(
                f"[PreviewTrash] 높이 {TARGET_HEIGHT_M}m 기준 스케일 보정({ratio:.4f}) -> "
                f"최종 크기(m): {tuple(round(float(v), 4) for v in size)}"
            )

    # 바닥 z=0에 맞추기
    min_z = float(bbox.GetMin()[2])
    if abs(min_z - PREVIEW_POS[2]) > 0.002:
        t_op.Set(Gf.Vec3d(PREVIEW_POS[0], PREVIEW_POS[1], PREVIEW_POS[2] - min_z))

    meshes = [str(p.GetPath()) for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh)]
    print(f"[PreviewTrash] 포함 메시 ({len(meshes)}개):")
    for m in meshes:
        print(f"  - {m}")

    if FOCUS_DEBUG_CAM:
        cam_prim = stage.GetPrimAtPath(DEBUG_CAM_PATH)
        if cam_prim.IsValid():
            look_at = Gf.Vec3d(PREVIEW_POS[0], PREVIEW_POS[1], PREVIEW_POS[2] + TARGET_HEIGHT_M * 0.5)
            cam_pos = Gf.Vec3d(
                PREVIEW_POS[0] + DEBUG_CAM_OFFSET[0],
                PREVIEW_POS[1] + DEBUG_CAM_OFFSET[1],
                PREVIEW_POS[2] + DEBUG_CAM_OFFSET[2],
            )
            _set_camera_look_at(cam_prim, cam_pos, look_at)
            print(f"[PreviewTrash] 디버그 카메라 시점을 프리뷰 위치로 이동했습니다.")


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    asyncio.ensure_future(preview_new_trash_pack())
