"""[3단계 테스크 B: 쓰레기 인식용 상대 좌표 다각도 캡처]

이미 세팅된 Stage(/World/TrashBags/<TARGET_BAG_NAME>)의 쓰레기 봉투를 대상으로:
1. 타겟 봉투의 현재 월드 좌표를 읽어, 정의된 상대 좌표(RELATIVE_VIEWPOINTS)마다
   전용 캡처 카메라(/World/CaptureRig/CaptureCam)를 배치하고 타겟 중심을 바라보게 회전시킵니다.
2. 활성 뷰포트 카메라를 전환해 PNG 이미지를 저장하고, 촬영 메타데이터(views_meta.json)를 기록합니다.
"""

import asyncio
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import omni.kit.app
import omni.kit.viewport.utility as vp_util
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom

# ============================================================
# 상단 설정 상수
# ============================================================
TARGET_BAG_PATH = "/World/TrashBags/TrashBag_01"
CAPTURE_RIG_PATH = "/World/CaptureRig"
CAPTURE_CAM_PATH = "/World/CaptureRig/CaptureCam"
TARGET_LOOK_OFFSET_Z = 0.12  # 봉투 바닥 기준 중심 높이 보정 (m)
SETTLE_FRAMES = 6            # 카메라 이동 후 렌더 안정화 대기 프레임 수

# 타겟 봉투 기준 상대 좌표 목록: (뷰 이름, dx, dy, dz) [단위: m]
RELATIVE_VIEWPOINTS: List[Tuple[str, float, float, float]] = [
    ("front_mid", -0.80, 0.00, 0.45),
    ("front_left_45", -0.60, 0.55, 0.45),
    ("front_right_45", -0.60, -0.55, 0.45),
    ("top_angled", -0.35, 0.00, 0.85),
    ("close_side", -0.45, 0.25, 0.28),
]


def _resolve_output_dir() -> Path:
    """캡처 이미지 저장 폴더 경로를 반환합니다."""
    candidates: List[Path] = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[1])
    home = Path.home()
    candidates.extend([home / "echo_trash", home / "workspace" / "echo_trash"])
    for root in candidates:
        if root.is_dir():
            out_dir = root / "captures" / "trashbag_views"
            out_dir.mkdir(parents=True, exist_ok=True)
            return out_dir
    out_dir = home / "echo_trash_captures"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _get_prim_world_pos(stage: Usd.Stage, prim_path: str) -> Optional[Gf.Vec3d]:
    """대상 프림의 현재 월드 좌표를 반환합니다."""
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return None
    mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return mat.ExtractTranslation()


def _set_camera_look_at(cam_prim: Usd.Prim, cam_pos: Gf.Vec3d, target_pos: Gf.Vec3d) -> None:
    """USD 카메라(-Z 전방, +Y 상방)가 target_pos를 바라보도록 월드 Transform을 설정합니다."""
    forward = (target_pos - cam_pos).GetNormalized()
    world_up = Gf.Vec3d(0.0, 0.0, 1.0)
    if abs(Gf.Dot(forward, world_up)) > 0.99:
        world_up = Gf.Vec3d(0.0, 1.0, 0.0)
    right = Gf.Cross(forward, world_up).GetNormalized()
    up = Gf.Cross(right, forward).GetNormalized()

    # USD 카메라는 로컬 -Z가 시선 방향
    rot_mat = Gf.Matrix4d(
        right[0], right[1], right[2], 0.0,
        up[0], up[1], up[2], 0.0,
        -forward[0], -forward[1], -forward[2], 0.0,
        cam_pos[0], cam_pos[1], cam_pos[2], 1.0,
    )
    xformable = UsdGeom.Xformable(cam_prim)
    xformable.ClearXformOpOrder()
    xformable.AddTransformOp().Set(rot_mat)


async def run_capture_views_task() -> None:
    """타겟 봉투 주변의 상대 좌표들을 순회하며 뷰포트를 캡처합니다."""
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        print("[CaptureTask] 열린 Stage가 없습니다. 먼저 01_env_setup_base.py를 실행하세요.")
        return

    bag_pos = _get_prim_world_pos(stage, TARGET_BAG_PATH)
    if bag_pos is None:
        print(
            f"[CaptureTask] 타겟 봉투 '{TARGET_BAG_PATH}'를 찾을 수 없습니다.\n"
            "먼저 02_01_place_trashbags.py를 실행해 봉투를 배치하세요."
        )
        return

    viewport = vp_util.get_active_viewport()
    if viewport is None:
        print("[CaptureTask] 활성 Viewport를 찾을 수 없습니다 (GUI 모드 필요).")
        return

    prev_cam_path = viewport.camera_path
    if not stage.GetPrimAtPath(CAPTURE_RIG_PATH).IsValid():
        UsdGeom.Xform.Define(stage, CAPTURE_RIG_PATH)

    cam_schema = UsdGeom.Camera.Define(stage, CAPTURE_CAM_PATH)
    cam_schema.CreateFocalLengthAttr(24.0)
    cam_prim = cam_schema.GetPrim()

    out_dir = _resolve_output_dir()
    look_target = Gf.Vec3d(bag_pos[0], bag_pos[1], bag_pos[2] + TARGET_LOOK_OFFSET_Z)
    app = omni.kit.app.get_app()

    meta_records: List[Dict] = []
    viewport.camera_path = Sdf.Path(CAPTURE_CAM_PATH)

    print(f"[CaptureTask] 캡처 시작 -> 저장 폴더: {out_dir}")
    for view_name, dx, dy, dz in RELATIVE_VIEWPOINTS:
        cam_pos = Gf.Vec3d(bag_pos[0] + dx, bag_pos[1] + dy, bag_pos[2] + dz)
        _set_camera_look_at(cam_prim, cam_pos, look_target)

        for _ in range(SETTLE_FRAMES):
            await app.next_update_async()

        img_path = out_dir / f"{view_name}.png"
        vp_util.capture_viewport_to_file(viewport, str(img_path))
        await app.next_update_async()

        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        print(f"  [저장] {img_path.name} (상대좌표=({dx:+.2f}, {dy:+.2f}, {dz:+.2f}), 거리={dist:.2f}m)")
        meta_records.append(
            {
                "view_name": view_name,
                "image_file": img_path.name,
                "relative_offset_m": [dx, dy, dz],
                "camera_world_pos_m": [round(float(v), 4) for v in cam_pos],
                "target_world_pos_m": [round(float(v), 4) for v in look_target],
            }
        )

    # 원래 뷰포트 카메라 복원
    viewport.camera_path = prev_cam_path

    meta_path = out_dir / "views_meta.json"
    meta_path.write_text(json.dumps(meta_records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[CaptureTask] 완료! 메타데이터 저장: {meta_path}")


if __name__ in ("__main__", "isaacsim.code_editor.vscode.extension") or "__file__" not in globals():
    asyncio.ensure_future(run_capture_views_task())
