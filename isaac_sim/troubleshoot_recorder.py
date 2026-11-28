"""Isaac Sim 트러블슈팅 핫키 캡처·녹화 어댑터 (F9 스냅샷 / Ctrl+F9 녹화 토글).

사용법:
  Isaac Sim Script Editor 또는 VS Code Isaac Sim 익스텐션에서 1회 실행해 두면:
  - F9      : 현재 뷰포트 PNG + Isaac Sim 상태(Play/Stop, 시간, 카메라, 선택 프림 좌표/관절값) JSON 동시 저장
  - Ctrl+F9 : 녹화 시작/종료 토글 (MP4 영상 + 프레임별 timeline.jsonl 동기화 저장)

저장 경로:
  기본 `<repo_root>/docs/troubleshooting/captures/` (환경변수 `TS_CAPTURE_DIR`로 변경 가능)
"""

from __future__ import annotations

import asyncio
import builtins
import os
import sys
from pathlib import Path
from typing import Any, Dict

import carb.input
import omni.appwindow
import omni.kit.app
import omni.kit.viewport.utility as vp_util
import omni.timeline
import omni.usd
from pxr import UsdGeom, UsdPhysics


def _repo_root() -> Path:
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve()
    candidates = []
    f = globals().get("__file__")
    if f:
        p = Path(f).resolve()
        candidates.extend([p] + list(p.parents))
    candidates.extend([Path.cwd()] + list(Path.cwd().parents))
    candidates.extend([Path.home() / "workspace" / "echo_trash", Path.home() / "echo_trash"])
    for cand in candidates:
        if (cand / "AGENTS.md").is_file() and (cand / "scripts" / "troubleshoot_capture_core.py").is_file():
            return cand
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요.")


ROOT = _repo_root()
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from troubleshoot_capture_core import CaptureSession  # noqa: E402


def _collect_isaac_state() -> Dict[str, Any]:
    """Isaac Sim 현재 타임라인·뷰포트 카메라·선택 프림의 좌표/관절 상태를 수집합니다."""
    tl = omni.timeline.get_timeline_interface()
    ctx = omni.usd.get_context()
    stage = ctx.get_stage()
    vp = vp_util.get_active_viewport()

    state: Dict[str, Any] = {
        "stage_url": ctx.get_stage_url() or "",
        "is_playing": bool(tl.is_playing()),
        "sim_time_s": round(float(tl.get_current_time()), 4),
        "camera_path": str(vp.camera_path) if vp else "",
    }

    if stage is not None and vp is not None:
        cam_prim = stage.GetPrimAtPath(vp.camera_path)
        if cam_prim.IsValid() and cam_prim.IsA(UsdGeom.Xformable):
            cam_xf = UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(0)
            cam_pos = cam_xf.ExtractTranslation()
            state["camera_xyz"] = [round(float(cam_pos[i]), 4) for i in range(3)]

        sel_paths = ctx.get_selection().get_selected_prim_paths() or []
        selected_info = []
        for sp in sel_paths[:6]:
            prim = stage.GetPrimAtPath(sp)
            if not prim.IsValid():
                continue
            item: Dict[str, Any] = {"path": sp, "type": prim.GetTypeName()}
            if prim.IsA(UsdGeom.Xformable):
                xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
                t = xf.ExtractTranslation()
                q = xf.ExtractRotationQuat()
                img = q.GetImaginary()
                item["world_xyz"] = [round(float(t[i]), 4) for i in range(3)]
                item["world_quat_wxyz"] = [
                    round(float(q.GetReal()), 5),
                    round(float(img[0]), 5),
                    round(float(img[1]), 5),
                    round(float(img[2]), 5),
                ]
            if prim.IsA(UsdPhysics.Joint):
                for attr_name in ("state:angular:physics:position", "drive:angular:physics:targetPosition"):
                    a = prim.GetAttribute(attr_name)
                    if a and a.Get() is not None:
                        item[attr_name.split(":")[-1]] = round(float(a.Get()), 3)
            selected_info.append(item)
        if selected_info:
            state["selected_prims"] = selected_info

    return state


class IsaacTroubleshootRecorder:
    """Isaac Sim 뷰포트 F9(스냅샷) / F10(녹화) 핫키 핸들러."""

    def __init__(self, output_dir: Path, record_fps: int = 20) -> None:
        self.session = CaptureSession(output_dir=output_dir, state_provider=_collect_isaac_state)
        self.record_fps = record_fps
        self._busy_capture = False
        self._frame_in_flight = False
        self._kb_sub = None
        self._upd_sub = None
        self._install()

    def _install(self) -> None:
        self.uninstall()
        app_window = omni.appwindow.get_default_app_window()
        keyboard = app_window.get_keyboard()
        inp = carb.input.acquire_input_interface()
        self._kb_sub = inp.subscribe_to_keyboard_events(keyboard, self._on_key)
        self._upd_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
            self._on_update, name="echo_trash_ts_recorder"
        )

    def uninstall(self) -> None:
        if self.session.is_recording:
            self.session.stop_recording(fps=self.record_fps)
        if self._kb_sub is not None:
            app_window = omni.appwindow.get_default_app_window()
            keyboard = app_window.get_keyboard()
            carb.input.acquire_input_interface().unsubscribe_to_keyboard_events(keyboard, self._kb_sub)
            self._kb_sub = None
        if self._upd_sub is not None:
            self._upd_sub.unsubscribe()
            self._upd_sub = None

    def _on_key(self, event, *_args, **_kwargs) -> bool:
        if event.type != carb.input.KeyboardEventType.KEY_PRESS:
            return True
        if event.input == carb.input.KeyboardInput.F9:
            ctrl = bool(event.modifiers & carb.input.KEYBOARD_MODIFIER_FLAG_CONTROL)
            if ctrl:
                self.toggle_recording()
            else:
                asyncio.ensure_future(self.capture_snapshot())
        return True

    async def capture_snapshot(self) -> None:
        if self._busy_capture:
            return
        self._busy_capture = True
        try:
            vp = vp_util.get_active_viewport()
            if vp is None:
                print("[TS Recorder] 활성 뷰포트 없음")
                return
            png_path, json_path = self.session.next_snapshot_paths("snap")
            self.session.write_snapshot_state(json_path, image_path=png_path)
            helper = vp_util.capture_viewport_to_file(vp, str(png_path))
            await helper.wait_for_result()
            print(f"[TS Snapshot] 저장 완료: {png_path.name} + {json_path.name}")
        finally:
            self._busy_capture = False

    def toggle_recording(self) -> None:
        if not self.session.is_recording:
            jsonl = self.session.start_recording("rec")
            print(f"[TS Record] 녹화 시작 (Ctrl+F9로 종료) -> {jsonl.name}")
        else:
            res = self.session.stop_recording(fps=self.record_fps)
            print(f"[TS Record] 녹화 종료: frames={res.get('frames')}, mp4={res.get('mp4')}, log={res.get('timeline_jsonl')}")
            if res.get("encode_error"):
                print(f"[TS Record warn] {res['encode_error']}")

    def _on_update(self, _e) -> None:
        if not self.session.is_recording or self._frame_in_flight:
            return
        vp = vp_util.get_active_viewport()
        if vp is None:
            return
        self._frame_in_flight = True
        asyncio.ensure_future(self._capture_rec_frame(vp))

    async def _capture_rec_frame(self, vp) -> None:
        try:
            if not self.session.is_recording:
                return
            fpath = self.session.next_frame_path()
            self.session.log_frame_state()
            helper = vp_util.capture_viewport_to_file(vp, str(fpath))
            await helper.wait_for_result()
        finally:
            self._frame_in_flight = False


def install_recorder():
    prev = getattr(builtins, "_echo_ts_recorder", None)
    if prev is not None:
        prev.uninstall()
    out_dir = Path(os.environ.get("TS_CAPTURE_DIR", str(ROOT / "docs" / "troubleshooting" / "captures")))
    rec = IsaacTroubleshootRecorder(output_dir=out_dir)
    builtins._echo_ts_recorder = rec
    print(f"[TS Recorder] 활성화 완료! (F9: 스냅샷 PNG+JSON, Ctrl+F9: 녹화 토글 MP4+JSONL) -> {out_dir}")
    return rec


if __name__ == "__main__":
    install_recorder()
