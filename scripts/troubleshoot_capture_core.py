"""범용 트러블슈팅 캡처·녹화 & 상태 동기화 코어 모듈 (시뮬레이터/프레임워크 비종속).

어떤 프로젝트(Isaac Sim, ROS 2, Gazebo, 일반 파이썬 앱 등)에서도 상태 수집 콜백만 연결하면
1) 단일 스냅샷: `<tag>_<ts>.png` + `<tag>_<ts>.json`
2) 연속 녹화  : `<tag>_<ts>.mp4` + `<tag>_<ts>_timeline.jsonl` (프레임별 상태 1:1 매칭)
을 동일한 포맷으로 저장할 수 있습니다.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


class CaptureSession:
    """스냅샷(PNG+JSON) 및 녹화(MP4+JSONL)를 동기화 저장하는 범용 세션 관리자."""

    def __init__(
        self,
        output_dir: Path,
        state_provider: Optional[Callable[[], Dict[str, Any]]] = None,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.state_provider = state_provider

        self._recording = False
        self._rec_name = ""
        self._rec_dir: Optional[Path] = None
        self._rec_jsonl_path: Optional[Path] = None
        self._rec_jsonl_fp = None
        self._frame_idx = 0

    @property
    def is_recording(self) -> bool:
        return self._recording

    def collect_state(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """현재 상태 딕셔너리를 수집해 타임스탬프와 함께 반환합니다."""
        data: Dict[str, Any] = {
            "wall_time": datetime.now().isoformat(timespec="milliseconds"),
        }
        if self.state_provider is not None:
            try:
                provided = self.state_provider()
                if isinstance(provided, dict):
                    data.update(provided)
            except Exception as exc:
                data["state_provider_error"] = str(exc)
        if extra:
            data.update(extra)
        return data

    def next_snapshot_paths(self, tag: str = "snap") -> tuple[Path, Path]:
        """새 스냅샷용 (png_path, json_path) 쌍을 생성합니다."""
        stem = f"{tag}_{_now_tag()}"
        png_path = self.output_dir / f"{stem}.png"
        json_path = self.output_dir / f"{stem}.json"
        idx = 1
        while png_path.exists() or json_path.exists():
            png_path = self.output_dir / f"{stem}_{idx:02d}.png"
            json_path = self.output_dir / f"{stem}_{idx:02d}.json"
            idx += 1
        return png_path, json_path

    def write_snapshot_state(
        self,
        json_path: Path,
        image_path: Optional[Path] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """스냅샷 시점의 상태 JSON을 기록합니다."""
        state = self.collect_state(extra=extra)
        if image_path is not None:
            state["image_file"] = image_path.name
        json_path.write_text(json.dumps(state, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return state

    def start_recording(self, tag: str = "rec") -> Path:
        """연속 녹화 세션을 시작하고 임시 프레임 폴더 + JSONL 로그를 엽니다."""
        if self._recording:
            raise RuntimeError("이미 녹화가 진행 중입니다.")
        self._rec_name = f"{tag}_{_now_tag()}"
        self._rec_dir = self.output_dir / f".tmp_{self._rec_name}"
        self._rec_dir.mkdir(parents=True, exist_ok=True)
        self._rec_jsonl_path = self.output_dir / f"{self._rec_name}_timeline.jsonl"
        self._rec_jsonl_fp = self._rec_jsonl_path.open("w", encoding="utf-8")
        self._frame_idx = 0
        self._recording = True
        return self._rec_jsonl_path

    def next_frame_path(self) -> Path:
        """녹화 중 다음 프레임 이미지 경로를 반환합니다."""
        if not self._recording or self._rec_dir is None:
            raise RuntimeError("녹화가 시작되지 않았습니다.")
        return self._rec_dir / f"frame_{self._frame_idx:06d}.png"

    def log_frame_state(self, extra: Optional[Dict[str, Any]] = None) -> int:
        """현재 프레임 인덱스와 상태를 timeline.jsonl 한 줄로 기록하고 인덱스를 증가시킵니다."""
        if not self._recording or self._rec_jsonl_fp is None:
            raise RuntimeError("녹화가 시작되지 않았습니다.")
        idx = self._frame_idx
        state = self.collect_state(extra={"frame_idx": idx, **(extra or {})})
        self._rec_jsonl_fp.write(json.dumps(state, ensure_ascii=False, default=str) + "\n")
        self._rec_jsonl_fp.flush()
        self._frame_idx += 1
        return idx

    def stop_recording(self, fps: int = 24, keep_frames: bool = False) -> Dict[str, Any]:
        """녹화를 종료하고 ffmpeg로 MP4 인코딩 후 결과 요약 딕셔너리를 반환합니다."""
        if not self._recording:
            return {"recording": False}

        self._recording = False
        if self._rec_jsonl_fp is not None:
            self._rec_jsonl_fp.close()
            self._rec_jsonl_fp = None

        mp4_path = self.output_dir / f"{self._rec_name}.mp4"
        encoded = False
        encode_error = None

        if self._rec_dir is not None and self._frame_idx > 0:
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin:
                cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-framerate",
                    str(max(1, int(fps))),
                    "-i",
                    str(self._rec_dir / "frame_%06d.png"),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-vf",
                    "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    str(mp4_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode == 0 and mp4_path.is_file():
                    encoded = True
                else:
                    encode_error = proc.stderr[-500:] if proc.stderr else f"ffmpeg exit {proc.returncode}"
            else:
                encode_error = "ffmpeg 미설치 (프레임 폴더 보존됨)"

        if encoded and not keep_frames and self._rec_dir is not None and self._rec_dir.exists():
            shutil.rmtree(self._rec_dir, ignore_errors=True)

        return {
            "frames": self._frame_idx,
            "mp4": str(mp4_path) if encoded else None,
            "timeline_jsonl": str(self._rec_jsonl_path) if self._rec_jsonl_path else None,
            "frames_dir": str(self._rec_dir) if (not encoded or keep_frames) and self._rec_dir else None,
            "encode_error": encode_error,
        }
