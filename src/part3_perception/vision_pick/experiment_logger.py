"""실행 결과 자동 아카이빙 로거 (덮어쓰기 방지 + git 해시/설정 스냅샷 + history.csv 누적).

저장 구조:
- captures/vision_pick/runs/YYYYMMDD_HHMMSS_<tag>/
    - summary.json  (git commit, tag, config 스냅샷, 전체 결과 리스트)
    - report_*.png  (시각화 이미지들)
- captures/vision_pick/runs/history.csv (실행마다 1행씩 append)
- captures/vision_pick/latest -> 최신 런 폴더 심볼릭 링크
"""

from __future__ import annotations

import csv
import dataclasses
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import REPO_ROOT


def _git_short_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


class ExperimentLogger:
    """매 실행마다 고유 런 폴더와 누적 history.csv를 관리하는 경량 로거."""

    def __init__(self, tag: str, base_dir: Optional[str | Path] = None) -> None:
        self.base_dir = Path(base_dir) if base_dir is not None else (REPO_ROOT / "captures/vision_pick")
        self.runs_dir = self.base_dir / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_tag = "".join(c if (c.isalnum() or c in "-_") else "_" for c in tag)
        self.run_id = f"{ts}_{safe_tag}"
        self.run_dir = self.runs_dir / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.git_hash = _git_short_hash()
        self.tag = tag

        # latest 심볼릭 링크 갱신
        latest_link = self.base_dir / "latest"
        try:
            if latest_link.is_symlink() or latest_link.exists():
                latest_link.unlink()
            latest_link.symlink_to(self.run_dir.resolve())
        except Exception:
            pass

    def save_summary(
        self,
        results: List[Dict[str, Any]],
        cfg: Any = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """런 폴더에 summary.json 저장 + runs/history.csv에 행 추가."""
        payload = {
            "run_id": self.run_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "git_hash": self.git_hash,
            "tag": self.tag,
            "meta": extra_meta or {},
            "config": dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else None,
            "results": results,
        }
        summary_path = self.run_dir / "summary.json"
        summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

        # history.csv 누적
        csv_path = self.runs_dir / "history.csv"
        fieldnames = [
            "run_id", "git_hash", "tag", "model", "bag", "ok",
            "conf", "depth_min_m", "width_cm", "err_xy_cm", "err_yaw_deg", "std_cm", "pick_ok",
        ]
        write_header = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            model_name = (extra_meta or {}).get("model", "")
            for r in results:
                writer.writerow({
                    "run_id": self.run_id,
                    "git_hash": self.git_hash,
                    "tag": self.tag,
                    "model": r.get("model", model_name),
                    "bag": r.get("bag", ""),
                    "ok": r.get("ok", ""),
                    "conf": r.get("conf", ""),
                    "depth_min_m": r.get("depth_min_m", ""),
                    "width_cm": r.get("width_cm", ""),
                    "err_xy_cm": r.get("err_xy_cm", ""),
                    "err_yaw_deg": r.get("err_yaw_deg", ""),
                    "std_cm": r.get("std_cm", ""),
                    "pick_ok": r.get("pick_ok", ""),
                })
        return summary_path
