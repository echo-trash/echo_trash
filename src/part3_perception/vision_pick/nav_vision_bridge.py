"""mission_runner.py(전체 시나리오)용 vision_pick 풀 알고리즘(인식 + 파지 + Tray 바구니 적재) 브리지.

- 지원 vp_mode (A/B 비교용):
  1) "pitch_fallback" (Track A - 초기 수직 PCA 재사용 + 3단계 접근각 완화, 베이스 재배치 없음)
  2) "pitch_rescan"   (Track A - 경사 진입각 채택 시 해당 각도에서 D455 재스캔·PCA 보정 후 재계획)
  3) "vertical_repos" (Track B - 수직 90° 고정 + M4 베이스 재배치)
- 구조 (12-02 jhk 정리): 이 파일 = 바깥(호스트) 쪽 — 인자 정리·Isaac 소켓 호출·실시간 로그·결과 기록.
  Isaac 안에서 도는 알고리즘 본체는 `isaac_pick_job.py` (보통 파이썬 모듈, 단계별 함수).
  예전에는 본체 약 700줄이 이 파일의 f-문자열이었음.
- 모든 실행은 `captures/vision_pick/scenario_runs/<YYYYMMDD_HHMMSS>_<git_sha>_<vp_mode>/`에
  3-패널 리포트 이미지(RGB+Mask | Depth | XY 2D PCA), 파지 스냅샷, `results.json`, 누적 `history.csv`를 자동 저장한다.
"""

from __future__ import annotations

import csv
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from isaac_exec import exec_remote  # noqa: E402
from .report_viz import get_git_run_info, make_run_dir_name  # noqa: E402

HISTORY_FIELDS = [
    "timestamp",
    "git_sha",
    "git_subject",
    "run_id",
    "vp_mode",
    "door",
    "ok",
    "reason",
    "used_strategy",
    "used_pitch_deg",
    "repositioned",
    "rescan_applied",
    "rescan_delta_pos_cm",
    "rescan_delta_yaw_deg",
    "min_clr_cm",
    "grip_why",
    "forces_n",
    "lift_forces_n",
    "force_hold_steps",
    "drop_ik_ok",
    "drop_pitch_deg",
    "gt_pos_err_cm",
    "gt_bag_dz_cm",
    "gt_in_basket",
    "elapsed_s",
    "observe_img",
    "rescan_img",
    "grasp_img",
    "kin_img",
    "ts_img",
]


def _append_run_logs(
    run_dir: Path,
    git_sha: str,
    git_subject: str,
    vp_mode: str,
    door_name: str,
    payload: Dict[str, Any],
    elapsed_s: float,
) -> None:
    """실행 결과를 run_dir/results.json 및 scenario_runs/history.csv에 누적 기록."""
    run_dir.mkdir(parents=True, exist_ok=True)
    record = dict(payload)
    record["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    record["git_sha"] = git_sha
    record["git_subject"] = git_subject
    record["run_id"] = run_dir.name
    record["vp_mode"] = vp_mode
    record["door"] = door_name
    record["elapsed_s"] = round(elapsed_s, 2)

    results_json = run_dir / "results.json"
    existing = []
    if results_json.is_file():
        try:
            existing = json.loads(results_json.read_text(encoding="utf-8"))
        except Exception:
            existing = []
    existing.append(record)
    results_json.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    history_csv = run_dir.parent / "history.csv"
    write_hdr = not history_csv.is_file()
    with history_csv.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if write_hdr:
            w.writeheader()
        w.writerow({k: record.get(k, "") for k in HISTORY_FIELDS})


MODEL_FILES = {
    "v6": REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v6.pt",
    "v2": REPO_ROOT / "src/part3_perception/models/echo_trash_yolov8n_seg_v2.pt",
}
EXEC_TIMEOUT_S = 140.0

# Isaac 에 보내는 짧은 호출 코드: 모듈 캐시를 지우고(.pyc 재사용 방지) isaac_pick_job.run(params)
_STUB = r"""
import importlib, json, os, shutil, site, sys
_pyver = f"python{sys.version_info.major}.{sys.version_info.minor}"
for _sp in (os.path.expanduser(f"~/isaacsim/kit/python/lib/{_pyver}/site-packages"),
            os.path.abspath(os.path.join(os.path.dirname(sys.executable), "python", "lib", _pyver, "site-packages")),
            os.path.abspath(os.path.join(os.path.dirname(sys.executable), "..", "lib", _pyver, "site-packages"))):
    if os.path.isdir(_sp) and _sp not in sys.path:
        site.addsitedir(_sp)
_repo = __REPO__
if _repo in sys.path:
    sys.path.remove(_repo)
sys.path.insert(0, _repo)
# Isaac Sim(Kit)의 SourceFileLoader.path_stats 캐시가 구버전 .pyc 를 재사용하는 현상 차단
shutil.rmtree(os.path.join(_repo, "src", "part3_perception", "vision_pick", "__pycache__"), ignore_errors=True)
for _mk in [k for k in list(sys.modules) if k == "src.part3_perception.vision_pick" or k.startswith("src.part3_perception.vision_pick.")]:
    del sys.modules[_mk]
importlib.invalidate_caches()
from src.part3_perception.vision_pick.isaac_pick_job import run as _vp_run
print("VP_FULL_RES:" + json.dumps(_vp_run(json.loads(__PARAMS__)), default=str))
"""


def resolve_model(model_name: str) -> str:
    """'v6'·'v2' → 저장소 파일, 그 밖에는 경로로 봄 (v9 는 어댑터가 경로로 넘김)"""
    return str(MODEL_FILES.get(model_name, model_name))


def _tail_live_log(path: Path, start_off: int, stop_evt: threading.Event,
                   on_line: Optional[Callable[[str], None]]) -> None:
    """Isaac 쪽이 쓰는 live_trace.log 를 0.2 s 마다 읽어 [VP-LIVE] 로 출력"""
    off = start_off
    while not stop_evt.is_set():
        if path.is_file():
            try:
                with path.open("r", encoding="utf-8") as f:
                    f.seek(off)
                    chunk = f.read()
                    off = f.tell()
                for ln in chunk.splitlines():
                    if ln.strip():
                        print(f"[VP-LIVE] {ln}", flush=True)
                        if on_line is not None:
                            on_line(ln)
            except Exception:
                pass
        stop_evt.wait(0.2)


def run_full_vision_pick_and_load(
    host: str,
    port: int,
    door_name: str,
    slot_idx: int = 0,
    model_name: str = "v6",
    vp_mode: str = "pitch_fallback",
    run_dir: Optional[str] = None,
    on_live_line: Optional[Callable[[str], None]] = None,
    target_xy_world: Optional[tuple] = None,
    gt_bag_path: Optional[str] = None,
    bag_class: str = "trash_bag",
) -> Dict[str, Any]:
    """Isaac Sim 안에서 vision_pick 풀 알고리즘(M1~M6)으로 파지 후 Tray AMR 바구니에 적재.

    target_xy_world: 미션이 고른 봉투 월드 XY (한 구역 여러 개일 때 그 봉투 우선). gt_bag_path: 평가 기록용 정답 봉투 prim.
    실패 시 결과에 suggested_base_pose(월드)가 있으면 '그 자리로 가면 잡힘' (이동은 호출 쪽이).
    """
    t_start = time.perf_counter()
    git_sha, git_subject = get_git_run_info(REPO_ROOT)
    if run_dir:
        out_dir = Path(run_dir)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = REPO_ROOT / "captures" / "vision_pick" / "scenario_runs" / make_run_dir_name(ts, git_sha, vp_mode)
    out_dir.mkdir(parents=True, exist_ok=True)

    params = {
        "door_name": door_name, "slot_idx": int(slot_idx), "vp_mode": vp_mode, "git_sha": git_sha,
        "model_path": resolve_model(model_name), "out_dir": str(out_dir), "bag_class": bag_class,
        "target_xy_world": [float(target_xy_world[0]), float(target_xy_world[1])] if target_xy_world is not None else None,
        "gt_bag_path": gt_bag_path,
    }
    code = _STUB.replace("__REPO__", repr(str(REPO_ROOT))).replace("__PARAMS__", repr(json.dumps(params)))

    live = out_dir / "live_trace.log"
    stop_evt = threading.Event()
    thr = threading.Thread(target=_tail_live_log, daemon=True,
                           args=(live, live.stat().st_size if live.is_file() else 0, stop_evt, on_live_line))
    thr.start()
    try:
        res = exec_remote(code, host=host, port=port, timeout=EXEC_TIMEOUT_S)
    finally:
        stop_evt.set()
        thr.join(timeout=1.0)

    elapsed_s = time.perf_counter() - t_start
    if res.get("traceback"):
        out = {"ok": False, "reason": "vp_exec_error", "detail": "\n".join(res["traceback"])}
    else:
        lines = [l for l in (res.get("output") or "").splitlines() if l.startswith("VP_FULL_RES:")]
        if lines:
            out = json.loads(lines[-1][len("VP_FULL_RES:"):])
            out["run_dir"] = str(out_dir)
        else:
            out = {"ok": False, "reason": "vp_empty_response", "output": (res.get("output") or "")[-300:]}
    _append_run_logs(out_dir, git_sha, git_subject, vp_mode, door_name, out, elapsed_s)
    return out
