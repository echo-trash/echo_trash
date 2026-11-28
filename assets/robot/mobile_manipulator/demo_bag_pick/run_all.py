"""demo_bag_pick 원클릭 실행 런처 (setup_scene + spawn_bags + autoplay + F9/Ctrl+F9 녹화기)."""

import os
from pathlib import Path


def _demo_dir() -> Path:
    if os.environ.get("ECHO_TRASH_ROOT"):
        return Path(os.environ["ECHO_TRASH_ROOT"]).resolve() / "assets/robot/mobile_manipulator/demo_bag_pick"
    f = globals().get("__file__")
    if f:
        p = Path(f).resolve()
        for parent in [p] + list(p.parents):
            if (parent / "AGENTS.md").is_file():
                return parent / "assets/robot/mobile_manipulator/demo_bag_pick"
    for cand in (Path.home() / "workspace" / "echo_trash", Path.home() / "echo_trash"):
        if (cand / "AGENTS.md").is_file():
            return cand / "assets/robot/mobile_manipulator/demo_bag_pick"
    raise RuntimeError("ECHO_TRASH_ROOT 환경변수를 저장소 루트로 지정하세요.")


DEMO_DIR = _demo_dir()
REPO_ROOT = DEMO_DIR.parents[3]

for fname in ("setup_scene.py", "spawn_bags.py", "autoplay.py"):
    fp = str(DEMO_DIR / fname)
    exec(compile(open(fp, encoding="utf-8").read(), fp, "exec"), {"__name__": "__main__", "__file__": fp})

rec_fp = str(REPO_ROOT / "isaac_sim" / "troubleshoot_recorder.py")
if Path(rec_fp).is_file():
    exec(compile(open(rec_fp, encoding="utf-8").read(), rec_fp, "exec"), {"__name__": "__main__", "__file__": rec_fp})

print("[run_all] 데모 세팅 완료! Play 버튼을 눌러 확인하세요.")
