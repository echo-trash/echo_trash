#!/usr/bin/env python3
"""Echo Trash — 장면 준비 한 번 (echo_trash.launch.py 의 첫 단계, 12-02 jhk, WORKLOG 64)

Isaac 장면 준비는 ROS 노드가 아니라 Isaac 안에서 도는 스크립트(코드 소켓으로 보냄)라서,
launch 가 이 파일을 먼저 한 번 실행하고 '성공(코드 0)' 하면 Nav2·어댑터·미션·화면 노드를 띄운다.

하는 일 (run_full_scenario.py 의 같은 함수 재사용):
  1) Isaac 코드 소켓 연결 + ROS_DOMAIN_ID 가 Isaac 과 같은지
  2) 이미 떠 있는 Nav2 런치 / 남은 Nav2 노드가 없는지 (같은 이름이 겹치면 Nav2 목표가 전부 실패 — 12-01 겪음)
  3) 장면 준비: setup_scene.py → nav_spawn_bag.py (봉투·점선 구역) → 봉투 설정 → Play   (--skip-setup 이면 생략)
  4) YOLO 인식이면 손목 카메라 ROS 발행 그래프 (wrist_cam_ros.py)
  5) Isaac GUI에 천장 뷰와 AMR 추적 뷰 배치

실행 (보통은 launch 가 부름):
  python3 isaac_sim/nav2_test/scene_prepare.py --pick camera --detect yolo [--skip-setup] [--nav2-running] [--wrist-cam-view] [--no-recording-views]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_full_scenario as R  # noqa: E402


CLEAR_SUBS_CODE = ("import builtins\ndone = []\n"
                   "for k in ('_pick_sub', '_nav_reset_sub', '_nav_reset_upd', '_look_sub', '_clg_phys_sub', '_alm_sub'):\n"
                   "    s = getattr(builtins, k, None)\n"
                   "    if s is not None:\n        s.unsubscribe(); setattr(builtins, k, None); done.append(k)\n"
                   "builtins._plan_only = False\nbuiltins._pc_scan = None\nprint('@@' + (', '.join(done) or '없음'))\n")


def configure_recording_views(enabled: bool) -> None:
    """촬영 화면은 GUI 기능이므로 실패해도 미션은 계속 실행한다."""
    if enabled:
        script = Path(__file__).with_name("recording_views.py")
        source = script.read_text(encoding="utf-8")
        code = (
            "import traceback\n"
            "try:\n"
            f"    exec(compile({source!r}, {script.name!r}, 'exec'), {{}})\n"
            "except Exception:\n"
            "    print(traceback.format_exc())\n"
        )
    else:
        code = (
            "import builtins\n"
            "state = getattr(builtins, '_echo_recording_views', None)\n"
            "if state and state.get('stop'):\n"
            "    state['stop']()\n"
        )
    try:
        out = R.send_code(code, timeout=10)
        if not out.startswith("ok\n") or (enabled and "@@recording_views_ready" not in out):
            R.say(f"Isaac 촬영 화면 설정 실패:\n{out[-1200:]}")
        elif enabled:
            R.say("Isaac 촬영 화면 준비 → 왼쪽 천장 뷰 / 오른쪽 AMR 추적 뷰")
    except OSError as exc:
        R.say(f"Isaac 촬영 화면 설정 실패: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", default="camera", choices=("camera", "pointcloud", "classic", "vision_pick"))
    ap.add_argument("--detect", default="yolo", choices=("yolo", "truth"))
    ap.add_argument("--skip-setup", action="store_true", help="장면을 다시 안 만들고 지금 상태(Play 중)에서")
    ap.add_argument("--nav2-running", action="store_true", help="Nav2 를 따로 띄워 둠 (중복 검사 생략)")
    ap.add_argument("--wrist-cam-view", action="store_true", help="Isaac 화면을 손목 D455 카메라 시점으로 (vision_pick 시연)")
    ap.add_argument("--no-recording-views", action="store_true", help="천장·AMR 추적 분할 화면 끄기")
    a = ap.parse_args()

    R.check_isaac()                                   # 안 맞으면 sys.exit (코드 1) → launch 가 나머지를 안 띄움
    # 12-02: 이전 launch 를 파지 도중 Ctrl+C 하면 Isaac 안에 매 물리 스텝 파지 함수(_pick_sub 등)가 남음
    #   → 다음 Play 때 사라진 물리 뷰로 매 스텝 에러 (8천 줄) → 그리퍼 위치 NaN → PhysX 'Illegal BroadPhaseUpdateData' 로 Isaac 멈춤
    #   → 장면 준비 전에 남은 구독부터 해제
    out = R.send_code(CLEAR_SUBS_CODE, timeout=10)
    R.say("Isaac 에 남은 파지 콜백 해제: " + next((l[2:] for l in out.splitlines() if l.startswith("@@")), "?"))
    running = R.nav2_already_running()
    if running and not a.nav2_running:
        R.say(f"Nav2 런치가 이미 떠 있음 (pid {running}) → 두 벌이 겹치면 모든 Nav2 목표가 실패. 그쪽을 끄고 다시 (또는 nav2_running:=true)")
        return 1
    left = [] if running else R.nav2_leftovers()
    if left:
        R.say(f"이전 실행에서 남은 Nav2 노드 {left} → 먼저 정리: kill {' '.join(str(p) for p, _ in left)}")
        return 1
    if not a.skip_setup:
        R.setup_scene(a.pick)
    if a.detect == "yolo":
        R.start_wrist_cam()
    configure_recording_views(not (a.no_recording_views or a.wrist_cam_view))
    if a.wrist_cam_view:
        R.set_viewport_to_wrist_camera()
    R.say("장면 준비 끝 → Nav2·어댑터·미션 시작")
    return 0


if __name__ == "__main__":
    sys.exit(main())
