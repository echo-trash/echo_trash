#!/usr/bin/env python3
"""Echo Trash 전체 시나리오 한 번에 실행 (12-01 jhk, Part 1 검증용)

예전에는 4개를 따로 입력했음 → 이 파일 하나가 차례로 실행:
  1) Isaac 장면 준비   setup_scene.py → nav_spawn_bag.py (봉투 배치) → Play
  2) Nav2 두 벌 띄우기  nav2_dual.launch.py (Arm / Tray), 두 로봇 AMCL 위치가 나올 때까지 대기
  3) 미션             mission_runner.py --doors 3 2 1
                      3→2→1 수거(Nav2) → 시작 자리 → 엘리베이터(팔로 버튼) → B1 팔 투입 → 2층 시작 자리
  4) 끝나면(또는 Ctrl+C) Nav2 끄기. Isaac 은 그대로 둠 (화면 확인용)

실행 (저장소 루트, ROS 2 Jazzy 환경, Isaac 은 `source scripts/isaac_sim_env.sh 87` 로 켜 둔 상태):
  source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=87
  python3 isaac_sim/nav2_test/run_full_scenario.py                    # 전체
  python3 isaac_sim/nav2_test/run_full_scenario.py --doors 2 1        # 문 순서 바꾸기
  python3 isaac_sim/nav2_test/run_full_scenario.py --elevator-only    # 수거 없이 엘리베이터 → B1 → 2층만
  python3 isaac_sim/nav2_test/run_full_scenario.py --skip-setup       # 장면 다시 안 만들고 지금 상태에서 (이미 Play 중)
  python3 isaac_sim/nav2_test/run_full_scenario.py --nav2-running     # Nav2 를 이미 따로 띄워 둔 경우
  그 밖의 옵션(--no-elevator, --teleport-dump …)은 mission_runner 에 그대로 넘김
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent            # 절대경로 하드코딩 없이 이 파일 기준
ROOT = HERE.parents[1]
SETUP_SCRIPTS = (ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/setup_scene.py",
                 ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/nav_spawn_bag.py")
LAUNCH = HERE / "nav2_dual.launch.py"
MISSION = HERE / "mission_runner.py"
DEFAULT_DOORS = ("3", "2", "1")
ROBOT_NS = ("arm_robot", "tray_robot")

ISAAC_HOST = "127.0.0.1"
ISAAC_PORT = int(os.environ.get("ECHO_ISAAC_PORT", "8227"))   # 우리 Isaac 코드 소켓 (팀원 인스턴스는 8226 — 건드리지 않음)
WRIST_CAM_PRIM = "/World/arm_amr/m0609_2fgp20/Tool_2FGP20/Housing/realsense_d455/RSD455/Camera_OmniVision_OV9782_Color"
PLAY_SETTLE_S = 8.0           # Play 후 센서·TF 가 나오기까지 (12-01: 4 s 로는 Tray TF 가 늦어 Tray Nav2 기동 실패)
NAV2_READY_TIMEOUT_S = 60.0   # 한 번 띄운 Nav2 가 '활성'이 될 때까지 대기
NAV2_LAUNCH_TRIES = 2         # 기동 실패(활성 안 됨) 시 껐다가 다시 띄우는 횟수 포함 총 시도
LIFECYCLE_MANAGERS = ("lifecycle_manager_localization", "lifecycle_manager_navigation")
NAV2_EXTRA_WAIT_S = 3.0       # AMCL 위치가 나온 뒤 플래너·컨트롤러 활성까지 여유
NAV2_STOP_WAIT_S = 10.0


def say(msg: str) -> None:
    print(f"\033[1;36m[전체 시나리오]\033[0m {msg}", flush=True)


def send_code(code: str, timeout: float = 600.0) -> str:
    """Isaac 코드 소켓으로 파이썬 실행 → 출력 (send_isaac.py / mission_runner.send_code 와 같은 방식)"""
    with socket.create_connection((ISAAC_HOST, ISAAC_PORT), timeout=timeout) as sk:
        sk.sendall(code.encode("utf-8"))
        buf = b""
        while True:
            ch = sk.recv(65536)
            if not ch:
                break
            buf += ch
    try:
        r = json.loads(buf.decode("utf-8"))
        return f"{r.get('status')}\n{r.get('output', '')}"
    except Exception:
        return buf.decode("utf-8", "replace")


def send_file(fp: Path) -> str:
    f = str(fp)
    return send_code(f"__file__ = {f!r}\nexec(compile(open({f!r}, encoding='utf-8').read(), {f!r}, 'exec'), globals())\n")


def check_isaac() -> None:
    """Isaac 연결 + ROS_DOMAIN_ID 일치 확인 (다르면 토픽이 안 보여 Nav2 가 'map 없음'으로 멈춤 — 12-01 겪음)"""
    try:
        out = send_code("import os\nprint('@@' + str(os.environ.get('ROS_DOMAIN_ID')))\n", timeout=10)
    except OSError as e:
        sys.exit(f"Isaac 코드 소켓 {ISAAC_HOST}:{ISAAC_PORT} 연결 실패 ({e}) → Isaac 이 켜져 있는지 확인")
    isaac_dom = next((l[2:] for l in out.splitlines() if l.startswith("@@")), "?")
    mine = os.environ.get("ROS_DOMAIN_ID")
    say(f"Isaac 연결 OK (포트 {ISAAC_PORT}), ROS_DOMAIN_ID Isaac={isaac_dom} / 이 터미널={mine}")
    if mine is None or isaac_dom != mine:
        sys.exit("ROS_DOMAIN_ID 가 다름 → `export ROS_DOMAIN_ID=<Isaac 과 같은 값>` 후 다시 실행 "
                 "(Isaac 은 `source scripts/isaac_sim_env.sh 87` 로 켜야 함)")


def setup_scene() -> None:
    for fp in SETUP_SCRIPTS:
        say(f"Isaac: {fp.name} 실행 …")
        out = send_file(fp)
        tail = "\n".join(l for l in out.splitlines() if l.strip())[-600:]
        if "Traceback" in out or out.startswith("error"):
            sys.exit(f"{fp.name} 실패:\n{out[-1500:]}")
        print(tail, flush=True)
    say("Isaac: Play")
    send_code("import omni.timeline\nomni.timeline.get_timeline_interface().play()\n", timeout=30)
    time.sleep(PLAY_SETTLE_S)
    out = send_code("import omni.timeline\nprint('@@', omni.timeline.get_timeline_interface().is_playing())\n", timeout=10)
    if "@@ True" not in out:
        sys.exit("Isaac 이 Play 상태가 아님 → 화면 확인")


def nav2_already_running() -> list:
    """이미 떠 있는 nav2_dual 런치 (pid 목록). 12-01: 따로 띄운 런치 + 이 파일이 띄운 런치 = 같은 이름 노드 두 벌
    → bt_navigator 'unknown goal response' / FollowPath 'invalid status' 로 모든 목표 즉시 실패(status 6) → 수거 0건"""
    # 명령줄이 'python3 …/ros2 launch …nav2_dual.launch.py' 로 시작하는 것만 (그 문자열을 담은 셸 명령까지 잡지 않게)
    r = subprocess.run(["pgrep", "-f", r"^\S*python3\S* \S*/ros2 launch \S*nav2_dual\.launch\.py"], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split() if x.strip().isdigit() and int(x) != os.getpid()]


def nav2_leftovers() -> list:
    """런치는 꺼졌는데 남은 Nav2 노드 (우리 네임스페이스). 12-01: Tray lifecycle_manager_localization 하나가 남아 있으면
    다음 런치의 같은 이름 관리자와 겹쳐 'No transition matching … active' → 기동이 꼬임. → [(pid, 이름)]"""
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "--ros-args" in cmd and any(f"__ns:=/{ns}" in cmd for ns in ROBOT_NS) and "/opt/ros/" in cmd.split(" ")[0]:
            out.append((int(d.name), cmd.split(" ")[0].rsplit("/", 1)[-1]))
    return out


def start_nav2(log_path: Path) -> subprocess.Popen:
    say(f"Nav2 두 벌 띄우기 (로그: {log_path})")
    logf = open(log_path, "w", encoding="utf-8")
    # 새 프로세스 그룹 → 끝날 때 런치가 띄운 노드까지 한 번에 정리
    return subprocess.Popen(["ros2", "launch", str(LAUNCH)], cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT,
                            start_new_session=True)


def wait_nav2_ready(proc: subprocess.Popen | None, timeout: float = NAV2_READY_TIMEOUT_S) -> bool:
    """두 로봇 모두 Nav2 '활성' + AMCL 위치가 나오면 True. (액션 서버만 보면 안 됨 — 12-01: Tray 플래너가 기동 실패해
    비활성인데도 액션 서버는 보여서 미션이 시작됐고, 목표가 전부 즉시 실패함)
    활성 판정 = 각 로봇 lifecycle_manager_localization / _navigation 의 is_active 서비스가 True"""
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_srvs.srv import Trigger

    rclpy.init()
    node = rclpy.create_node("full_scenario_wait")
    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
    got = {ns: False for ns in ROBOT_NS}
    subs = [node.create_subscription(PoseWithCovarianceStamped, f"/{ns}/amcl_pose",
                                     lambda _m, ns=ns: got.__setitem__(ns, True), qos) for ns in ROBOT_NS]
    cli = {(ns, lm): node.create_client(Trigger, f"/{ns}/{lm}/is_active") for ns in ROBOT_NS for lm in LIFECYCLE_MANAGERS}
    active = {k: False for k in cli}
    t0, last, ok = time.time(), -1, False
    try:
        while True:
            rclpy.spin_once(node, timeout_sec=0.2)
            for k, c in cli.items():
                if not active[k] and c.service_is_ready():
                    fut = c.call_async(Trigger.Request())
                    rclpy.spin_until_future_complete(node, fut, timeout_sec=1.0)
                    active[k] = bool(fut.result() and fut.result().success)
            if all(active.values()) and all(got.values()):
                ok = True
                break
            if proc is not None and proc.poll() is not None:
                say("Nav2 런치가 중간에 꺼짐")
                break
            el = time.time() - t0
            if el > timeout:
                say(f"Nav2 활성 시간 초과 — 아직 비활성: {[f'{ns}/{lm}' for (ns, lm), v in active.items() if not v]}, AMCL 위치 {got}")
                break
            if int(el) // 5 != last:
                last = int(el) // 5
                say(f"  Nav2 준비 대기 {el:.0f} s — 활성 {sum(active.values())}/{len(active)}, AMCL 위치 {got}")
    finally:
        for sb in subs:
            node.destroy_subscription(sb)
        node.destroy_node()
        rclpy.shutdown()
    if ok:
        time.sleep(NAV2_EXTRA_WAIT_S)
        say("Nav2 준비 완료 (두 로봇 모두 활성 + AMCL 위치)")
    return ok


def stop_nav2(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    say("Nav2 끄는 중 …")
    try:
        os.killpg(proc.pid, signal.SIGINT)          # ros2 launch 는 SIGINT 로 정상 종료
        proc.wait(timeout=NAV2_STOP_WAIT_S)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)       # 안 꺼지고 남으면 다음 실행 때 같은 이름 노드가 겹침
    except ProcessLookupError:
        pass
    time.sleep(1.0)
    left = nav2_leftovers()
    if left:
        say(f"⚠ 꺼지지 않고 남은 Nav2 노드 {left} → 다음 실행 전에 `kill {' '.join(str(p) for p, _ in left)}`")


def set_viewport_to_wrist_camera(cam_prim: str = WRIST_CAM_PRIM) -> None:
    """Isaac Sim 활성 뷰포트 카메라를 로봇팔 손목 D455 카메라로 전환."""
    code = f"""
import omni.usd
from omni.kit.viewport.utility import get_active_viewport
st = omni.usd.get_context().get_stage()
vp = get_active_viewport()
if vp is not None and st.GetPrimAtPath({cam_prim!r}).IsValid():
    vp.camera_path = {cam_prim!r}
    print("VIEWPORT_CAM_OK:", vp.get_active_camera())
else:
    print("VIEWPORT_CAM_SKIP: prim or viewport missing")
"""
    out = send_code(code, timeout=15.0)
    say(f"손목 카메라 뷰포트 전환: {out.strip()}")


def main() -> int:
    args = sys.argv[1:]
    skip_setup = "--skip-setup" in args
    nav2_running = "--nav2-running" in args
    wrist_cam_view = "--wrist-cam-view" in args
    mission_args = [a for a in args if a not in ("--skip-setup", "--nav2-running", "--wrist-cam-view")]
    if "--doors" not in mission_args and "--elevator-only" not in mission_args:
        mission_args = ["--doors", *DEFAULT_DOORS] + mission_args

    check_isaac()
    running = nav2_already_running()
    if running and not nav2_running:
        sys.exit(f"Nav2 런치가 이미 떠 있음 (pid {running}) → 두 벌이 겹치면 모든 Nav2 목표가 실패함.\n"
                 "  그 터미널에서 Ctrl+C 로 끄고 다시 실행하거나, 그걸 그대로 쓰려면 --nav2-running")
    if nav2_running and not running:
        sys.exit("--nav2-running 인데 떠 있는 Nav2 런치가 없음")
    left = [] if running else nav2_leftovers()
    if left:
        sys.exit(f"이전 실행에서 꺼지지 않고 남은 Nav2 노드 {left} → 같은 이름이 겹쳐 기동이 꼬임.\n"
                 f"  먼저 정리: kill {' '.join(str(p) for p, _ in left)}   (안 꺼지면 kill -9)")
    if not skip_setup:
        setup_scene()
    if wrist_cam_view:
        set_viewport_to_wrist_camera()
    log_dir = Path(tempfile.mkdtemp(prefix="echo_full_scenario_"))
    nav2 = None
    rc = 1
    try:
        if nav2_running:
            if not wait_nav2_ready(None):
                sys.exit("떠 있는 Nav2 가 활성이 아님 → 그 런치를 껐다가 이 파일로 다시 실행")
        else:
            for k in range(1, NAV2_LAUNCH_TRIES + 1):
                nav2 = start_nav2(log_dir / f"nav2_dual_{k}.log")
                if wait_nav2_ready(nav2):
                    break
                stop_nav2(nav2)
                nav2 = None
                if k == NAV2_LAUNCH_TRIES:
                    sys.exit(f"Nav2 기동 {k}회 실패 → 로그 확인: {log_dir}")
                say(f"Nav2 기동 실패 → 껐다가 다시 띄움 ({k + 1}/{NAV2_LAUNCH_TRIES}) — Isaac 은 계속 Play 중이라 이번엔 TF 가 바로 있음")
        say(f"미션 시작: mission_runner.py {' '.join(mission_args)}")
        rc = subprocess.call([sys.executable, str(MISSION), *mission_args], cwd=str(ROOT))
        say(f"미션 종료 (코드 {rc})")
    except KeyboardInterrupt:
        say("Ctrl+C → 정리")
    finally:
        stop_nav2(nav2)
        say(f"Nav2 로그: {log_dir}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
