#!/usr/bin/env python3
"""Echo Trash 전체 시나리오 한 번에 실행 (12-01 jhk, Part 1 검증용)

★ 12-02: 기본 실행은 ROS launch 로 →  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py [ui:=true] (WORKLOG 64)
  이 파일은 예비용 (Nav2 기동 실패 시 자동 재시도는 여기에만 있음). 장면 준비 함수는 launch 의 scene_prepare.py 가 재사용.

예전에는 4개를 따로 입력했음 → 이 파일 하나가 차례로 실행:
  1) Isaac 장면 준비   setup_scene.py → nav_spawn_bag.py (봉투 배치) → Play
  2) Nav2 두 벌 띄우기  nav2_dual.launch.py (Arm / Tray), 두 로봇 AMCL 위치가 나올 때까지 대기
  3) 미션             mission_runner.py --doors 3 2 1
                      3→2→1 수거(Nav2) → 시작 자리 → 엘리베이터(팔로 버튼) → B1 덤프 배출 → 2층 시작 자리
     RViz 는 기본으로 안 띄움 (필요하면 --rviz combined | both | arm | tray)
  4) 끝나면(또는 Ctrl+C) Nav2 끄기. Isaac 은 그대로 둠 (화면 확인용)
  + isaac_sim_adapter.py (ICD 인식·파지·버튼 ROS 서버) 를 미션 전에 같이 띄움 → 미션은 ROS 로만 일을 시킴
    (common_interfaces 가 필요: 저장소 루트에서 colcon build --symlink-install && source install/setup.bash)

실행 (저장소 루트, ROS 2 Jazzy 환경, Isaac 은 `source scripts/isaac_sim_env.sh 87` 로 켜 둔 상태):
  source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=87
  python3 isaac_sim/nav2_test/run_full_scenario.py                    # 전체
  python3 isaac_sim/nav2_test/run_full_scenario.py --doors 2 1        # 문 순서 바꾸기
  python3 isaac_sim/nav2_test/run_full_scenario.py --elevator-only    # 수거 없이 엘리베이터 → B1 → 2층만
  python3 isaac_sim/nav2_test/run_full_scenario.py --skip-setup       # 장면 다시 안 만들고 지금 상태에서 (이미 Play 중)
  python3 isaac_sim/nav2_test/run_full_scenario.py --nav2-running     # Nav2 를 이미 따로 띄워 둔 경우
  python3 isaac_sim/nav2_test/run_full_scenario.py --rviz combined    # RViz 한 창에 두 대 (기본은 RViz 안 띄움)
  python3 isaac_sim/nav2_test/run_full_scenario.py --pick classic     # 파지 = 우리 nav_pick_bag, 봉투 점군 = 3D 모델(USD 메시)
  python3 isaac_sim/nav2_test/run_full_scenario.py --pick pointcloud  # 파지 = changro 점군 파지 전체 (pc_pick)
  python3 isaac_sim/nav2_test/run_full_scenario.py --pick vision_pick [--vp-mode pitch_fallback|pitch_rescan|vertical_repos]
          [--vision-model v9|v6|v2] [--wrist-cam-view]   # 파지 = Part 3 vision_pick (12-02 통합, YOLO 기본 v9)
  python3 isaac_sim/nav2_test/run_full_scenario.py --detect truth     # 봉투 위치 = 정답 (기본 yolo: 손목 D455 + YOLO v9, 12-02)
  python3 isaac_sim/nav2_test/run_full_scenario.py --no-yolo-view     # 시연용 YOLO 화면(rqt) 안 띄움
  python3 isaac_sim/nav2_test/run_full_scenario.py --ui               # 문을 미리 안 정함 → 호출 버튼 창(call_button_ui)으로 101~103호 호출,
                                                                      #   한 바퀴 끝나도 계속 호출 대기 (창·Ctrl+C 로 끝)
  ECHO_BAG_OFFSET="3:0.12,0;1:0,-0.10" python3 isaac_sim/nav2_test/run_full_scenario.py   # 봉투를 점선 구역 안에서 옮겨 놓고 시험
                                                                      # 기본 camera = 손목 카메라 촬영(changro 촬영 부분) + 우리 파지 (12-01)
  python3 isaac_sim/nav2_test/run_full_scenario.py --rviz both        # 예전 Nav2 화면 (nav2_test.rviz, 로봇마다 창: 전역/지역 costmap·경로)
                                                                      #   --rviz arm | tray = 한 대만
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

ISAAC_HOST = os.environ.get("ECHO_ISAAC_HOST", "127.0.0.1")   # Isaac 코드 소켓 주소 (기본 같은 PC, 바꾸려면 ECHO_ISAAC_HOST)
ISAAC_PORT = int(os.environ.get("ECHO_ISAAC_PORT", "8226"))   # Isaac 코드 소켓 (12-02: 혼자 쓰므로 기본 8226, 바꾸려면 ECHO_ISAAC_PORT)
# 12-02: 장면 스크립트는 Isaac 안에서 돌아 이 터미널의 환경변수를 못 봄 → 이 값들은 실행 전에 Isaac 쪽 os.environ 에 넣어 줌
#   (예전엔 ECHO_BAG_OFFSET 을 이 터미널에만 줘서 Isaac 에선 안 먹었음). 이 터미널에 없으면 Isaac 쪽에서도 지움 (이전 값 남지 않게)
FORWARD_ENV = ("ECHO_BAG_GAP", "ECHO_BAG_OFFSET", "ECHO_BAG_COUNT", "ECHO_BAG_KG", "ECHO_DOORS", "ECHO_SIDE_PICK", "ECHO_IK_MARKERS")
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
    env = {k: os.environ.get(k) for k in FORWARD_ENV}
    pre = (f"import os\nfor _k, _v in {env!r}.items():\n"
           "    os.environ.pop(_k, None) if _v is None else os.environ.__setitem__(_k, _v)\n")
    return send_code(pre + f"__file__ = {f!r}\nexec(compile(open({f!r}, encoding='utf-8').read(), {f!r}, 'exec'), globals())\n")


def check_isaac() -> None:
    """Isaac 연결 + ROS_DOMAIN_ID 일치 확인 (다르면 토픽이 안 보여 Nav2 가 'map 없음'으로 멈춤 — 12-01 겪음)"""
    try:
        out = send_code("import os\nprint('@@' + str(os.environ.get('ROS_DOMAIN_ID')))\n", timeout=10)
    except OSError as e:
        sys.exit(f"Isaac 코드 소켓 {ISAAC_HOST}:{ISAAC_PORT} 연결 실패 ({e}) → Isaac 이 켜져 있는지 확인. "
                 "Isaac 은 `source scripts/isaac_sim_env.sh <DOMAIN_ID>` 후 `isaac` 으로 켜야 코드 소켓 확장"
                 "(isaacsim.code_editor.vscode)이 자동으로 켜짐 (직접 켰다면 Window > Extensions 에서 활성화)")
    isaac_dom = next((l[2:] for l in out.splitlines() if l.startswith("@@")), "?")
    mine = os.environ.get("ROS_DOMAIN_ID")
    say(f"Isaac 연결 OK (포트 {ISAAC_PORT}), ROS_DOMAIN_ID Isaac={isaac_dom} / 이 터미널={mine}")
    if mine is None or isaac_dom != mine:
        sys.exit("ROS_DOMAIN_ID 가 다름 → `export ROS_DOMAIN_ID=<Isaac 과 같은 값>` 후 다시 실행 "
                 "(Isaac 은 `source scripts/isaac_sim_env.sh 87` 로 켜야 함)")


def setup_scene(pick_mode: str = "camera") -> None:
    for fp in SETUP_SCRIPTS:
        say(f"Isaac: {fp.name} 실행 …")
        out = send_file(fp)
        tail = "\n".join(l for l in out.splitlines() if l.strip())[-600:]
        if "Traceback" in out or out.startswith("error"):
            sys.exit(f"{fp.name} 실패:\n{out[-1500:]}")
        print(tail, flush=True)
    if pick_mode in ("pointcloud", "camera", "vision_pick"):   # 파지 방식끼리 같은 봉투로 비교 (12-02). camera 도 손목 카메라 마스크('trash_bag' 라벨)가 필요 → 같은 봉투 설정
        # changro 점군 파지 시험(changro_world_dec_01, 전 코스 정상) 때와 같은 봉투: 균일 스케일 0.24×0.24×0.36 m, 2.5 kg, 유연 접촉
        sys.path.insert(0, str(ROOT / "changro_integration"))
        import bags_like_test  # noqa: E402
        from closed_loop_grasp.isaac_adapter import IsaacRemoteSession  # noqa: E402
        r = bags_like_test.apply(IsaacRemoteSession(host=ISAAC_HOST, port=ISAAC_PORT, timeout=90), str(ROOT), str(ROOT))
        say(f"Isaac: 점군 파지 시험 봉투 설정 {len(r['bags'])}개 (0.24×0.24×0.36 m, {bags_like_test.MASS} kg, 유연 접촉)")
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


def start_nav2(log_path: Path, rviz: str = "combined") -> subprocess.Popen:
    say(f"Nav2 두 벌 띄우기{'' if rviz == 'none' else ' + RViz ' + rviz} (로그: {log_path})")
    logf = open(log_path, "w", encoding="utf-8")
    # 새 프로세스 그룹 → 끝날 때 런치가 띄운 노드까지 한 번에 정리
    return subprocess.Popen(["ros2", "launch", str(LAUNCH)] + [f"rviz:={rviz}"], cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT,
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


ADAPTER = HERE / "isaac_sim_adapter.py"
# 12-02 (WORKLOG 62): YOLO 인식 — 손목 카메라 ROS 발행(Isaac 세션 레이어 그래프) + 시연용 화면(yolo_view → rqt_image_view)
WRIST_CAM_SCRIPT = ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/wrist_cam_ros.py"
YOLO_VIEW = HERE / "yolo_view.py"
YOLO_PY = os.environ.get("ECHO_YOLO_PY", str(Path.home() / "venvs/yolo/bin/python"))
YOLO_VIEW_TOPIC = "/echo_trash/yolo/image_annotated"
CALL_UI = HERE / "call_button_ui.py"           # 세대 호출 버튼 (UI_changro_zinmak, /echo_trash/call_room 발행)


def start_wrist_cam() -> None:
    say("Isaac: 손목 카메라 ROS 발행 (wrist_cam_ros.py → /arm_robot/wrist_camera/...)")
    out = send_file(WRIST_CAM_SCRIPT)
    if "Traceback" in out or out.startswith("error"):
        sys.exit(f"wrist_cam_ros.py 실패:\n{out[-1500:]}")


def start_yolo_view(log_dir: Path) -> list:
    """시연 화면: YOLO 결과 영상 노드 + rqt_image_view 창 (판단에는 안 씀 → 실패해도 미션은 계속)"""
    if not Path(YOLO_PY).is_file():
        say(f"⚠ YOLO 파이썬 없음 ({YOLO_PY}) → YOLO 화면 생략"); return []
    say(f"시연 화면: yolo_view → {YOLO_VIEW_TOPIC} + rqt_image_view")
    procs = [subprocess.Popen([YOLO_PY, str(YOLO_VIEW)], cwd=str(ROOT), stdout=open(log_dir / "yolo_view.log", "w", encoding="utf-8"),
                              stderr=subprocess.STDOUT, start_new_session=True)]
    procs.append(subprocess.Popen(["ros2", "run", "rqt_image_view", "rqt_image_view", YOLO_VIEW_TOPIC], cwd=str(ROOT),
                                  stdout=open(log_dir / "rqt_image_view.log", "w", encoding="utf-8"), stderr=subprocess.STDOUT,
                                  start_new_session=True))
    return procs


def start_adapter(log_path: Path) -> subprocess.Popen | None:
    """ICD 인식·파지·버튼 ROS 서버 (Isaac 이 도는 이 PC 에서). --socket-cmd 면 안 띄움"""
    try:
        import common_interfaces.srv  # noqa: F401
    except ImportError:
        sys.exit("common_interfaces 를 못 찾음 → 저장소 루트에서:\n"
                 "  colcon build --symlink-install --packages-select common_interfaces && source install/setup.bash\n"
                 "  (예전 소켓 방식으로 돌리려면 --socket-cmd)")
    say(f"Isaac 어댑터 띄우기 (detect_trash[{os.environ.get('ECHO_DETECT')}] / pick_and_load[{os.environ.get('ECHO_PICK')}] / press_button, 로그: {log_path})")
    return subprocess.Popen([sys.executable, str(ADAPTER)], cwd=str(ROOT), stdout=open(log_path, "w", encoding="utf-8"),
                            stderr=subprocess.STDOUT, start_new_session=True)


def stop_proc(proc: subprocess.Popen | None):
    if proc is None or proc.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, 5), (signal.SIGTERM, 3), (signal.SIGKILL, 2)):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=wait)
            return
        except (subprocess.TimeoutExpired, ProcessLookupError):
            continue


def set_viewport_to_wrist_camera() -> None:
    """Isaac Sim 활성 뷰포트 카메라를 로봇팔 손목 D455 카메라로 전환."""
    cam_prim = "/World/arm_amr/m0609_2fgp20/Tool_2FGP20/Housing/realsense_d455/RSD455/Camera_OmniVision_OV9782_Color"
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
    use_vision_alias = "--vision" in args
    wrist_cam_view = "--wrist-cam-view" in args
    pick_mode = (
        args[args.index("--pick") + 1]
        if "--pick" in args
        else ("vision_pick" if use_vision_alias else os.environ.get("ECHO_PICK", "camera"))    # 기본 = 우리 파지 (12-02 통합)
    )
    if pick_mode not in ("camera", "pointcloud", "classic", "vision_pick"):
        sys.exit(f"--pick {pick_mode}: camera | pointcloud | classic | vision_pick 중 하나")
    os.environ["ECHO_PICK"] = pick_mode            # 어댑터가 읽음
    if "--vp-mode" in args:
        os.environ["ECHO_VP_MODE"] = args[args.index("--vp-mode") + 1]
    if "--vision-model" in args:
        os.environ["ECHO_VP_MODEL"] = args[args.index("--vision-model") + 1]
    # 문 앞 인식은 파지 방식과 상관없이 YOLO v9 기본 (봉투 여러 개·다시 인식이 이 결과를 씀). 정답 위치는 --detect truth
    default_detect = os.environ.get("ECHO_DETECT", "yolo")
    detect_mode = args[args.index("--detect") + 1] if "--detect" in args else default_detect
    if detect_mode not in ("yolo", "truth"):
        sys.exit(f"--detect {detect_mode}: yolo | truth 중 하나")
    os.environ["ECHO_DETECT"] = detect_mode        # 어댑터·미션이 읽음
    yolo_view = detect_mode == "yolo" and "--no-yolo-view" not in args
    ui = "--ui" in args
    rviz = "none" if "--no-rviz" in args else (args[args.index("--rviz") + 1] if "--rviz" in args else "none")   # 12-01 사용자: 기본 RViz 끔
    if rviz not in ("none", "combined", "arm", "tray", "both"):
        sys.exit(f"--rviz {rviz}: none | combined | arm | tray | both 중 하나")
    mission_args = [a for a in args if a not in ("--skip-setup", "--nav2-running", "--no-rviz", "--no-yolo-view", "--ui", "--vision", "--wrist-cam-view")]
    if "--detect" in mission_args:
        i = mission_args.index("--detect"); del mission_args[i:i + 2]
    if "--pick" in mission_args:
        i = mission_args.index("--pick"); del mission_args[i:i + 2]
    if "--vp-mode" in mission_args:
        i = mission_args.index("--vp-mode"); del mission_args[i:i + 2]
    if "--vision-model" in mission_args:
        i = mission_args.index("--vision-model"); del mission_args[i:i + 2]
    if "--rviz" in mission_args:
        i = mission_args.index("--rviz"); del mission_args[i:i + 2]
    if ui:
        if "--socket-cmd" in mission_args:
            sys.exit("--ui 는 ROS 방식 전용 (--socket-cmd 와 같이 못 씀)")
        mission_args = mission_args + ["--wait-calls"]      # 문은 버튼으로 (--doors 를 같이 주면 그 문부터 하고 이어서 대기)
    elif "--doors" not in mission_args and "--elevator-only" not in mission_args:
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
        setup_scene(pick_mode)
    if wrist_cam_view:
        set_viewport_to_wrist_camera()
    if detect_mode == "yolo":
        start_wrist_cam()        # 세션 레이어 그래프라 장면을 새로 열면 사라짐 → 매번 (이미 있으면 지우고 다시)
    log_dir = Path(tempfile.mkdtemp(prefix="echo_full_scenario_"))
    nav2 = adapter = None
    views = []
    rc = 1
    try:
        if nav2_running:
            if not wait_nav2_ready(None):
                sys.exit("떠 있는 Nav2 가 활성이 아님 → 그 런치를 껐다가 이 파일로 다시 실행")
        else:
            for k in range(1, NAV2_LAUNCH_TRIES + 1):
                nav2 = start_nav2(log_dir / f"nav2_dual_{k}.log", rviz)
                if wait_nav2_ready(nav2):
                    break
                stop_nav2(nav2)
                nav2 = None
                if k == NAV2_LAUNCH_TRIES:
                    sys.exit(f"Nav2 기동 {k}회 실패 → 로그 확인: {log_dir}")
                say(f"Nav2 기동 실패 → 껐다가 다시 띄움 ({k + 1}/{NAV2_LAUNCH_TRIES}) — Isaac 은 계속 Play 중이라 이번엔 TF 가 바로 있음")
        if "--socket-cmd" not in mission_args:
            _ad_log = log_dir / "isaac_sim_adapter.log"
            adapter = start_adapter(_ad_log)
            import threading as _th
            _ad_stop = _th.Event()
            def _tail_vp_live():
                _off = 0
                while not _ad_stop.is_set():
                    if _ad_log.is_file():
                        try:
                            with _ad_log.open("r", encoding="utf-8", errors="replace") as _f:
                                _f.seek(_off)
                                _ch = _f.read()
                                _off = _f.tell()
                            for _ln in _ch.splitlines():
                                if "[VP-LIVE]" in _ln:
                                    print(f"\033[1;33m{_ln}\033[0m", flush=True)
                        except Exception:
                            pass
                    _ad_stop.wait(0.25)
            _th.Thread(target=_tail_vp_live, daemon=True).start()
        if yolo_view:
            views = start_yolo_view(log_dir)
        if ui:
            say("호출 버튼 창 (call_button_ui.py) → 101/102/103호 버튼으로 수거 호출")
            views.append(subprocess.Popen([sys.executable, str(CALL_UI)], cwd=str(ROOT), stdout=open(log_dir / "call_button_ui.log", "w", encoding="utf-8"),
                                          stderr=subprocess.STDOUT, start_new_session=True))
        say(f"미션 시작: mission_runner.py {' '.join(mission_args)}")
        rc = subprocess.call([sys.executable, str(MISSION), *mission_args], cwd=str(ROOT))
        say(f"미션 종료 (코드 {rc})")
    except KeyboardInterrupt:
        say("Ctrl+C → 정리")
    finally:
        for v in views:
            stop_proc(v)
        stop_proc(adapter)
        stop_nav2(nav2)
        say(f"Nav2·어댑터 로그: {log_dir}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
