"""Echo Trash 전체 시나리오 — ros2 launch 한 줄 (12-02 jhk, WORKLOG 64)

예전 `python3 run_full_scenario.py` (파이썬이 프로세스를 하나씩 켜고 끔) → ROS 표준 실행으로.
순서:
  ① scene_prepare.py (한 번 실행): Isaac 연결·도메인 확인, Nav2 중복 검사, 장면 준비(맵·로봇·봉투·Play), 손목 카메라 발행
     → 실패(코드 ≠ 0)하면 launch 종료
  ② 성공하면 동시에:
     - Nav2 두 벌 (nav2_dual.launch.py, /arm_robot · /tray_robot)
     - isaac_sim_adapter : /echo_trash/detect_trash · pick_and_load (Service), press_button (Action)
     - mission_runner    : /echo_trash/call_room 호출 → 수거 → B1 배출 → 2층 (Nav2 활성 확인 뒤 출동)
     - (detect=yolo) yolo_view → /echo_trash/yolo/image_annotated + rqt_image_view 창   (시연 화면)
     - (ui=true) call_button_ui : 101/102/103호 호출 버튼 창
  미션이 끝나면(ui=false 일 때 한 바퀴 뒤) launch 전체 종료. Ctrl+C 로도 정리됨.

실행 (저장소 루트, ros_set && source install/setup.bash, ROS_DOMAIN_ID 는 Isaac 과 같게):
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py                       # 문 3 → 2 → 1 자동 (기본)
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py ui:=true              # 문 미리 안 정함 → 호출 버튼으로, 계속 대기
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py doors:="2 1"          # 문 순서
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py detect:=truth         # 봉투 위치 = 정답 (YOLO 끔)
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py setup:=false          # 장면 다시 안 만들고 지금 상태(Play 중)에서
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py rviz:=combined        # RViz (한 창에 두 대)
  ECHO_BAG_OFFSET="3:0.12,0" ros2 launch isaac_sim/nav2_test/echo_trash.launch.py   # 봉투를 점선 구역 가장자리로
인자: ui, detect(yolo|truth), pick(camera|pointcloud|classic), doors, setup, nav2_running, rviz, yolo_view, elevator, isaac_port
⚠ 새 이름 /echo_trash/yolo/image_annotated, /arm_robot/wrist_camera/* 는 ICD 미기재 (팀장 합의 필요)
"""
import os
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, IncludeLaunchDescription, LogInfo, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

HERE = Path(__file__).resolve().parent             # 절대경로 하드코딩 없이 이 파일 기준
ROOT = HERE.parents[1]
PY = sys.executable                                # ros2 launch 의 파이썬 (시스템 ROS, common_interfaces 보임)
YOLO_PY = os.environ.get("ECHO_YOLO_PY", str(Path.home() / "venvs/yolo/bin/python"))   # torch·ultralytics 있는 가상환경
YOLO_VIEW_TOPIC = "/echo_trash/yolo/image_annotated"
DEFAULT_DOORS = "3 2 1"


def _true(v: str) -> bool:
    return v.strip().lower() in ("1", "true", "yes", "on")


def _launch(context):
    g = lambda k: LaunchConfiguration(k).perform(context)   # noqa: E731
    ui, detect, pick = _true(g("ui")), g("detect"), g("pick")
    doors = g("doors").strip()
    if doors == "auto":
        doors = "" if ui else DEFAULT_DOORS                  # ui 면 버튼으로만 호출
    if detect not in ("yolo", "truth") or pick not in ("camera", "pointcloud", "classic"):
        return [LogInfo(msg=f"인자 오류: detect={detect} (yolo|truth), pick={pick} (camera|pointcloud|classic)"), EmitEvent(event=Shutdown())]
    env = {"ECHO_DETECT": detect, "ECHO_PICK": pick, "ECHO_ISAAC_PORT": g("isaac_port")}

    prep = ExecuteProcess(
        name="scene_prepare", output="screen", cwd=str(ROOT), additional_env=env,
        cmd=[PY, str(HERE / "scene_prepare.py"), "--pick", pick, "--detect", detect]
        + ([] if _true(g("setup")) else ["--skip-setup"]) + (["--nav2-running"] if _true(g("nav2_running")) else []))

    mission_args = ["--detect", detect]
    if doors:
        mission_args += ["--doors", *doors.split()]
    if ui:
        mission_args.append("--wait-calls")
    if not _true(g("elevator")):
        mission_args.append("--no-elevator")
    mission = ExecuteProcess(name="mission_runner", output="screen", cwd=str(ROOT), additional_env=env,
                             cmd=[PY, str(HERE / "mission_runner.py"), *mission_args])
    rest = []
    if not _true(g("nav2_running")):
        rest.append(IncludeLaunchDescription(PythonLaunchDescriptionSource(str(HERE / "nav2_dual.launch.py")),
                                             launch_arguments={"rviz": g("rviz")}.items()))
    rest.append(ExecuteProcess(name="isaac_sim_adapter", output="screen", cwd=str(ROOT), additional_env=env,
                               cmd=[PY, str(HERE / "isaac_sim_adapter.py")]))
    rest.append(mission)
    if detect == "yolo" and _true(g("yolo_view")):
        if Path(YOLO_PY).is_file():
            rest.append(ExecuteProcess(name="yolo_view", output="log", cwd=str(ROOT), additional_env=env,
                                       cmd=[YOLO_PY, str(HERE / "yolo_view.py")]))
            rest.append(ExecuteProcess(name="rqt_image_view", output="log", cmd=["ros2", "run", "rqt_image_view", "rqt_image_view", YOLO_VIEW_TOPIC]))
        else:
            rest.append(LogInfo(msg=f"⚠ YOLO 파이썬 없음 ({YOLO_PY}) → YOLO 화면 생략 (ECHO_YOLO_PY 로 지정)"))
    if ui:
        rest.append(ExecuteProcess(name="call_button_ui", output="log", cwd=str(ROOT), cmd=[PY, str(HERE / "call_button_ui.py")]))
    # 미션이 끝나면 전체 종료 (ui 면 계속 대기라 Ctrl+C 로 끝)
    rest.append(RegisterEventHandler(OnProcessExit(target_action=mission, on_exit=[
        LogInfo(msg="미션 끝 → 전체 종료"), EmitEvent(event=Shutdown(reason="mission_runner 종료"))])))

    def _after_prep(event, _ctx):
        if event.returncode != 0:
            return [LogInfo(msg=f"장면 준비 실패 (코드 {event.returncode}) → 위 [전체 시나리오] 메시지 확인, 종료"),
                    EmitEvent(event=Shutdown(reason="scene_prepare 실패"))]
        return rest

    return [prep, RegisterEventHandler(OnProcessExit(target_action=prep, on_exit=_after_prep))]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("ui", default_value="false", description="true = 호출 버튼 창, 문 미리 안 정함, 한 바퀴 뒤에도 호출 대기"),
        DeclareLaunchArgument("detect", default_value=os.environ.get("ECHO_DETECT", "yolo"), description="yolo (손목 D455 + YOLO v9) | truth (정답 위치)"),
        DeclareLaunchArgument("pick", default_value=os.environ.get("ECHO_PICK", "camera"), description="camera | pointcloud | classic"),
        DeclareLaunchArgument("doors", default_value="auto", description='수거할 문 순서 (예 "3 2 1"). auto = ui 면 없음, 아니면 3 2 1'),
        DeclareLaunchArgument("setup", default_value="true", description="false = 장면 다시 안 만듦 (이미 Play 중)"),
        DeclareLaunchArgument("nav2_running", default_value="false", description="true = Nav2 를 따로 띄워 둠"),
        DeclareLaunchArgument("rviz", default_value="none", description="none | combined | arm | tray | both"),
        DeclareLaunchArgument("yolo_view", default_value="true", description="YOLO 시연 화면(rqt_image_view)"),
        DeclareLaunchArgument("elevator", default_value="true", description="false = B1 배출 없이 시작 자리에서 끝"),
        DeclareLaunchArgument("isaac_port", default_value=os.environ.get("ECHO_ISAAC_PORT", "8226"), description="Isaac 코드 소켓 포트"),
        OpaqueFunction(function=_launch),
    ])
