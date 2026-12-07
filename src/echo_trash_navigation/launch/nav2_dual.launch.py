"""Echo Trash — Arm AMR + Tray AMR 를 Nav2 로 '동시에' 주행 (Part 1 검증용, 12-01 jhk)

nav2_test.launch.py 는 한 대만, 네임스페이스 없이 띄움 → 두 대를 띄우면 노드·액션 이름이 겹친다.
여기서는 로봇마다 네임스페이스를 붙여 Nav2 한 벌씩 띄운다 (같은 지도, 같은 map 프레임).
  /arm_robot/navigate_to_pose   ← mission_runner 가 Arm 목표 전송
  /tray_robot/navigate_to_pose  ← mission_runner 가 Tray 목표 전송 (예전 tray_follower 의 cmd_vel 추종 대신)

왜 네임스페이스?  같은 이름의 노드(bt_navigator, controller_server …)가 두 개 뜨면 서로 덮어씀 →
  /arm_robot/…, /tray_robot/… 로 '방 번호'를 붙여 따로 돌린다.
⚠ TF 주의: nav2_bringup 은 네임스페이스를 주면 /tf 를 /<ns>/tf 로 바꿔 버림. Isaac 은 /tf 하나로 내보내므로
  SetRemap('/tf' → '/tf') 를 먼저 걸어 되돌린다 (launch 전역 리맵이 노드 리맵보다 먼저 적용, 먼저 맞는 규칙이 이김).

map 프레임 = Arm 시작 자세(mm_config.SPAWN_ELEVATOR) 기준 (지도를 그 자세에서 만듦).
  → Tray AMCL 초기 위치 = Tray 시작 자세를 Arm 시작 자세 기준으로 바꾼 값 (자동 계산).

실행 (Isaac 과 같은 ROS_DOMAIN_ID, 저장소 루트):
  ros2 launch isaac_sim/nav2_test/nav2_dual.launch.py map:=maps/corridor.yaml
  rviz 는 기본으로 안 띄움 (Nav2 동작과 무관). 화면이 필요할 때만 rviz:=combined | arm | tray | both
    combined = 한 창에 두 로봇 (nav2_dual.rviz: 지도·차체 외곽·AMCL 입자·라이다·전역/지역 경로, 주황 Arm / 파랑 Tray) ← 발표용
⚠ tray_follower.py 는 같이 켜지 말 것 (Tray cmd_vel 을 두 군데서 보내 싸움)
"""
import importlib.util
import math
import re
import sys
import tempfile
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushROSNamespace, SetRemap

from echo_trash_navigation.coords import find_repo_root

PKG_SHARE = Path(get_package_share_directory("echo_trash_navigation"))
CFG_DIR = PKG_SHARE / "config"
ROOT = find_repo_root(Path(__file__).resolve())
BASE_NAME = "arm_robot"                         # 설정 파일에 적힌 기준 이름
ROBOTS = ("arm_robot", "tray_robot")
SPAWN_CFG = {"arm_robot": "assets/robot/mobile_manipulator/mm_config.py",
             "tray_robot": "assets/robot/tray_amr/tray_config.py"}
# 네임스페이스 안에서 따로 써야 하는데 설정 파일에 절대 이름(/…)으로 적힌 토픽 → 상대 이름으로
ABS_TO_REL = ("/local_costmap/published_footprint",)
# rviz 에서 로봇별로 보는 토픽 (nav2_test.rviz 기준)
RVIZ_NS_TOPICS = ("/map", "/map_updates", "/particle_cloud", "/global_costmap/", "/local_costmap/",
                  "/downsampled_costmap", "/plan", "/local_plan", "/marker", "/waypoints", "/initialpose", "/goal_pose")


def _spawn(robot: str):
    """config 의 SPAWN_ELEVATOR (x, y, yaw_deg) 월드 좌표."""
    sys.path.insert(0, str(ROOT / "assets/robot/mobile_manipulator"))
    fp = ROOT / SPAWN_CFG[robot]
    spec = importlib.util.spec_from_file_location("_cfg_" + fp.stem, fp)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return tuple(m.SPAWN_ELEVATOR)


def _initial_pose_in_map(robot: str):
    """로봇 시작 자세 → map 좌표 (= Arm 시작 자세 기준). Arm 이면 (0, 0, 0)."""
    (sx, sy, syaw), (x, y, yaw) = _spawn(BASE_NAME), _spawn(robot)
    c, s = math.cos(math.radians(syaw)), math.sin(math.radians(syaw))
    dx, dy = x - sx, y - sy
    return c * dx + s * dy, -s * dx + c * dy, math.atan2(math.sin(math.radians(yaw - syaw)), math.cos(math.radians(yaw - syaw)))


def _write(text: str, name: str, out_dir: Path) -> str:
    dst = out_dir / name
    dst.write_text(text, encoding="utf-8")
    return str(dst)


def _robot_files(robot: str, nav2_params: str, out_dir: Path):
    """설정 파일을 로봇 이름으로 바꿔 임시 폴더에 저장 → (amcl, nav2, rviz) 경로."""
    amcl = (CFG_DIR / "amcl_params.yaml").read_text(encoding="utf-8").replace(BASE_NAME, robot)
    ix, iy, iyaw = _initial_pose_in_map(robot)
    amcl = re.sub(r"initial_pose: \{[^}]*\}", f"initial_pose: {{x: {ix:.4f}, y: {iy:.4f}, z: 0.0, yaw: {iyaw:.4f}}}", amcl)
    nav = (CFG_DIR / nav2_params).read_text(encoding="utf-8").replace(BASE_NAME, robot)
    for t in ABS_TO_REL:
        nav = nav.replace(t, t.lstrip("/"))
    rviz = (CFG_DIR / "nav2_test.rviz").read_text(encoding="utf-8").replace(BASE_NAME, robot)
    for t in RVIZ_NS_TOPICS:
        rviz = rviz.replace(f"Value: {t}", f"Value: /{robot}{t}")
    return (_write(amcl, "amcl_params.yaml", out_dir), _write(nav, nav2_params, out_dir),
            _write(rviz, "nav2_test.rviz", out_dir), (ix, iy, iyaw))


def _setup(context):
    map_yaml = LaunchConfiguration("map").perform(context)
    map_path = Path(map_yaml) if Path(map_yaml).is_absolute() else (PKG_SHARE / map_yaml)
    nav2_params = LaunchConfiguration("nav2_params").perform(context)
    rviz_sel = LaunchConfiguration("rviz").perform(context)
    log_level = LaunchConfiguration("log_level").perform(context)
    nav2_dir = Path(get_package_share_directory("nav2_bringup")) / "launch"
    acts = []
    for idx, robot in enumerate(ROBOTS):
        out_dir = Path(tempfile.mkdtemp(prefix=f"nav2_dual_{robot}_"))
        amcl_f, nav_f, rviz_f, ip = _robot_files(robot, nav2_params, out_dir)
        print(f"[nav2_dual] {robot}: AMCL 초기 위치 (map) x={ip[0]:.3f} y={ip[1]:.3f} yaw={math.degrees(ip[2]):.1f}°")
        common = {"use_sim_time": "true", "namespace": robot, "use_composition": "False", "autostart": "true", "log_level": log_level}
        # localization(map_server+AMCL)이 /map과 TF를 먼저 올린 뒤 navigation을 순차 기동해
        # 동시 autostart 레이스('활성 3/4' 간헐 멈춤)를 방지한다 (arm=2.0s, tray=7.0s).
        nav_delay_s = 2.0 + idx * 5.0
        acts.append(GroupAction([
            # Jazzy nav2_bringup 은 namespace 인자를 파라미터 정리에만 쓰고 노드에 안 붙임 (12-01 확인: 두 벌이 같은 이름으로 뜸)
            #   → 여기서 직접 네임스페이스를 씌움
            PushROSNamespace(robot),
            SetRemap(src="/tf", dst="/tf"),                    # Isaac 의 /tf 그대로 사용 (위 ⚠ 참고)
            SetRemap(src="/tf_static", dst="/tf_static"),
            # 지도 + AMCL (map → <robot>/odom TF)
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(nav2_dir / "localization_launch.py")),
                launch_arguments={**common, "map": str(map_path.resolve()), "params_file": amcl_f}.items()),
            # 경로 계획·추종·충돌 감시 → /<robot>/cmd_vel (localization 안정화 후 순차 기동)
            TimerAction(
                period=nav_delay_s,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(str(nav2_dir / "navigation_launch.py")),
                        launch_arguments={**common, "params_file": nav_f}.items()),
                ],
            ),
        ]))
        if rviz_sel in ("both", robot.split("_")[0]):
            # 12-01: rviz 를 로봇 네임스페이스에 띄움 → Nav2 패널이 /<robot>/lifecycle_manager_* 에 상태를 물어 'active' 로 표시
            #   (네임스페이스 없이 띄우면 /lifecycle_manager_navigation 을 찾다가 'unknown' — Nav2 는 실제로 active 인데)
            #   패널의 Nav2 Goal 도 /<robot>/navigate_to_pose 로 감. /tf 는 Isaac 것 그대로 (위 ⚠)
            acts.append(Node(package="rviz2", executable="rviz2", name=f"rviz_{robot}", namespace=robot, arguments=["-d", rviz_f],
                             parameters=[{"use_sim_time": True}], output="screen",
                             remappings=[("/tf", "/tf"), ("/tf_static", "/tf_static"), ("tf", "/tf"), ("tf_static", "/tf_static")]))
    if rviz_sel == "combined":
        acts.append(Node(package="rviz2", executable="rviz2", name="rviz_dual", arguments=["-d", str(CFG_DIR / "nav2_dual.rviz")],
                         parameters=[{"use_sim_time": True}], output="screen"))
    return acts


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("map", default_value="maps/corridor.yaml", description="저장된 지도 yaml (이 폴더 기준 또는 절대경로)"),
        DeclareLaunchArgument("nav2_params", default_value="nav2_params_omni.yaml", description="이 폴더의 Nav2 설정 (옆 이동 허용판)"),
        DeclareLaunchArgument("rviz", default_value="none", description="none(기본) | combined(한 창에 두 대) | arm | tray | both"),
        DeclareLaunchArgument("log_level", default_value="error", description="Nav2 노드 로그 레벨: error(기본, 조용함) | warn | info | debug"),
        OpaqueFunction(function=_setup),
    ])
