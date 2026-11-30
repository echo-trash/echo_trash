"""Echo Trash — AMR Nav2 연동 시험 (Part 1 검증용, Arm AMR / Tray AMR 공용)

SLAM(slam_toolbox)으로 지도를 만들면서 Nav2 로 목표점까지 주행·장애물 회피를 시험한다.
  - slam_toolbox : /<robot>/scan + TF(<robot>/odom→base_link) → /map, TF(map→<robot>/odom)
  - Nav2         : /map·/<robot>/scan → 경로 계획/추종 → /<robot>/cmd_vel
  - rviz2        : 'Nav2 Goal' 버튼으로 목표 지정

실행 (Isaac 과 같은 ROS_DOMAIN_ID, 저장소 루트에서):
  ros2 launch isaac_sim/nav2_test/nav2_test.launch.py                    # Arm AMR (기본)
  ros2 launch isaac_sim/nav2_test/nav2_test.launch.py robot:=tray_robot  # Tray AMR
  ... nav2_params:=nav2_params_omni.yaml                                  # 옆 이동·후진 허용

설정 파일은 arm_robot 기준으로 적혀 있고, robot 인자를 주면 이름(프레임 접두어·토픽 네임스페이스)만 바꿔
임시 폴더에 복사해 쓴다. 두 로봇은 차체(Ranger Mini)와 발자국(0.80 × 0.54 m)이 같아 나머지 값은 공용.
"""
import tempfile
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

HERE = Path(__file__).resolve().parent   # 절대경로 하드코딩 없이 이 파일 옆의 설정 사용
BASE_NAME = "arm_robot"                  # 설정 파일에 적힌 기준 이름


def _renamed(src: Path, robot: str, out_dir: Path) -> str:
    if robot == BASE_NAME:
        return str(src)
    dst = out_dir / src.name
    dst.write_text(src.read_text(encoding="utf-8").replace(BASE_NAME, robot), encoding="utf-8")
    return str(dst)


def _setup(context):
    robot = LaunchConfiguration("robot").perform(context)
    out_dir = Path(tempfile.mkdtemp(prefix=f"nav2_test_{robot}_"))
    nav2_dir = Path(get_package_share_directory("nav2_bringup")) / "launch"
    slam_dir = Path(get_package_share_directory("slam_toolbox")) / "launch"
    map_yaml = LaunchConfiguration("map").perform(context)
    if map_yaml:
        # 저장된 지도로 주행: map_server + AMCL (map → <robot>/odom TF)
        map_path = Path(map_yaml) if Path(map_yaml).is_absolute() else (HERE / map_yaml)
        localize = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(nav2_dir / "localization_launch.py")),
            launch_arguments={"use_sim_time": "true", "map": str(map_path.resolve()),
                              "params_file": _renamed(HERE / "amcl_params.yaml", robot, out_dir)}.items())
    else:
        # 지도 작성 + 위치 추정 (map → <robot>/odom TF)
        localize = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(slam_dir / "online_async_launch.py")),
            launch_arguments={"use_sim_time": "true",
                              "slam_params_file": _renamed(HERE / LaunchConfiguration("slam_params").perform(context), robot, out_dir)}.items())
    return [
        localize,
        # 경로 계획·추종·충돌 감시
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(nav2_dir / "navigation_launch.py")),
            launch_arguments={"use_sim_time": "true",
                              "params_file": _renamed(HERE / LaunchConfiguration("nav2_params").perform(context), robot, out_dir)}.items()),
        Node(package="rviz2", executable="rviz2", arguments=["-d", _renamed(HERE / "nav2_test.rviz", robot, out_dir)],
             parameters=[{"use_sim_time": True}], output="screen"),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot", default_value=BASE_NAME, description="arm_robot 또는 tray_robot"),
        # 지도 저장용: slam_params:=slam_mapping_params.yaml (스캔 매칭 끔 → 시뮬 오돔 그대로, 가짜 벽 방지)
        # 저장된 지도로 주행: map:=maps/corridor.yaml (이 폴더 기준 상대경로 또는 절대경로) → SLAM 대신 map_server + AMCL
        DeclareLaunchArgument("map", default_value="", description="저장된 지도 yaml. 비우면 SLAM"),
        # 옆 이동·후진 시험: nav2_params:=nav2_params_omni.yaml (11-30)
        DeclareLaunchArgument("nav2_params", default_value="nav2_params.yaml", description="이 폴더의 Nav2 설정 파일 이름"),
        DeclareLaunchArgument("slam_params", default_value="slam_params.yaml", description="이 폴더의 slam_toolbox 설정 파일 이름"),
        OpaqueFunction(function=_setup),
    ])
