"""Echo Trash — Arm AMR Nav2 연동 시험 (Part 1 검증용)

SLAM(slam_toolbox)으로 지도를 만들면서 Nav2 로 목표점까지 주행·장애물 회피를 시험한다.
  - slam_toolbox : /arm_robot/scan + TF(arm_robot/odom→base_link) → /map, TF(map→arm_robot/odom)
  - Nav2         : /map·/arm_robot/scan → 경로 계획/추종 → /arm_robot/cmd_vel
  - rviz2        : 'Nav2 Goal' 버튼으로 목표 지정

실행 (Isaac 과 같은 ROS_DOMAIN_ID, 저장소 루트에서):
  ros2 launch isaac_sim/nav2_test/nav2_test.launch.py
"""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

HERE = Path(__file__).resolve().parent   # 절대경로 하드코딩 없이 이 파일 옆의 설정 사용


def generate_launch_description():
    nav2_dir = Path(get_package_share_directory("nav2_bringup")) / "launch"
    slam_dir = Path(get_package_share_directory("slam_toolbox")) / "launch"
    return LaunchDescription([
        # 지도 작성 + 위치 추정 (map → arm_robot/odom TF)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(slam_dir / "online_async_launch.py")),
            launch_arguments={"use_sim_time": "true",
                              "slam_params_file": str(HERE / "slam_params.yaml")}.items()),
        # 경로 계획·추종·충돌 감시
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(nav2_dir / "navigation_launch.py")),
            launch_arguments={"use_sim_time": "true",
                              "params_file": str(HERE / "nav2_params.yaml")}.items()),
        Node(package="rviz2", executable="rviz2", arguments=["-d", str(HERE / "nav2_test.rviz")],
             parameters=[{"use_sim_time": True}], output="screen"),
    ])
