"""Echo Trash Part 2 — Arm AMR (SLAM + Nav2) + Tray AMR Action 서버 통합 런치 파일.

실행 예시 (echo_trash 루트 터미널):
  source scripts/ros_net_env.sh 123
  source install/setup.bash
  ros2 launch part2_nav_coordinator dual_amr_nav.launch.py

RViz 없이 실행:
  ros2 launch part2_nav_coordinator dual_amr_nav.launch.py use_rviz:=false
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_share = Path(get_package_share_directory("part2_nav_coordinator"))
    nav2_launch_dir = Path(get_package_share_directory("nav2_bringup")) / "launch"
    slam_launch_dir = Path(get_package_share_directory("slam_toolbox")) / "launch"

    use_sim_time = LaunchConfiguration("use_sim_time")
    use_rviz = LaunchConfiguration("use_rviz")
    slam_params_file = LaunchConfiguration("slam_params_file")
    nav2_params_file = LaunchConfiguration("nav2_params_file")
    rviz_config_file = LaunchConfiguration("rviz_config_file")

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("use_rviz", default_value="true"),
            DeclareLaunchArgument(
                "slam_params_file",
                default_value=str(pkg_share / "config" / "slam_params.yaml"),
            ),
            DeclareLaunchArgument(
                "nav2_params_file",
                default_value=str(pkg_share / "config" / "nav2_params.yaml"),
            ),
            DeclareLaunchArgument(
                "rviz_config_file",
                default_value=str(pkg_share / "config" / "nav2_arm_amr.rviz"),
            ),
            # 1) SLAM: /arm_robot/scan -> /map 및 TF(map -> arm_robot/odom)
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(slam_launch_dir / "online_async_launch.py")),
                launch_arguments={
                    "use_sim_time": use_sim_time,
                    "slam_params_file": slam_params_file,
                }.items(),
            ),
            # 2) Nav2: Arm AMR 자율주행 (/arm_robot/cmd_vel 출력)
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(nav2_launch_dir / "navigation_launch.py")),
                launch_arguments={
                    "use_sim_time": use_sim_time,
                    "params_file": nav2_params_file,
                }.items(),
            ),
            # 3) Tray AMR 시작 오프셋 정적 TF (map -> tray_robot/odom = (0, -1.84, 0)): RViz에서 두 대 동시 시각화
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="map_to_tray_odom_tf",
                arguments=["--x", "0.0", "--y", "-1.84", "--z", "0.0", "--frame-id", "map", "--child-frame-id", "tray_robot/odom"],
                parameters=[{"use_sim_time": use_sim_time}],
            ),
            # 4) Tray AMR NavigateToPose Action 서버 (/tray_robot/dispatch_to_pose)
            Node(
                package="part2_nav_coordinator",
                executable="tray_nav_server",
                parameters=[{"use_sim_time": use_sim_time}],
                output="screen",
            ),
            # 5) RViz2 시각화
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=["-d", rviz_config_file],
                parameters=[{"use_sim_time": use_sim_time}],
                condition=IfCondition(use_rviz),
                output="screen",
            ),
        ]
    )
