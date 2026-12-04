"""하위호환 래퍼: 신규 표준 런치(src/echo_trash_mission/launch/echo_trash.launch.py)로 그대로 포워딩.

신규 표준 실행:
  ros2 launch echo_trash_mission echo_trash.launch.py
기존 호환 실행:
  ros2 launch isaac_sim/nav2_test/echo_trash.launch.py
"""
from pathlib import Path

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

_TARGET = Path(__file__).resolve().parents[2] / "src/echo_trash_mission/launch/echo_trash.launch.py"


def generate_launch_description():
    return LaunchDescription([
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(_TARGET))),
    ])
