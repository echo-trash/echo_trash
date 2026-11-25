"""원격(SSH / VS Code Remote)에서 Isaac Sim Standalone 구동 및 ROS 2 토픽 송신을 검증하는 테스트 스크립트.

실행 예시 (노트북에서 데스크탑/MSI로 SSH 접속한 터미널):
  cd ~/workspace/echo_trash
  source scripts/isaac_sim_env.sh 11 192.168.219.   # (현장 스위치망이면: source scripts/ros_net_env.sh 11 대신 isaac_sim_env.sh 11)
  isaac_python isaac_sim/verify_remote_standalone.py

창 없이(Headless) 테스트할 때:
  isaac_python isaac_sim/verify_remote_standalone.py --headless

노트북 로컬 터미널에서 수신 확인:
  source scripts/ros_net_env.sh 11 192.168.219.
  ros2 topic echo /echo_trash/sim_ping
"""

import argparse
import socket
import time

parser = argparse.ArgumentParser(description="Verify remote Isaac Sim Standalone + ROS 2 Bridge")
parser.add_argument("--headless", action="store_true", help="GUI 창 없이 Headless 모드로 실행")
args, _ = parser.parse_known_args()

# 1. SimulationApp은 다른 모든 Isaac 모듈보다 먼저 초기화해야 함
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

from isaacsim.core.utils.extensions import enable_extension

enable_extension("isaacsim.ros2.bridge")
simulation_app.update()

# 2. ROS 2 Bridge 활성화 이후 Isaac Core 및 rclpy 로드
import numpy as np
import rclpy
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid
from std_msgs.msg import String


def main() -> None:
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()
    world.scene.add(
        DynamicCuboid(
            prim_path="/World/TestCube",
            name="test_cube",
            position=np.array([0.0, 0.0, 0.5]),
            scale=np.array([0.15, 0.15, 0.15]),
            color=np.array([0.1, 0.6, 1.0]),
        )
    )
    world.reset()

    rclpy.init()
    node = rclpy.create_node("isaac_remote_verify_node")
    pub = node.create_publisher(String, "/echo_trash/sim_ping", 10)
    hostname = socket.gethostname()

    print(f"[검증 시작] 호스트='{hostname}', headless={args.headless}")
    print("종료하려면 터미널에서 Ctrl+C를 누르거나 Isaac Sim 창을 닫으세요.")

    last_pub = 0.0
    step_count = 0
    try:
        while simulation_app.is_running():
            world.step(render=not args.headless)
            rclpy.spin_once(node, timeout_sec=0.0)
            step_count += 1

            now = time.monotonic()
            if now - last_pub >= 1.0:
                msg = String()
                msg.data = f"alive from {hostname} (step={step_count})"
                pub.publish(msg)
                print(f"[ROS2 Publish] /echo_trash/sim_ping -> '{msg.data}'")
                last_pub = now
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        simulation_app.close()


if __name__ == "__main__":
    main()
