#!/usr/bin/env python3
"""주행 흔들림 비교 시험용 cmd_vel 순서 발행 (ROS 2 터미널에서 실행, Isaac 터미널 아님).

    source scripts/ros_net_env.sh 87
    python3 assets/robot/mobile_manipulator/demo_bag_pick/drive_sway_cmd.py

팔 모델과 상관없이 같은 순서를 주기 위한 스크립트. 급출발·급정지가 흔들림을 가장 크게 만들므로 그 구간을 일부러 넣음.
가속 제한 없이 계단 명령 → 실제 가속은 Ranger 바퀴 구동 한계가 정함.
"""
import time

import rclpy
from geometry_msgs.msg import Twist

TOPIC = "/arm_robot/cmd_vel"   # docs/04_ICD_TEMPLATE.md (mm_config.ROS_NAMESPACE + TOPIC_CMD_VEL)
RATE_HZ = 20.0                 # cmd_watchdog 타임아웃 0.5 s 보다 충분히 자주
VX = 0.36                      # m/s (Nav2 주행 때 명령 최대값과 같음)
WZ = 0.6                       # rad/s
# (구간 이름, 시간 s, vx m/s, wz rad/s)
PROFILE = [
    ("wait", 2.0, 0.0, 0.0),
    ("forward_1", 3.0, VX, 0.0),
    ("stop_1", 3.0, 0.0, 0.0),        # 급정지 → 팔이 앞으로 쏠렸다 돌아오는 흔들림
    ("rotate", 3.0, 0.0, WZ),
    ("stop_2", 3.0, 0.0, 0.0),        # 회전 급정지 → 옆 방향 흔들림
    ("forward_2", 1.5, VX, 0.0),      # 회전 후 방향이 복도 벽(−y) 쪽 → 짧게 (0.54 m)
    ("stop_3", 4.0, 0.0, 0.0),
]


def main():
    rclpy.init()
    node = rclpy.create_node("drive_sway_cmd")
    pub = node.create_publisher(Twist, TOPIC, 10)
    time.sleep(1.0)    # 구독 연결 대기
    t0 = time.monotonic()
    for name, dur, vx, wz in PROFILE:
        print(f"[{time.monotonic() - t0:5.1f} s] {name}: vx {vx} m/s, wz {wz} rad/s", flush=True)
        end = time.monotonic() + dur
        while time.monotonic() < end:
            msg = Twist(); msg.linear.x = vx; msg.angular.z = wz
            pub.publish(msg)
            time.sleep(1.0 / RATE_HZ)
    pub.publish(Twist())
    print(f"[{time.monotonic() - t0:5.1f} s] 끝", flush=True)
    node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
