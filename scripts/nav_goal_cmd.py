#!/usr/bin/env python3
"""Nav2 목표 보내기 도우미 — 월드 좌표(맵 USD 기준)를 Nav2 'map' 좌표로 바꿔 ros2 action 명령을 만든다.

왜 필요한가: Nav2 지도의 map 프레임은 Arm 시작 자세(mm_config.SPAWN_ELEVATOR) 기준이라
월드 좌표와 다름. 변환식은 navigation/go_to_bag.world_to_map 과 같다 (여기선 ROS 없이 계산만).

사용 (저장소 루트):
  python3 scripts/nav_goal_cmd.py --list                     # 이름 붙은 지점 목록
  python3 scripts/nav_goal_cmd.py arm door3                  # 명령만 출력
  python3 scripts/nav_goal_cmd.py arm -4.0 -1.70 0 --send    # 월드 x y yaw_deg 로 바로 전송 (ROS 터미널에서)
  python3 scripts/nav_goal_cmd.py tray tray_start --send
"""
import argparse
import importlib.util
import math
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 이름 붙은 지점 (월드 m, yaw deg). 문 앞 목표는 nav_spawn_bag.py 가 만드는 arm_goal_world 와 같은 값
SPOTS = {
    "arm_start": (-7.5, 2.3, 180.0),        # Arm 시작 자리 (엘리베이터 앞) = map 원점
    "tray_start": (-7.5, 3.05, 180.0),      # Tray 시작 자리
    "hall_button": (-6.60, 3.06, 180.0),    # Arm 이 2층 엘리베이터 호출 버튼을 누르는 자리 (mission_runner ARM_HALL_X/Y)
    "corridor_mid": (-4.0, -1.70, 0.0),     # 가로 복도 가운데 (장애물 없음)
    "door1": (-2.874, -1.262, 90.0),        # 101호 봉투 앞 Arm 정차 자리
    "door2": (-3.057, -2.105, -90.0),       # 102호
    "door3": (-7.416, -2.353, -180.0),      # 103호
}
ROBOT_NS = {"arm": "/arm_robot", "tray": "/tray_robot"}


def arm_spawn():
    """map 원점 = Arm 시작 자세. mm_config.py 에서 읽음 (pxr 없이 import 가능한 파일)"""
    fp = ROOT / "assets/robot/mobile_manipulator/mm_config.py"
    sys.path.insert(0, str(fp.parent))
    spec = importlib.util.spec_from_file_location("_mm_cfg", fp)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return tuple(m.SPAWN_ELEVATOR)


def world_to_map(x, y, yaw_deg, spawn):
    """navigation/go_to_bag.world_to_map 과 같은 식"""
    sx, sy, syaw = spawn
    c, s = math.cos(math.radians(syaw)), math.sin(math.radians(syaw))
    dx, dy = x - sx, y - sy
    yaw = math.radians(yaw_deg - syaw)
    yaw = math.atan2(math.sin(yaw), math.cos(yaw))   # -π ~ π 로 정리 (Nav2 에는 같은 방향)
    return c * dx + s * dy, -s * dx + c * dy, yaw


def main():
    ap = argparse.ArgumentParser(description="월드 좌표 → Nav2 NavigateToPose 명령")
    ap.add_argument("robot", nargs="?", choices=tuple(ROBOT_NS))
    ap.add_argument("where", nargs="*", help="지점 이름 하나, 또는 월드 x y yaw_deg")
    ap.add_argument("--send", action="store_true", help="명령을 바로 실행 (ROS 환경 필요)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.robot:
        for k, v in SPOTS.items():
            print(f"  {k:13s} world x={v[0]:7.3f} y={v[1]:7.3f} yaw={v[2]:6.1f}°")
        return 0
    if len(a.where) == 1 and a.where[0] in SPOTS:
        x, y, yaw = SPOTS[a.where[0]]
    elif len(a.where) == 3:
        x, y, yaw = map(float, a.where)
    else:
        ap.error("지점 이름 하나 또는 x y yaw_deg 세 값을 주세요 (--list 로 이름 확인)")
    mx, my, myaw = world_to_map(x, y, yaw, arm_spawn())
    goal = ("{pose: {header: {frame_id: map}, pose: {position: {x: %.3f, y: %.3f, z: 0.0}, "
            "orientation: {z: %.4f, w: %.4f}}}}" % (mx, my, math.sin(myaw / 2), math.cos(myaw / 2)))
    cmd = ["ros2", "action", "send_goal", "--feedback", f"{ROBOT_NS[a.robot]}/navigate_to_pose",
           "nav2_msgs/action/NavigateToPose", goal]
    print(f"# world ({x}, {y}, {yaw}°) → map ({mx:.3f}, {my:.3f}, {math.degrees(myaw):.1f}°)")
    print(" ".join(shlex.quote(c) for c in cmd))
    if a.send:
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
