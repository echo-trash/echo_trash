"""봉투 시나리오 ②+③ — Arm AMR 을 Nav2 로 봉투 옆 자리까지 보내고, Tray 가 뒤에 붙으면 싣기까지 자동 실행 (11-30 jhk, Part 1 검증용).

nav_spawn_bag.py 가 저장한 test_results/nav_bag_target.json 의 arm_goal_world (월드 좌표) 를
Nav2 지도(map) 좌표로 바꿔 NavigateToPose 액션(목적지를 주고 결과를 기다리는 요청)으로 보낸다.
map 좌표 = Arm 시작 자세(mm_config.SPAWN_ELEVATOR) 기준 (지도를 엘리베이터 앞 스폰에서 만들었고 AMCL 초기 위치도 원점)

실행 (Nav2 + tray_follower 가 켜진 상태, 저장소 루트):
  source scripts/ros_net_env.sh 87
  python3 isaac_sim/nav2_test/go_to_bag.py
(먼저 Isaac 에서 nav_spawn_bag.py 실행 → Play 해야 목표 파일이 생김)
도착 후 /arm_robot/odom·/tray_robot/odom 으로 Tray 일렬 정렬(간격 0.85 ± 0.08 m, 2 s 정지)을 확인하면
Isaac 코드 소켓(기본 127.0.0.1:8226)으로 nav_pick_bag.py 를 보내 싣기 시작. 싣기 생략: --no-pick
"""
from __future__ import annotations

import importlib.util
import json
import os
import math
import socket
import sys
from pathlib import Path

import rclpy
import rclpy.parameter
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

ROOT = Path(__file__).resolve().parents[1]
TARGET_JSON = ROOT / "assets/robot/mobile_manipulator/test_results/nav_bag_target.json"
NAV_ACTION = "navigate_to_pose"   # nav2_test.launch.py 의 bt_navigator (네임스페이스 없음)
MAP_FRAME = "map"
PICK_SCRIPT = ROOT / "assets/robot/mobile_manipulator/demo_bag_pick/nav_pick_bag.py"
ISAAC_HOST = os.environ.get("ECHO_ISAAC_HOST", "127.0.0.1")   # Isaac 코드 소켓 주소 (ECHO_ISAAC_HOST 또는 ROS 파라미터 isaac_host 로 변경)
ISAAC_PORT = int(os.environ.get("ECHO_ISAAC_PORT", "8226"))   # Isaac 코드 소켓 (12-02: 혼자 쓰므로 기본 8226. ECHO_ISAAC_PORT 또는 ROS 파라미터 isaac_port 로 변경)
DOCK_GAP_M, DOCK_GAP_TOL_M = 0.85, 0.08       # tray_follower DOCK_GAP_M 과 같음
DOCK_STILL_V, DOCK_STILL_S = 0.02, 2.0        # Tray 가 이 속도 미만으로 이 시간 유지 → 정렬 완료
DOCK_TIMEOUT_S = 120.0                        # 시뮬 시간


def _spawn(rel: str):
    sys.path.insert(0, str(ROOT / "assets/robot/mobile_manipulator"))
    fp = ROOT / rel
    spec = importlib.util.spec_from_file_location("_cfg_" + fp.stem, fp)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return tuple(m.SPAWN_ELEVATOR)


def _arm_spawn():
    return _spawn("assets/robot/mobile_manipulator/mm_config.py")


def _odom_world_xy(msg: Odometry, sp):
    """Isaac odom(시작 자세 기준) → 월드 xy."""
    c, s = math.cos(math.radians(sp[2])), math.sin(math.radians(sp[2]))
    px, py = msg.pose.pose.position.x, msg.pose.pose.position.y
    return sp[0] + c * px - s * py, sp[1] + s * px + c * py


def send_to_isaac(script: Path, host: str, port: int) -> str:
    """isaac_sim/send_isaac.py 와 같은 방식: 파일을 Isaac 안에서 exec (Isaac VS Code 익스텐션 소켓)."""
    fp = str(script.resolve())
    code = f"__file__ = {fp!r}\nexec(compile(open({fp!r}, encoding='utf-8').read(), {fp!r}, 'exec'), globals())\n"
    with socket.create_connection((host, port), timeout=120) as sk:
        sk.sendall(code.encode("utf-8"))   # shutdown(SHUT_WR) 하면 Isaac 답장이 안 옴 (11-30)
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


def world_to_map(x, y, yaw_deg, spawn):
    """월드 → map (= Arm 시작 자세 기준 좌표)."""
    sx, sy, syaw = spawn
    c, s = math.cos(math.radians(syaw)), math.sin(math.radians(syaw))
    dx, dy = x - sx, y - sy
    return c * dx + s * dy, -s * dx + c * dy, math.radians(yaw_deg - syaw)


class GoToBag(Node):
    def __init__(self):
        super().__init__("go_to_bag", parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time", rclpy.parameter.Parameter.Type.BOOL, True)])
        self.cli = ActionClient(self, NavigateToPose, NAV_ACTION)
        self.isaac_host = self.declare_parameter("isaac_host", ISAAC_HOST).value
        self.isaac_port = int(self.declare_parameter("isaac_port", ISAAC_PORT).value)
        self.do_pick = "--no-pick" not in sys.argv
        self.arm_sp, self.tray_sp = _arm_spawn(), _spawn("assets/robot/tray_amr/tray_config.py")
        self.arm_xy = self.tray_xy = None
        self.tray_v = 1.0
        self.create_subscription(Odometry, "/arm_robot/odom", self._on_arm, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/tray_robot/odom", self._on_tray, qos_profile_sensor_data)

    def _on_arm(self, m):
        self.arm_xy = _odom_world_xy(m, self.arm_sp)

    def _on_tray(self, m):
        self.tray_xy = _odom_world_xy(m, self.tray_sp)
        self.tray_v = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)

    def wait_docked(self) -> bool:
        """Tray 가 Arm 뒤 일렬 간격에 멈출 때까지 대기 (tray_follower 가 붙여 줌)."""
        self.get_logger().info("Tray 일렬 정렬 대기 중...")
        t0 = self.get_clock().now().nanoseconds * 1e-9
        still_since = None
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            now = self.get_clock().now().nanoseconds * 1e-9
            if now - t0 > DOCK_TIMEOUT_S:
                self.get_logger().error("Tray 정렬 시간 초과 → tray_follower 로그 확인"); return False
            if self.arm_xy is None or self.tray_xy is None:
                continue
            gap = math.hypot(self.arm_xy[0] - self.tray_xy[0], self.arm_xy[1] - self.tray_xy[1])
            ok = abs(gap - DOCK_GAP_M) < DOCK_GAP_TOL_M and self.tray_v < DOCK_STILL_V
            still_since = (still_since or now) if ok else None
            if still_since is not None and now - still_since >= DOCK_STILL_S:
                self.get_logger().info(f"Tray 정렬 완료 (간격 {gap:.3f} m)"); return True

    def run(self) -> bool:
        if not TARGET_JSON.is_file():
            self.get_logger().error("목표 파일 없음 → Isaac 에서 nav_spawn_bag.py 먼저 실행"); return False
        t = json.loads(TARGET_JSON.read_text(encoding="utf-8"))
        g = t["arm_goal_world"]
        mx, my, myaw = world_to_map(g["x"], g["y"], g["yaw_deg"], _arm_spawn())
        self.get_logger().info(f"{t['door']} 앞 봉투 {t['bag']['center']} → Arm 목표 월드 ({g['x']}, {g['y']}, {g['yaw_deg']}°) "
                               f"= map ({mx:.3f}, {my:.3f}, {math.degrees(myaw):.1f}°)")
        if not self.cli.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("Nav2 navigate_to_pose 서버 없음 → nav2_test.launch.py 실행 확인")
            return False
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = MAP_FRAME
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = mx, my
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(myaw / 2), math.cos(myaw / 2)
        fut = self.cli.send_goal_async(goal, feedback_callback=self._fb)
        rclpy.spin_until_future_complete(self, fut)
        h = fut.result()
        if not h.accepted:
            self.get_logger().error("목표 거절됨"); return False
        res_fut = h.get_result_async()
        rclpy.spin_until_future_complete(self, res_fut)
        status = res_fut.result().status   # 4 = SUCCEEDED
        ok = status == 4
        if not ok:
            self.get_logger().error(f"도착 실패 (status {status})"); return False
        self.get_logger().info("도착 성공")
        if not self.do_pick:
            self.get_logger().info("--no-pick → 싣기 생략 (수동: send_isaac.py nav_pick_bag.py)"); return True
        if not self.wait_docked():
            return False
        self.get_logger().info(f"싣기 시작 → Isaac {self.isaac_host}:{self.isaac_port} 로 nav_pick_bag.py 전송")
        try:
            out = send_to_isaac(PICK_SCRIPT, self.isaac_host, self.isaac_port)
        except OSError as e:
            self.get_logger().error(f"Isaac 소켓 연결 실패 ({e}) → 포트/주소 확인"); return False
        for line in out.splitlines():
            if line.strip() and not line.startswith(("FK 대조", "IK & Planner")):
                self.get_logger().info("  [isaac] " + line[:300])
        self.get_logger().info("파지 진행은 Isaac 콘솔 '[pick] ...' 줄에서 확인 (결과: '[pick] 결과:')")
        return True

    _last = 0.0

    def _fb(self, fb):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self._last > 3.0:
            self._last = now
            self.get_logger().info(f"  남은 거리 {fb.feedback.distance_remaining:.2f} m")


def main():
    rclpy.init()
    n = GoToBag()
    try:
        n.run()
    finally:
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
