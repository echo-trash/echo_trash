"""arm_tray_amr_testing ROS 2 Task Node (Trash-Based Room Dispatch + Inline Behind Alignment).

역할 분리:
- Task (`ArmTrayAmrTestingTask`): 호출 큐, 상태 머신(FSM), ROS 2 토픽 입출력, 5초 대기
- Controller (`CorridorPathPlanner`, `RangerMotionController`, `DualAmrCollisionGuard`):
  L자 복도 경로 생성, 후진 금지 주행, 충돌 방지 및 Arm 뒤쪽 1열(종대) 정렬 계산

호출 예시:
  ros2 topic pub --once /echo_trash/call_room std_msgs/msg/Int32 "{data: 1}"
  ros2 topic pub --once /echo_trash/call_sequence std_msgs/msg/Int32MultiArray "{data: [1, 3, 2, 0]}"
"""

from collections import deque
from enum import Enum
import json
import math
from typing import Deque, List, Optional, Tuple

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from std_msgs.msg import Int32, Int32MultiArray, String

from arm_tray_amr_testing.config.corridor_rooms import (
    ELEVATOR_ARM_POSE,
    ELEVATOR_TRAY_POSE,
    PERCEPTION_WAIT_SEC,
    Pose2D,
    ROOMS,
)
from arm_tray_amr_testing.controller.motion_controller import (
    DualAmrCollisionGuard,
    RangerMotionController,
    VelocityCmd,
)
from arm_tray_amr_testing.controller.path_planner import CorridorPathPlanner, normalize_angle


class DispatchState(str, Enum):
    IDLE = "IDLE"
    DISPATCH_BOTH = "DISPATCH_BOTH"          # Arm+Tray 동시 출발, Arm 먼저 쓰레기 1m 앞 도착
    TRAY_ALIGN_BEHIND = "TRAY_ALIGN_BEHIND"  # Arm 실제 위치 기준 바로 뒤쪽 1열(종대) 정렬
    PERCEPTION_WAIT = "PERCEPTION_WAIT"      # 객체인식 대체 5초 대기
    RETURN_ELEVATOR = "RETURN_ELEVATOR"      # 0번 호출 시 엘리베이터 앞 동시 복귀


def _quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _odom_to_world(spawn: Pose2D, ox: float, oy: float, oyaw: float) -> Pose2D:
    """스폰 원점 기준 상대 오도메트리(ox, oy, oyaw)를 월드 좌표 Pose2D로 변환한다."""
    c = math.cos(spawn.yaw)
    s = math.sin(spawn.yaw)
    return Pose2D(
        x=spawn.x + ox * c - oy * s,
        y=spawn.y + ox * s + oy * c,
        yaw=normalize_angle(spawn.yaw + oyaw),
    )


class ArmTrayAmrTestingTask(Node):
    """쓰레기 기준 1m 앞 Arm 배치 + Arm 뒤쪽 1열 Tray 정렬 ROS 2 Task 노드."""

    def __init__(self) -> None:
        super().__init__("arm_tray_amr_testing")

        self.declare_parameter("perception_wait_sec", PERCEPTION_WAIT_SEC)
        self.declare_parameter("control_hz", 20.0)
        self.declare_parameter("arm_spawn_x", ELEVATOR_ARM_POSE.x)
        self.declare_parameter("arm_spawn_y", ELEVATOR_ARM_POSE.y)
        self.declare_parameter("arm_spawn_yaw", ELEVATOR_ARM_POSE.yaw)
        self.declare_parameter("tray_spawn_x", ELEVATOR_TRAY_POSE.x)
        self.declare_parameter("tray_spawn_y", ELEVATOR_TRAY_POSE.y)
        self.declare_parameter("tray_spawn_yaw", ELEVATOR_TRAY_POSE.yaw)

        self.perception_wait_sec = float(self.get_parameter("perception_wait_sec").value)
        control_hz = float(self.get_parameter("control_hz").value)
        self.arm_spawn = Pose2D(
            x=float(self.get_parameter("arm_spawn_x").value),
            y=float(self.get_parameter("arm_spawn_y").value),
            yaw=float(self.get_parameter("arm_spawn_yaw").value),
        )
        self.tray_spawn = Pose2D(
            x=float(self.get_parameter("tray_spawn_x").value),
            y=float(self.get_parameter("tray_spawn_y").value),
            yaw=float(self.get_parameter("tray_spawn_yaw").value),
        )

        # Controller 계층
        self.planner = CorridorPathPlanner()
        self.arm_ctrl = RangerMotionController(max_lin_vel=0.45, max_ang_vel=0.65)
        self.tray_ctrl = RangerMotionController(max_lin_vel=0.35, max_ang_vel=0.60)
        self.guard = DualAmrCollisionGuard()

        self.arm_pose: Optional[Pose2D] = None
        self.tray_pose: Optional[Pose2D] = None

        self.state: DispatchState = DispatchState.IDLE
        self.room_queue: Deque[int] = deque()
        self.active_room_id: Optional[int] = None

        self.arm_wps: List[Tuple[float, float]] = []
        self.arm_wp_idx: int = 0
        self.arm_goal_yaw: Optional[float] = None
        self.arm_arrived: bool = False

        self.tray_wps: List[Tuple[float, float]] = []
        self.tray_wp_idx: int = 0
        self.tray_goal_yaw: Optional[float] = None
        self.tray_arrived: bool = False

        self.wait_start_sec: Optional[float] = None
        self.last_guard_note: str = "clear"

        # ROS 2 인터페이스
        self.create_subscription(Odometry, "/arm_robot/odom", self._on_arm_odom, 10)
        self.create_subscription(Odometry, "/tray_robot/odom", self._on_tray_odom, 10)
        self.create_subscription(Int32, "/echo_trash/call_room", self._on_call_room, 10)
        self.create_subscription(Int32MultiArray, "/echo_trash/call_sequence", self._on_call_sequence, 10)

        self.arm_cmd_pub = self.create_publisher(Twist, "/arm_robot/cmd_vel", 10)
        self.tray_cmd_pub = self.create_publisher(Twist, "/tray_robot/cmd_vel", 10)
        self.state_pub = self.create_publisher(String, "/echo_trash/dispatch_state", 10)

        self.create_timer(1.0 / control_hz, self._control_step)
        self.create_timer(0.5, self._publish_state)

        self.get_logger().info(
            "arm_tray_amr_testing 준비 완료! "
            "(쓰레기 기준 1m 앞 Arm + Arm 뒤쪽 1열 Tray 정렬)"
        )

    def _on_arm_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.arm_pose = _odom_to_world(self.arm_spawn, float(p.x), float(p.y), _quat_to_yaw(q.x, q.y, q.z, q.w))

    def _on_tray_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.tray_pose = _odom_to_world(self.tray_spawn, float(p.x), float(p.y), _quat_to_yaw(q.x, q.y, q.z, q.w))

    def _on_call_room(self, msg: Int32) -> None:
        room_id = int(msg.data)
        if room_id not in (0, 1, 2, 3):
            self.get_logger().warn(f"지원하지 않는 호출 번호입니다: {room_id} (허용: 0, 1, 2, 3)")
            return
        self.room_queue.append(room_id)
        label = "엘리베이터 복귀" if room_id == 0 else ROOMS[room_id].name
        self.get_logger().info(f"[호출 접수] {room_id} ({label}) | 대기 큐={list(self.room_queue)}")

    def _on_call_sequence(self, msg: Int32MultiArray) -> None:
        valid = [int(r) for r in msg.data if int(r) in (0, 1, 2, 3)]
        if not valid:
            return
        for r in valid:
            self.room_queue.append(r)
        self.get_logger().info(f"[연속 호출 접수] {valid} | 전체 큐={list(self.room_queue)}")

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _start_next_dispatch(self) -> None:
        if not self.room_queue or self.arm_pose is None or self.tray_pose is None:
            return

        room_id = self.room_queue.popleft()
        self.active_room_id = room_id
        self.arm_arrived = False
        self.tray_arrived = False
        self.wait_start_sec = None

        if room_id == 0:
            self.arm_wps = self.planner.plan_waypoints(
                (self.arm_pose.x, self.arm_pose.y),
                (ELEVATOR_ARM_POSE.x, ELEVATOR_ARM_POSE.y),
                lane_offset=+0.55,
            )
            self.arm_wp_idx = 0
            self.arm_goal_yaw = ELEVATOR_ARM_POSE.yaw

            self.tray_wps = self.planner.plan_waypoints(
                (self.tray_pose.x, self.tray_pose.y),
                (ELEVATOR_TRAY_POSE.x, ELEVATOR_TRAY_POSE.y),
                lane_offset=-0.55,
            )
            self.tray_wp_idx = 0
            self.tray_goal_yaw = ELEVATOR_TRAY_POSE.yaw
            self.state = DispatchState.RETURN_ELEVATOR
            self.get_logger().info("[출발] 0번 — 엘리베이터 앞 동시 복귀 시작")
            return

        room = ROOMS[room_id]
        # 벽·장애물 안전거리를 만족하면서 불필요한 회전을 최소화하는 최적 정차 포즈 선택
        arm_goal, tray_expected, stop_mode = self.planner.select_optimal_stop_pose(
            room, (self.arm_pose.x, self.arm_pose.y)
        )
        # Tray 대기점: 선택된 최적 정차 포즈의 뒤쪽 1.8m (Arm 도착 전 안전한 후방 대기)
        fx, fy = math.cos(arm_goal.yaw), math.sin(arm_goal.yaw)
        tray_stage = self.planner.clamp_to_corridor(
            arm_goal.x - fx * 2.0,
            arm_goal.y - fy * 2.0,
        )

        self.arm_wps = self.planner.plan_waypoints(
            (self.arm_pose.x, self.arm_pose.y),
            (arm_goal.x, arm_goal.y),
            lane_offset=+0.25,
        )
        self.arm_wp_idx = 0
        self.arm_goal_yaw = arm_goal.yaw

        self.tray_wps = self.planner.plan_waypoints(
            (self.tray_pose.x, self.tray_pose.y),
            tray_stage,
            lane_offset=-0.25,
        )
        self.tray_wp_idx = 0
        self.tray_goal_yaw = None

        self.state = DispatchState.DISPATCH_BOTH
        self.get_logger().info(
            f"[동시 출발] {room.name} (모드={stop_mode}, 쓰레기={room.trash_xy}) | "
            f"Arm 최적목표=({arm_goal.x:.2f}, {arm_goal.y:.2f}, {math.degrees(arm_goal.yaw):.0f}°) | "
            f"Tray 예상1열=({tray_expected.x:.2f}, {tray_expected.y:.2f})"
        )

    def _begin_tray_behind_alignment(self) -> None:
        assert self.arm_pose is not None and self.tray_pose is not None
        tray_goal, align_wps = self.planner.plan_tray_behind_waypoints(
            (self.tray_pose.x, self.tray_pose.y), self.arm_pose
        )
        self.tray_wps = align_wps
        self.tray_wp_idx = 0
        self.tray_goal_yaw = tray_goal.yaw
        self.tray_arrived = False

        self.state = DispatchState.TRAY_ALIGN_BEHIND
        self.get_logger().info(
            f"[Arm 도착 완료] 실제 Arm=({self.arm_pose.x:.2f}, {self.arm_pose.y:.2f}, "
            f"{math.degrees(self.arm_pose.yaw):.0f}°) -> Tray 뒤쪽 1열 목표="
            f"({tray_goal.x:.2f}, {tray_goal.y:.2f}, {math.degrees(tray_goal.yaw):.0f}°)"
        )

    def _control_step(self) -> None:
        if self.arm_pose is None or self.tray_pose is None:
            return

        if self.state == DispatchState.IDLE:
            self._send_cmd(VelocityCmd(), VelocityCmd())
            if self.room_queue:
                self._start_next_dispatch()
            return

        if self.state == DispatchState.DISPATCH_BOTH:
            arm_cmd, self.arm_wp_idx, self.arm_arrived = self.arm_ctrl.compute_cmd(
                self.arm_pose, self.arm_wps, self.arm_wp_idx, self.arm_goal_yaw
            )
            tray_cmd, self.tray_wp_idx, tray_stage_arrived = self.tray_ctrl.compute_cmd(
                self.tray_pose, self.tray_wps, self.tray_wp_idx, None
            )
            if tray_stage_arrived:
                tray_cmd = VelocityCmd(0.0, 0.0)

            safe_arm, safe_tray, self.last_guard_note = self.guard.filter_commands(
                self.arm_pose, self.tray_pose, arm_cmd, tray_cmd, arm_arrived=self.arm_arrived
            )
            self._send_cmd(safe_arm, safe_tray)

            if self.arm_arrived:
                self._begin_tray_behind_alignment()
            return

        if self.state == DispatchState.TRAY_ALIGN_BEHIND:
            tray_cmd, self.tray_wp_idx, self.tray_arrived = self.tray_ctrl.compute_cmd(
                self.tray_pose, self.tray_wps, self.tray_wp_idx, self.tray_goal_yaw
            )
            safe_arm, safe_tray, self.last_guard_note = self.guard.filter_commands(
                self.arm_pose, self.tray_pose, VelocityCmd(), tray_cmd, arm_arrived=True
            )
            self._send_cmd(safe_arm, safe_tray)

            if self.tray_arrived:
                self._send_cmd(VelocityCmd(), VelocityCmd())
                self.wait_start_sec = self._now_sec()
                self.state = DispatchState.PERCEPTION_WAIT
                self.get_logger().info(
                    f"[1열 정렬 완료] {ROOMS[self.active_room_id].name} — "
                    f"객체인식 대체 {self.perception_wait_sec:.1f}초 대기 시작"
                )
            return

        if self.state == DispatchState.PERCEPTION_WAIT:
            self._send_cmd(VelocityCmd(), VelocityCmd())
            elapsed = self._now_sec() - (self.wait_start_sec or self._now_sec())
            if elapsed >= self.perception_wait_sec:
                self.get_logger().info(
                    f"[대기 완료 ({self.perception_wait_sec:.1f}s)] "
                    f"{ROOMS[self.active_room_id].name} 처리 완료 -> IDLE"
                )
                self.active_room_id = None
                self.state = DispatchState.IDLE
            return

        if self.state == DispatchState.RETURN_ELEVATOR:
            arm_cmd, self.arm_wp_idx, self.arm_arrived = self.arm_ctrl.compute_cmd(
                self.arm_pose, self.arm_wps, self.arm_wp_idx, self.arm_goal_yaw
            )
            tray_cmd, self.tray_wp_idx, self.tray_arrived = self.tray_ctrl.compute_cmd(
                self.tray_pose, self.tray_wps, self.tray_wp_idx, self.tray_goal_yaw
            )
            safe_arm, safe_tray, self.last_guard_note = self.guard.filter_commands(
                self.arm_pose, self.tray_pose, arm_cmd, tray_cmd, arm_arrived=self.arm_arrived
            )
            self._send_cmd(safe_arm, safe_tray)

            if self.arm_arrived and self.tray_arrived:
                self._send_cmd(VelocityCmd(), VelocityCmd())
                self.get_logger().info("[엘리베이터 복귀 완료] -> IDLE")
                self.active_room_id = None
                self.state = DispatchState.IDLE

    def _send_cmd(self, arm_cmd: VelocityCmd, tray_cmd: VelocityCmd) -> None:
        t_arm = Twist()
        t_arm.linear.x = float(arm_cmd.vx)
        t_arm.angular.z = float(arm_cmd.wz)
        self.arm_cmd_pub.publish(t_arm)

        t_tray = Twist()
        t_tray.linear.x = float(tray_cmd.vx)
        t_tray.angular.z = float(tray_cmd.wz)
        self.tray_cmd_pub.publish(t_tray)

    def _publish_state(self) -> None:
        payload = {
            "state": self.state.value,
            "active_room": self.active_room_id,
            "queue": list(self.room_queue),
            "guard": self.last_guard_note,
            "arm_ready": self.arm_pose is not None,
            "tray_ready": self.tray_pose is not None,
        }
        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self.state_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ArmTrayAmrTestingTask()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._send_cmd(VelocityCmd(), VelocityCmd())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
