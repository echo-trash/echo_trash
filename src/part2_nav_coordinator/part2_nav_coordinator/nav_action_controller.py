"""[Controller] Arm AMR / Tray AMR 공용 NavigateToPose Action 클라이언트 제어기.

역할:
  - `nav2_msgs/action/NavigateToPose` 규격을 사용하는 Arm AMR(`/navigate_to_pose`)과
    Tray AMR(`/tray_robot/dispatch_to_pose`)을 동일한 인터페이스로 비동기 제어한다.
  - 비동기(`send_goal_async`) 전송이므로 두 대의 AMR을 동시에 출발시킬 수 있다.
  - 목표 반경 도달 확정(`arrival_radius_m`) 옵션을 지원해 좁은 벽 앞 미세 정렬 무한 대기를 방지한다.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node

DEFAULT_ARM_NAV_ACTION = "navigate_to_pose"
DEFAULT_SERVER_WAIT_SEC = 10.0
FEEDBACK_LOG_INTERVAL_SEC = 1.5


def yaw_to_quaternion(yaw_rad: float) -> tuple[float, float, float, float]:
    """Z축 회전각(rad)을 쿼터니언 (x, y, z, w)로 변환한다."""
    half = 0.5 * yaw_rad
    return (0.0, 0.0, math.sin(half), math.cos(half))


class NavActionController:
    """NavigateToPose Action을 감싸는 공용 비동기 주행 제어기 (Controller)."""

    def __init__(
        self,
        node: Node,
        name: str = "Nav",
        action_name: str = DEFAULT_ARM_NAV_ACTION,
        frame_id: str = "map",
        server_wait_sec: float = DEFAULT_SERVER_WAIT_SEC,
    ) -> None:
        self._node = node
        self._name = name
        self._action_name = action_name
        self._frame_id = frame_id
        self._server_wait_sec = server_wait_sec
        self._client = ActionClient(node, NavigateToPose, action_name)

        self._goal_seq: int = 0
        self._active_goal_handle = None
        self._is_busy: bool = False
        self._last_feedback_sec: float = 0.0
        self._arrival_radius_m: Optional[float] = None
        self._arrival_hold_sec: float = 0.0
        self._near_goal_since_sec: Optional[float] = None
        self._early_succeeded: bool = False
        self._on_done: Optional[Callable[[bool, str], None]] = None

    @property
    def is_busy(self) -> bool:
        return self._is_busy

    def wait_for_server(self, timeout_sec: Optional[float] = None) -> bool:
        wait_sec = self._server_wait_sec if timeout_sec is None else timeout_sec
        ready = self._client.wait_for_server(timeout_sec=wait_sec)
        if not ready:
            self._node.get_logger().error(
                f"[{self._name}] Action 서버({self._action_name}) 연결 실패 "
                "— dual_amr_nav.launch.py 실행 상태를 확인하세요."
            )
        return ready

    def send_goal(
        self,
        x: float,
        y: float,
        yaw_rad: float,
        label: str = "",
        on_done: Optional[Callable[[bool, str], None]] = None,
        arrival_radius_m: Optional[float] = None,
        arrival_hold_sec: float = 0.0,
    ) -> bool:
        """목표 포즈(x, y, yaw_rad)를 비동기로 전송한다."""
        if self._is_busy:
            self._node.get_logger().warn(f"[{self._name}] 이미 주행 중이라 새 목표를 무시했습니다.")
            return False

        if not self._client.server_is_ready() and not self.wait_for_server(timeout_sec=5.0):
            return False

        self._goal_seq += 1
        seq = self._goal_seq

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = self._build_pose(x, y, yaw_rad)

        self._is_busy = True
        self._on_done = on_done
        self._arrival_radius_m = arrival_radius_m
        self._arrival_hold_sec = max(0.0, float(arrival_hold_sec))
        self._near_goal_since_sec = None
        self._early_succeeded = False
        self._last_feedback_sec = 0.0

        tag = f" ({label})" if label else ""
        self._node.get_logger().info(
            f"[{self._name}] 목표 출발{tag}: "
            f"x={x:.2f} m, y={y:.2f} m, yaw={math.degrees(yaw_rad):.1f} deg"
        )
        future = self._client.send_goal_async(
            goal_msg,
            feedback_callback=lambda fb, s=seq: self._on_feedback(fb, s),
        )
        future.add_done_callback(lambda fut, s=seq: self._on_goal_response(fut, s))
        return True

    def cancel_goal(self) -> None:
        if self._active_goal_handle is not None:
            self._active_goal_handle.cancel_goal_async()

    def _build_pose(self, x: float, y: float, yaw_rad: float) -> PoseStamped:
        pose = PoseStamped()
        pose.header.frame_id = self._frame_id
        # stamp=0: 최신 TF 시각을 사용해 시뮬레이션 시간 오차로 인한 거절을 방지
        pose.header.stamp = Time(sec=0, nanosec=0)
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        qx, qy, qz, qw = yaw_to_quaternion(yaw_rad)
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        return pose

    def _on_goal_response(self, future, seq: int) -> None:
        if seq != self._goal_seq:
            return
        goal_handle = future.result()
        if not goal_handle.accepted:
            self._node.get_logger().error(f"[{self._name}] 목표가 거절되었습니다.")
            self._finish(False, "목표 거절", seq)
            return
        self._active_goal_handle = goal_handle
        goal_handle.get_result_async().add_done_callback(lambda fut, s=seq: self._on_result(fut, s))

    def _on_feedback(self, feedback_msg, seq: int) -> None:
        if seq != self._goal_seq or not self._is_busy:
            return

        dist = float(feedback_msg.feedback.distance_remaining)
        now_sec = self._node.get_clock().now().nanoseconds * 1e-9

        # 목표 반경 이내에서 hold 시간 유지 시 도착 확정 (벽 앞 미세 정렬 지연 방지)
        if (
            self._arrival_radius_m is not None
            and not self._early_succeeded
            and 0.01 < dist <= self._arrival_radius_m
            and self._active_goal_handle is not None
        ):
            if self._near_goal_since_sec is None:
                self._near_goal_since_sec = now_sec
            if now_sec - self._near_goal_since_sec >= self._arrival_hold_sec:
                self._early_succeeded = True
                self._node.get_logger().info(
                    f"[{self._name}] 목표 반경({self._arrival_radius_m:.2f} m) 도달 확정 "
                    f"(남은 거리 {dist:.2f} m)"
                )
                self._active_goal_handle.cancel_goal_async()
                return
        elif dist > 0.01:
            self._near_goal_since_sec = None

        if now_sec - self._last_feedback_sec < FEEDBACK_LOG_INTERVAL_SEC:
            return
        self._last_feedback_sec = now_sec
        self._node.get_logger().info(f"[{self._name}] 주행 중... 남은 거리: {dist:.2f} m")

    def _on_result(self, future, seq: int) -> None:
        if seq != self._goal_seq:
            return
        status = future.result().status
        if self._early_succeeded:
            self._finish(True, "목표 반경 도달 완료", seq)
        elif status == GoalStatus.STATUS_SUCCEEDED:
            self._finish(True, "도착 성공", seq)
        elif status == GoalStatus.STATUS_CANCELED:
            self._finish(False, "주행 취소", seq)
        else:
            self._finish(False, f"주행 실패 (status={status})", seq)

    def _finish(self, success: bool, message: str, seq: int) -> None:
        if seq != self._goal_seq:
            return
        cb = self._on_done
        self._active_goal_handle = None
        self._is_busy = False
        self._arrival_radius_m = None
        self._arrival_hold_sec = 0.0
        self._near_goal_since_sec = None
        self._early_succeeded = False
        self._on_done = None
        if cb is not None:
            cb(success, message)
