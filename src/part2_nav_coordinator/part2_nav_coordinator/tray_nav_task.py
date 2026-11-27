"""[Task] Tray AMR (/tray_robot) NavigateToPose Action 서버 노드.

역할:
  - `/tray_robot/dispatch_to_pose` (`nav2_msgs/action/NavigateToPose`) Action 서버를 제공한다.
  - 현재 Tray 위치와 목표 위치의 복도 구역(엘베홀/1번 방 vs 긴 복도 2·3번 방)을 비교해
    필요한 복도 교차점 경유지를 자동으로 삽입하므로 0 <-> 1 <-> 2 <-> 3 어느 순서로 이동해도
    박스와 자전거를 안전하게 우회한다.
  - 실제 속도 계산과 충돌 방지·양보는 `TrayDriveController`(Controller)에 위임한다.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

from nav2_msgs.action import NavigateToPose
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from part2_nav_coordinator.tray_drive_controller import (
    DEFAULT_TRAY_ORIGIN_IN_MAP_X,
    DEFAULT_TRAY_ORIGIN_IN_MAP_Y,
    DEFAULT_XY_TOLERANCE_M,
    TrayDriveController,
    quat_to_yaw,
)

ACTION_TRAY_NAV = "/tray_robot/dispatch_to_pose"
CONTROL_RATE_HZ = 20.0
FEEDBACK_INTERVAL_SEC = 0.5
BLOCKED_TIMEOUT_SEC = 12.0

# 복도 구역 전환 판별선(map_y) 및 공용 교차점 (room_goals.yaml hubs와 동일)
CORRIDOR_SPLIT_Y_MAP = 0.30
WEST_CORNER_MAP = (3.75, -1.25)
EAST_ENTRY_MAP = (4.00, 0.85)
WAYPOINT_PASS_TOL_M = 0.38


class TrayNavTask(Node):
    """Tray AMR용 NavigateToPose Action 서버 노드 (Task)."""

    def __init__(self) -> None:
        super().__init__("tray_nav_server")

        self.declare_parameter("action_name", ACTION_TRAY_NAV)
        self.declare_parameter("tray_origin_in_map_x", DEFAULT_TRAY_ORIGIN_IN_MAP_X)
        self.declare_parameter("tray_origin_in_map_y", DEFAULT_TRAY_ORIGIN_IN_MAP_Y)

        action_name = self.get_parameter("action_name").get_parameter_value().string_value
        ox = self.get_parameter("tray_origin_in_map_x").get_parameter_value().double_value
        oy = self.get_parameter("tray_origin_in_map_y").get_parameter_value().double_value

        self._controller = TrayDriveController(
            node=self,
            tray_origin_in_map_x=ox,
            tray_origin_in_map_y=oy,
        )
        self._action_server = ActionServer(
            self,
            NavigateToPose,
            action_name,
            execute_callback=self._execute_goal,
            goal_callback=self._on_goal_request,
            cancel_callback=self._on_cancel_request,
            callback_group=ReentrantCallbackGroup(),
        )
        self.get_logger().info(f"[TrayNavTask] Action 서버 준비 완료: {action_name}")

    def _on_goal_request(self, goal_request: NavigateToPose.Goal) -> GoalResponse:
        p = goal_request.pose.pose.position
        self.get_logger().info(f"[TrayNavTask] 목표 수신 -> x={p.x:.2f} m, y={p.y:.2f} m")
        return GoalResponse.ACCEPT

    def _on_cancel_request(self, _goal_handle) -> CancelResponse:
        return CancelResponse.ACCEPT

    def _build_legs(
        self, goal_x: float, goal_y: float, goal_yaw: float
    ) -> List[Tuple[float, float, float, Optional[float], str]]:
        """현재 구역과 목표 구역을 비교해 복도 코너 경유지를 자동 구성한다."""
        legs: List[Tuple[float, float, float, Optional[float], str]] = []
        pose = self._controller.tray_pose_map
        if pose is not None:
            curr_y = pose[1]
            in_corridor_now = curr_y >= CORRIDOR_SPLIT_Y_MAP
            in_corridor_goal = goal_y >= CORRIDOR_SPLIT_Y_MAP

            if not in_corridor_now and in_corridor_goal:
                # 엘베홀/1번 방 -> 긴 복도(2·3번 방): 코너 두 점을 거쳐 박스·자전거 완전 회피
                legs.append((WEST_CORNER_MAP[0], WEST_CORNER_MAP[1], WAYPOINT_PASS_TOL_M, None, "엘베홀 코너 경유"))
                legs.append((EAST_ENTRY_MAP[0], EAST_ENTRY_MAP[1], WAYPOINT_PASS_TOL_M, None, "긴 복도 입구 경유"))
            elif in_corridor_now and not in_corridor_goal:
                # 긴 복도(2·3번 방) -> 엘베홀/1번 방: 역순으로 안전 탈출
                legs.append((EAST_ENTRY_MAP[0], EAST_ENTRY_MAP[1], WAYPOINT_PASS_TOL_M, None, "긴 복도 출구 경유"))
                legs.append((WEST_CORNER_MAP[0], WEST_CORNER_MAP[1], WAYPOINT_PASS_TOL_M, None, "엘베홀 코너 경유"))

        legs.append((goal_x, goal_y, DEFAULT_XY_TOLERANCE_M, goal_yaw, "최종 목표 지점"))
        return legs

    def _execute_goal(self, goal_handle) -> NavigateToPose.Result:
        pose_req = goal_handle.request.pose.pose
        goal_x = float(pose_req.position.x)
        goal_y = float(pose_req.position.y)
        q = pose_req.orientation
        goal_yaw = quat_to_yaw(q.x, q.y, q.z, q.w)

        # /tray_robot/odom 최초 수신 대기
        t0 = time.monotonic()
        while self._controller.tray_pose_map is None and time.monotonic() - t0 < 5.0:
            if goal_handle.is_cancel_requested:
                self._controller.stop()
                goal_handle.canceled()
                return NavigateToPose.Result()
            time.sleep(0.05)

        if self._controller.tray_pose_map is None:
            self.get_logger().error("[TrayNavTask] /tray_robot/odom 미수신으로 중단합니다.")
            goal_handle.abort()
            return NavigateToPose.Result()

        dt = 1.0 / CONTROL_RATE_HZ
        last_fb = 0.0
        blocked_since = None
        was_yielding = False
        fb = NavigateToPose.Feedback()
        self._controller.reset_motion_state()

        for lx, ly, tol, align_yaw, label in self._build_legs(goal_x, goal_y, goal_yaw):
            self.get_logger().info(f"[TrayNavTask] {label} 이동 시작 -> ({lx:.2f}, {ly:.2f})")
            while rclpy.ok():
                if goal_handle.is_cancel_requested:
                    self._controller.stop()
                    goal_handle.canceled()
                    return NavigateToPose.Result()

                total_dist = self._controller.distance_to(goal_x, goal_y)
                arrived, _, state = self._controller.step_toward(
                    lx,
                    ly,
                    xy_tolerance=tol,
                    final_goal_dist=total_dist,
                    align_yaw_rad=align_yaw,
                )
                now = time.monotonic()

                if state == "yielding_to_arm":
                    # Arm AMR이 먼저 통과할 때까지 타임아웃 없이 양보 대기
                    blocked_since = None
                    if not was_yielding:
                        was_yielding = True
                        self.get_logger().info(
                            f"[TrayNavTask] Arm AMR 양보 정지 (거리 {self._controller.arm_distance_m:.2f} m)"
                        )
                elif state.startswith("blocked_"):
                    was_yielding = False
                    if blocked_since is None:
                        blocked_since = now
                        self.get_logger().warn(f"[TrayNavTask] 안전 정지 ({state}) — 경로 확보 대기")
                    elif now - blocked_since >= BLOCKED_TIMEOUT_SEC:
                        self._controller.stop()
                        self.get_logger().error(f"[TrayNavTask] 장애물({state}) 타임아웃 중단")
                        goal_handle.abort()
                        return NavigateToPose.Result()
                else:
                    if was_yielding:
                        was_yielding = False
                        self.get_logger().info(
                            f"[TrayNavTask] Arm AMR 안전 거리 확보 ({self._controller.arm_distance_m:.2f} m) -> 주행 재개"
                        )
                    blocked_since = None

                if now - last_fb >= FEEDBACK_INTERVAL_SEC:
                    last_fb = now
                    fb.distance_remaining = float(total_dist)
                    goal_handle.publish_feedback(fb)

                if arrived:
                    break
                time.sleep(dt)

        self._controller.stop()
        goal_handle.succeed()
        self.get_logger().info("[TrayNavTask] 목표 지점 도착 완료!")
        return NavigateToPose.Result()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TrayNavTask()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        node._controller.stop()
    finally:
        node._controller.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
