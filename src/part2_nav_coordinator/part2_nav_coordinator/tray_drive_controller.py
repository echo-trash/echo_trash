"""[Controller] Tray AMR (/tray_robot) 전용 4WS 주행 및 동적 양보(충돌 방지) 제어기.

역할:
  - Arm AMR(0.55 m/s)보다 느린 속도(0.38 m/s)로 추종해 항상 Arm AMR이 먼저 도착하도록 유도한다.
  - 방 간 연속 이동(1 <-> 2 <-> 3 <-> 0) 시 좁은 복도에서 벽에 부딪히지 않도록
    방향 오차가 크면 제자리 회전(4륜 조향) 후 직진한다.
  - 동적 양보(Yield) 로직:
      1) 일반 주행 중 Arm AMR과의 거리가 `YIELD_STOP_DIST_M`(1.20 m) 이내면 즉시 양보 정지
      2) `YIELD_RESUME_DIST_M`(1.45 m) 이상 벌어지거나 Arm이 뒤쪽으로 벗어나면 자동 재출발
      3) 최종 도킹 구간(목표 1.25 m 이내 + Arm 정지 상태)에서는 `DOCK_MIN_CLEARANCE_M`(0.72 m)만
         유지해 로봇팔 적재 거리(~0.90 m)까지 안전하게 근접 합류한다.
"""

from __future__ import annotations

import math
from typing import Optional

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

# ICD(docs/04_ICD_TEMPLATE.md) 기준 토픽 상수
TOPIC_TRAY_CMD_VEL = "/tray_robot/cmd_vel"
TOPIC_TRAY_ODOM = "/tray_robot/odom"
TOPIC_TRAY_SCAN = "/tray_robot/scan"
TOPIC_ARM_ODOM = "/arm_robot/odom"

# map(=arm_robot 시작점 world (-5.97, 2.20)) 기준 tray_robot 시작 오프셋 (-7.81 - (-5.97)) = -1.84 m
DEFAULT_TRAY_ORIGIN_IN_MAP_X = 0.0
DEFAULT_TRAY_ORIGIN_IN_MAP_Y = -1.84

# 속도 및 허용 오차 상수 (Arm 0.55 m/s > Tray 0.38 m/s)
MAX_LINEAR_SPEED_MPS = 0.38
MIN_LINEAR_SPEED_MPS = 0.18
MAX_DRIVE_ANGULAR_RADPS = 0.35
ROTATE_IN_PLACE_SPEED_RADPS = 0.42
MIN_ROTATE_SPEED_RADPS = 0.22
DEFAULT_XY_TOLERANCE_M = 0.14
DEFAULT_YAW_TOLERANCE_RAD = math.radians(15.0)

# 제자리 회전 히스테리시스 (55도 초과 시 제자리 회전 진입 -> 20도 이내로 정렬되면 전진)
ROTATE_ENTER_ERR_RAD = math.radians(55.0)
ROTATE_EXIT_ERR_RAD = math.radians(20.0)

# 동적 양보 및 최종 도킹 충돌 방지 거리 상수 (단위: m)
YIELD_STOP_DIST_M = 1.20
YIELD_RESUME_DIST_M = 1.45
DOCK_ZONE_DIST_M = 1.25
DOCK_MIN_CLEARANCE_M = 0.72
ARM_MOVING_SPEED_EPS = 0.05
FRONT_OBSTACLE_MIN_DIST_M = 0.36
FRONT_SCAN_HALF_ANGLE_RAD = math.radians(26.0)
ARM_BLOCK_CONE_RAD = math.radians(110.0)


def normalize_angle(rad: float) -> float:
    return math.atan2(math.sin(rad), math.cos(rad))


def quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class TrayDriveController:
    """Tray AMR 4WS 주행·동적 양보·도킹 정렬 제어기 (Controller)."""

    def __init__(
        self,
        node: Node,
        tray_origin_in_map_x: float = DEFAULT_TRAY_ORIGIN_IN_MAP_X,
        tray_origin_in_map_y: float = DEFAULT_TRAY_ORIGIN_IN_MAP_Y,
    ) -> None:
        self._origin_x = tray_origin_in_map_x
        self._origin_y = tray_origin_in_map_y

        self._tray_pose_map: Optional[tuple[float, float, float]] = None
        self._arm_pose_map: Optional[tuple[float, float, float]] = None
        self._arm_speed_mps: float = 0.0
        self._front_min_range: float = float("inf")
        self._yielding_to_arm: bool = False
        self._rotating_in_place: bool = False

        self._cmd_pub = node.create_publisher(Twist, TOPIC_TRAY_CMD_VEL, 10)
        node.create_subscription(Odometry, TOPIC_TRAY_ODOM, self._on_tray_odom, 10)
        node.create_subscription(Odometry, TOPIC_ARM_ODOM, self._on_arm_odom, 10)
        node.create_subscription(LaserScan, TOPIC_TRAY_SCAN, self._on_scan, qos_profile_sensor_data)

    @property
    def tray_pose_map(self) -> Optional[tuple[float, float, float]]:
        return self._tray_pose_map

    @property
    def arm_distance_m(self) -> float:
        """현재 Tray AMR과 Arm AMR 사이의 중심 거리(m)를 반환한다."""
        if self._tray_pose_map is None or self._arm_pose_map is None:
            return float("inf")
        return math.hypot(
            self._arm_pose_map[0] - self._tray_pose_map[0],
            self._arm_pose_map[1] - self._tray_pose_map[1],
        )

    def reset_motion_state(self) -> None:
        """새 목표 주행 시작 시 양보·회전 상태를 초기화한다."""
        self._yielding_to_arm = False
        self._rotating_in_place = False

    def _on_tray_odom(self, msg: Odometry) -> None:
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self._tray_pose_map = (
            float(p.x) + self._origin_x,
            float(p.y) + self._origin_y,
            quat_to_yaw(q.x, q.y, q.z, q.w),
        )

    def _on_arm_odom(self, msg: Odometry) -> None:
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        v = msg.twist.twist.linear
        self._arm_pose_map = (float(p.x), float(p.y), quat_to_yaw(q.x, q.y, q.z, q.w))
        self._arm_speed_mps = math.hypot(float(v.x), float(v.y))

    def _on_scan(self, msg: LaserScan) -> None:
        min_r = float("inf")
        for idx, r in enumerate(msg.ranges):
            if 0.28 < r < 25.0:
                ang = msg.angle_min + idx * msg.angle_increment
                if abs(ang) <= FRONT_SCAN_HALF_ANGLE_RAD and r < min_r:
                    min_r = r
        self._front_min_range = min_r

    def stop(self) -> None:
        self._cmd_pub.publish(Twist())

    def distance_to(self, target_x: float, target_y: float) -> float:
        if self._tray_pose_map is None:
            return float("inf")
        return math.hypot(target_x - self._tray_pose_map[0], target_y - self._tray_pose_map[1])

    def _check_arm_yield_or_collision(self, target_x: float, target_y: float, goal_dist: float) -> Optional[str]:
        """Arm AMR과의 상대 위치·이동 상태에 따라 양보 정지 또는 충돌 정지 여부를 판정한다."""
        if self._tray_pose_map is None or self._arm_pose_map is None:
            return None

        tx, ty, _ = self._tray_pose_map
        ax, ay, _ = self._arm_pose_map
        dist = math.hypot(ax - tx, ay - ty)

        # 진행 방향(목표 벡터 기준) ±110도 이내에 Arm이 있을 때만 경로 간섭으로 판정
        path_yaw = math.atan2(target_y - ty, target_x - tx)
        rel_angle = abs(normalize_angle(math.atan2(ay - ty, ax - tx) - path_yaw))
        arm_in_path = rel_angle < ARM_BLOCK_CONE_RAD

        # 최종 도킹 구간(목표 1.25 m 이내 + Arm 정지 상태): 근접 합류 허용
        in_final_docking = (goal_dist <= DOCK_ZONE_DIST_M) and (
            self._arm_speed_mps < ARM_MOVING_SPEED_EPS
        )
        if in_final_docking:
            self._yielding_to_arm = False
            if dist < DOCK_MIN_CLEARANCE_M and arm_in_path:
                return "blocked_by_arm_amr"
            return None

        # 일반 주행 구간: 히스테리시스 양보 (1.20 m 정지 -> 1.45 m 이상 확보 시 재개)
        if self._yielding_to_arm:
            if dist >= YIELD_RESUME_DIST_M or not arm_in_path:
                self._yielding_to_arm = False
                return None
            return "yielding_to_arm"

        if dist <= YIELD_STOP_DIST_M and arm_in_path:
            self._yielding_to_arm = True
            return "yielding_to_arm"
        return None

    def step_toward(
        self,
        target_x: float,
        target_y: float,
        xy_tolerance: float = DEFAULT_XY_TOLERANCE_M,
        final_goal_dist: Optional[float] = None,
        align_yaw_rad: Optional[float] = None,
    ) -> tuple[bool, float, str]:
        """목표 (target_x, target_y[, align_yaw_rad])로 1스텝 주행 명령을 발행한다."""
        if self._tray_pose_map is None:
            self.stop()
            return False, float("inf"), "waiting_odom"

        x, y, yaw = self._tray_pose_map
        dx, dy = target_x - x, target_y - y
        dist = math.hypot(dx, dy)

        # 1) 위치 도달 후 필요하면 최종 자세(yaw) 제자리 정렬
        if dist <= xy_tolerance:
            self._rotating_in_place = False
            if align_yaw_rad is not None:
                yaw_err = normalize_angle(align_yaw_rad - yaw)
                if abs(yaw_err) > DEFAULT_YAW_TOLERANCE_RAD:
                    cmd = Twist()
                    wz = max(-ROTATE_IN_PLACE_SPEED_RADPS, min(ROTATE_IN_PLACE_SPEED_RADPS, yaw_err * 0.9))
                    if abs(wz) < MIN_ROTATE_SPEED_RADPS:
                        wz = math.copysign(MIN_ROTATE_SPEED_RADPS, yaw_err)
                    cmd.angular.z = wz
                    self._cmd_pub.publish(cmd)
                    return False, dist, "aligning_yaw"
            self.stop()
            return True, dist, "arrived"

        # 2) Arm AMR 동적 양보 / 근접 충돌 방지 확인
        gdist = dist if final_goal_dist is None else final_goal_dist
        arm_state = self._check_arm_yield_or_collision(target_x, target_y, gdist)
        if arm_state is not None:
            self.stop()
            return False, dist, arm_state

        # 3) 목표 방위 오차 계산 -> 크면 제자리 회전, 작으면 부드럽게 전진
        heading_err = normalize_angle(math.atan2(dy, dx) - yaw)
        if self._rotating_in_place:
            if abs(heading_err) <= ROTATE_EXIT_ERR_RAD:
                self._rotating_in_place = False
        elif abs(heading_err) > ROTATE_ENTER_ERR_RAD:
            self._rotating_in_place = True

        cmd = Twist()
        if self._rotating_in_place:
            wz = max(-ROTATE_IN_PLACE_SPEED_RADPS, min(ROTATE_IN_PLACE_SPEED_RADPS, heading_err * 0.9))
            if abs(wz) < MIN_ROTATE_SPEED_RADPS:
                wz = math.copysign(MIN_ROTATE_SPEED_RADPS, heading_err)
            cmd.angular.z = wz
            self._cmd_pub.publish(cmd)
            return False, dist, "rotating"

        # 전진 시에만 전방 라이다 장애물 검사 (제자리 회전 중 오탐 정지 방지)
        if self._front_min_range < FRONT_OBSTACLE_MIN_DIST_M:
            self.stop()
            return False, dist, "blocked_by_lidar"

        vx = min(MAX_LINEAR_SPEED_MPS, max(MIN_LINEAR_SPEED_MPS, dist * 0.55))
        wz = 0.0
        if abs(heading_err) > 0.04:
            wz = max(-MAX_DRIVE_ANGULAR_RADPS, min(MAX_DRIVE_ANGULAR_RADPS, heading_err * 0.9))

        cmd.linear.x = vx
        cmd.angular.z = wz
        self._cmd_pub.publish(cmd)
        return False, dist, "driving"
