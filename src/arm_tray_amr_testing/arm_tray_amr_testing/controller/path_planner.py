"""L-shaped corridor waypoint planner and minimal-rotation optimal stop pose selector (Controller)."""

import math
from typing import List, Optional, Tuple

from arm_tray_amr_testing.config.corridor_rooms import (
    ARM_STANDOFF_M,
    CORNER_WAYPOINT,
    CircleObstacle,
    HORIZONTAL_CENTER_Y,
    HORIZONTAL_X_BOUNDS,
    HORIZONTAL_Y_BOUNDS,
    Pose2D,
    ROBOT_FOOTPRINT_RADIUS_M,
    RoomTrashSpec,
    STATIC_OBSTACLES,
    TRAY_BEHIND_OFFSET_M,
    VERTICAL_CENTER_X,
    VERTICAL_X_BOUNDS,
    VERTICAL_Y_BOUNDS,
)


def normalize_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def distance_2d(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class CorridorPathPlanner:
    """임의의 시작/목표 위치 간 L자 복도 안전 경로와 최소 회전 최적 정차 포즈를 계산한다."""

    @staticmethod
    def is_inside_corridor(x: float, y: float) -> bool:
        in_vert = (VERTICAL_X_BOUNDS[0] <= x <= VERTICAL_X_BOUNDS[1]) and (
            VERTICAL_Y_BOUNDS[0] <= y <= VERTICAL_Y_BOUNDS[1]
        )
        in_horiz = (HORIZONTAL_X_BOUNDS[0] <= x <= HORIZONTAL_X_BOUNDS[1]) and (
            HORIZONTAL_Y_BOUNDS[0] <= y <= HORIZONTAL_Y_BOUNDS[1]
        )
        return in_vert or in_horiz

    @staticmethod
    def clamp_to_corridor(x: float, y: float) -> Tuple[float, float]:
        """좌표를 복도 벽 안전 마진 내부로 보정한다."""
        if x < -5.45 and y > -0.68:
            cx = max(VERTICAL_X_BOUNDS[0], min(VERTICAL_X_BOUNDS[1], x))
            cy = max(VERTICAL_Y_BOUNDS[0], min(VERTICAL_Y_BOUNDS[1], y))
            return (cx, cy)
        if x >= -5.45:
            cx = max(HORIZONTAL_X_BOUNDS[0], min(HORIZONTAL_X_BOUNDS[1], x))
            cy = max(HORIZONTAL_Y_BOUNDS[0], min(HORIZONTAL_Y_BOUNDS[1], y))
            return (cx, cy)
        cx = max(VERTICAL_X_BOUNDS[0], min(HORIZONTAL_X_BOUNDS[1], x))
        cy = max(HORIZONTAL_Y_BOUNDS[0], min(VERTICAL_Y_BOUNDS[1], y))
        return (cx, cy)

    @staticmethod
    def _is_clear_of_obstacles(
        xy: Tuple[float, float],
        obstacles: List[CircleObstacle],
        extra_margin: float = 0.08,
    ) -> bool:
        for obs in obstacles:
            min_clear = ROBOT_FOOTPRINT_RADIUS_M + obs.radius + extra_margin
            if distance_2d(xy, (obs.x, obs.y)) < min_clear:
                return False
        return True

    def select_optimal_stop_pose(
        self,
        room: RoomTrashSpec,
        approach_from_xy: Tuple[float, float],
        obstacles: Optional[List[CircleObstacle]] = None,
    ) -> Tuple[Pose2D, Pose2D, str]:
        """벽·장애물 안전거리를 만족하면서 불필요한 회전을 최소화하는 (Arm, Tray) 최적 정차 포즈를 선택한다.

        후보 우선 평가:
          1) 복도 평행 정방향 (corridor_yaw) — 주행 방향 그대로 정차 (회전 최소화)
          2) 복도 평행 역방향 (corridor_yaw + pi) — 반대쪽에서 진입 시 회전 최소화
          3) 쓰레기 정면 회전 (inward_normal 반대 방향) — 평행 일렬이 장애물에 막혔을 때 대체
        """
        obs_list = STATIC_OBSTACLES if obstacles is None else obstacles
        nx, ny = room.inward_normal
        arm_xy = self.clamp_to_corridor(
            room.trash_xy[0] + nx * ARM_STANDOFF_M,
            room.trash_xy[1] + ny * ARM_STANDOFF_M,
        )

        # 접근 방향 각도 추정 (현재 위치 -> Arm 목표 방향)
        dx = arm_xy[0] - approach_from_xy[0]
        dy = arm_xy[1] - approach_from_xy[1]
        approach_yaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 0.3 else room.corridor_yaw

        door_facing_yaw = math.atan2(-ny, -nx)
        candidates = [
            ("parallel_fwd", normalize_angle(room.corridor_yaw), 0.0),
            ("parallel_rev", normalize_angle(room.corridor_yaw + math.pi), 0.0),
            ("face_trash", normalize_angle(door_facing_yaw), 0.65),  # 꼭 필요할 때만 회전 선택
        ]

        best = None
        best_cost = float("inf")
        for label, yaw, mode_penalty in candidates:
            fx, fy = math.cos(yaw), math.sin(yaw)
            tray_xy = (arm_xy[0] - fx * TRAY_BEHIND_OFFSET_M, arm_xy[1] - fy * TRAY_BEHIND_OFFSET_M)

            # 1) Arm & 뒤쪽 1열 Tray 모두 복도 벽 안전 마진 + 장애물 충돌 없음 검사
            if not self.is_inside_corridor(arm_xy[0], arm_xy[1]):
                continue
            if not self.is_inside_corridor(tray_xy[0], tray_xy[1]):
                continue
            if not self._is_clear_of_obstacles(arm_xy, obs_list):
                continue
            if not self._is_clear_of_obstacles(tray_xy, obs_list):
                continue
            # Tray가 쓰레기봉투 자체와 너무 가까워지지 않도록 보호
            if distance_2d(tray_xy, room.trash_xy) < 0.75:
                continue

            # 2) 비용 = 현재 접근 방향 대비 회전량(|Δyaw|) + 정면 회전 페널티
            turn_cost = abs(normalize_angle(yaw - approach_yaw))
            total_cost = turn_cost + mode_penalty
            if total_cost < best_cost:
                best_cost = total_cost
                best = (
                    Pose2D(x=arm_xy[0], y=arm_xy[1], yaw=yaw),
                    Pose2D(x=tray_xy[0], y=tray_xy[1], yaw=yaw),
                    label,
                )

        if best is not None:
            return best

        # 모든 후보가 제약에 걸린 극단적 경우: 기본 평행 포즈를 클램프해 반환
        yaw = normalize_angle(room.corridor_yaw)
        tray_xy = self.clamp_to_corridor(
            arm_xy[0] - math.cos(yaw) * TRAY_BEHIND_OFFSET_M,
            arm_xy[1] - math.sin(yaw) * TRAY_BEHIND_OFFSET_M,
        )
        return Pose2D(arm_xy[0], arm_xy[1], yaw), Pose2D(tray_xy[0], tray_xy[1], yaw), "fallback_parallel"

    def plan_waypoints(
        self,
        start_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
        lane_offset: float = 0.0,
    ) -> List[Tuple[float, float]]:
        """L자 복도 벽을 침범하지 않도록 경유 웨이포인트 리스트를 생성한다."""
        sx, sy = start_xy
        gx, gy = goal_xy

        start_north = sy > -0.60
        goal_north = gy > -0.60
        start_east = sx > -5.50
        goal_east = gx > -5.50

        raw_pts: List[Tuple[float, float]] = []

        if (start_north and goal_east) or (start_east and goal_north):
            cx = max(VERTICAL_X_BOUNDS[0] + 0.2, min(VERTICAL_X_BOUNDS[1] - 0.2, VERTICAL_CENTER_X + lane_offset))
            cy = max(HORIZONTAL_Y_BOUNDS[0] + 0.2, min(HORIZONTAL_Y_BOUNDS[1] - 0.2, HORIZONTAL_CENTER_Y + lane_offset))
            if start_north:
                raw_pts.append((cx, max(sy - 0.8, 0.2)))
                raw_pts.append((cx, cy))
                raw_pts.append((max(gx, -5.20), cy))
            else:
                raw_pts.append((min(sx, -5.20), cy))
                raw_pts.append((cx, cy))
                raw_pts.append((cx, min(gy - 0.5, 1.5)))
        elif start_east and goal_east and distance_2d(start_xy, goal_xy) > 1.2:
            mid_x = gx if abs(sx - gx) > 0.6 else (sx - 0.8 if sx > -3.5 else sx + 0.8)
            cy = max(HORIZONTAL_Y_BOUNDS[0] + 0.2, min(HORIZONTAL_Y_BOUNDS[1] - 0.2, HORIZONTAL_CENTER_Y + lane_offset))
            if abs(sx - gx) > 0.8:
                raw_pts.append((mid_x, sy))
            else:
                raw_pts.append((mid_x, cy))
        elif (not start_east) and (not goal_east) and abs(sy - gy) > 1.5:
            # 세로 복도 직진 시 목표 X선에 자연스럽게 합류 (불필요한 지그재그 최소화)
            cx = max(VERTICAL_X_BOUNDS[0] + 0.2, min(VERTICAL_X_BOUNDS[1] - 0.2, 0.5 * (sx + gx) + 0.35 * lane_offset))
            raw_pts.append((cx, 0.5 * (sy + gy)))
        elif (not start_north and not start_east and goal_east) or (start_east and not goal_north and not goal_east):
            cy = max(HORIZONTAL_Y_BOUNDS[0] + 0.2, min(HORIZONTAL_Y_BOUNDS[1] - 0.2, HORIZONTAL_CENTER_Y + lane_offset))
            cx = max(sx, CORNER_WAYPOINT[0] + 0.4) if goal_east else min(sx, CORNER_WAYPOINT[0] + 0.4)
            raw_pts.append((cx, cy))

        raw_pts.append(self.clamp_to_corridor(gx, gy))

        filtered: List[Tuple[float, float]] = []
        prev = start_xy
        for pt in raw_pts:
            clamped = self.clamp_to_corridor(pt[0], pt[1])
            if distance_2d(prev, clamped) >= 0.20:
                filtered.append(clamped)
                prev = clamped
        if not filtered:
            filtered.append(self.clamp_to_corridor(gx, gy))
        return filtered

    @staticmethod
    def _point_to_segment_dist(
        p: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]
    ) -> float:
        vx, vy = b[0] - a[0], b[1] - a[1]
        wx, wy = p[0] - a[0], p[1] - a[1]
        seg_len_sq = vx * vx + vy * vy
        if seg_len_sq < 1e-8:
            return distance_2d(p, a)
        t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len_sq))
        proj = (a[0] + t * vx, a[1] + t * vy)
        return distance_2d(p, proj)

    def compute_tray_behind_alignment_pose(
        self,
        arm_pose: Pose2D,
        behind_offset: float = TRAY_BEHIND_OFFSET_M,
    ) -> Pose2D:
        """Arm 실제 위치 기준 바로 뒤쪽 1열(종대) 목표를 계산한다."""
        fwd_x = math.cos(arm_pose.yaw)
        fwd_y = math.sin(arm_pose.yaw)
        tx, ty = self.clamp_to_corridor(
            arm_pose.x - fwd_x * behind_offset,
            arm_pose.y - fwd_y * behind_offset,
        )
        return Pose2D(x=tx, y=ty, yaw=normalize_angle(arm_pose.yaw))

    def plan_tray_behind_waypoints(
        self,
        tray_xy: Tuple[float, float],
        arm_pose: Pose2D,
        behind_offset: float = TRAY_BEHIND_OFFSET_M,
    ) -> Tuple[Pose2D, List[Tuple[float, float]]]:
        """Tray가 정지한 Arm 몸체를 건드리지 않고 뒤쪽 1열 목표까지 진입하는 웨이포인트를 생성한다."""
        tray_goal = self.compute_tray_behind_alignment_pose(arm_pose, behind_offset)
        arm_xy = (arm_pose.x, arm_pose.y)
        goal_xy = (tray_goal.x, tray_goal.y)

        same_horizontal = tray_xy[0] > -5.50 and goal_xy[0] > -5.50
        same_vertical = tray_xy[0] <= -5.50 and goal_xy[0] <= -5.50
        if same_horizontal or same_vertical:
            wps = [goal_xy]
        else:
            wps = self.plan_waypoints(tray_xy, goal_xy, lane_offset=0.0)

        left_x, left_y = -math.sin(arm_pose.yaw), math.cos(arm_pose.yaw)
        fwd_x, fwd_y = math.cos(arm_pose.yaw), math.sin(arm_pose.yaw)
        cand_a = self.clamp_to_corridor(arm_pose.x - fwd_x * 1.10 + left_x * 1.00, arm_pose.y - fwd_y * 1.10 + left_y * 1.00)
        cand_b = self.clamp_to_corridor(arm_pose.x - fwd_x * 1.10 - left_x * 1.00, arm_pose.y - fwd_y * 1.10 - left_y * 1.00)
        detour = cand_a if distance_2d(tray_xy, cand_a) <= distance_2d(tray_xy, cand_b) else cand_b

        safe_wps: List[Tuple[float, float]] = []
        prev = tray_xy
        for pt in wps:
            if self._point_to_segment_dist(arm_xy, prev, pt) < 0.92:
                if distance_2d(prev, detour) > 0.25 and distance_2d(detour, pt) > 0.25:
                    safe_wps.append(detour)
            safe_wps.append(pt)
            prev = pt

        return tray_goal, safe_wps
